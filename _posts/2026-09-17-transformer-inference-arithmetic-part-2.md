---
layout: post
title: "Transformer Inference Arithmetic, Part 2"
date: 2026-09-17
categories: [Tech, machine-learning, llm]
tags: [machine-learning, llm, systems, transformers, inference, gpu]
series: "Transformer Inference Arithmetic"
series_part: 2
description: "What it costs to split a model across GPUs, when more GPUs stop helping, and how far the estimates are from a real benchmark."
---

[Part 1](/blog/2026/transformer-inference-arithmetic-part-1/) took a 52B model with eight conversations of 2,048 tokens each and found that it needs four A100s. I assumed the work splits evenly across them and said nothing about what the split costs. This post fills that in, adds up a full step, and compares the method with a real measurement. As before, this follows [kipply's post](https://kipp.ly/p/transformer-inference-arithmetic).

These are the numbers from part 1 that I'll use again. The model has 64 layers and $$d = 8192$$, and its weights take 104 GB. One A100 reads $$1.5 \times 10^{12}$$ bytes and does $$312 \times 10^{12}$$ FLOPs per second. Four of them read all the weights in 17.3 ms and do the math for one token in 0.083 ms.

## Splitting the matrices

With tensor parallelism, every large matrix is cut into four and each GPU keeps one piece. Each GPU then reads a quarter of the weights and does a quarter of the math.

The catch is that some results are only partial. $$W_q$$, $$W_k$$ and $$W_v$$ can be cut by attention head, so each GPU works on its own heads and doesn't need the others. $$W_o$$ mixes all the heads together. Each GPU can only compute its share of that sum, and the shares have to be added up before the next layer can start. The MLP is the same, where $$W_1$$ can stay local and $$W_2$$ needs a sum.

<figure class="fig" markdown="0">{% include figures/tensor-parallel.svg %}</figure>

Adding up partial results across GPUs and giving everyone the total is called an all-reduce. There are two per block, so our 64 layers need 2 × 64 = 128 of them per step.

## What the communication costs

There is a fixed cost to start each one and a cost for the bytes it sends.

For the fixed cost, kipply uses 8 microseconds per message, taken from a paper that measured the older V100. It is a guess for the A100, but it gives the right order of magnitude. 128 all-reduces at 8 µs is about 1 ms. An all-reduce is usually done in two rounds, one to add up the pieces and one to hand out the result. If each round pays the 8 µs, it is 2 ms. I'll use 1 ms below.

The bytes hardly matter for us. Each all-reduce covers one vector per conversation. That is 8 vectors of 8,192 numbers at two bytes each, or 128 KiB. In each of the two rounds, a GPU sends the three quarters that belong to the other GPUs, so it sends 1.5 times the 128 KiB, about 200 KB. All 128 all-reduces add up to about 25 MB. The links between A100s move 300 GB per second in each direction, so this takes 25 MB / 300 GB/s, or about 0.08 ms.

The bytes grow with the batch. With 500 conversations instead of 8 there are 62.5 times as many, and 0.084 ms becomes 5.2 ms. Then it does matter.

## Adding up one step

Here is the whole step for eight conversations on four GPUs.

| Part                             |    Time |
| -------------------------------- | ------: |
| Reading the weights              | 17.3 ms |
| Reading the KV cache             |  5.7 ms |
| Starting 128 all-reduces         |    1 ms |
| Math (overlaps with the reading) | 0.66 ms |

The math is 8 × 0.083 ms, and the first and third lines are from above. The cache line is new. Attention has to read all 32 GiB of the cache at every step. That is 8 GiB per GPU, and at 1.5 TB per second it takes 5.7 ms.

The math that goes with the cache is tiny. The new token compares its query with 2,049 keys and adds up 2,049 values, each 8,192 numbers long, in 64 layers. At two FLOPs per number that is $$2 \times 2 \times 2049 \times 8192 \times 64 \approx 4.3$$ billion FLOPs, only 4% of the 103 billion the rest of the model needs per token. But the read is about a quarter of the step, so if you only count FLOPs you miss it.

The math happens during the reads, so it doesn't add anything. The total is 17.3 + 5.7 + 1 = 24 ms. Each person gets one token per step, and 1 / 0.024 s is about 42 tokens per second. For eight people that is about 330. With the smaller cache from the end of part 1 (8 sets of keys and values instead of 64), the cache read is 8 times shorter, 0.7 ms, and the step takes 19 ms.

## Total speed and speed per person

A bigger batch gives more tokens per second in total, but past a point each person gets theirs more slowly. To see how far that goes, leave the cache out and pretend that 500 conversations fit in memory.

The step is then three things added up. The first is the read or the math, whichever is slower. The read is always 17.3 ms, and the math is 0.0826 ms per token (the 0.083 from before with one more digit), so 41.3 ms for 500. The second is the 1 ms to start the all-reduces. The third is sending the bytes, which was 5.2 ms for 500 and is 2.2 ms for 208.

| Batch | One step                 | Per person |    Total |
| ----: | ------------------------ | ---------: | -------: |
|     1 | 17.3 + 1 = 18.3 ms       |       55/s |     55/s |
|   208 | 17.3 + 1 + 2.2 = 20.5 ms |       49/s | 10,100/s |
|   500 | 41.3 + 1 + 5.2 = 47.5 ms |       21/s | 10,500/s |

Each person gets one token per step, so their speed is one divided by the step time. The total is that times the batch size.

Going from 1 to 208, which is the crossover from part 1, each person loses little and the total goes up almost 200 times. Going from 208 to 500, the total hardly changes and everyone gets less than half the speed. So one speed number for a server doesn't say much unless you know the batch size.

## Would more GPUs help?

Yes, but less each time. With four GPUs the weight and cache reads take 17.3 + 5.7 = 23 ms. With eight they take half of that, 11.5 ms, while the 1 ms of all-reduce startup stays. With sixteen the reads are down to about 5.8 ms and the startup is still there. And each time you are paying for twice as many GPUs.

Large batches have a different limit. There the step is compute-bound, and the question is whether each GPU has enough math to do for the bytes it sends. An A100 can do $$312 \times 10^{12}$$ FLOPs in the time it sends $$300 \times 10^9$$ bytes, so it needs 312,000 / 300 = 1,040 FLOPs for every byte it sends to stay busy.

The tightest spot is $$W_o$$. It has $$d^2$$ weights at two FLOPs each, so for a batch of $$B$$ on $$N$$ GPUs, each GPU does $$2Bd^2/N$$ FLOPs. Then it sends its results. The vectors are $$2Bd$$ bytes, and in each of the two rounds a GPU sends the $$(N-1)/N$$ of them that belongs to the others. That makes $$4Bd(N-1)/N$$ bytes. Dividing the FLOPs by the bytes gives

$$\frac{d}{2(N-1)}$$

The batch size cancels, so a bigger batch won't help. For our model on four GPUs this is 8192 / 6 = 1,365, just above the 1,040 we need. On eight it is 8192 / 14 = 585, and that layer spends more time sending than computing. $$W_2$$ in the MLP is four times as big as $$W_o$$ and sends the same bytes, so its ratio is four times higher. On sixteen GPUs that is 4 × 8192 / 30 = 1,092, still just enough.

## Compared with a real run

All of this is best case arithmetic, so how far off is it? kipply ran a 13B model (40 layers, $$d = 5120$$) with NVIDIA's FasterTransformer, using a 512 token context and a batch of one.

|                           | Estimate | Measured |
| ------------------------- | -------: | -------: |
| One token, one GPU        |  16.8 ms |  22.0 ms |
| One token, two GPUs       |   9.4 ms |  13.5 ms |
| 512 token prompt, one GPU |  41.3 ms |  63.2 ms |

The measured times are kipply's, and the estimates come from the same method as above. The blocks have $$12 \times 40 \times 5120^2 \approx 12.6$$ billion weights, or 25.2 GB. Reading that at 1.5 TB per second takes 16.8 ms. Two GPUs take half, 8.4 ms, plus about 1 ms that kipply estimates for communication. For the prompt the math is slower than the read. It is 512 tokens × 25.2 billion FLOPs, which takes 41.3 ms at $$312 \times 10^{12}$$ per second.

kipply also recorded a profile, which shows how long each operation took, and it explains most of the gap. On one GPU, the memory reached about 90% of its rated speed, so the read took 16.8 / 0.9 = 18.7 ms. Another 2.2 ms went to small operations like layer norm and softmax. The last millisecond or so is a mix of sampling, embeddings and the time to launch each operation.

The small operations are easy to miss because they do almost no math. A layer norm only needs a few FLOPs per number, but it has to read the whole vector from memory and write it back. If the next operation is a separate GPU program, it reads the same vector again. Combining several of them into one program keeps the data on the chip in between, which is called kernel fusion. The math stays the same and there are fewer trips to memory.

On two GPUs, the profile shows about 1.7 ms of communication instead of the estimated 1, and the small operations took as long as before. Those are the parts that don't shrink when you add GPUs.

The prompt is compute-bound, so there the gap comes from the math. One MLP matrix has $$4 \times 5120^2$$ weights, so for 512 tokens it needs $$2 \times 512 \times 4 \times 5120^2$$ FLOPs. At the rated speed that takes 344 µs. It took 476, so it ran at 72% of the rated speed. An attention matrix is a quarter of the size and should take 86 µs. The one in the profile took 159, only 54%.

So the estimates come out at 65 to 76% of the measured times (41.3 / 63.2 for the prompt and 16.8 / 22.0 for one GPU). They are too optimistic, but they are right about what the GPU is waiting for in each case. For a new model you can go in the same order. Check how many GPUs the weights need, how many tokens of cache fit in what is left, and whether the batch you can reach is above or below the crossover. That takes a few minutes, and it tells you what to look at first when you do run a benchmark.
