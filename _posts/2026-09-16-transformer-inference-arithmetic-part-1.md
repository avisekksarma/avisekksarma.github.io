---
layout: post
title: "Transformer Inference Arithmetic, Part 1"
date: 2026-09-16
categories: [Tech, machine-learning, llm]
tags: [machine-learning, llm, systems, transformers, inference, gpu]
series: "Transformer Inference Arithmetic"
series_part: 1
description: "How big the KV cache gets, and why a GPU generating text spends most of its time waiting on memory."
---

These are my notes on [kipply's Transformer Inference Arithmetic](https://kipp.ly/p/transformer-inference-arithmetic). The original covers a lot of ground quickly, so I redid the numbers with a single example that runs through both posts. This part covers the KV cache, why generation waits on memory, and how many conversations fit on the GPUs. [Part 2](/blog/2026/transformer-inference-arithmetic-part-2/) splits the model across GPUs and compares the estimates with a real benchmark.

The example is a model with $$d = 8192$$ and 64 layers. From [the parameter count](/blog/2026/counting-transformer-parameters/), its blocks have $$12 \times 64 \times 8192^2 \approx 51.5$$ billion parameters. The embedding table adds about 0.4 billion, so it is a 52B model. At 16 bits, or two bytes, per number, it takes 104 GB. Eight people are chatting with it, and each conversation is 2,048 tokens long so far.

It runs on A100s with 40 GB of memory. According to [NVIDIA](https://developer.nvidia.com/blog/nvidia-ampere-architecture-in-depth/), one of those can do $$312 \times 10^{12}$$ floating point operations per second (FLOPs) and read 1,555 GB per second from its memory. I'll round that to $$1.5 \times 10^{12}$$ bytes, as kipply does. A real program never quite reaches these speeds, so every time below is a best case.

## The KV cache

In every layer, attention lets a token collect information from the tokens before it. To do that, each token's vector is multiplied by three learned matrices, which gives three new vectors. The query describes what this token is looking for. The key describes what it has to offer to others, and the value is the content it passes on if it gets picked.

Take the sentence "The capital of France is". When the model works on "is", it compares the query of "is" with the key of every token so far, including its own. Each comparison is a dot product and gives one number. Softmax turns those numbers into weights that add up to one, and the result is the sum of all the values, each multiplied by its weight. If "France" gets a large weight, most of what "is" receives comes from the value of "France".

A model writes one token at a time, and each new token needs the keys and values of all the tokens before it. An old token can't see anything that comes after it, so its key and value never change. We compute them once and keep them. That is the KV cache. Queries aren't kept, because a token's query is only used while that token is being processed.

For each token we store two vectors (the key and the value) in each of the 64 layers. Each vector has 8,192 numbers, and each number takes two bytes.

$$2 \times 2 \times 64 \times 8192 = 2{,}097{,}152 \text{ bytes} = 2 \text{ MiB}$$

Two megabytes for a single token is a lot. One conversation of 2,048 tokens takes 2,048 × 2 MiB = 4 GiB, and our eight take 32 GiB.

What do we get for that? A matrix multiply costs about two FLOPs per weight, one multiply and one add, so running one token through the 51.5 billion weights in the blocks takes about 103 billion FLOPs. With the cache, a step for eight conversations processes eight tokens, the newest one in each. Without it, a step would process the 2,048 old tokens of every conversation again along with the new one. That is $$8 \times 2049$$ tokens instead of 8, so about 2,000 times more work.

The cache doesn't make long contexts free. The new token still has to be compared with every cached one, so each step gets a little slower as the conversation grows.

## Waiting on memory

The weights live in the GPU's main memory (HBM). The on-chip memory next to the compute units is far too small to hold them, so every step has to read all the weights again. For our model that is 104 GB per step.

The model doesn't fit on one A100, so I'll use four and assume the work splits evenly. (Why four and not three comes at the end.) Together they read four times as fast as one, so reading the weights takes

$$\frac{104 \times 10^9}{4 \times 1.5 \times 10^{12}} \approx 17.3 \text{ ms}$$

and the 103 billion FLOPs for one token take

$$\frac{103 \times 10^9}{4 \times 312 \times 10^{12}} \approx 0.083 \text{ ms}$$

The GPU can read and compute at the same time, so a step takes as long as the slower of the two. Here that is the read, which takes about 200 times longer (17.3 / 0.083). The compute units are idle almost the whole time.

Batching fixes this. If eight conversations are processed together, the weights are still read once, and each weight is used eight times. The math goes up to 8 × 0.083 = 0.66 ms and the step still takes 17.3 ms, so we get eight tokens for the price of one.

<figure class="fig" markdown="0">{% include figures/batch-crossover.svg %}</figure>

This works until the math takes as long as the read. We can work out where that happens. Say the model has $$P$$ weights and the batch is $$B$$. Reading is $$2P$$ bytes, and the math is $$2PB$$ FLOPs, two per weight for each token. The two take the same time when

$$\frac{2P}{1.5 \times 10^{12}} = \frac{2PB}{312 \times 10^{12}}$$

The $$2P$$ is on both sides, so the size of the model cancels and we are left with $$B = 312 / 1.5 = 208$$. It is just how fast the GPU computes divided by how fast it reads. Below a batch of 208 the step is memory-bound and extra conversations are nearly free. Above it the step is compute-bound, and doubling the batch doubles the time.

Processing the prompt is a different story. All 2,048 tokens are known in advance, so they go through together and act like a batch of 2,048. That is far past 208. The math takes 2,048 × 0.083 ms, or about 170 ms, against the same 17.3 ms read. I wrote more about this in [Prefill vs Decode](/blog/2026/prefill-vs-decode/).

The same ratio also tells you when the cache isn't worth having. If you have fewer than about 208 tokens in total, recomputing all of them is like running a batch of that size. The math still takes no longer than reading the weights, which you have to do anyway. This one is kipply's observation.

## What fits

So we want a batch of about 208. Can we get there?

The weights need 104 GB, which means at least three A100s. Three have 3 × 40 = 120 GB, so there are 16 GB left for the cache. At 2 MiB per token that is about 7,600 tokens. Our eight conversations have 8 × 2,048 = 16,384 tokens, so more than half of them don't fit.

Four have 160 GB. That leaves 56 GB, which at 2 MiB per token is about 26,700 tokens. Divide by 2,048 and you get 13 conversations. In practice it is fewer, since the runtime needs some memory too.

Thirteen is nowhere near 208. We run out of memory long before the compute units have enough to do, and this is the normal situation when serving a large model.

The most direct fix is a smaller cache. Attention is split into heads that work side by side, and our model has 64 of them. Each has its own queries, keys and values. With grouped-query attention, several query heads share one set of keys and values. If every 8 query heads share one, there are 8 sets instead of 64. The cache is then 8 times smaller, 256 KiB per token instead of 2 MiB, and the same 56 GB holds 8 times as many conversations, 8 × 13 = 104. This is a big reason why most recent open models use it.

[Part 2](/blog/2026/transformer-inference-arithmetic-part-2/) looks at what I skipped here, which is what it costs four GPUs to work on one model.
