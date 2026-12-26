---
layout: post
title: "Prefill vs Decode"
date: 2026-09-21
categories: [Tech, machine-learning, llm]
tags: [machine-learning, llm, systems, inference, kv-cache]
description: "Reading a prompt and writing an answer use the GPU in opposite ways, and a lot of LLM serving follows from that."
---

When you send a prompt to an LLM, the GPU does two quite different jobs. First it reads your prompt, which is called prefill. Then it writes the answer one token at a time, which is called decode. On the same GPU, a token in the prompt can be over 100 times cheaper than a token in the answer. This post is about why, and what serving systems do about it.

I'll use a model with 7 billion parameters. At 16 bits, or two bytes, each, that is 14 GB of weights. It runs on an A100 with 80 GB of memory. According to [NVIDIA](https://www.nvidia.com/en-us/data-center/a100/), that GPU does $$312 \times 10^{12}$$ FLOPs per second and reads about $$2 \times 10^{12}$$ bytes per second. (In the [inference arithmetic posts](/blog/2026/transformer-inference-arithmetic-part-1/) I used the 40 GB version, which has slower memory, so the ratios there are a bit different.)

## Two phases

The model predicts one token, adds it to the text, and runs again. It has no memory between runs, so the simple way is to give it the whole text every time. For the prompt "The cat sat" that looks like this.

| Run | Text going in      | Token coming out |
| --- | ------------------ | ---------------- |
| 1   | The cat sat        | on               |
| 2   | The cat sat on     | the              |
| 3   | The cat sat on the | mat              |

Run 3 processes five tokens, and four of them were already processed in run 2. With a prompt of 1,000 tokens and an answer of 200, the last run processes 1,199 tokens (the prompt and the 199 tokens written so far), and only one of them is new.

The repeated work isn't needed, because an earlier token never sees the ones after it, and so nothing computed for it changes when the text grows. All that later tokens need from it is its key and value vectors, so we store those in the KV cache.

In prefill, the whole prompt is known. All its tokens go through the model in one pass, which fills the cache and gives the first token of the answer. In decode, each pass takes only the newest token, reads the cache, and gives the next one. These passes can't run in parallel, because each one needs the token the previous one produced.

## Why one is so much cheaper

In both phases, a pass has to read all 14 GB of weights from the GPU's memory. They don't fit in the small memory next to the compute units, so they are read again every time. That takes 14 GB / 2 TB/s = 7 ms.

A decode pass uses each weight for a single token. Using a weight means one multiply and one add, so 7 billion weights take about 14 billion FLOPs. At $$312 \times 10^{12}$$ per second that is 0.045 ms. The GPU reads and computes at the same time, so the pass takes as long as the slower one, 7 ms. The compute units work for 0.045 of those 7 ms and are idle for more than 99% of the time. Decode is limited by memory bandwidth.

A prefill pass for a 512 token prompt reads the weights once and uses each of them 512 times. Now the math takes 512 × 0.045 = 23 ms, which is longer than the 7 ms read. Prefill is limited by compute.

So 512 tokens take 23 ms in prefill. In decode, the same 512 tokens would take 512 passes of 7 ms, or 3.6 seconds. That is about 156 times slower.

The 156 comes from the GPU. A token costs 7 ms of reading in decode and 0.045 ms of math in prefill. The read is 14 billion bytes and the math is 14 billion FLOPs, so the only difference is how fast the GPU does each. It computes $$312 \times 10^{12}$$ per second and reads $$2 \times 10^{12}$$, and $$312 / 2 = 156$$. That is also how many tokens have to share one read of the weights before the math takes longer than the read.

It follows that a prompt shorter than about 156 tokens takes the same 7 ms whatever its length. Very long prompts cost more than this simple picture says, because the attention part grows with the square of the length.

All of these are ideal numbers. A real GPU is slower in both phases, so the exact ratio will be different.

## Batching helps decode, up to a point

If decode is slow because each weight is used once, the obvious thing is to use it for more requests. Take 64 users, run their next tokens in one pass, and each weight is used 64 times. [Batching LLM Inference](/blog/2026/batching-llm-inference/) is about how servers do this.

You don't get 64 times the throughput though, because the KV cache isn't shared. Every request has its own, and it all has to be read at every step. A typical 7B model has 32 layers and vectors of 4,096 numbers. For each token it keeps a key and a value in every layer, at two bytes per number, which is $$2 \times 32 \times 4096 \times 2$$ bytes, or about 0.5 MB.

A request with 1,024 tokens then has about 0.54 GB of cache. Alone, its step reads 14 + 0.54 GB, which takes 7.3 ms at 2 TB per second. With 64 such requests the cache is 34 GB, more than the weights, and the step reads 14 + 34 = 48 GB in 24 ms. So the step gives 64 times as many tokens but takes 3.3 times as long, and the throughput goes up about 19 times.

Batching does little for prefill. One long prompt already keeps the compute units busy.

## When they share a GPU

There are two numbers users notice. The time to first token is the wait in the queue plus the prefill. After that, the time between tokens is the length of a decode step.

If both phases run on the same GPU, they get in each other's way. When someone sends a very long prompt, its prefill can take much longer than a decode step, and everyone else's answer stops until it is done.

<figure class="fig" markdown="0">{% include figures/prefill-stall.svg %}</figure>

The usual fix is chunked prefill, from [Sarathi-Serve](https://arxiv.org/abs/2403.02310). The prompt is cut into pieces and one piece is added to each decode step. The decode step wasn't using its compute anyway, so a piece of the right size costs little. The person with the long prompt waits a bit longer, and everyone else keeps getting tokens.

You can also run the two phases on separate GPUs, as in [DistServe](https://arxiv.org/abs/2401.09670) and [Splitwise](https://arxiv.org/abs/2311.18677). They no longer interfere, but the KV cache has to be copied from one GPU to the other.

[Speculative decoding](https://arxiv.org/abs/2211.17192) makes decode look more like prefill. A small model guesses the next few tokens, and the large model checks all of them in one pass. When the guesses are good, you get several tokens for one read of the weights.

And if many prompts start the same way, for example with a long system prompt, their cache for that part is identical. You can keep it and skip that part of the prefill.
