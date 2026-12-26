---
layout: post
title: "PagedAttention"
date: 2026-09-26
categories: [Tech, machine-learning, llm]
tags: [machine-learning, llm, systems, inference, kv-cache]
description: "How vLLM stores the KV cache in small blocks, like an operating system does with memory, and fits more requests on the GPU."
---

How many requests a GPU can serve at once usually comes down to memory. The weights take a fixed amount, and what is left goes to the KV cache, the keys and values that every request keeps for each of its tokens. The [vLLM paper](https://arxiv.org/abs/2309.06180) found that serving systems at the time were wasting most of that space. Its fix, PagedAttention, is borrowed from how operating systems manage memory.

The paper's running example is OPT-13B on an A100 with 40 GB of memory. Its 13 billion weights take two bytes each, so 26 GB. Some memory is needed for other things while the model runs, and the paper has about 12 GB left for the cache.

Each token needs a key and a value in each of the model's 40 layers. Those are vectors of 5,120 numbers at two bytes each, so one token takes $$2 \times 40 \times 5120 \times 2$$ bytes, or about 800 KB. Divide 12 GB by 800 KB and there is room for about 15,000 tokens.

## Where the memory goes

You don't know how long an answer will be until the model stops. Older systems like Orca kept each request's cache in one continuous piece of memory, so they had to reserve enough for the longest possible answer. OPT-13B can handle at most 2,048 tokens, and 2,048 × 800 KB is about 1.6 GB per request. Only 7 of those fit in 12 GB, even if most of them stop after a few hundred tokens.

<figure class="fig" markdown="0">{% include figures/kv-contiguous.svg %}</figure>

Memory gets lost in three ways. Some of it is reserved for tokens that will come later, and nobody else can use it until then. Some is reserved for tokens that never come, because the answer was short. And some is free but in gaps that are too small. In the figure 12 slots are free, but they are split into 7 and 5, so request D doesn't fit.

The authors ran these older systems and measured how much of the cache memory held actual tokens. Depending on the system, it was between 20% and 38%.

## Blocks

Operating systems had this problem with programs long ago. The solution was to cut memory into small pages of equal size, give a program pages from wherever there is room, and keep a table of where each one went. The program sees one continuous piece of memory and never knows that it is scattered.

vLLM does the same with the cache. Memory is cut into blocks that hold 16 tokens each by default. Every request has a block table that says where its first block is, where its second block is, and so on. The figure uses blocks of 4 to keep it small.

<figure class="fig" markdown="0">{% include figures/kv-blocks.svg %}</figure>

When request A computes attention, it goes through its table in order and reads blocks 7, 1 and 3. It sees the same tokens in the same order as before, so the result is the same. The attention code did have to be rewritten to look things up this way, and that rewritten attention is what the name PagedAttention refers to.

When A produces a new token, it goes into the next empty spot of its last block. If that block is full, A gets any free block and adds it to the table.

Take a request with a prompt of 6 tokens, still with blocks of 4. It starts with two blocks and 2 empty spots. Tokens 7 and 8 fill those. Token 9 needs a third block, and tokens 10 and 11 go into it. If the answer ends there, the request has used three blocks with 1 spot empty, and all three go back to the free list. If it had to reserve space for a maximum of 16 tokens, it would have held all 16 spots from start to end.

All three kinds of waste mostly disappear. Nothing is reserved for later. A request can only waste the empty part of its last block, which is at most 15 of its 16 spots. And since all blocks are the same size, any free block fits any request. In the same measurement as before, vLLM used about 96% of the cache memory for actual tokens.

The block size is a compromise. Large blocks leave more empty space at the end, and very small ones make reading the cache slower. The authors tried different sizes and found that 16 works well.

## Sharing blocks

The table also makes it possible for two requests to use the same block. If you ask for three answers to one prompt, the cache for the prompt is the same for all of them, so it is stored once and all three tables point to it.

When one of them has to write into a shared block, it first gets its own copy. Operating systems do the same thing after a `fork()`, where it is called copy on write. A count of how many tables point to each block tells vLLM when it can be freed.

## Running out of blocks

Reserving for the worst case has one advantage, which is that a running request can never run out of space. vLLM gives that up. It lets requests in based on what they need now, and they all keep growing. At some point a request needs a new block and there are none.

It can't simply wait. The other requests are growing too, and if all of them wait for memory, none of them finishes and nothing gets freed. So vLLM evicts the request that arrived last.

<figure class="fig" markdown="0">{% include figures/kv-preemption.svg %}</figure>

It takes away all of that request's blocks, not just one. A request needs its entire cache to produce the next token, so with a block missing it couldn't do anything with the rest. The text it has written so far is kept, and it continues when there is space again.

Its cache can come back in two ways. One is to copy it to the CPU's memory and back. The other is to throw it away and compute it again. That sounds wasteful, but it is much faster than it was the first time. The tokens were generated one by one, and now they are all known, so they can go through the model in a single pass like a prompt.

We can estimate how much faster. A 40 GB A100 reads about 1.5 TB per second and does about $$312 \times 10^{12}$$ operations per second, according to [NVIDIA](https://developer.nvidia.com/blog/nvidia-ampere-architecture-in-depth/). Every pass has to read all 26 GB of weights, which takes 26 / 1,500 s, or about 17 ms. The math for one token is one multiply and one add per weight, so 26 billion operations, and that takes only 0.083 ms.

Now take a request with a prompt of 100 tokens that has written 400 tokens when it is evicted. Writing them took 400 passes of 17 ms each, about 7 seconds. Computing the cache again is a single pass over all 500 tokens. The weights are read once, which takes 17 ms, and the math takes 500 × 0.083 = 42 ms. The GPU does both at the same time, so the pass takes about 42 ms. A real GPU is slower than this, but the gap is so big that it doesn't change the conclusion. [Prefill vs Decode](/blog/2026/prefill-vs-decode/) goes through the same calculation in more detail.

The paper found the two about equally fast at normal block sizes. vLLM now recomputes by default.

If memory is very tight, requests can be evicted again and again, and the GPU spends its time rebuilding caches. Most answers are much shorter than the limit though, so usually the bet pays off.

## What it gains

Go back to the 15,000 tokens. With 2,048 reserved for each request, 7 fit. In the chat data the authors tested with (ShareGPT), a prompt has about 161 tokens on average and an answer about 338, so a whole request is about 500. With blocks, 15,000 / 500 = 30 of those fit.

More requests in a batch means more tokens per second, because each step reads the weights once for all of them. That read is the 17.3 ms from before. Each request adds the time to read its own cache, which is 500 tokens × 800 KB = 0.4 GB, or about 0.27 ms.

With 7 requests a step takes 17.3 + 7 × 0.27 = 19.2 ms and gives 7 tokens, so about 360 tokens per second. With 30 it takes 17.3 + 30 × 0.27 = 25.4 ms and gives 30 tokens, so about 1,180 per second. That is about three times as much from the same GPU and the same model.

That is only an estimate, but it is close to what the authors measured, which is 2 to 4 times the throughput of earlier systems at the same latency. The last part matters, because any server can look fast if its users are allowed to wait forever. So the authors send requests at a higher and higher rate and measure how long users wait per token. At low rates every system is fine. Close to the most a system can handle, requests start to queue and the wait shoots up. A system that fits more requests in memory reaches that point later. You pick a wait that is acceptable and compare how many requests per second each system handles before it gets there.

vLLM was also compared with a version of Orca that is told in advance how long every answer will be. Even against that, on real chat data, vLLM handles 1.7 to 2.7 times as many requests. Knowing the length only removes one kind of waste. The space still sits empty until the tokens arrive, and the gaps are still there.
