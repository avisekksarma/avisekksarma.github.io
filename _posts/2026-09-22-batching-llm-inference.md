---
layout: post
title: "Batching LLM Inference"
date: 2026-09-22
categories: [Tech, machine-learning, llm]
tags: [machine-learning, llm, systems, inference, batching]
description: "How servers run many requests at once, why static batching wastes the GPU, and what continuous batching changes."
---

Serving an LLM one request at a time leaves an expensive GPU mostly idle. Systems like vLLM, TensorRT-LLM and SGLang exist largely to keep it busy with many requests at once, without making any one of them wait too long. The basic tool is batching, and how you do it makes a big difference.

## Why batching works

Each step of generation produces one new token for every request being served. In that step the GPU does two things at the same time. It reads the model's weights from memory, and it multiplies them with the token vectors. The step takes as long as the slower of the two.

Say the model has $$P$$ parameters, stored in two bytes each. Reading them is $$2P$$ bytes, whatever the batch size. The math is about $$2P$$ FLOPs per token, one multiply and one add for each parameter, so a batch of $$B$$ requests needs $$2PB$$.

```
read time = 2P / memory bandwidth
math time = 2P·B / compute speed
```

With a small batch the read is slower, and adding a request changes almost nothing. You make the same trip to memory whether the weights are used for one request or thirty. With a large batch the math is slower, and every new request makes the step longer.

Set the two equal and the $$2P$$ cancels. What is left is $$B$$ = compute speed / memory bandwidth, so the size of the model doesn't matter, only the GPU. According to [NVIDIA](https://www.nvidia.com/en-us/data-center/a100/), an 80 GB A100 does about 312 trillion FLOPs per second and reads about 2 trillion bytes per second. That gives a batch of 312 / 2 = 156. [This post](/blog/2026/transformer-inference-arithmetic-part-1/) goes through the calculation in more detail.

Going far beyond that point isn't useful. The total number of tokens per second barely goes up, and each user gets their answer more slowly.

## Static batching

The simplest way to batch is to collect a few requests, run them together, and return when all of them are done. This is static batching, and it wastes a lot of GPU time.

Think of a bus that doesn't let anyone on or off until every passenger has reached their stop. It keeps driving with the seats of people who arrived long ago still blocked.

Requests don't all have the same length, so the batch runs for as long as its longest one. If one answer is 2,000 tokens and the rest are 100, the batch runs for 2,000 steps. The short ones are done after 100 of them, so their slots do nothing for the other 1,900, which is 95% of the time. A request that arrives just after the batch has started waits for all of it to finish before it even begins.

## Continuous batching

The [Orca paper](https://www.usenix.org/conference/osdi22/presentation/yu) fixes this by making the decision at every step instead of once per batch. After each step, the finished requests leave and waiting ones take their place. People get on and off at every stop.

Here are the same eight requests in four slots, done both ways. The width of a box is how many steps that request needs. A needs 2, B needs 8, and so on.

<figure class="fig" markdown="0">{% include figures/static-vs-continuous.svg %}</figure>

With static batching, the first four requests take 8 steps, because B needs 8. Only then can E, F, G and H start, and they take 4 more because of G. That is 12 in total. With continuous batching, E starts as soon as A is done, F takes over from C, and so on. By the time B finishes after 8 steps, all the others are done too.

## The problem with attention

Swapping requests in and out sounds easy, but the requests in a batch are now all at different points. One has 5 tokens in its KV cache, another has 900.

For most of the model this doesn't matter. The linear layers handle each token on its own with the same weights, so you can stack one token from each request and do a single matrix multiply. In attention, each request has to look at its own cache, and caches of different lengths don't stack into one neat matrix.

Orca's answer is selective batching. The linear layers run on the whole batch, and attention runs separately for each request.

<figure class="fig" markdown="0">{% include figures/selective-batching.svg %}</figure>

You lose little by doing this. The point of batching is to share the read of the weights, and attention over the cache has no weights to share.

## What limits the batch

In practice you rarely get to a batch of 156, because the GPU runs out of memory first. Every request keeps its KV cache in GPU memory until it is finished. The cache grows with every token, and unlike the weights, every request needs its own.

Orca makes this worse, because it reserves space for the longest possible answer when a request comes in. Say a request is allowed 512 tokens but its answer ends after 40. It holds space for the other 472 until it ends, and nobody else can use them. [PagedAttention](/blog/2026/paged-attention/), the idea behind vLLM, fixes that by handing out the memory in small blocks as it is needed.

There is one more problem. A new request has to process its whole prompt before it can join the others, and that step is much heavier than a normal one. Everyone else in the batch waits for it. [Prefill vs Decode](/blog/2026/prefill-vs-decode/) covers what can be done about it.
