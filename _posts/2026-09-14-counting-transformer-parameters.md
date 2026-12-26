---
layout: post
title: "Counting Transformer Parameters"
date: 2026-09-14
categories: [Tech, machine-learning, llm]
tags: [machine-learning, llm, transformers]
description: "Where the 7 billion numbers in a 7B model are, and why loading them takes about 14 GB."
---

A 7B model has about seven billion learned numbers in it. This post counts where they are. The method is from [kipply's parameter counting post](https://kipp.ly/p/transformer-param-count), applied to a different model. It is worth doing once by hand, because the memory a model needs and the speed it runs at both follow from this count.

I'm assuming you know roughly what a GPT style transformer looks like. If not, read [The Illustrated GPT-2](https://jalammar.github.io/illustrated-gpt2/) first.

## One block

Every token is a vector of length $$d$$, and it keeps that length all the way through the model. A block has two parts, attention and an MLP.

Attention has four matrices. $$W_q$$, $$W_k$$ and $$W_v$$ make the queries, keys and values, and $$W_o$$ projects the result back. The heads don't add anything to the count. With 32 heads, each head works on a slice of width $$d/32$$, so all of them together are still one $$d \times d$$ matrix. That gives $$4d^2$$ parameters.

The MLP goes from $$d$$ up to $$4d$$ and back down to $$d$$, so it has two matrices of $$4d^2$$ each, or $$8d^2$$ in total. So two thirds of a block is the MLP, even though attention gets most of the discussion.

One block is then

$$4d^2 + 8d^2 = 12d^2$$

There are also layer norms and sometimes biases, but those are vectors of length $$d$$. Next to $$d^2$$ they are nothing.

## The whole model

Let's make up a model with $$d = 4096$$, 32 blocks, and a vocabulary of 65,536 tokens. One block is $$12 \times 4096^2 \approx 201$$ million parameters, and 32 of them are $$32 \times 201$$ million, or about 6.44 billion.

The embedding table has one row of length $$d$$ per vocabulary entry, so it adds $$65536 \times 4096 \approx 268$$ million. That brings us to 6.7 billion. At the other end, the model needs a matrix to turn the last vector into a score for every vocabulary entry. Some models reuse the embedding table for this. If this one doesn't, add another 268 million and we are at 7.0 billion.

In general, for $$L$$ blocks and a vocabulary of size $$V$$,

$$P \approx 12\,L\,d^2 + V d$$

## Checking it on Llama 2 7B

Llama 2 7B also has $$d = 4096$$ and 32 blocks, but its MLP is different. It uses SwiGLU, which has three matrices instead of two, with a hidden size of 11,008 instead of $$4d = 16384$$.

The attention part is still $$4d^2 \approx 67.1$$ million. The MLP is $$3 \times 4096 \times 11008 \approx 135.3$$ million, and $$8d^2$$ would have been 134.2 million. The odd hidden size was picked so that three matrices cost about the same as the usual two. For that, each one has to be two thirds of the usual size, and two thirds of 16,384 is 10,923. Rounding up to the next multiple of 256 gives 11,008. This is why the $$12d^2$$ rule still works.

One block is then $$67.1 + 135.3 = 202.4$$ million, and 32 of them are 6.48 billion. The vocabulary has 32,000 entries, and the input and output tables are separate, so together they add $$2 \times 32000 \times 4096 \approx 262$$ million. The total is 6.74 billion, which is the real parameter count of the model.

The rule does break for some models. Newer ones often use grouped-query attention, which makes $$W_k$$ and $$W_v$$ smaller, and mixture of experts models have many MLPs per block. You can still count them the same way, one matrix at a time.

## From parameters to gigabytes

Weights are usually stored in 16 bits, which is two bytes per number. So a 7B model takes 7 billion × 2 bytes, or about 14 GB. In 8 bits it is one byte per number and 7 GB, and in 4 bits it is half a byte and 3.5 GB.

That is only what it takes to load the model. While generating, the model also keeps keys and values for every token it has seen so far (the KV cache), and that grows as the text gets longer. This is why a model that loads fine can still run out of memory on a long prompt. [The next post](/blog/2026/transformer-inference-arithmetic-part-1/) works out how big that cache gets and what it does to speed.
