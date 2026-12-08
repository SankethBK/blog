---
title: "Grouped-query attention — How many keys does one token need?"
date: 2026-11-30T00:04:00+05:30
description: "Follow four query heads into two stored KV heads and count the cache bytes for a decode step."
categories: ["ml"]
tags: ["ml", "attention", "gqa", "kv-cache"]
---

The [rotary-position note]({{< relref "posts/ml/2026-11-30-13-rotary-positions.markdown" >}}) left you with rotated keys ready to cache. In your miniature GPT, each of four query heads gets a private key and value projection. Could you keep all four queries and store just two sets of keys and values?

## 1. Read the projection widths

Take a residual vector of width 32 and keep the head width at eight. In your GPT the packed projection returns 96 coordinates per token. You split them evenly into 32 each for queries, keys and values. Now choose four query heads and two KV heads. A packed projection would return $32+16+16=64$ coordinates. Reading code for this layer, you would look for three **explicit split sizes**. Three equal chunks worked in the old layer because all its head counts happened to agree.

For one new token, omitting batch size one, the projected queries have shape $(4,8)$. Suppose the cache contains six positions including the new token. Keys and values each have shape $(2,6,8)$. Every query picks one group. Within a group both queries read the same six keys:

```text
query 0 ----+                        query 2 ----+
            +--> KV head 0                       +--> KV head 1
query 1 ----+                        query 3 ----+
```

Take query 0 of shape $(1,8)$ times its group's transposed keys of shape $(8,6)$. You get six scores. Scale them and apply softmax, then multiply the resulting $(1,6)$ row by values of shape $(6,8)$. Query 1 repeats this computation with its own query vector. Sharing the lookup table still lets one query attend to the first word while the other attends to the last. Concatenating all four outputs restores width 32 for the output projection.

## 2. Count what stays resident

Let $L$ be the number of layers, $B$ the number of equal-length sequences, $T$ their cached length, $H_{kv}$ the number of KV heads, $d$ the width per head, and $s$ the bytes per stored element. Keys and values together occupy

$$
2LBT H_{kv} d s\quad\text{bytes}.
$$

For a single layer and sequence with six positions, two KV heads, width eight and four-byte elements, you get $2\times6\times2\times8\times4=768$ bytes. Giving each of four queries a private cache doubles it to 1,536 bytes. You still compute four rows of attention scores. The savings come from storing fewer independent K and V projections, with an opportunity to reuse their reads during decoding. A memory ratio alone cannot tell you a wall-clock speedup.

## 3. Which equality should a test enforce?

Make a slow reference by copying KV head 0 twice and KV head 1 twice. Ordinary head-by-head attention on these four copies must agree with grouped attention on the two originals. Starting from a trained model with four independently learned heads is a different situation. Collapsing two distinct value projections can discard information. The GQA paper studies adapting multi-head checkpoints with additional training. Keep that as a trail for a later checkpoint-conversion exercise. [GQA paper](https://arxiv.org/abs/2305.13245)

Pause for [Lab 3.8]({{< relref "posts/ml/labs/2026-11-24-lab-3-8-modernizing-attention" >}}). First predict the compact cache size from the dimensions, then check it against the actual arrays. In the attention heatmap find the two rows that read precisely the same keys. What still gives each row its own distribution?

You can now read two architectural decisions from an attention implementation: where position enters the score, and how many independent histories each token contributes to the cache. The next place to inspect is the input to those projections. What changes if normalization controls the length of a token vector without subtracting its mean?
