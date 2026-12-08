---
title: "Rotary positions — How does a dot product see distance?"
date: 2026-11-30T00:03:00+05:30
description: "Rotate one query and key by hand, then test which position a cached decode must use."
categories: ["ml"]
tags: ["ml", "attention", "rope", "transformers"]
---

The [GPT training-step note]({{< relref "posts/ml/2026-11-30-12-one-gpt-update.markdown" >}}) asked you to trace the output projection back to the token embedding it shares. Follow that embedding forward again. Your local GPT adds a learned position row to it before the first block. Suppose you open another decoder and that addition is missing. Where could the attention score pick up the distance between two tokens?

## 1. Turn one pair of coordinates

Hold the content fixed. Take a query and key that both equal the column vector $(1,0)^\top$, shape $(2,1)$. Their dot product is 1. Imagine each token position turns its vector a quarter turn counterclockwise. At position two your query points left. At position one your key points up. Their dot product is zero. Move them both forward one slot. Your query now points down and your key points left. Still zero. Changing both absolute positions kept the angle between the vectors intact.

Write $R(a)$ for the $(2,2)$ matrix that turns a vector counterclockwise by $a$ radians:

$$
R(a)=\begin{bmatrix}\cos a & -\sin a \\ \sin a & \cos a\end{bmatrix}.
$$

Let $m$ be the query position, $n$ the key position, and $\omega$ the angle per position. For content vectors $q,k$ of shape $(2,1)$ the rotated dot product is a scalar:

$$
(R(m\omega)q)^\top R(n\omega)k
= q^\top R(-m\omega)R(n\omega)k
= q^\top R((n-m)\omega)k.
$$

Read the middle expression as two turns applied to the key. The transpose undoes the query's turn, so only the difference survives. Content still matters: even at the same separation, swapping the key for a different word can change the score. [RoFormer paper](https://arxiv.org/abs/2104.09864)

## 2. Give a head several rates of rotation

A quarter turn per token repeats every four positions. That single pair cannot distinguish offsets one and five. For an even head width $d$, split the projected coordinates into $d/2$ pairs. A standard choice gives pair index $j$, starting at zero, angular frequency $\omega_j=10000^{-2j/d}$. At width eight those frequencies are $1,0.1,0.01,0.001$ radians per position. Over ten tokens one pair has turned ten radians while the slowest has turned only a hundredth. The head's dot product sums contributions from all four pairs.

For a sequence of $T$ tokens, one head's query and key tensors each keep shape $(T,d)$. Rotate every pair at its token's position, then form the same $(T,T)$ score matrix as before. The values still carry the content you mix. The causal mask still decides which earlier tokens are visible. An angle you can compute for position 100,000 gives you a defined score there. Prediction quality at that distance is a separate empirical question.

## 3. A one-token tensor can start at position three

The [KV-cache note]({{< relref "posts/ml/2026-11-10-4-kv-cache-making-autoregressive-generation-practical.markdown" >}}) already gave you the cache invariant. Here is where it meets the rotation:

```text
cached positions      0       1       2
cached keys          R0 k0   R1 k1   R2 k2
new token at 3       rotate q3 and k3 by position 3
score row            q3 rotated at 3 against all four rotated keys
```

Pause for [Lab 3.8]({{< relref "posts/ml/labs/2026-11-24-lab-3-8-modernizing-attention" >}}). Shift the whole prompt, then introduce an offset error only at decode. Predict which entry of the last score row will still look correct even with the bug.

Once the keys have been rotated and cached, how many distinct key vectors does one token need to store? Your GPT stores one per query head. That choice leads directly to grouped-query attention.
