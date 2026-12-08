---
title: "Assemble a decoder block — Where can a token edit travel?"
date: 2026-11-30T00:07:00+05:30
description: "Trace a causal edit through a block with RMSNorm, rotary grouped-query attention, and SwiGLU."
categories: ["ml"]
tags: ["ml", "transformers", "attention"]
---

The [SwiGLU note]({{< relref "posts/ml/2026-11-30-16-swiglu.markdown" >}}) ended with a question about information flow. Change token two in a four-token sequence, numbering positions from zero. Can you predict which rows might change at each residual addition before you see the weights?

## 1. Keep a ledger of the two writes

Let $X$ be the incoming $(4,8)$ residual stream. Let $N$ denote per-token RMS normalization, $A$ causal grouped-query attention with rotary positions and its output projection, and $M$ a SwiGLU MLP. The two writes are

$$
Z=X+A(N(X)),\qquad Y=Z+M(N(Z)).
$$

Each branch must produce $(4,8)$ at its addition. Notice which stream goes into the second normalization. Feeding it the original $X$ would type-check and silently make the MLP miss the attention update. Shapes tell you whether an addition is possible. The dependency tells you what computation it performs.

```text
X --> normalize --> rotary grouped attention --> add X --> Z
Z --> normalize --> gated MLP                --> add Z --> Y
```

## 2. Follow a single edit

Give each of four query heads width two and use two KV heads. The projected query tensor is $(4,4,2)$ in token/head/feature order, while keys and values are each $(4,2,2)$. Each head produces a $(4,4)$ matrix of query-to-key scores. The causal mask excludes entries to the right of each diagonal. Before row two, no query can read the edited key or its value.

At row two, the edit can change its own query, key, value, and bypass. At row three, the input and its query still match the original run. Yet one available key and value has changed. Softmax can redistribute probability over *all* visible keys, so the later row can change even if it assigned the edited position little weight previously. Concatenating the four width-two head outputs restores $(4,8)$.

Now walk through the MLP. If a row of $Z$ matched between runs, a deterministic position-wise MLP gets identical inputs there. It cannot introduce a difference at a previously matching row on its own. If the attention branch already changed row three, the MLP may amplify or attenuate that change.

## 3. Pause before reading someone else's block

[Lab 3.9]({{< relref "posts/ml/labs/2026-11-24-lab-3-9-modern-decoder-block" >}}) checks each prefix against the corresponding output of the full sequence, then measures the edit at both additions. Random weights suffice: causal isolation is built into the operation before any training begins.

Take that same ledger into [the nanochat walkthrough]({{< relref "posts/ml/2026-11-30-18-reading-nanochat" >}}). Can you follow the first generated token and one training update even when the source chooses a different MLP and optimizer?
