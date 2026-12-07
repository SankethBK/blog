---
title: "Reading a GPT training step — From five text windows to one changed weight"
date: 2026-11-30T00:02:00+05:30
description: "Trace the local GPT forward pass, token-weighted backward passes and one AdamW update against executable code."
categories: ["ml"]
tags: ["ml", "gpt", "training", "transformers"]
---

The [clipping note]({{< relref "posts/ml/2026-11-30-11-gradient-clipping.markdown" >}}) ended with one number to account for. A training step changed an entry of the first attention projection. Could you predict its new value just before the optimizer writes it? Read along with [Lab 3.5]({{< relref "posts/ml/labs/2026-11-24-lab-3-5-one-gpt-training-update" >}}). Its two implementation files are `llm_lab/experiments.py` and `llm_lab/gpt.py` next to the notebook.

## 1. Find where the target is chosen

Start at `windows` in `experiments.py`. For the string `KING`, a three-position input would be `KIN` and its targets would be `ING`. The middle position sees the prefix `KI` and tries to predict `N`. In the lab, each row contains 33 consecutive character IDs. The first 32 become inputs, the last 32 become targets. The shift happens here, before the model sees anything.

Call the number of windows $B=5$, the context length $T=32$, the model width $D=32$, and the vocabulary size $V$. Both ID tensors have shape $(B,T)$. When you read another training loop, locate both the shift and the loss. Applying the shift twice would quietly train a different prediction task.

## 2. Follow the tensor that will receive the loss

Open `GPT.forward` in `gpt.py`. The token lookup returns $(B,T,D)$. The position lookup returns $(T,D)$ and broadcasts across the five windows when you add them. Each of the two blocks returns another $(B,T,D)$ residual stream. Inside the first one, `h[0].attn.c_attn` produces $(B,T,3D)$ packed query, key and value coordinates. Its weight matrix has shape $(3D,D)$ because the linear layer stores one output coordinate per row. Pick a single entry there as your witness.

After the final layer norm, the return line passes the hidden states and `self.wte.weight` to a linear operation. This is **weight tying** in the code: the $(V,D)$ table you indexed to read token vectors now scores each hidden vector against every token row. A single parameter receives gradients through both uses. The result has shape $(B,T,V)$. The [attention note]({{< relref "posts/ml/2026-09-20-1-attention-turning-token-vectors-into-context.markdown" >}}) explains how the chosen projection entry can affect those scores through earlier context.

## 3. Count the targets before you run backward

Flatten the first two logits axes to get $(BT,V)$ and the targets to $(BT,)$. Each row now has one observed next character. You want the mean loss over $BT=160$ such rows, even if you only have memory to evaluate two windows at a time in the first pass and three in the second.

Let $S_1$ and $S_2$ be the scalar sums of losses for the first 64 and remaining 96 targets. The objective is $(S_1+S_2)/160$. Backpropagate $S_1/160$, release its computation graph, then backpropagate $S_2/160$ at the same weights. The parameter gradient buffers survive both calls. Their entries add because differentiation distributes over this sum. If you used the mean of each microbatch directly and averaged those two means, the first 64 targets would carry half the influence, even though they supply only 40 percent of the evidence.

```text
64 token losses  -> sum / 160 -> backward --+
                                            +-> one gradient per parameter
96 token losses  -> sum / 160 -> backward --+             |
                                                        clip
                                                         |
                                              one optimizer update
```

## 4. Predict the write

Look for three different kinds of state in the lab. The weight begins at its current value; in this lab it starts from random initialization. Its gradient buffer describes this particular batch and gets cleared before the next accumulation. The optimizer moments will persist across updates, but this lab starts a *fresh optimizer*, so its history begins at zero. Loading weights alone and resuming an interrupted training run are different operations.

Call the chosen weight $w$, its scalar gradient after global clipping $g$, the scheduled rate $\eta$, the decay coefficient $\lambda$, and the denominator stabilizer $\epsilon$. For this first optimizer update the bias-corrected moments simplify to $g$ and $g^2$. Write your prediction before you run the cell:

$$
w_{\mathrm{new}}=(1-\eta\lambda)w-\eta\frac{g}{|g|+\epsilon}.
$$

Pause here and run **Lab 3.5**. First check every accumulated tensor against a full-batch backward pass. Then compare the predicted and measured write to the chosen coordinate. The first check can catch a target-weighting error that the second would miss: an optimizer can faithfully apply the wrong gradient.

When you open a larger GPT implementation, try the same reading exercise with the output projection. Find out whether its weight is tied, which parameters share its optimizer group, and what the checkpoint restores before the next step. You now have a small executable example against which to test your reading.
