---
title: "Gradient clipping — What survives a spike?"
date: 2026-11-30T00:01:00+05:30
description: "Compute one global gradient norm by hand and follow the clipped gradient into AdamW's memory."
categories: ["ml"]
tags: ["ml", "optimization", "gradients", "adamw"]
---

The [schedules note]({{< relref "posts/ml/2026-11-30-10-learning-rate-schedules.markdown" >}}) left you with one unusually large batch gradient. Your learning rate already has a value for this update. Where could you intervene so this particular batch has less influence on the optimizer's memory?

## 1. Measure one length across the model

Imagine a tiny model with two scalar parameters. Backward gives you derivatives of 3 and 4. Write the pair as an arrow $g=(3,4)$ of shape $(2,)$. Its Euclidean length is $\sqrt{3^2+4^2}=5$. You want to keep its direction and limit its length to 2. Both entries must shrink by the same fraction, $2/5$. The new arrow $(1.2,1.6)$ has length 2. Capping each coordinate separately at 2 would give $(2,2)$, pointing in a different direction with length $\sqrt{8}$.

In a GPT the derivatives live in tensors of different shapes. Let $G_i$ be the gradient tensor for trainable parameter tensor $i$, with the same shape as that parameter. Let $j$ index its entries after flattening. The **global gradient norm** $N$ is a scalar. For a positive threshold $C$ and nonzero $N$, the common scale $s$ and the applied gradients are

$$
N=\sqrt{\sum_i\sum_j G_{i,j}^2},\qquad
s=\min(1,C/N),\qquad
G_i^{\mathrm{applied}}=sG_i.
$$

If every derivative is zero, leave all gradients at zero. Each applied tensor keeps its original shape. You can compute the sum of squares one tensor at a time without building a giant vector. A large gradient in the embedding table can therefore scale down a small gradient in an attention projection. They share a length budget.

## 2. Clip once you know the batch gradient

Suppose two equally sized microbatches give scalar mean gradients of $8$ and $-6$ at the same weight. The mean across the batch is $1$. With $C=2$, clipping that mean leaves it alone. If you clip each microbatch first, you average $2$ and $-2$ and get zero. You have erased the small positive signal that survived cancellation.

```text
backward on each weighted microbatch loss
                  |
                  v
 accumulated gradient -> measure length -> apply one scale
                                                  |
                                                  v
                                        AdamW reads gradients
```

The timing also explains a diagnostic detail. A run can keep reporting gradient norms above the configured threshold because it logs the length measured **before** rescaling. In Lab 3.5 you measure again afterward. The first reading tells you how unusual the batch was. The second tells you what reached the optimizer.

## 3. Where the spike can outlive its batch

Recall the [AdamW update]({{< relref "posts/ml/2026-11-24-9-adamw.markdown" >}}). On one coordinate, the incoming gradient contributes linearly to the first moment and quadratically to the second. A clip scale of $0.1$ multiplies today's contributions by $0.1$ and $0.01$ respectively. The old contributions retain their usual decay factors. Tomorrow's batch therefore encounters different optimizer state even if you never clip again.

Try the limiting case of an optimizer with empty history. Call one nonzero derivative $g$ and the small denominator stabilizer $\epsilon$. After bias correction, the adaptive direction on step one is $g/(|g|+\epsilon)$. Replace $g$ with $0.1g$. If both magnitudes are large compared with $\epsilon$, both directions are almost the same sign with magnitude one. You cut the gradient tenfold and barely changed that coordinate's adaptive step. With accumulated history the ratio depends on the old moments. The weight-decay term still uses the current weight and learning rate.

## 4. Pause for the spike experiment

In [Lab 3.5]({{< relref "posts/ml/labs/2026-11-24-lab-3-5-one-gpt-training-update" >}}), fork a trained GPT after three ordinary optimizer updates. Multiply one batch loss by 100 in both copies and clip it in just one. Before looking at the plot, mark the one quantity whose value the threshold lets you predict exactly in ideal arithmetic. Then follow the next ordinary batch.

You now know where clipping belongs in isolation. Can you start at a slice of training text and account for the actual number written to one attention weight, including every operation between the two? Follow that weight in [one complete GPT update]({{< relref "posts/ml/2026-11-30-12-one-gpt-update.markdown" >}}).
