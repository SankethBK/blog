---
title: "Learning-rate schedules — How far should the next update move?"
date: 2026-11-30T00:00:00+05:30
description: "Follow one AdamW update through a learning-rate change, then design a warmup and decay schedule for a fixed token budget."
categories: ["ml"]
tags: ["ml", "training", "adamw", "optimization"]
---

# Learning-rate schedules — How far should the next update move?

The [AdamW note]({{< relref "posts/ml/2026-11-24-9-adamw.markdown" >}}) left you halfway through training, about to halve the learning rate. Imagine you have already run backward on the next batch. If you change the rate now, which numbers in the optimizer change immediately?

## 1. Freeze the instant before the update

Take one scalar weight $w$. Let $d$ be its bias-corrected Adam direction computed from the gradient and the two moments, and let $\lambda$ be its weight-decay coefficient. At optimizer update $t$, choose a scalar learning rate $\eta_t$. The signed change in this weight is

$$
\Delta w=-\eta_t d-\eta_t\lambda w.
$$

Try $w=2$, $d=0.5$, and $\lambda=0.1$. With a rate of $0.02$ the adaptive step subtracts $0.010$ and decay subtracts $0.004$. Turn the rate down to $0.01$ on this very same batch. Those contributions become $0.005$ and $0.002$. The moment estimates still incorporate the same gradient and the optimizer's step counter still advances once.

For a matrix with $r$ rows and $c$ columns, the weight, its direction, and its change all have shape $(r,c)$. One scalar rate multiplies every entry in that parameter group. On the **next** backward pass you evaluate the loss at different weights. From that point onward even the directions can diverge. This is why you can predict exactly what halving the rate does to one pending update and still need an experiment to see where forty updates land.

## 2. Choose the rate before you see the gradient

A **learning-rate schedule** assigns a rate to each update. Suppose your entire training budget is six updates. Start at $0.001$, reach $0.003$ on the third update, then taper to $0.0006$.

```text
update       1       2       3       4       5       6
rate      .001    .002    .003   .0022   .0014   .0006
          |--- linear warmup ---|---- linear decay ----|
```

During **warmup**, you limit how far the first few batches can move the weights while the optimizer gathers its first gradient observations. Adam's bias correction already compensates for initializing its moments at zero. But the first corrected direction still comes from a single batch. If that batch happens to be unusual, bias correction has no way to know.

Why bring the rate down later? Imagine a coordinate close to a minimum. Neighboring batches can pull it in opposite directions. A smaller late rate reduces the distance each of those pulls can move it. The tradeoff is visible in the same picture. If all six batches were pushing consistently toward a better region, tapering early could slow your progress.

To reconstruct the descending part, call the peak update $p$, the final update $T$, and their rates $a$ and $b$. All four quantities are scalars. The fraction of the descent completed at update $t$ is $u=(t-p)/(T-p)$, assuming $T>p$. Linear decay sets $\eta_t=(1-u)a+ub$. At step four you are one third of the way down, so the rate is $0.003+(0.0006-0.003)/3=0.0022$. If you encounter **cosine decay** in a training script, it replaces that straight interpolation with $\eta_t=b+(a-b)(1+\cos(\pi u))/2$. It has the same endpoints and a gentler slope near each end.

## 3. Decide what the clock counts

In the lab, one optimizer update consumes 32 windows of 32 target characters each. By update eight the model has seen $8\times32\times32=8192$ target positions, counting repeated text each time it appears. Split each batch into four microbatches and accumulate the correctly weighted gradients. You still reach the peak after 8192 targets if you advance the schedule once per optimizer update. Advancing it after every microbatch would reach the eighth rate after just 2048 targets.

This gives you a concrete question to ask of an unfamiliar GPT training loop. Find the line that sets the learning rate, then find the line that advances its counter. How many contributing tokens pass between successive increments? Doubling the tokens per update doubles the text consumed during a fixed eight-update warmup.

## 4. Pause theory and try Lab 3.13

[Lab 3.13]({{< relref "posts/ml/labs/2026-11-30-lab-3-13-learning-rate-schedules" >}}) gives two copies of the same GPT checkpoint the same 40 batches. One uses a constant learning rate equal to the mean of the other run's scheduled rates. This controls for a simple explanation of any difference in loss: one run might otherwise have used larger rates on average. Predict the ratio of the first weight changes, then inspect the two held-out loss curves.

Carry one question forward. If a single batch produces a huge gradient, lowering the scheduled rate changes the step for *every* batch at that point in training. Where in the backward-to-update sequence could you intervene specifically on an unusually large gradient? That is the question behind gradient clipping.
