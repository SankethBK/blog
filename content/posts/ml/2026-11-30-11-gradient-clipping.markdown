---
title: "Gradient clipping — What survives a spike?"
date: 2026-11-30T00:01:00+05:30
description: "Compute one global gradient norm by hand and follow the clipped gradient into AdamW's memory."
categories: ["ml"]
tags: ["ml", "optimization", "gradients", "adamw"]
---

# Gradient Clipping: What Survives a Spike?

The [learning-rate schedule note]({{< relref "posts/ml/2026-11-30-10-learning-rate-schedules.markdown" >}}) left us with an uncomfortable situation. We have already chosen the learning rate for this update, but backward has just produced a gradient norm 100 times larger than usual. The schedule will faithfully apply its chosen rate to whatever AdamW produces from that gradient. Where can we intervene before this one batch dominates the optimizer's memory?

**Global-norm gradient clipping** gives one answer:

```text
accumulate the complete batch gradient
                  │
                  ▼
       measure one norm across the model
                  │
                  ▼
    if too large, multiply every tensor by one scale
                  │
                  ▼
          let AdamW consume the result
```

The guarantee is deliberately narrow. Clipping limits the length of the gradient vector handed to the optimizer. It does not guarantee a proportionally smaller weight update, a lower loss on the next batch, or a repaired training run. To understand that distinction, we first need to see exactly what the clipping operation preserves.

---

## 1. Shrink the arrow, not each coordinate separately

Imagine a model with only two scalar parameters. After backward, their derivatives are 3 and 4. Collect them into one gradient vector:

$$g=(3,4).$$

Its Euclidean norm, or length, is:

$$\lVert g\rVert_2=\sqrt{3^2+4^2}=5.$$

Suppose our clipping threshold is $C=2$. To retain the direction but reduce the length to 2, multiply both entries by the same factor:

$$s=\frac{C}{\lVert g\rVert_2}=\frac25.$$

The clipped gradient is therefore:

$$g_{\mathrm{clipped}}=\frac25(3,4)=(1.2,1.6).$$

Check its length:

$$\lVert g_{\mathrm{clipped}}\rVert_2
=\sqrt{1.2^2+1.6^2}
=\sqrt{1.44+2.56}=2.$$

The direction survives because the ratio between the coordinates is unchanged: $3/4=1.2/1.6$.

Capping each coordinate independently would do something else. Both 3 and 4 would become 2, producing $(2,2)$. Its length is only $\sqrt8\approx2.828$, yet it exceeds our desired norm of 2 and points in a different direction. Coordinate-wise value clipping and global-norm clipping are not interchangeable.

```text
original       (3, 4)  ──╲
                          ╲── direction preserved by one common scale
clipped      (1.2, 1.6) ──╱

coordinate cap (2, 2)  ──── a different direction
```

If the original norm were 1.5 and the threshold were still 2, we would leave the gradient untouched. Clipping is an upper bound, not an instruction to stretch every small gradient up to the threshold.

---

## 2. Measure one length across the entire model

A GPT does not have one gradient vector with two entries. It has gradient tensors for embeddings, attention projections, layer norms, and every other trainable parameter. Each gradient tensor has the same shape as its parameter.

We can still apply the same idea. Imagine flattening every gradient tensor and concatenating the results into one long vector. We never need to materialize that vector; the imagined construction just tells us which norm to compute.

Let $G_i$ be the gradient for parameter tensor $i$, and let $j$ index its entries after flattening. For a positive threshold $C$, define:

$$N=\sqrt{\sum_i\sum_j G_{i,j}^2}$$

and, when $N>0$:

$$s=\min\left(1,\frac{C}{N}\right),\qquad
G_i^{\mathrm{applied}}=sG_i.$$

Every applied tensor keeps its original shape. Only its entries are rescaled.

The three cases are:

| accumulated gradient | scale | applied gradient |
|---|---:|---|
| $N<C$ | $s=1$ | unchanged |
| $N=C$ | $s=1$ | unchanged |
| $N>C$ | $s=C/N$ | global norm becomes $C$ |

When $N=0$, all gradients are already zero. We leave them alone rather than evaluating $C/N$.

The word **global** matters. Suppose an embedding gradient contributes almost all of the squared norm while one attention projection has a tiny gradient. If $s=0.01$, both tensors are multiplied by $0.01$. The small attention gradient does not get its own private threshold.

This is what preserves direction in the full parameter space. The relative contributions of all gradient coordinates stay fixed; only the length of the complete vector changes.

---

## 3. Clip after accumulation, not before it

The operation assumes that $N$ measures the gradient for the optimizer update we are about to take. With gradient accumulation, that gradient does not exist until all microbatch contributions have been added.

Start with a scalar toy example. Two equally sized microbatches produce mean gradients of $8$ and $-6$ at the same weight. The full-batch mean gradient is:

$$g=\frac{8+(-6)}{2}=1.$$

With $C=2$, this accumulated gradient survives untouched because $\lvert1\rvert<2$.

Now clip each microbatch independently before averaging. For a scalar, the Euclidean norm is just the absolute value, so 8 becomes 2 and $-6$ becomes $-2$. Their mean is:

$$\frac{2+(-2)}{2}=0.$$

The small positive signal that remained after cancellation has disappeared. We answered a different question by clipping two partial gradients instead of the gradient for the update.

Unequal microbatches require one more piece of care. Suppose microbatch $k$ contains $n_k$ target positions and $S_k$ is the **sum** of their losses. If the complete update contains $n=\sum_k n_k$ targets, the full-batch mean loss is:

$$L=\frac{\sum_k S_k}{n}.$$

Backpropagate each contribution $S_k/n$ at the same weights. Autograd adds their derivatives into the parameter gradient buffers. Only then do we measure and clip the global norm:

```text
microbatch 1: S₁ / n ──backward──┐
microbatch 2: S₂ / n ──backward──┼──► accumulated gradient
microbatch 3: S₃ / n ──backward──┘              │
                                                ▼
                                        one global clip
                                                │
                                                ▼
                                        one AdamW update
```

In [Lab 3.5]({{< relref "posts/ml/labs/2026-11-24-lab-3-5-one-gpt-training-update" >}}), five text windows contain 160 target positions. Splitting them into microbatches of 64 and 96 targets and applying this weighting matches a full-batch backward pass to within a largest absolute gradient discrepancy of $2.384\times10^{-7}$ in the lab's floating-point run. That agreement checks the accumulation before we trust any clipping result built on it.

---

## 4. Keep three different controls separate

Clipping, schedules, and weight decay can all influence a weight's movement, but they enter the computation at different places.

| mechanism | what it inspects | what it changes |
|---|---|---|
| learning-rate schedule | the update's position on a training clock | the scalar $\eta_t$ multiplying the AdamW update |
| gradient clipping | the accumulated gradient norm for this batch | the gradient entering AdamW's moments |
| decoupled weight decay | the current weight and configured $\lambda$ | a separate shrink toward zero |

For one coordinate, recall the [AdamW update]({{< relref "posts/ml/2026-11-24-9-adamw.markdown" >}}):

$$w_t=(1-\eta_t\lambda)w_{t-1}
-\eta_t\frac{\hat m_t}{\sqrt{\hat v_t}+\epsilon}.$$

Clipping changes the $g_t$ used to construct $\hat m_t$ and $\hat v_t$. A schedule changes $\eta_t$. Weight decay contributes $-\eta_t\lambda w_{t-1}$ through its own path.

If raw and clipped runs begin an update with the same weight, learning rate, and decay coefficient, their explicit decay contributions are initially the same. Clipping does not directly multiply that term by the gradient scale. The adaptive contribution can differ because the optimizer has received a different gradient.

This also explains why lowering the learning rate is not a substitute for clipping when our concern is optimizer memory. A smaller $\eta_t$ reduces the immediate weight movement, but the unclipped gradient can still enter $m_t$ and $v_t$ at full size.

---

## 5. Read the norm before and after clipping

There are two useful measurements here:

```text
accumulated gradient
        │
        ├──► pre-clip norm N: how large was this batch?
        ▼
apply scale s
        │
        └──► post-clip norm: what actually reached the optimizer?
```

When $N>C$, ideal arithmetic gives a post-clip norm of $C$. Floating-point computation can produce a tiny numerical discrepancy, but a value far above the threshold would tell us to inspect the implementation.

A training log can legitimately report values above $C$ on every clipping update if it records the **pre-clip** norm. PyTorch's `torch.nn.utils.clip_grad_norm_` also returns the total norm computed before clipping. That returned value is a diagnostic, not evidence that clipping failed.

The two readings answer different questions. The pre-clip norm helps us notice rare batches and choose a threshold. The post-clip norm verifies the intervention. Recording only the post-clip value would hide how often clipping activated and how severe the original spikes were.

---

## 6. Follow the clipped gradient into AdamW's memory

Suppose the raw gradient at one coordinate is $g_t$ and the global clipping scale is $s$. The optimizer receives $sg_t$, not $g_t$.

For that coordinate, Adam's moment updates become:

$$m_t=\beta_1m_{t-1}+(1-\beta_1)sg_t$$

$$v_t=\beta_2v_{t-1}+(1-\beta_2)s^2g_t^2.$$

The current batch's contribution to the first moment is multiplied by $s$. Its contribution to the second moment is multiplied by $s^2$. A scale of $0.1$ therefore makes those new contributions 10 times and 100 times smaller respectively.

The old moments are not discarded. They remain inside the recurrences with their usual retention factors $\beta_1$ and $\beta_2$. Clipping changes the history that later updates inherit; it does not reset that history.

### The first AdamW step exposes the subtlety

Start with empty moments, so $m_0=v_0=0$. On the first update, bias correction gives:

$$\hat m_1=sg_1,\qquad \hat v_1=s^2g_1^2.$$

The adaptive direction is consequently:

$$a_1=\frac{sg_1}{\lvert sg_1\rvert+\epsilon}.$$

If $\lvert sg_1\rvert\gg\epsilon$, this is approximately $\operatorname{sign}(g_1)$, with magnitude 1. Without clipping, the direction would be:

$$\frac{g_1}{\lvert g_1\rvert+\epsilon},$$

which is also approximately $\operatorname{sign}(g_1)$ under the corresponding large-magnitude assumption.

So on this first step, reducing a large gradient by a factor of 100 can leave the coordinate's adaptive direction almost unchanged. AdamW normalizes each coordinate using its own gradient history. The global gradient became much smaller; the first-step direction did not become 100 times smaller.

Once the moments contain earlier batches, we cannot reduce the direction to such a simple sign expression. The result depends on the old first moment, old second moment, retention factors, step count, and the newly scaled gradient together.

This is the key boundary: **a bound on gradient norm is not a bound on every parameter's AdamW movement by the same factor.**

---

## 7. Let the spike experiment test that claim

Lab 3.5 manufactures a controlled spike in the small GPT. It first gives AdamW three ordinary adaptation batches to build nonempty moments. Immediately before the fourth batch, it forks the model and optimizer together, so both runs inherit identical weights, moments, and step counts.

The fourth batch's loss is multiplied by 100 in both runs. The raw run leaves its gradient alone. The clipped run applies global-norm clipping with $C=1$. Both then take an AdamW step and receive the same ordinary fifth batch without another clip.

The first packed query-key-value projection, called QKV below, gives us one tensor to inspect. “QKV move” is the norm of its entire weight change, and the final column is the norm of its raw second-moment tensor after the update.

| run and batch | input norm | applied norm | QKV move | QKV second-moment norm |
|---|---:|---:|---:|---:|
| raw, spike | 193.455627 | 193.455627 | 0.032943 | 0.025739 |
| clipped, spike | 193.455627 | 1.000000 | 0.041403 | 0.000013 |
| raw, next ordinary batch | 1.896040 | 1.896040 | 0.028074 | 0.025715 |
| clipped, next ordinary batch | 1.874481 | 1.874481 | 0.040109 | 0.000015 |

Two observations deserve separate explanations.

First, the clipping mechanism worked exactly as advertised: $193.455627$ became $1.000000$. The common scale was approximately $1/193.455627$.

Second, the clipped run's QKV tensor moved **more**, not less: $0.041403$ versus $0.032943$. This is not a contradiction and not a universal law that clipping increases movement. It is the coordinate-wise adaptive mechanism operating on different gradients and histories. The raw spike greatly enlarged the second-moment estimate; the clipped spike left a much smaller one. The resulting tensor-wide movement cannot be inferred from the global norm alone.

The next batch is messier in an instructive way. Its input norms are no longer identical, $1.896040$ versus $1.874481$, because the fourth updates placed the two models at different weights. Their optimizer moments differ as well. The next movements therefore combine two aftereffects: different weights producing different gradients, and different optimizer histories processing those gradients. This comparison does not isolate memory alone.

To isolate memory in another experiment, we would need to restore identical weights while deliberately keeping different optimizer states. The lab instead follows the actual training trajectory, where both kinds of state naturally move forward together.

---

## 8. What clipping can and cannot protect

The exact guarantee is local: for finite gradients with $N>C$, the rescaled global gradient has norm $C$ in ideal arithmetic. Everything beyond that requires more assumptions or an experiment.

Clipping does not tell us why the spike happened. A corrupted batch, an incorrect target shift, an accumulation bug, numerical overflow, an unsuitable model configuration, or a genuinely difficult region of training can all produce large gradients. Rescaling the symptom may keep a run going while hiding the evidence we need to diagnose it.

Non-finite values need explicit handling. If a gradient contains NaN or infinity, the global norm can become non-finite too, and naïvely rescaling may spread that contamination through the gradients. PyTorch offers an `error_if_nonfinite` option; another training loop may skip the update or abort for inspection. Neither choice repairs the underlying computation.

There are also two easy edge cases to state explicitly:

- If all gradients are zero, leave them zero and avoid dividing by $N=0$.
- If $N\leq C$, the common scale is 1; clipping should not amplify the gradient.

Finally, a threshold is a training hyperparameter, not a universal constant. A very large threshold may rarely activate. A very small one may rescale nearly every batch, changing ordinary training rather than acting as an occasional guard. Pre-clip norm measurements and downstream validation losses tell us what the chosen threshold is actually doing in a particular run.

---

## 9. Summary

- Global-norm clipping treats every parameter gradient as part of one vector. It computes $N=\sqrt{\sum_i\sum_jG_{i,j}^2}$ and applies one scale $s=\min(1,C/N)$ to every tensor.
- The operation preserves the full gradient's direction and caps its norm. Capping coordinates independently would change its direction and implement a different rule.
- With gradient accumulation, weight each microbatch loss correctly, finish all backward passes, and clip once before the optimizer update.
- Schedules change $\eta_t$, clipping changes the gradient entering AdamW, and decoupled weight decay uses the current weight through a separate term.
- The pre-clip norm measures the incoming spike. The post-clip norm checks what the optimizer received.
- A clipping scale of $s$ multiplies the current contribution to Adam's first moment by $s$ and its second-moment contribution by $s^2$. Old moments remain.
- AdamW's adaptive normalization means a smaller gradient need not produce a proportionally smaller weight move. In Lab 3.5, clipping reduced the spike norm from $193.455627$ to $1$, yet the clipped QKV tensor moved more than the raw one.
- Clipping limits one quantity; it does not diagnose bad data, repair non-finite arithmetic, or guarantee better generalization.

---

## 10. Exercises — reasoning only

1. A two-parameter gradient is $(6,8)$ and the threshold is $C=5$. Compute its norm, the common scale, and the clipped vector. Verify the final norm.
2. For that same gradient, what vector would coordinate-wise clipping at $\pm5$ produce? Why is its direction different?
3. A model has two gradient tensors with norms 3 and 4. What is its global gradient norm? If $C=2$, what scale does each tensor receive?
4. One gradient tensor has norm $0.001$, while the complete model gradient has norm 100. With $C=1$, what happens to the tiny tensor? Why does global clipping not preserve its norm?
5. Two equally sized microbatches produce scalar gradients 10 and $-4$. Compare clipping the accumulated mean at $C=2$ with clipping each microbatch before averaging.
6. Two microbatches contain 32 and 96 targets with loss sums 80 and 360 respectively. What divisors should their two backward passes use to reproduce the mean over all targets?
7. Why can a training log correctly show a returned gradient norm of 50 when `clip_grad_norm_` was called with threshold 1?
8. On AdamW's first update, a coordinate receives gradient $g=100$. Ignore weight decay and use $\epsilon=10^{-8}$. Compare the adaptive directions for $g$ and $0.01g$. Why are they nearly equal?
9. If a global clip scale is $0.2$, by what factors does the current gradient's contribution to the first and second moments change? What happens to the moments stored before this update?
10. In the Lab 3.5 spike experiment, why is it invalid to conclude “clipping increases weight movement” from the single observed QKV result? What would a broader claim require?
11. Why do the raw and clipped runs have different gradient norms on the following ordinary batch even though it contains the same text?
12. A run contains NaN in one gradient tensor. Why is “multiply everything by $C/N$” not a sufficient recovery strategy?

---

## 11. What comes next

We can now predict the norm just before AdamW consumes it, and we know why the eventual weight change needs more information. But we have not yet followed one complete training example from text to a changed parameter.

Lab 3.5 records a selected QKV coordinate whose first-step adaptive contribution is $0.0002499998$, nearly the learning rate $0.00025$ itself. Where did the gradient behind that movement come from, how did two unequal microbatches contribute to it, and what remains of the write once weight decay is included?

Follow that coordinate through [one complete GPT update]({{< relref "posts/ml/2026-11-30-12-one-gpt-update.markdown" >}}), with [Lab 3.5]({{< relref "posts/ml/labs/2026-11-24-lab-3-5-one-gpt-training-update" >}}) as the executable companion.

**Reading:**

- Pascanu, Mikolov & Bengio, [*On the Difficulty of Training Recurrent Neural Networks*](https://arxiv.org/abs/1211.5063) (2013) — exploding gradients and norm-based clipping.
- PyTorch documentation, [`torch.nn.utils.clip_grad_norm_`](https://pytorch.org/docs/stable/generated/torch.nn.utils.clip_grad_norm_.html) — the global norm, in-place rescaling, returned pre-clip norm, and non-finite handling.
