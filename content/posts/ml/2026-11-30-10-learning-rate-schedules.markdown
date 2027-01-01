---
title:  "Learning-Rate Schedules: How Far Should the Next Update Move?"
date:   2026-11-30T00:00:00+05:30
description: "Follow one AdamW update through a learning-rate change, then design warmup and decay for a fixed training budget."
categories: ["ml"]
tags: ["ml", "training", "optimization", "adamw", "learning-rate", "warmup"]
---

# Learning-Rate Schedules: How Far Should the Next Update Move?

The [AdamW note](/posts/ml/2026-11-24-9-adamw) used a constant learning rate so we could isolate the optimizer's moments, bias correction, adaptive direction, and decoupled weight decay. But the learning rate itself does not have to remain constant.

A **learning-rate schedule** chooses a rate $\eta_t$ for each optimizer update. It can start with small steps during **warmup**, allow larger steps around a peak, and reduce the rate later through **decay**.

```text
learning rate
     ^
     |                         peak
     |                       /──────╲
     |                     /          ╲
     |                   /              ╲
     |                 /                  ╲
     |       warmup  /                     ╲  decay
     |             /                        ╲
     +----------/----------------------------╲--------> optimizer updates
     0
```

The curve looks simple, but it sits inside a stateful training loop. Changing the rate for one update does not rescale old gradients or erase Adam's moments. It changes how strongly the current update moves the weights. The next backward pass then sees those changed weights, so later gradients can diverge too.

We will first freeze one pending AdamW update and predict the immediate effect of halving its rate. Then we will reconstruct linear and cosine schedules, decide what their clock counts, and connect them to Lab 3.5.

> A learning-rate schedule simply makes the learning rate a function of the training step instead of a constant.
>
> Instead of:
>
> $$W_{t+1}=W_t-\alpha g_t$$
>
> We have:
>
> $$W_{t+1}=W_t-\alpha_t g_t$$
>
> The subscript $t$ indicates that the learning rate can be different at every optimizer update.
>
> ### 1. Why would we want to change the learning rate?
>
> Recall the loss surface you studied in your optimizer notes.
>
> Ideally, when we are far away from the minimum, we want to take large steps to cover ground quickly. But as we approach the minimum, we want to take smaller, more precise steps to avoid overshooting.
>
> You might immediately ask:
>
> Doesn't gradient descent already achieve this? Gradients become smaller as we approach the minimum, so the step size naturally decreases.
>
> Yes, but there are two important complications:
> - In mini-batch SGD, gradients remain noisy even near the minimum because different batches have different loss surfaces.
> - In Adam, gradients are normalized by their historical magnitude. Smaller gradients don't necessarily translate into proportionally smaller updates.
>
> Reducing the learning rate later in training gives us explicit control over how aggressively the optimizer updates the weights.
>
> ### 2. Why not start with a large learning rate?
>
> This introduces another concept called warmup.
>
> At the beginning of training:
> - Weights are typically randomly initialized.
> - Adam's moment estimates have very little gradient history.
> - The model has not yet established useful internal representations.
>
> Taking aggressive steps during this unstable period can destabilize training, especially in large Transformers.
>
> Instead, we gradually increase the learning rate over the first few hundred or thousand updates, allowing training to stabilize before reaching the intended peak learning rate.
>
> This is called learning-rate warmup.
>
> ### 3. Putting warmup and decay together
>
> ![Illustration of linear warmup followed by cosine decay](/blog/images/learning-rate-warmup-cosine-decay.png)
>
> Suppose we plan to train a model for 10,000 optimizer steps.
>
> | Training step | Learning rate | Purpose |
> | ---: | ---: | --- |
> | 0 | 0 | Start cautiously |
> | 500 | 0.0005 | Build up gradually |
> | 1,000 | 0.001 | Reach peak learning rate |
> | 5,000 | 0.00063 | Gradually reduce step size |
> | 8,000 | 0.00021 | Refine the weights |
> | 10,000 | 0.0001 | Finish with small updates |
>
> These are illustrative values, not universal defaults.
>
> ### 4. How does this interact with AdamW?
>
> Recall the AdamW equation you just studied:
>
> $$W_{t+1}=(1-\alpha\lambda)W_t-\alpha\frac{\hat{m}_t}{\sqrt{\hat{v}_t}+\epsilon}$$
>
> The only change is replacing the constant $\alpha$ with $\alpha_t$:
>
> $$W_{t+1}=(1-\alpha_t\lambda)W_t-\alpha_t\frac{\hat{m}_t}{\sqrt{\hat{v}_t}+\epsilon}$$
>
> Notice a few interesting things:
> - The equations for $m_t$ and $v_t$ remain unchanged.
> - Bias correction remains unchanged.
> - Previously accumulated gradient history is preserved.
> - Both the gradient update and weight decay become smaller as the learning rate decreases.
>
> If we halve the learning rate while keeping everything else fixed, the entire current weight displacement is halved.
>
> ### 5. Isn't Adam already adapting the learning rate?
>
> This is an important distinction.
>
> Adam effectively gives every parameter its own adaptive learning rate:
>
> $$\underbrace{\frac{\alpha}{\sqrt{\hat{v}_{t,i}}+\epsilon}}_{\text{adaptive scale for parameter }i}$$
>
> There are two independent mechanisms at play:
>
> | Mechanism | What it controls |
> | --- | --- |
> | Adam's adaptive scaling | How aggressively individual parameters should be updated relative to one another |
> | Learning-rate schedule | How aggressively the entire model should be updated at this stage of training |
>
> Adam adapts across parameters, while the learning-rate schedule controls the global rate across time. Adam's own adaptive scaling also evolves over time.
>
---

## 1. Freeze the instant before an optimizer update

Take one scalar weight $w$. Suppose backward has already run, and AdamW has already supplied its bias-corrected adaptive direction $d$ from the gradient and the two moments. Let $\lambda$ be the weight-decay coefficient.

At optimizer update $t$, the signed change is:

$$\Delta w=-\eta_td-\eta_t\lambda w$$

Choose:

$$w=2,\qquad d=0.5,\qquad\lambda=0.1$$

With rate $\eta_t=0.02$:

$$\text{adaptive contribution}=-0.02(0.5)=-0.010$$

$$\text{decay contribution}=-0.02(0.1)(2)=-0.004$$

So the new weight is:

$$w+\Delta w=2-0.010-0.004=1.986$$

Now halve the rate to $0.01$ on this same pending update:

| quantity | $\eta_t=0.02$ | $\eta_t=0.01$ |
|---|---:|---:|
| adaptive contribution | −0.010 | −0.005 |
| decay contribution | −0.004 | −0.002 |
| total change | −0.014 | −0.007 |
| new weight | 1.986 | 1.993 |

Both contributions halve immediately.

The current gradient does not change merely because we selected a different rate. Adam's previous moments do not get multiplied by the new rate either. If the moment update for this batch is performed using the same gradient and retention factors, its numerical value is the same in both comparisons. The optimizer's step counter still advances once.

```text
same gradient → same moment updates
same step event → same increment of t
chosen rate ηₜ → different weight movement
```

For a parameter matrix with shape $(r,c)$, its gradient, moments, direction, and update all have shape $(r,c)$. One scalar rate normally multiplies every entry in that parameter group.

### The next batch is no longer an isolated comparison

After the two hypothetical updates, the weights differ: 1.986 versus 1.993. The next backward pass evaluates the loss at different parameters, so even identical text can produce different gradients. From there, the moments and future directions can diverge as well.

This gives us two different kinds of prediction:

- **Immediate prediction:** halving this update's rate exactly halves its two contributions.
- **Training prediction:** determining where 40 such choices will land requires running the training loop or reasoning about a much simpler model.

A schedule is therefore easy to specify locally and genuinely experimental globally.

---

## 2. Construct a six-update schedule

Suppose the entire training budget is $T=6$ optimizer updates. Start at rate $0.001$, reach a peak of $0.003$ on update 3, then taper to $0.0006$ on update 6.

```text
update       1       2       3       4       5       6
rate      .001    .002    .003   .0022   .0014   .0006
          |--- linear warmup ---|---- linear decay ----|
                               peak
```

There are three boundaries worth naming:

$$\eta_{\text{start}}=0.001,\qquad
\eta_{\text{peak}}=0.003,\qquad
\eta_{\text{end}}=0.0006$$

The peak occurs at update $p=3$.

### Linear warmup

For $1\leq t\leq p$, linearly interpolate from the starting rate to the peak:

$$\eta_t=\eta_{\text{start}}
+(\eta_{\text{peak}}-\eta_{\text{start}})\frac{t-1}{p-1}$$

The fraction is zero at update 1 and one at update $p$. Here:

| update $t$ | warmup fraction $(t-1)/(p-1)$ | rate |
|---:|---:|---:|
| 1 | 0 | 0.001 |
| 2 | 1/2 | 0.002 |
| 3 | 1 | 0.003 |

A schedule can start at zero, but it does not have to. In this example, even the first update has a nonzero rate.

### Linear decay

For $p<t\leq T$, define the fraction of the decay phase completed:

$$u=\frac{t-p}{T-p}$$

Then linear decay is:

$$\eta_t=(1-u)\eta_{\text{peak}}+u\eta_{\text{end}}$$

At update 4, one third of the descent has completed:

$$u=\frac{4-3}{6-3}=\frac13$$

$$\eta_4=\frac23(0.003)+\frac13(0.0006)=0.0022$$

The remaining values are:

| update $t$ | decay fraction $u$ | rate |
|---:|---:|---:|
| 3 | 0 | 0.0030 |
| 4 | 1/3 | 0.0022 |
| 5 | 2/3 | 0.0014 |
| 6 | 1 | 0.0006 |

This is the complete schedule. There is no separate optimizer algorithm hidden inside it: each update still runs ordinary AdamW with the currently selected scalar $\eta_t$.

> ### 1. What does freezing an optimizer update mean?
> 
> Recall our AdamW equation:
> $$ W_{t+1}=(1-\eta_t\lambda)W_t-\eta_t\frac{\hat m_t}{\sqrt{\hat v_t}+\epsilon} $$
>
> Let's introduce a variable \(d_t\) to simplify the equation:
> $$ d_t=\frac{\hat m_t}{\sqrt{\hat v_t}+\epsilon} $$
>
> This is the adaptive direction that Adam has computed using its two moments.
>
> Substituting and expanding:
>
> $$ W_{t+1}=W_t-\eta_t\lambda W_t-\eta_t d_t$$
>
> Therefore, the change in weights is:
>
> $$ \Delta W=-\eta_t(d_t+\lambda W_t) $$
>
>
> Imagine we have paused the training loop immediately before updating the weights. At this point:
> - Forward propagation is complete.
> - Backpropagation is complete.
> - Gradients have been calculated.
> - Adam's moments have been updated.
> - Bias correction has been applied.
> Everything is ready. The only remaining decision is how far to move the weights.
>
> That is what the author means by freezing the instant before an optimizer update.
>
> **Key takeaway: The learning rate directly controls only the magnitude of the current AdamW update, including weight decay. However, by changing the weights, it indirectly influences future gradients, moment estimates and the entire optimization trajectory.**

---

## 3. Why warm up?

The first updates happen with very little recent gradient history. Adam's bias correction removes the numerical shrinkage caused by initializing its moments at zero, but it cannot make one batch statistically representative of the training data.

Recall the first Adam step from the previous note. Ignoring $\epsilon$, a coordinate's corrected direction is approximately:

$$\frac{g_1}{|g_1|}\in\{-1,+1\}$$

The first learning rate therefore plays a direct role in how far that coordinate moves. Bias correction does not tell us whether the first batch was unusual, whether the model's activations are stable, or whether a large early move will help the later trajectory.

Warmup limits the earliest steps and gradually gives later batches more influence through the learning rate. It can be useful when:

- a large model is sensitive to unstable early updates;
- the optimizer has empty or newly reset state;
- a new training stage changes the data, objective, or batch scale;
- large early steps empirically damage the later training trajectory.

It is not a universal requirement. A schedule that warms up too slowly can waste a small training budget. If the first few batches already contain useful, consistent evidence, delaying larger steps may slow learning.

The important distinction is:

```text
bias correction: fixes zero-initialized moment estimates
warmup:          limits weight movement during early optimizer updates
```

They solve different problems and can coexist.

> ### 1. What happens during the first step?
>
> Initially, both moments are zero:
> $$ m_0=0,\qquad v_0=0 $$
>
> After processing the first batch:
>
> $$ m_1=(1-\beta_1)g_1 $$
>
> $$ v_1=(1-\beta_2)g_1^2 $$
>
> Applying bias correction:
>
> $$ \hat m_1=\frac{(1-\beta_1)g_1}{1-\beta_1}=g_1 $$
>
> $$ \hat v_1=\frac{(1-\beta_2)g_1^2}{1-\beta_2}=g_1^2 $$
>
> Substituting these into Adam's adaptive direction (ignoring epsilon):
> $$ d_1=\frac{g_1}{\sqrt{g_1^2}} $$
>
> $$ d_1=\frac{g_1}{|g_1|} $$
>
> For any nonzero gradient, this is either +1 or −1.
>
> Regardless of the gradient's magnitude, the first adaptive weight movement is approximately equal to the learning rate in magnitude.
>
> And this decision is based on just one batch of training data.
>
> ### 2. Why might this be problematic?
> 
> Imagine that the first few batches produce the following gradients for a particular weight:
>
> The first batch suggests moving in the opposite direction from what the subsequent batches suggest.
>
> Bias correction cannot identify this. It only corrects the mathematical bias introduced by initializing the moments to zero.
>
> If we start with a large learning rate, we might make a substantial movement based on an unrepresentative batch.
>
> Warmup allows the optimizer to accumulate some gradient history while keeping the initial weight movements small.
>
> **Key takeaway: Allow the optimizer to build up gradient history without letting the model make large movements based on limited early evidence. Once training becomes more established, allow larger steps.**

---

## 4. Why decay later?

As training progresses, the model may reach a region where large steps repeatedly move it back and forth across a good solution. Mini-batch gradients also contain sampling noise: neighboring batches can pull the same coordinate in different directions.

A smaller late learning rate reduces the distance each of those pulls can move the weights. This can allow finer progress and less late-training oscillation.

But decay is not free. If the model still has consistent progress to make, reducing the rate too early can slow it down. A long low-rate tail may produce little improvement within a fixed compute budget.

```text
warmup that is too short  → early instability may remain
warmup that is too long   → useful early training time may be underused
decay that is too early   → later progress may slow too much
decay that is too late    → less time for small, settled updates
```

The goal is not to make the curve aesthetically pleasing. It is to spend a finite number of updates in a way that improves the final model.

---

## 5. Replace the straight descent with cosine decay

Linear decay changes the rate by the same amount at every update. **Cosine decay** changes it slowly near the endpoints and more quickly around the middle of the decay phase.

Using the same $u=(t-p)/(T-p)$, endpoints, and peak:

$$\eta_t=\eta_{\text{end}}
+(\eta_{\text{peak}}-\eta_{\text{end}})
\frac{1+\cos(\pi u)}{2}$$

The cosine factor starts at 1 when $u=0$ and ends at 0 when $u=1$, so the endpoints are exactly $\eta_{\text{peak}}$ and $\eta_{\text{end}}$.

For our six-update example:

| update | $u$ | cosine factor | linear rate | cosine rate |
|---:|---:|---:|---:|---:|
| 3 | 0 | 1.00 | 0.0030 | 0.0030 |
| 4 | 1/3 | 0.75 | 0.0022 | 0.0024 |
| 5 | 2/3 | 0.25 | 0.0014 | 0.0012 |
| 6 | 1 | 0.00 | 0.0006 | 0.0006 |

At update 4, cosine decay is still above linear decay. At update 5, it is below. Both reach the same final rate.

```text
rate
0.0030 |        P
0.0024 |          C
0.0022 |            L
0.0014 |              L
0.0012 |                C
0.0006 |                  E
       +----------------------------> update
         3    4    5    6

P = shared peak, C = cosine, L = linear, E = shared endpoint
```

Matching endpoints does not mean matching trajectories. The rate assigned to every intermediate update can differ, and those differences accumulate through the weights and optimizer state.

Other families include step decay, exponential decay, inverse-square-root decay, and a stable phase between warmup and a shorter final decay. They are different ways of assigning $\eta_t$, not different meanings of the learning rate.

> Cosine decay is simply another way of gradually reducing the learning rate. Instead of decreasing it by a constant amount at every step, we borrow the shape of a cosine function.
>
> The interesting part is how we transform the cosine function into a learning-rate schedule.
>
> Suppose:
> - $p$ is the step at which warmup ends and decay begins.
> - $T$ is the final training step.
> - $t$ is the current optimizer step.
> We define:
>
> $$ u=\frac{t-p}{T-p} $$
>
> This converts the progress through the decay phase into a number between 0 and 1.
>
> However, cosine goes from +1 to −1. We want a decay factor that goes from 1 to 0.
>
> So we add 1 and divide by 2:
>
> $$ f(u)=\frac{1+\cos(\pi u)}{2} $$
>
> Multiply the factor by the difference between the peak and final learning rates, and add the final learning rate.
> $$
\boxed{
\eta_t=\eta_{\text{end}}+
(\eta_{\text{peak}}-\eta_{\text{end}})
\frac{1+\cos(\pi u)}{2}
}
$$
>
> Adding the final learning rate ensures that we don't necessarily decay all the way to zero.
>
> Compare this with linear decay:
> $$ \eta_t=\eta_{\text{end}}+(\eta_{\text{peak}}-\eta_{\text{end}}(1-u) $$
>
> The only difference is the function used to calculate the decay factor.

---

## 6. Decide what the schedule's clock counts

A schedule needs a clock. Common choices are optimizer updates, tokens, examples, epochs, or wall-clock steps. For language-model training, optimizer updates and tokens are especially easy to confuse when gradient accumulation is involved.

In Lab 3.5, one optimizer update consumes:

$$32\text{ windows}\times32\text{ target characters}
=1024\text{ target positions}$$

By optimizer update 8, the model has seen:

$$8\times1024=8192\text{ target positions}$$

Repeated text counts each time it contributes to a training loss.

Now split each batch into four microbatches and accumulate their correctly weighted gradients. The schedule should still advance once per **optimizer update** if its rates are indexed by optimizer updates:

| optimizer updates completed | target positions consumed | microbatch backward passes |
|---:|---:|---:|
| 1 | 1024 | 4 |
| 2 | 2048 | 8 |
| 8 | 8192 | 32 |

If the schedule instead advances after every microbatch, it reaches its eighth rate after only two optimizer updates:

$$2\times1024=2048\text{ target positions}$$

The model would move through warmup four times faster in tokens than intended.

```text
microbatch backward ─┐
microbatch backward ─┤
microbatch backward ─┼─→ one optimizer.step() → advance ηₜ once
microbatch backward ─┘
```

Advancing a schedule by tokens instead is also legitimate—but then its implementation and hyperparameters should actually be expressed in tokens. The bug is mixing one clock's schedule with another clock's increment.

This also explains why batch sizing matters to schedule design. Doubling the tokens per optimizer update doubles the text consumed during a fixed eight-update warmup. The same eight rates now cover 16,384 rather than 8,192 target positions.

### Resuming requires the schedule position

A training resume needs to know not only the current rate but also where the schedule is in its clock. Restoring weights and Adam moments while restarting warmup at update 1 creates a different training trajectory. The optimizer step count, scheduler position, and tokens consumed should agree with the intended run.

> A learning-rate schedule is simply a function of some measure of training progress. Whether that measure is optimizer updates, tokens or epochs is a design choice. What matters is that the implementation increments the same quantity that the schedule was designed around.

---

## 7. Change the rate, not the optimizer's identity

A typical update-indexed loop has this order:

```text
choose ηₜ for this optimizer update
set the existing optimizer's learning rate to ηₜ
clear old gradient buffers
accumulate the current batch gradient
call optimizer.step() once
advance the schedule clock once
```

Setting a new value in the optimizer's parameter group preserves its first and second moments. Creating a fresh optimizer at every step does not: it resets the state that AdamW was designed to carry across batches.

Likewise, changing the rate does not retroactively rescale old updates. It changes the next weight movement and therefore influences future gradients indirectly.

### Learning-rate decay is not weight decay

The names are similar, but they refer to different quantities:

| mechanism | symbol here | what it does |
|---|---|---|
| learning-rate decay | decreasing $\eta_t$ | reduces the scale of later optimizer updates |
| weight decay | $\lambda$ | adds a pull on weights toward zero |
| learning-rate warmup | increasing early $\eta_t$ | limits the earliest update sizes |

In the AdamW equation:

$$\Delta w=-\eta_td-\eta_t\lambda w$$

the schedule controls $\eta_t$. Weight decay is governed by $\lambda$. The current learning rate scales the decay contribution too, but scheduling the rate and configuring weight decay remain different decisions.

### A schedule is not gradient clipping

A schedule assigns a rate before or independently of knowing the current batch's exact gradient. It applies at that point in training to every batch, ordinary or unusual.

Gradient clipping inspects the accumulated gradient and rescales it when a norm exceeds a threshold. One changes the multiplier outside the adaptive direction; the other changes the gradient that enters the optimizer's memory.

That distinction becomes important when one batch is vastly larger than its neighbors.

> Gradient Clipping is controlling the damage that unusually large gradients cause to adam's moments by clipping it to some threshold.
>
> Gradient clipping happens before Adam updates its moments. The learning rate is applied after the moments have been computed.
>
> This is significant because Adam remembers gradients across iterations. An unusually large gradient can influence its moment estimates for many subsequent updates, particularly the second moment, where gradients are squared.
>
> Simply reducing the learning rate for that iteration would not prevent the large gradient from entering Adam's memory. Clipping would limit its contribution.
>
> **Key takeaway: Learning-rate scheduling controls how far we move. Gradient clipping controls the gradient information we allow into the optimizer in the first place.**
---

## 8. Put the schedules under one controlled experiment

[Lab 3.5]({{< relref "posts/ml/labs/2026-11-24-lab-3-5-one-gpt-training-update" >}}) compares two copies of the same GPT checkpoint over the same 40 batches:

- one uses a constant learning rate;
- the other uses eight warmup updates followed by linear decay;
- both start with identical weights and empty optimizer state;
- the constant rate equals the **mean of all scheduled rates**, so the two lists have the same sum.

That last control matters. Without it, a final-loss difference could be explained merely by one run using systematically larger rates.

The first update is exactly predictable. The scheduled run starts at $0.00025$, while the constant run uses approximately $0.001083$:

$$\frac{\eta_{\text{scheduled,1}}}{\eta_{\text{constant}}}
\approx0.231$$

With identical initial weights, gradients, and optimizer state, the first QKV weight-change norm has the same ratio. The lab measures moves of 0.01386 and 0.06000, whose ratio is also approximately 0.231.

That agreement verifies the immediate mechanism. It does not predict the final held-out loss.

After the first update, the models occupy different weights. Later gradients differ even on identical batches. The experiment must therefore inspect the full held-out loss curves rather than declaring a winner from the schedule's shape or from which run is ahead at one intermediate evaluation.

A single comparison also cannot isolate every design choice. To attribute an effect specifically to warmup, for example, another comparison would need to control what happens after the peak.

---

## 9. A practical checklist for reading or designing a schedule

When you encounter a schedule in a training script, locate these decisions explicitly:

1. **Clock:** does $t$ count optimizer updates, tokens, examples, epochs, or microbatches?
2. **Warmup:** where does the rate start, and when does it reach the peak?
3. **Peak:** what is the maximum rate, and which parameter groups use it?
4. **Middle:** is there a stable phase, or does decay begin immediately?
5. **Decay:** is it linear, cosine, stepped, exponential, or something else?
6. **Endpoint:** does the rate reach zero or a positive floor?
7. **Budget:** how many updates or tokens was the shape designed for?
8. **Resume behavior:** which counters are saved and restored?
9. **Evaluation:** which held-out metric determines whether the schedule helped?

There is no universally best warmup fraction, peak, or decay shape. Those choices interact with model scale, batch size, optimizer state, data, and total training budget. A schedule tuned for 100,000 updates cannot simply be copied into a 40-update adaptation run without reconsidering its clock and phases.

---

## 10. Summary

- A learning-rate schedule assigns $\eta_t$ to each point on a training clock. AdamW continues to maintain its own moments and state.
- For one pending update, halving $\eta_t$ immediately halves both the adaptive contribution and the decoupled weight-decay contribution. Later gradients can diverge because the weights now differ.
- Linear warmup interpolates from a starting rate to a peak. Linear decay interpolates from the peak to an endpoint.
- Cosine decay has the same endpoints as a matching linear schedule but changes slowly near the endpoints and faster around the middle.
- Warmup and Adam's bias correction solve different problems. Warmup limits early movement; bias correction normalizes zero-initialized moment estimates.
- Learning-rate decay, weight decay, and gradient clipping are separate mechanisms.
- The schedule's clock must match its implementation. With gradient accumulation, an update-indexed schedule advances once after accumulation and `optimizer.step()`, not once per microbatch.
- Controlled comparisons need identical initialization, data order, optimizer state, and training budget. Equal average rates remove one simple confound but do not make final outcomes predictable.

---

## 11. Exercises — reasoning only

1. In the pending update with $w=2$, $d=0.5$, and $\lambda=0.1$, calculate the new weight at $\eta=0.005$. Which contributions changed relative to $\eta=0.01$?
2. Why can two runs have identical gradients on update 1 but different gradients on update 2 even when they see the same batches in the same order?
3. Construct a linear warmup that starts at zero on update 1 and reaches $0.004$ on update 5. What are the five rates?
4. Using the six-update example, verify the linear rates at updates 4 and 5 from the interpolation formula rather than reading them from the table.
5. For cosine decay, why does the factor $(1+\cos(\pi u))/2$ equal 1 at the peak and 0 at the endpoint?
6. At $u=0.5$, which is larger: the linear-decay rate or the cosine-decay rate? What does the cosine factor equal there?
7. Why does Adam's bias correction not remove every reason to use warmup?
8. A batch contains 2048 target tokens and is split into eight microbatches. If warmup lasts 16 optimizer updates, how many target tokens and microbatch backward passes does it span?
9. What goes wrong if that update-indexed schedule advances after every microbatch instead? After how many tokens would it reach update 16's rate?
10. Why should you modify an existing optimizer's learning rate rather than instantiate a new AdamW optimizer before every update?
11. Explain why decreasing $\eta_t$ is not the same mechanism as increasing $\lambda$, even though both can reduce a particular weight's movement.
12. Lab 3.5 gives the constant and scheduled runs the same average rate. Why does that not force their first updates—or their final losses—to be equal?
13. A resumed run restores model weights and optimizer moments but restarts the scheduler at update 1. Which unintended phase might the model enter, and why does that change the run?
14. Why can a schedule that improves final held-out loss in one training budget perform poorly when the total number of updates is sharply reduced?

---

## 12. What comes next

A schedule can make every update at a particular stage smaller. It does not specifically detect that one batch has produced an enormous gradient.

Suppose the current rate is already chosen, but the accumulated gradient norm is suddenly 100 times its usual value. Where can we intervene before that gradient enters AdamW's moment estimates?

That leads to [gradient clipping]({{< relref "posts/ml/2026-11-30-11-gradient-clipping.markdown" >}}): measuring one global gradient norm, rescaling every tensor by a common factor, and following the clipped gradient into the optimizer's memory.

**Reading:**

- Goyal et al., [*Accurate, Large Minibatch SGD: Training ImageNet in 1 Hour*](https://arxiv.org/abs/1706.02677) (2017) — a practical discussion of warmup and learning-rate scaling.
- Loshchilov & Hutter, [*SGDR: Stochastic Gradient Descent with Warm Restarts*](https://arxiv.org/abs/1608.03983) (ICLR 2017) — cosine annealing and scheduled restarts.
- Vaswani et al., [*Attention Is All You Need*](https://arxiv.org/abs/1706.03762) (NeurIPS 2017) — the original Transformer's warmup followed by inverse-square-root decay.
