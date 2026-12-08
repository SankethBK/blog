---
title:  "Lab 3.5: What Actually Happens in One GPT Training Update?"
date:   2026-11-24T00:00:00+05:30
categories: ["ml"]
tags: ["ml","lab","training","adamw","gradient-clipping","learning-rate","llm"]
aliases: ["/posts/ml/labs/2026-11-24-lab-3-9-dense-training/", "/posts/ml/labs/2026-11-30-lab-3-13-learning-rate-schedules/", "/posts/ml/labs/2026-11-30-lab-3-14-gradient-clipping/", "/posts/ml/labs/2026-11-30-lab-3-15-one-gpt-update/"]
---

# Lab 3.5: What Actually Happens in One GPT Training Update?

**LLM internals series.** [Lab 3.4](/posts/ml/labs/2026-11-24-lab-3-4-gpt2-from-text-to-logits/) ended with two implementations producing the same GPT-2 logits from the same fixed checkpoint. That test said nothing about how the checkpoint changed during training. We will now follow weights in the opposite situation: not loading them for inference, but deliberately changing them.

The complete update has more moving parts than `loss.backward()` followed by `optimizer.step()` suggests:

```text
text windows → shifted targets → token losses → one mean loss
                                                 │
                         weighted microbatch backward passes
                                                 │
                                                 ▼
                                      accumulated gradients
                                                 │
                                      optional global clipping
                                                 │
                                                 ▼
                              AdamW moments + decoupled decay
                                                 │
                   learning rate for this optimizer update
                                                 │
                                                 ▼
                                         changed weights
```

**Our central claim is that a training update is an event we can account for exactly, even though a whole training trajectory remains experimental.** We should be able to reproduce the accumulated gradient by another route and predict one changed weight before calling AdamW. But exact local mechanics do not tell us which learning-rate schedule will generalize best, or what a large gradient will do after it enters optimizer memory.

We will test that distinction in five stages:

1. Split five text windows into unequal microbatches and require their accumulated gradient to match one full-batch backward pass.
2. Clip the complete gradient, predict one QKV weight's first AdamW update with pencil arithmetic, and compare every updated tensor with a full-batch twin.
3. Separate repeated-batch memorization from held-out improvement, then train and save one shared base checkpoint.
4. Fork that base into constant and warmup–decay schedules with identical batches and equal average learning rates.
5. Independently fork it into raw and clipped gradient-spike runs, following both the immediate update and the next ordinary batch.

## 0. Setup: small enough to inspect every gradient

We return to the 65-character, two-block GPT used by the miniature in Lab 3.4. Its 28,576 parameters are small enough for full-gradient comparisons and fast CPU training. The input is Tiny Shakespeare, split into contiguous training and validation slices before any windows are drawn.

All runs use float32 on CPU and one PyTorch thread. Random initialization, repeated experiments, training windows, and adaptation windows have explicit seeds. `dense_base.npz` will store the shared weights used by the later fine-tuning, LoRA, and Mixture-of-Experts labs.

```python
from copy import deepcopy
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
from torch.nn import functional as F

from llm_lab.experiments import adaptation, corpus, loss, record, show, windows
from llm_lab.gpt import GPT

torch.manual_seed(34)
torch.set_num_threads(1)
DEVICE = torch.device("cpu")

text = corpus()
alphabet = sorted(set(text))
index = {ch: i for i, ch in enumerate(alphabet)}
ids = torch.tensor([index[ch] for ch in text])
train = ids[:7 * len(ids) // 10]
valid = ids[7 * len(ids) // 10:8 * len(ids) // 10]
initial = GPT(len(alphabet), 32, 32, 4, 2).train()

print(f"PyTorch {torch.__version__} | device={DEVICE}")
print(f"Characters={len(text):,} | vocabulary={len(alphabet)} | train={len(train):,} | validation={len(valid):,}")
print("Trainable parameters:", sum(p.numel() for p in initial.parameters()))
```

    PyTorch 2.9.1 | device=cpu
    Characters=1,115,394 | vocabulary=65 | train=780,775 | validation=111,540
    Trainable parameters: 28576


## 1. Turn text into a shifted prediction problem

Take five windows of 32 input characters. Each target is the same window shifted one character to the right: after seeing `Before`, the model should predict the next character after every prefix. One five-window batch therefore contains $5\times32=160$ target positions.

The model returns logits with shape $(B,T,V)=(5,32,65)$. Cross-entropy compares all 160 rows of vocabulary scores with their integer targets. Its default mean gives every target position equal weight.

```python
batch = windows(train, torch.arange(5) * 113)
x, y = batch
assert torch.equal(x[:, 1:], y[:, :-1])
assert y.numel() == 160
for label, tensor in (("Input ", x), ("Target", y)):
    print(label, tuple(tensor.shape), repr("".join(alphabet[i] for i in tensor[0].tolist())))
with torch.inference_mode():
    print("Logits:", tuple(initial(x).shape), "| initial mean loss:", loss(initial, batch).item())
```

    Input  (5, 32) 'First Citizen:\nBefore we proceed'
    Target (5, 32) 'irst Citizen:\nBefore we proceed '
    Logits: (5, 32, 65) | initial mean loss: 19.532392501831055


## 2. Give each target one vote across unequal microbatches

Split those same five windows into two rows and three rows. If we averaged the two microbatch **means** equally, the first 64 targets would receive half the total weight and the remaining 96 targets the other half. That is not the full-batch mean.

Instead, sum each microbatch's token losses and divide by all 160 targets before backward:

$$L=\frac{L_{0:2}^{\mathrm{sum}}+L_{2:5}^{\mathrm{sum}}}{160}.$$

Both backward passes see the same weights. Autograd adds their contributions into the same `.grad` buffers. Only after both contributions exist will we clip and step.

```python
one_step = deepcopy(initial)
reference = deepcopy(initial)
loss(reference, batch).backward()

one_step.zero_grad(set_to_none=True)
for rows in (slice(0, 2), slice(2, 5)):
    logits = one_step(x[rows])
    targets = y[rows].flatten()
    scores = logits.flatten(0, 1)
    contribution = F.cross_entropy(scores, targets, reduction="sum") / y.numel()
    contribution.backward()
    print(f"microbatch {rows}: logits={tuple(logits.shape)}, targets={targets.numel()}, weighted loss={contribution.item():.8f}")

gradient_errors = []
for parameter, reference_parameter in zip(one_step.parameters(), reference.parameters(), strict=True):
    torch.testing.assert_close(parameter.grad, reference_parameter.grad, rtol=1e-4, atol=3e-6)
    gradient_errors.append((parameter.grad - reference_parameter.grad).abs().max().item())
print("Gradient tensors checked:", len(gradient_errors))
print("Largest absolute gradient discrepancy:", max(gradient_errors))
```

    microbatch slice(0, 2, None): logits=(2, 32, 65), targets=64, weighted loss=7.92805767
    microbatch slice(2, 5, None): logits=(3, 32, 65), targets=96, weighted loss=11.60433388
    Gradient tensors checked: 28
    Largest absolute gradient discrepancy: 2.384185791015625e-07


The comparison covers every gradient tensor, not just a scalar loss. Small differences come from floating-point reduction order; the weighting rule is mathematically the same.

## 3. Clip once, then predict one AdamW weight

Treat all parameter gradients as one vector. Global-norm clipping computes

$$g_{\mathrm{global}}=\sqrt{\sum_j\|g_j\|_2^2},\qquad g\leftarrow g\min\left(1,\frac{c}{g_{\mathrm{global}}}\right),$$

where $c=1$ here. Every gradient tensor receives the same scale factor. Clipping before the second microbatch would solve a different problem; this is the accumulated gradient for one optimizer update.

Now choose the QKV entry with the largest absolute accumulated gradient. Our optimizer has empty moments, so on its first step bias correction gives $\hat m_1=g$ and $\hat v_1=g^2$. With learning rate $\eta=0.00025$, weight decay $\lambda=0.01$, and stability constant $\epsilon$, the selected coordinate should become

$$w_1=(1-\eta\lambda)w_0-\eta\frac{g}{|g|+\epsilon}.$$

The adaptive term is approximately a sign times $\eta$, not the raw gradient magnitude times $\eta$. Weight decay is a separate shrink of the old weight. We will calculate both contributions before calling `step()`.

```python
rate = 0.00025
weight_decay = 0.01
optimizer = torch.optim.AdamW(one_step.parameters(), lr=rate, weight_decay=weight_decay)
reference_optimizer = torch.optim.AdamW(reference.parameters(), lr=rate, weight_decay=weight_decay)

weight = one_step.h[0].attn.c_attn.weight
flat_index = weight.grad.abs().argmax()
old = weight.detach().flatten()[flat_index].item()
before_clip = weight.grad.flatten()[flat_index].item()
preclip_norm = torch.nn.utils.clip_grad_norm_(one_step.parameters(), 1.0).item()
applied = weight.grad.flatten()[flat_index].item()
scale = min(1.0, 1.0 / preclip_norm)
np.testing.assert_allclose(applied, before_clip * scale, rtol=1e-6, atol=1e-8)

group = optimizer.param_groups[0]
predicted = old * (1 - rate * group["weight_decay"]) - rate * applied / (abs(applied) + group["eps"])
optimizer.step()
actual = weight.detach().flatten()[flat_index].item()
np.testing.assert_allclose(actual, predicted, rtol=0, atol=1e-7)
assert optimizer.state[weight]["step"].item() == 1

reference_preclip = torch.nn.utils.clip_grad_norm_(reference.parameters(), 1.0).item()
reference_optimizer.step()
np.testing.assert_allclose(reference_preclip, preclip_norm, rtol=1e-6)
for parameter, reference_parameter in zip(one_step.parameters(), reference.parameters(), strict=True):
    torch.testing.assert_close(parameter, reference_parameter, rtol=2e-5, atol=2e-7)
with torch.inference_mode():
    micro_logits = one_step(x)
    full_logits = reference(x)
max_logit_difference = (micro_logits - full_logits).abs().max().item()

print(f"Pre-clip global norm: {preclip_norm:.8f} | common scale: {scale:.8f}")
print(f"Selected QKV gradient: {before_clip:.8f} → {applied:.8f}")
print(f"Old weight {old:.10f} | predicted {predicted:.10f} | observed {actual:.10f}")
print(f"Decay contribution: {-rate * weight_decay * old:.10f}")
print(f"Adaptive contribution: {-rate * applied / (abs(applied) + group['eps']):.10f}")
print("All updated parameters agree with the full-batch twin; max logit difference:", max_logit_difference)
```

    Pre-clip global norm: 5.63160229 | common scale: 0.17756936
    Selected QKV gradient: -0.08903134 → -0.01580923
    Old weight 0.1379450709 | predicted 0.1381947258 | observed 0.1381947249
    Decay contribution: -0.0000003449
    Adaptive contribution: 0.0002499998
    All updated parameters agree with the full-batch twin; max logit difference: 5.7220458984375e-06


Two different agreements matter here. The gradient check validates accumulation; the pencil calculation validates clipping, first-step bias correction, adaptive scaling, and decoupled decay for one coordinate. Stepping the full-batch twin then checks that the complete microbatch path lands at the same model, not merely the same gradient.

If we resumed with populated AdamW moments, the simple $g/(|g|+\epsilon)$ expression would no longer apply. We would need the stored first moment, second moment, and step count. Model weights alone are not a complete training checkpoint.

The plot below separates a large vector-wide intervention from a tiny scalar weight change. Their numerical scales are intentionally different.

```python
fig, axes = plt.subplots(1, 2, figsize=(10, 3.4))
axes[0].bar(["Before clipping", "After clipping"], [preclip_norm, min(preclip_norm, 1.0)],
            color=["#b35c44", "#3568a9"])
axes[0].set(ylabel="Global gradient norm", title="One common scale for every gradient")
axes[1].bar(["Pencil prediction", "AdamW step"], [predicted - old, actual - old], color="#719ac7")
axes[1].set(ylabel="Signed QKV weight change", title="One coordinate, predicted before stepping")
axes[1].ticklabel_format(axis="y", style="sci", scilimits=(0, 0))
show(35, "one_update")

update_path = record(
    35, "update_trace", gradient_errors=np.array(gradient_errors),
    qkv_flat_index=np.array(flat_index.item()), preclip_norm=np.array(preclip_norm),
    clip_scale=np.array(scale), gradients=np.array([before_clip, applied]),
    rate=np.array(rate), weight_decay=np.array(weight_decay), old=np.array(old),
    predicted=np.array(predicted), actual=np.array(actual),
    max_logit_difference=np.array(max_logit_difference))
```


    
![png](05_one_gpt_training_update_10_0.png)
    


## 4. Memorizing a batch is not the same as generalizing

One correctly computed update does not establish that training works. First give a fresh copy of the initial model the same eight windows 100 times. A near-zero loss would demonstrate that this model and optimizer can memorize those examples.

Then train a separate fresh copy on newly sampled windows from the training slice. Evaluate it on 128 fixed windows from the disjoint validation slice every 50 updates. The base run uses 400 updates, 48 windows per update, 20 warmup updates, and a cosine-shaped multiplier that ends above zero. Its purpose is to create a useful shared checkpoint—not to prove that this schedule is optimal.

The two experiments answer different questions. If only repeated-batch loss falls, the machinery can fit known text but we have no evidence of generalization.

```python
memorization_batch = windows(train, torch.arange(8) * 113)
memorizer = deepcopy(initial)
memorizer_optimizer = torch.optim.AdamW(memorizer.parameters(), lr=0.004)
repeated_losses = []
for step in range(101):
    with torch.inference_mode():
        repeated_losses.append(loss(memorizer, memorization_batch).item())
    if step == 100:
        break
    memorizer_optimizer.zero_grad()
    loss(memorizer, memorization_batch).backward()
    memorizer_optimizer.step()

base = deepcopy(initial)
base_optimizer = torch.optim.AdamW(base.parameters(), lr=0.003)
held = windows(valid, torch.linspace(0, len(valid) - 33, 128).long())
rng = torch.Generator().manual_seed(340)
eval_steps = np.arange(0, 401, 50)
validation_losses = []
training_losses = []
learning_rates = []
for step in range(401):
    if step % 50 == 0:
        with torch.inference_mode():
            validation_losses.append(loss(base, held).item())
    if step == 400:
        break
    rate = 0.003 * min((step + 1) / 20, 1) * (0.55 + 0.45 * np.cos(np.pi * step / 400))
    base_optimizer.param_groups[0]["lr"] = float(rate)
    base_optimizer.zero_grad()
    starts = torch.randint(len(train) - 32, (48,), generator=rng)
    current_loss = loss(base, windows(train, starts))
    current_loss.backward()
    base_optimizer.step()
    training_losses.append(current_loss.item())
    learning_rates.append(rate)

print(f"Repeated-batch loss: {repeated_losses[0]:.6f} → {repeated_losses[-1]:.6f}")
print(f"Held-out loss: {validation_losses[0]:.6f} → {validation_losses[-1]:.6f}")
print("Base learning rate: first", learning_rates[0], "peak", max(learning_rates), "last", learning_rates[-1])
```

    Repeated-batch loss: 19.064627 → 0.012848
    Held-out loss: 18.972589 → 3.025931
    Base learning rate: first 0.00015000000000000001 peak 0.0029849967733050816 last 0.00030004163717953415


## 5. Save the shared base and read the two curves differently

The repeated-batch curve is a capacity and optimization check. The held-out curve measures next-character prediction on text that supplied no training windows. Both are single runs of one tiny model, not confidence intervals or a claim about large-language-model training.

```python
fig, axes = plt.subplots(1, 3, figsize=(13, 3.5))
axes[0].semilogy(repeated_losses, color="#b35c44")
axes[0].set(xlabel="Updates on the same eight windows", ylabel="Mean loss, log scale",
            title="Memorization check")
axes[1].plot(eval_steps, validation_losses, marker="o", color="#3568a9")
axes[1].set(xlabel="Updates on fresh training windows", ylabel="Held-out nats / character",
            title="Base-model generalization")
axes[2].plot(np.arange(1, 401), learning_rates, color="#719ac7")
axes[2].set(xlabel="Optimizer update", ylabel="Learning rate", title="Base warmup and decay")
show(35, "base_training")

base_path = record(
    35, "dense_base", alphabet=np.array(alphabet), eval_steps=eval_steps,
    validation=np.array(validation_losses), training_losses=np.array(training_losses),
    learning_rates=np.array(learning_rates), repeated_losses=np.array(repeated_losses),
    **{name: tensor.detach() for name, tensor in base.state_dict().items()})
print("Saved shared base:", base_path)
```


    
![png](05_one_gpt_training_update_14_0.png)
    


    Saved shared base: checkpoints/lab35/dense_base.npz


## 6. Does it matter when the largest steps happen?

Now freeze the trained base weights and adapt to uppercase Shakespeare for 40 updates. Both runs receive exactly the same batches and start with empty AdamW moments. One uses a constant learning rate. The other warms up for eight updates and then linearly decays.

The constant rate is the mean of all 40 scheduled rates, so both lists have the same sum. This removes one simple explanation for a final difference: one run merely using systematically larger rates. It does not make the trajectories equivalent.

On update 1, identical weights and gradients make the QKV movement ratio predictable from the two rates. After that, the weights differ, so even identical text can produce different gradients. Final held-out loss must be measured rather than inferred from the schedule's shape.

```python
adapt_train, adapt_starts, adapt_held = adaptation(alphabet)
batches = adapt_starts[:40]
steps = np.arange(1, len(batches) + 1)
warmup = np.linspace(0.00025, 0.002, 8)
decay = np.linspace(warmup[-1], 0.0002, 33)[1:]
scheduled = np.concatenate([warmup, decay])
constant = np.full(len(steps), scheduled.mean())
assert len(scheduled) == len(steps)
np.testing.assert_allclose(scheduled.sum(), constant.sum())


def run_schedule(rates):
    model = deepcopy(base)
    optimizer = torch.optim.AdamW(model.parameters(), lr=float(rates[0]), weight_decay=0.01)
    weight = model.h[0].attn.c_attn.weight
    initial_weight = weight.detach().clone()
    with torch.inference_mode():
        scores = [loss(model, adapt_held).item()]
    for step, (current_rate, offsets) in enumerate(zip(rates, batches, strict=True), start=1):
        optimizer.param_groups[0]["lr"] = float(current_rate)
        optimizer.zero_grad()
        loss(model, windows(adapt_train, offsets)).backward()
        optimizer.step()
        if step == 1:
            first_move = (weight.detach() - initial_weight).norm().item()
        if step % 5 == 0:
            with torch.inference_mode():
                scores.append(loss(model, adapt_held).item())
    return np.array(scores), first_move


flat_loss, flat_move = run_schedule(constant)
ramp_loss, ramp_move = run_schedule(scheduled)
np.testing.assert_allclose(flat_loss[0], ramp_loss[0])
np.testing.assert_allclose(ramp_move / flat_move, scheduled[0] / constant[0], rtol=0.001)
print(f"Constant rate {constant[0]:.8f} | scheduled first rate {scheduled[0]:.8f}")
print(f"First QKV move: constant {flat_move:.8f}, scheduled {ramp_move:.8f}")
print(f"Move ratio {ramp_move / flat_move:.6f} | rate ratio {scheduled[0] / constant[0]:.6f}")
print(f"Final held-out loss: constant {flat_loss[-1]:.6f}, scheduled {ramp_loss[-1]:.6f}")
```

    Constant rate 0.00108250 | scheduled first rate 0.00025000
    First QKV move: constant 0.05999332, scheduled 0.01385525
    Move ratio 0.230947 | rate ratio 0.230947
    Final held-out loss: constant 3.190466, scheduled 3.224995


Changing the value in the existing optimizer preserves its moments. Creating a fresh optimizer each update would erase them. Likewise, if each batch were split into microbatches, an update-indexed schedule should advance once after accumulation and `optimizer.step()`, not once per backward pass.

The first-move ratio checks the immediate mechanism. The two loss curves answer the empirical question under this particular budget. Equal average rates do not force equal final losses, and one comparison cannot isolate every possible warmup or decay design.

```python
eval_adapt_steps = np.arange(0, len(steps) + 1, 5)
fig, axes = plt.subplots(1, 2, figsize=(11, 3.5))
axes[0].plot(steps, constant, label="Constant", color="#999999")
axes[0].plot(steps, scheduled, label="Warmup and decay", color="#3568a9")
axes[0].set(xlabel="Optimizer update", ylabel="Learning rate", title="Equal total learning-rate budget")
axes[0].legend(frameon=False)
axes[1].plot(eval_adapt_steps, flat_loss, marker="o", label="Constant", color="#999999")
axes[1].plot(eval_adapt_steps, ramp_loss, marker="o", label="Warmup and decay", color="#3568a9")
axes[1].set(xlabel="Optimizer update", ylabel="Held-out nats / character", title="Same base and adaptation batches")
axes[1].legend(frameon=False)
show(35, "schedule_comparison")

schedule_path = record(
    35, "schedule_trace", steps=steps, eval_steps=eval_adapt_steps,
    constant=constant, scheduled=scheduled, flat_loss=flat_loss, ramp_loss=ramp_loss,
    first_moves=np.array([flat_move, ramp_move]),
    rate_ratio=np.array(scheduled[0] / constant[0]))
```


    
![png](05_one_gpt_training_update_18_0.png)
    


## 7. Where does a gradient spike go?

A schedule scales every update at a particular stage. It does not inspect the current gradient and specifically restrain an unusual batch. To study that separate mechanism, return again to the same saved base weights—not to either schedule endpoint.

Give AdamW three ordinary adaptation batches to build moments. On the fourth batch, multiply the loss by 100. This manufactures a known spike. Fork the model and optimizer **together** immediately before that batch so raw and clipped runs inherit identical weights, moments, and step counts. The clipped run rescales the spike gradient to global norm 1; the raw run leaves it untouched. Both then receive the same ordinary fifth batch.

If clipping divides the input gradient by a large factor, will every QKV weight also move by that factor? AdamW's coordinate-wise normalization and stored moments say we should not expect that simple ratio.

```python
spike_base = deepcopy(base)
spike_optimizer = torch.optim.AdamW(spike_base.parameters(), lr=0.001)
for offsets in adapt_starts[:3]:
    spike_optimizer.zero_grad()
    loss(spike_base, windows(adapt_train, offsets)).backward()
    spike_optimizer.step()


def grad_norm(model):
    return torch.stack([parameter.grad.norm() for parameter in model.parameters()]).norm().item()


def trace_spike(clip_spike):
    model, optimizer = deepcopy((spike_base, spike_optimizer))
    weight = model.h[0].attn.c_attn.weight
    rows = []
    for offsets, multiplier in zip(adapt_starts[3:5], [100, 1], strict=True):
        optimizer.zero_grad()
        (multiplier * loss(model, windows(adapt_train, offsets))).backward()
        before = grad_norm(model)
        if clip_spike and multiplier == 100:
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        after = grad_norm(model)
        old_weight = weight.detach().clone()
        optimizer.step()
        state = optimizer.state[weight]
        rows.append([before, after, (weight.detach() - old_weight).norm().item(),
                     state["exp_avg_sq"].norm().item()])
    return np.array(rows)


raw = trace_spike(False)
clipped = trace_spike(True)
np.testing.assert_allclose(raw[0, 0], clipped[0, 0])
np.testing.assert_allclose(clipped[0, 1], 1.0, rtol=1e-5)
for name, rows in (("Raw", raw), ("Clipped", clipped)):
    print(name, "   input norm   applied norm   QKV move   QKV second-moment norm")
    for batch_name, row in zip(("spike", "next "), rows):
        print(batch_name, " ".join(f"{value:12.6f}" for value in row))
```

    Raw    input norm   applied norm   QKV move   QKV second-moment norm
    spike   193.455627   193.455627     0.032943     0.025739
    next      1.896040     1.896040     0.028074     0.025715
    Clipped    input norm   applied norm   QKV move   QKV second-moment norm
    spike   193.455627     1.000000     0.041403     0.000013
    next      1.874481     1.874481     0.040109     0.000015


Clipping changes the gradient that enters AdamW, so it also changes the moments carried forward. The raw spike can enlarge the second-moment estimate and alter later adaptive steps. Clipping can leave its own different history. On the fifth batch, the models have both different weights and different optimizer state; the observed difference is their combined aftereffect, not optimizer memory in isolation.

The ratios below compare clipped with raw measurements. A ratio of 1 means agreement. The input-gradient ratio is deliberately omitted because both runs receive the same manufactured spike before intervention.

```python
ratios = clipped / raw
fig, axes = plt.subplots(1, 2, figsize=(10, 3.5), sharey=True)
for ax, row, title in zip(axes, ratios, ("Spike batch", "Next ordinary batch")):
    ax.bar(["Applied gradient", "QKV move", "QKV second\nmoment"], row[1:], color="#719ac7")
    ax.set_yscale("log")
    ax.axhline(1, color="#252525", linewidth=1)
    ax.set_title(title)
axes[0].set_ylabel("Clipped / raw, log scale")
show(35, "spike_ratios")

record(
    35, "spike_trace", raw=raw, clipped=clipped,
    columns=np.array(["input_norm", "applied_norm", "qkv_move", "qkv_second_moment_norm"]),
    batches=np.array(["spike", "next"]), ratios=ratios)

print("Saved measurements:")
for path in sorted(Path("checkpoints/lab35").glob("*.npz")):
    print(" ", path, f"({path.stat().st_size:,} bytes)")
```


    
![png](05_one_gpt_training_update_22_0.png)
    


    Saved measurements:
      checkpoints/lab35/dense_base.npz (130,914 bytes)
      checkpoints/lab35/schedule_trace.npz (3,220 bytes)
      checkpoints/lab35/spike_trace.npz (1,826 bytes)
      checkpoints/lab35/update_trace.npz (3,114 bytes)


## 8. What one update explains—and what it does not

**The local pipeline is checkable.** Unequal microbatches reproduced every full-batch gradient when their summed losses were weighted by target count. Global clipping applied one common scale after accumulation. The selected QKV coordinate matched its pencil-predicted AdamW update, and every updated parameter agreed with the full-batch twin.

**Capacity and generalization are different observations.** Repeated exposure to eight windows drove their loss close to zero. Fresh-window training also reduced loss on a disjoint validation slice, giving a separate kind of evidence and producing the shared base checkpoint for later labs.

**Across updates, state creates history.** Equal-average constant and warmup–decay schedules had a predictable first-step movement ratio but experimentally different loss curves. A manufactured spike changed not only the immediate update but also AdamW's moments and the next ordinary batch. Clipping altered that history rather than simply dividing every weight move by the clipping ratio.

The boundaries are important:

- All experiments use one tiny character model, one corpus, and seeded CPU runs. They expose mechanisms, not universal rankings of optimizers or schedules.
- The schedule comparison controls initialization, batch order, empty optimizer state, and total learning-rate budget. It does not isolate every variation of warmup, peak, and decay.
- The next-batch spike comparison combines changed weights with changed optimizer moments. Isolating memory alone would require restoring identical weights before that backward pass while preserving the different moments.
- The saved `dense_base.npz` contains model weights and measured traces, not a complete exact-resume optimizer checkpoint. The schedule and spike experiments intentionally start new optimizer state.

We now have a common trained starting point and a precise account of an update. That makes a controlled adaptation question possible: should every parameter receive those updates, or can a low-rank adapter learn the same task while the base remains frozen? [Lab 3.6](/posts/ml/labs/2026-11-24-lab-3-6-full-finetuning-vs-lora/) picks up that question in one controlled full-tuning and LoRA comparison.

**Reading:**
1. Our [AdamW note](/posts/ml/2026-11-24-9-adamw/) — moment estimates, bias correction, decoupled decay, and optimizer checkpoint state.
2. Our [learning-rate-schedule note](/posts/ml/2026-11-30-10-learning-rate-schedules/) — schedule clocks, warmup, decay, and the immediate effect of changing a rate.
3. Kingma & Ba, [*Adam: A Method for Stochastic Optimization*](https://arxiv.org/abs/1412.6980), and Loshchilov & Hutter, [*Decoupled Weight Decay Regularization*](https://arxiv.org/abs/1711.05101).

---

### Reproduce

```bash
cd labs/ml/llm-internals
../mnist-internals/.venv/bin/python -m nbconvert --to notebook --execute --inplace \
    --ExecutePreprocessor.kernel_name=python3 \
    --ExecutePreprocessor.timeout=300 05_one_gpt_training_update.ipynb
```

Artifacts: `figures/lab35/` contains the one-update check, memorization and base-training curves, schedule comparison, and spike ratios. `checkpoints/lab35/` contains `update_trace.npz`, `dense_base.npz`, `schedule_trace.npz`, `spike_trace.npz`, and `manifest.json`. Later adaptation labs load `dense_base.npz` through `llm_lab.experiments.loads_base()`.
