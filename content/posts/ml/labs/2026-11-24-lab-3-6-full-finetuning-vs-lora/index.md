---
title:  "Lab 3.6: Can a Low-Rank Adapter Match Full Fine-Tuning?"
date:   2026-11-24T00:00:00+05:30
categories: ["ml"]
tags: ["ml","lab","fine-tuning","lora","transformer","llm"]
aliases: ["/posts/ml/labs/2026-11-24-lab-3-10-full-fine-tuning/", "/posts/ml/labs/2026-11-24-lab-3-11-lora/"]
---

# Lab 3.6: Can a Low-Rank Adapter Match Full Fine-Tuning?

**LLM internals series.** [Lab 3.5](/posts/ml/labs/2026-11-24-lab-3-5-one-gpt-training-update/) trained one small dense GPT and then inspected schedules and gradient spikes. Its final `dense_base.npz` checkpoint is our shared starting point. We will now adapt that pretrained model to a deliberately changed distribution: uppercase Shakespeare dialogue.

Full fine-tuning lets every parameter move. LoRA instead freezes the pretrained weights and learns a low-rank change to selected linear maps. Both methods can descend the same adaptation loss, but they are allowed to write very different parameter updates.

**Our central claim is that “low-rank update” is a constraint on each adapted weight matrix, not a prediction of final loss or total memory use.** A post-training singular-value decomposition can tell us how compressible one full-tuning delta is. It cannot tell us whether a model forced to learn through that bottleneck will discover the same solution.

We will test that distinction in six stages:

1. Insert a rank-$r$ $BA$ path into both packed QKV projections without changing the initial logits.
2. Compare full tuning and rank-four LoRA with identical data order, learning rate, and 120-update budget.
3. Measure training-distribution and held-out losses throughout adaptation, then probe the original-case distribution afterward.
4. Decompose the full QKV update and test its best rank-four truncation directly.
5. Repeat the same LoRA experiment at ranks 1 and 16 rather than generalizing from one rank.
6. Count trainable parameters, gradients, and AdamW state separately from the memory both methods still share.


## 0. Setup: one base, two distributions, one batch schedule

The base has 28,576 parameters, two transformer blocks, and a 65-character vocabulary. The adaptation helper uppercases a fresh training slice and the final held-out slice. It also fixes 120 training windows with seed 310, so every run sees the same batches in the same order.

Our training-distribution evaluation uses 128 evenly spaced windows from the adaptation training slice. The uppercase held-out set measures generalization to unseen uppercase text. A second held-out set preserves the original casing from the same final corpus slice, letting us ask what happened to the old behavior.


```python
from copy import deepcopy
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
from torch import nn

from llm_lab.experiments import adaptation, corpus, loads_base, loss, record, show, windows

ADAPTER_SEED = 34
LR = 0.002
RANKS = (1, 4, 16)

torch.manual_seed(ADAPTER_SEED)
torch.set_num_threads(1)

base, alphabet = loads_base()
train, schedule, held = adaptation(alphabet)
train_eval = windows(train, torch.linspace(0, len(train) - 33, 128).long())

text = corpus()
original_text = text[9 * len(text) // 10:]
index = {ch: i for i, ch in enumerate(alphabet)}
original_ids = torch.tensor([index[ch] for ch in original_text])
original_held = windows(original_ids, torch.linspace(0, len(original_ids) - 33, 128).long())


def evaluate(model, batch):
    with torch.inference_mode():
        return loss(model, batch).item()


eval_steps = list(range(0, 121, 20))
print("PyTorch", torch.__version__, "| device=cpu | adaptation updates:", len(schedule))
print("Base parameters:", sum(p.numel() for p in base.parameters()))
print("Train batch:", tuple(schedule.shape), "| evaluation windows:", held[0].shape)
print("Base loss: uppercase train", evaluate(base, train_eval),
      "| uppercase held", evaluate(base, held),
      "| original-case held", evaluate(base, original_held))

```

    PyTorch 2.9.1 | device=cpu | adaptation updates: 120
    Base parameters: 28576
    Train batch: (120, 32) | evaluation windows: torch.Size([128, 32])
    Base loss: uppercase train 4.793540954589844 | uppercase held 4.791465759277344 | original-case held 3.0806243419647217


## 1. Freeze the pretrained map and add a low-rank path

For one packed QKV projection, PyTorch stores:

$$W\in\mathbb{R}^{96\times32}.$$

Full tuning replaces $W$ with $W+\Delta W$, where every entry of $\Delta W$ can vary independently. Rank-$r$ LoRA instead keeps $W$ frozen and parameterizes:

$$\Delta W=BA,\qquad
A\in\mathbb{R}^{r\times32},\quad
B\in\mathbb{R}^{96\times r}.$$

For an input row $x$, the adapter computes $xW^\top+(xA^\top)B^\top$. The intermediate has only $r$ features. Since $BA$ is a product through that $r$-dimensional bottleneck, its rank is at most $r$.

The two factors contain:

$$r(32+96)=128r$$

trainable parameters per projection. We adapt two projections, giving $256r$ trainable parameters in total. This implementation uses scaling 1; some LoRA implementations add an $\alpha/r$ multiplier.

We initialize $B=0$ and leave $A$ random. Therefore $\Delta W=BA=0$ at the start and the adapted model must reproduce the base logits exactly. This initialization creates an instructive gradient asymmetry:

$$\frac{\partial L}{\partial A}
=B^\top\frac{\partial L}{\partial(BA)}=0,
\qquad
\frac{\partial L}{\partial B}
=\frac{\partial L}{\partial(BA)}A^\top,$$

where the second expression need not be zero. After the first update makes $B$ nonzero, $A$ can begin receiving a nonzero gradient too.


```python
class Adapter(nn.Module):
    def __init__(self, original, rank):
        super().__init__()
        self.original = original
        self.A = nn.Linear(original.in_features, rank, bias=False)
        self.B = nn.Linear(rank, original.out_features, bias=False)
        nn.init.zeros_(self.B.weight)

    def forward(self, x):
        return self.original(x) + self.B(self.A(x))


def attach_lora(model, rank):
    model.requires_grad_(False)
    torch.manual_seed(ADAPTER_SEED)
    for block in model.h:
        block.attn.c_attn = Adapter(block.attn.c_attn, rank)
    return model


probe_model, _ = loads_base()
probe = torch.tensor([[1, 2, 3]])
with torch.inference_mode():
    before = probe_model(probe)
attach_lora(probe_model, 4)
with torch.inference_mode():
    after = probe_model(probe)
torch.testing.assert_close(after, before, rtol=0, atol=0)

first_batch = windows(train, schedule[0])
probe_optimizer = torch.optim.AdamW(
    [p for p in probe_model.parameters() if p.requires_grad], lr=LR)
adapter = probe_model.h[0].attn.c_attn
loss(probe_model, first_batch).backward()
first_a = adapter.A.weight.grad.norm().item()
first_b = adapter.B.weight.grad.norm().item()
probe_optimizer.step()
probe_optimizer.zero_grad()
loss(probe_model, first_batch).backward()
second_a = adapter.A.weight.grad.norm().item()

print("Initial logits identical after inserting B=0:", torch.equal(before, after))
print("First backward: A gradient", first_a, "| B gradient", first_b)
print("After one optimizer update, next A gradient:", second_a)
print("Frozen original QKV gradient:", adapter.original.weight.grad)
print("Trainable LoRA tensors:", [(n, tuple(p.shape)) for n, p in probe_model.named_parameters() if p.requires_grad])

```

    Initial logits identical after inserting B=0: True
    First backward: A gradient 0.0 | B gradient 0.044043123722076416
    After one optimizer update, next A gradient: 0.003612563945353031
    Frozen original QKV gradient: None
    Trainable LoRA tensors: [('h.0.attn.c_attn.A.weight', (4, 32)), ('h.0.attn.c_attn.B.weight', (96, 4)), ('h.1.attn.c_attn.A.weight', (4, 32)), ('h.1.attn.c_attn.B.weight', (96, 4))]


## 2. Change only which parameters may move

The comparison needs controls stronger than “train both on uppercase text.” Every run shares:

| choice | controlled value |
|---|---|
| initial weights | `dense_base.npz` from Lab 3.5 |
| training windows and order | the same 120 seeded batches |
| optimizer | AdamW, including its default decay settings |
| learning rate | 0.002 |
| evaluation points | every 20 updates, plus the initial and final states |
| train and held-out evaluation windows | identical across runs |

There is no dropout in this model and no gradient clipping in this adaptation loop. Full tuning starts with all parameters trainable. Each LoRA run starts by reinstalling $B=0$ adapters into a fresh copy of the same base.

The evaluation curves answer two different questions. Falling training-distribution loss shows adaptation to the new distribution; falling uppercase held-out loss shows that the learned behavior transfers to unseen uppercase windows. Original-case held-out loss will later tell us what changed on the old distribution.


```python
def fit_trace(model):
    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=LR)
    train_scores, held_scores = [], []
    for step, starts in enumerate(schedule):
        if step % 20 == 0:
            train_scores.append(evaluate(model, train_eval))
            held_scores.append(evaluate(model, held))
        optimizer.zero_grad()
        loss(model, windows(train, starts)).backward()
        optimizer.step()
    train_scores.append(evaluate(model, train_eval))
    held_scores.append(evaluate(model, held))
    trainable = sum(p.numel() for p in params)
    gradient_bytes = sum(p.numel() * p.element_size() for p in params)
    moment_bytes = 2 * gradient_bytes
    state_bytes = sum(
        t.numel() * t.element_size()
        for state in optimizer.state.values()
        for t in state.values() if torch.is_tensor(t)
    )
    return {
        "train": np.array(train_scores),
        "held": np.array(held_scores),
        "trainable": trainable,
        "gradient_bytes": gradient_bytes,
        "moment_bytes": moment_bytes,
        "step_bytes": state_bytes - moment_bytes,
        "state_bytes": state_bytes,
    }


full_model, _ = loads_base()
full = fit_trace(full_model)
lora4_model = attach_lora(loads_base()[0], 4)
lora4 = fit_trace(lora4_model)

np.testing.assert_allclose(full["held"][0], lora4["held"][0], rtol=0, atol=1e-7)
for block, base_block in zip(lora4_model.h, base.h, strict=True):
    torch.testing.assert_close(
        block.attn.c_attn.original.weight,
        base_block.attn.c_attn.weight,
        rtol=0, atol=0,
    )

print("Full: trainable", full["trainable"],
      "| uppercase held", full["held"][0], "→", full["held"][-1])
print("LoRA r=4: trainable", lora4["trainable"],
      "| uppercase held", lora4["held"][0], "→", lora4["held"][-1])
print("Full uppercase train:", full["train"])
print("LoRA r=4 uppercase train:", lora4["train"])

```

    Full: trainable 28576 | uppercase held 4.791465759277344 → 2.711919069290161
    LoRA r=4: trainable 1024 | uppercase held 4.791465759277344 → 3.9872913360595703
    Full uppercase train: [4.79354095 3.25390339 2.97526932 2.87202764 2.80194283 2.74932933
     2.71007633]
    LoRA r=4 uppercase train: [4.79354095 4.69449806 4.47412586 4.23673487 4.11881495 4.04613018
     3.99650002]


The full and rank-four runs begin at exactly the same loss, but they do not follow the same trajectory. The plots below separate adaptation loss from held-out loss; neither curve is a one-batch training loss, which would move around with the seeded batch order.


```python
full["original"] = evaluate(full_model, original_held)
lora4["original"] = evaluate(lora4_model, original_held)

fig, axes = plt.subplots(1, 2, figsize=(10, 3.6), sharex=True)
for label, trace, color in (("Full", full, "#b35c44"), ("LoRA rank 4", lora4, "#3568a9")):
    axes[0].plot(eval_steps, trace["train"], marker="o", label=label, color=color)
    axes[1].plot(eval_steps, trace["held"], marker="o", label=label, color=color)
axes[0].set(title="Adaptation training distribution", xlabel="Updates", ylabel="Nats per character")
axes[1].set(title="Unseen uppercase windows", xlabel="Updates")
for ax in axes:
    ax.legend()
show(36, "adaptation_curves")

print("Original-case held after adaptation: base", evaluate(base, original_held),
      "| full", full["original"], "| LoRA r=4", lora4["original"])

```


    
![png](06_full_finetuning_vs_lora_8_0.png)
    


    Original-case held after adaptation: base 3.0806243419647217 | full 5.928066730499268 | LoRA r=4 3.6637396812438965


Full tuning reduces uppercase held-out loss from **4.7915 to 2.7119**, while rank-four LoRA reaches **3.9873**. Within each run, the training-distribution and held-out curves nearly coincide, so these evaluation sets show no large train–held gap under this budget. That observation does not rule out overfitting with longer training or a different split.

The original-case probe exposes another dimension. The base starts at **3.0806** nats per character. Full tuning ends at **5.9281**, whereas rank-four LoRA ends at **3.6637**. Full tuning both adapts more strongly and disrupts the original distribution more. Rank-four LoRA is less adapted but better retained here; calling it simply “better” or “worse” would hide the tradeoff.


## 3. How compressible is the full-tuning update?

Return to the first QKV projection and compute its full-tuning change:

$$\Delta W_{\mathrm{full}}=W_{\mathrm{after}}-W_{\mathrm{before}}.$$

Its singular-value decomposition is:

$$\Delta W_{\mathrm{full}}=U\Sigma V^\top
=\sum_i\sigma_i u_iv_i^\top.$$

Each term is rank one. Keeping the first $k$ terms gives the best rank-$k$ approximation under squared entrywise, or Frobenius, error. The fraction of squared update magnitude retained is:

$$E_k=\frac{\sum_{i=1}^{k}\sigma_i^2}{\sum_i\sigma_i^2}.$$

This is an approximation statement about **one already observed matrix**. It is not the fraction of model behavior retained, the fraction of loss improvement preserved, or a prediction that rank-$k$ LoRA training will find those same directions.

For comparison, the first QKV delta learned by rank-four LoRA is $B A$. It has at most four nonzero singular values by construction, so its own rank-four energy fraction is approximately one. That does not make it a better update.


```python
base_qkv = base.h[0].attn.c_attn.weight.detach()
full_delta = full_model.h[0].attn.c_attn.weight.detach() - base_qkv
lora4_delta = (
    lora4_model.h[0].attn.c_attn.B.weight.detach()
    @ lora4_model.h[0].attn.c_attn.A.weight.detach()
)

U, sigma, Vh = torch.linalg.svd(full_delta, full_matrices=False)
energy = sigma.square().cumsum(0) / sigma.square().sum()
lora4_sigma = torch.linalg.svdvals(lora4_delta)
lora4_energy = lora4_sigma.square().cumsum(0) / lora4_sigma.square().sum()

torch.testing.assert_close((U * sigma) @ Vh, full_delta, rtol=2e-5, atol=2e-7)
truncated = (U[:, :4] * sigma[:4]) @ Vh[:4]
assert torch.linalg.matrix_rank(truncated).item() == 4

compressed_model = deepcopy(full_model)
with torch.no_grad():
    compressed_model.h[0].attn.c_attn.weight.copy_(base_qkv + truncated)
compressed = {
    "train": evaluate(compressed_model, train_eval),
    "held": evaluate(compressed_model, held),
    "original": evaluate(compressed_model, original_held),
}

print("Full QKV delta norm:", full_delta.norm().item())
print("Full update rank-four energy:", energy[3].item())
print("LoRA QKV delta norm:", lora4_delta.norm().item(),
      "| numerical rank:", torch.linalg.matrix_rank(lora4_delta).item())
print("Full tuned: uppercase train", full["train"][-1],
      "| uppercase held", full["held"][-1],
      "| original held", full["original"])
print("Only first QKV delta truncated to rank 4:", compressed)

fig, ax = plt.subplots(figsize=(6.5, 3.8))
ax.plot(np.arange(1, len(energy) + 1), energy, marker="o", label="Full-tuning delta")
ax.plot(np.arange(1, len(lora4_energy) + 1), lora4_energy, marker="o", label="LoRA rank-4 delta")
ax.axvline(4, color="#777777", linestyle="--", linewidth=1)
ax.set(xlabel="Retained singular directions", ylabel="Cumulative squared-update fraction",
       title="A post-hoc spectrum and a learned low-rank delta", ylim=(-0.02, 1.04))
ax.legend()
show(36, "update_rank")

```

    Full QKV delta norm: 2.6880855560302734
    Full update rank-four energy: 0.4957998991012573
    LoRA QKV delta norm: 5.1633734703063965 | numerical rank: 4
    Full tuned: uppercase train 2.710076332092285 | uppercase held 2.711919069290161 | original held 5.928066730499268
    Only first QKV delta truncated to rank 4: {'train': 2.73282527923584, 'held': 2.7342395782470703, 'original': 5.939154148101807}



    
![png](06_full_finetuning_vs_lora_11_1.png)
    


The full update's first four singular directions retain **49.58%** of its squared entrywise magnitude. Yet replacing that one delta with its best rank-four truncation changes uppercase held-out loss only from **2.7119 to 2.7342**. Training-distribution loss changes from 2.7101 to 2.7328, while original-case loss remains almost unchanged at 5.9392.

This is a direct functional test of that matrix approximation. It still is not a LoRA training run: the directions come from the completed full update, and every other layer retains its full-tuned values. The small loss change here does not follow from the 49.58% energy number alone, and it does not promise equally benign compression elsewhere.

The learned LoRA delta tells another cautionary story. Its first-QKV norm is 5.1634, larger than the full delta's 2.6881, even though LoRA adapts less successfully. Parameter-change magnitude is not a score for learning.


## 4. Does the rank-four result generalize to other ranks?

One rank cannot reveal the rank–adaptation tradeoff. We now run ranks 1 and 16 with exactly the same controls and place them beside the completed rank-four run. A larger rank increases both the expressivity of each QKV delta and the number of trainable parameters:

| rank | parameters per adapted projection | trainable parameters across two projections |
|---:|---:|---:|
| 1 | 128 | 256 |
| 4 | 512 | 1,024 |
| 16 | 2,048 | 4,096 |

This is still one seed, one target choice, one learning rate, and one budget. It can establish the observed trend at these three ranks; it cannot prove monotonic behavior for every rank or identify the best LoRA configuration.


```python
models = {4: lora4_model}
traces = {4: lora4}
for rank in (1, 16):
    model = attach_lora(loads_base()[0], rank)
    traces[rank] = fit_trace(model)
    traces[rank]["original"] = evaluate(model, original_held)
    models[rank] = model

for rank in RANKS:
    trace = traces[rank]
    print(f"Rank {rank:2d}: trainable={trace['trainable']:5d}",
          f"train={trace['train'][-1]:.6f}",
          f"uppercase held={trace['held'][-1]:.6f}",
          f"original held={trace['original']:.6f}")
print(f"Full   : trainable={full['trainable']:5d}",
      f"train={full['train'][-1]:.6f}",
      f"uppercase held={full['held'][-1]:.6f}",
      f"original held={full['original']:.6f}")

fig, ax = plt.subplots(figsize=(7, 4))
ax.plot(eval_steps, full["held"], marker="o", linewidth=2.2,
        color="#252525", label="Full tuning")
for rank, color in zip(RANKS, ("#86a860", "#3568a9", "#9b6ab8"), strict=True):
    ax.plot(eval_steps, traces[rank]["held"], marker="o",
            color=color, label=f"LoRA rank {rank}")
ax.set(xlabel="Updates", ylabel="Uppercase held-out nats per character",
       title="Same adaptation budget, different rank constraints")
ax.legend()
show(36, "rank_sweep")

```

    Rank  1: trainable=  256 train=4.159927 uppercase held=4.156402 original held=3.465746
    Rank  4: trainable= 1024 train=3.996500 uppercase held=3.987291 original held=3.663740
    Rank 16: trainable= 4096 train=3.846772 uppercase held=3.834419 original held=3.953707
    Full   : trainable=28576 train=2.710076 uppercase held=2.711919 original held=5.928067



    
![png](06_full_finetuning_vs_lora_14_1.png)
    


The three LoRA ranks improve monotonically in this particular sweep: ranks 1, 4, and 16 finish at **4.1564**, **3.9873**, and **3.8344** uppercase held-out loss. All remain well above full tuning's 2.7119 under the same rate and budget.

Their original-case losses move in the opposite direction: **3.4657**, **3.6637**, and **3.9537**. More rank buys more adaptation here while also changing the old behavior more. Three points do not prove a general monotonic law, but they prevent us from treating the single rank-four result as the whole rank–memory–behavior tradeoff.


## 5. Count the memory claim precisely

For float32 parameters, each trainable coordinate occupies 4 bytes in its trainable tensor and another 4 bytes in its gradient. AdamW stores two moment tensors of the same shape, or 8 bytes per trainable coordinate. This PyTorch run also stores a small scalar step tensor for every stateful parameter tensor.

Let $P$ be the number of trainable scalar parameters. The measured optimizer-state approximation is therefore:

$$\text{AdamW state bytes}=8P+\text{step-tensor bytes}.$$

Full tuning has 28 stateful parameter tensors. LoRA has four: $A$ and $B$ in each of two adapters. We will use the actual optimizer state rather than relying only on that formula.

These figures do **not** include the shared frozen base weights, activations, temporary workspace, or allocator overhead. They also do not show that the rest of training memory scales with rank. The controlled comparison is about trainable-side storage and optimizer state, not total device memory.


```python
labels = ["Full"] + [f"Rank {r}" for r in RANKS]
all_traces = [full] + [traces[r] for r in RANKS]
trainable_counts = np.array([t["trainable"] for t in all_traces])
gradient_bytes = np.array([t["gradient_bytes"] for t in all_traces])
moment_bytes = np.array([t["moment_bytes"] for t in all_traces])
step_bytes = np.array([t["step_bytes"] for t in all_traces])
state_bytes = np.array([t["state_bytes"] for t in all_traces])
original_scores = np.array([full["original"]] + [traces[r]["original"] for r in RANKS])

print("Method  trainable  gradient bytes  moment bytes  step bytes  optimizer bytes")
for label, trace in zip(labels, all_traces, strict=True):
    print(f"{label:7s} {trace['trainable']:9d} {trace['gradient_bytes']:15d}",
          f"{trace['moment_bytes']:13d} {trace['step_bytes']:10d} {trace['state_bytes']:16d}")
print("Full / rank-4 trainable ratio:", full["trainable"] / lora4["trainable"])
print("Full / rank-4 optimizer-state ratio:", full["state_bytes"] / lora4["state_bytes"])

fig, ax = plt.subplots(figsize=(7.5, 4))
x = np.arange(len(labels))
ax.bar(x, moment_bytes, label="Two AdamW moments", color="#3568a9")
ax.bar(x, step_bytes, bottom=moment_bytes, label="Step tensors", color="#86a860")
ax.set_xticks(x, labels)
ax.set_yscale("log")
ax.set_ylim(1000, 500000)
ax.set(ylabel="Measured bytes, log scale", title="Optimizer state scales with trainable parameters")
ax.legend()
show(36, "memory_accounting")

```

    Method  trainable  gradient bytes  moment bytes  step bytes  optimizer bytes
    Full        28576          114304        228608        112           228720
    Rank 1        256            1024          2048         16             2064
    Rank 4       1024            4096          8192         16             8208
    Rank 16      4096           16384         32768         16            32784
    Full / rank-4 trainable ratio: 27.90625
    Full / rank-4 optimizer-state ratio: 27.86549707602339



    
![png](06_full_finetuning_vs_lora_17_1.png)
    


Rank-four LoRA uses **1,024** trainable parameters instead of **28,576**, a factor of 27.91 fewer. Its measured AdamW state is **8,208 bytes** instead of **228,720 bytes**, a factor of 27.87 smaller. The two ratios are close because moments dominate and the four LoRA step tensors add only 16 bytes.

Rank 1 needs 2,064 optimizer-state bytes and rank 16 needs 32,784. Trainable gradients add another 114,304 bytes for full tuning versus 4,096 for rank-four LoRA, before counting any shared weights or activations.

These ratios describe this exact configuration: two QKV adapters, float32 AdamW, and no trainable biases or other projection adapters. Changing the target modules changes the parameter count even at the same rank. Counting total training memory would require a separate profiler and would include substantial shared costs.


```python
record(
    36, "full_tune",
    steps=np.array(eval_steps), train=full["train"], held=full["held"],
    original=full["original"], trainable=full["trainable"],
    gradient_bytes=full["gradient_bytes"], moment_bytes=full["moment_bytes"],
    step_bytes=full["step_bytes"], state_bytes=full["state_bytes"],
    singular_values=sigma, energy=energy, delta_qkv=full_delta,
    **{k: v.detach() for k, v in full_model.state_dict().items()},
)

for rank in RANKS:
    model = models[rank]
    trace = traces[rank]
    first = model.h[0].attn.c_attn
    second = model.h[1].attn.c_attn
    record(
        36, f"lora_rank{rank}",
        rank=rank, steps=np.array(eval_steps), train=trace["train"], held=trace["held"],
        original=trace["original"], trainable=trace["trainable"],
        gradient_bytes=trace["gradient_bytes"], moment_bytes=trace["moment_bytes"],
        step_bytes=trace["step_bytes"], state_bytes=trace["state_bytes"],
        delta_qkv0=first.B.weight.detach() @ first.A.weight.detach(),
        delta_qkv1=second.B.weight.detach() @ second.A.weight.detach(),
        **{k: v.detach() for k, v in model.named_parameters() if v.requires_grad},
    )

record(
    36, "comparison",
    ranks=np.array(RANKS), steps=np.array(eval_steps),
    full_train=full["train"], full_held=full["held"],
    lora_train=np.stack([traces[r]["train"] for r in RANKS]),
    lora_held=np.stack([traces[r]["held"] for r in RANKS]),
    original_scores=original_scores,
    trainable=trainable_counts, gradient_bytes=gradient_bytes,
    moment_bytes=moment_bytes, step_bytes=step_bytes, state_bytes=state_bytes,
    compressed_train=compressed["train"], compressed_held=compressed["held"],
    compressed_original=compressed["original"],
    full_rank4_energy=energy[3], full_singular_values=sigma,
)

for path in sorted(Path("checkpoints/lab36").glob("*.npz")):
    print(path, f"({path.stat().st_size:,} bytes)")

```

    checkpoints/lab36/comparison.npz (5,254 bytes)
    checkpoints/lab36/full_tune.npz (137,526 bytes)
    checkpoints/lab36/lora_rank1.npz (29,954 bytes)
    checkpoints/lab36/lora_rank16.npz (45,314 bytes)
    checkpoints/lab36/lora_rank4.npz (33,026 bytes)


## 6. What the experiment establishes

On this task, full fine-tuning adapts much further under the fixed budget. It reduces uppercase held-out loss from **4.7915 to 2.7119**. Rank-four LoRA reaches **3.9873**, and increasing rank from 1 to 16 improves the result from **4.1564 to 3.8344**. None of the tested LoRA ranks matches full tuning.

That adaptation comes with a measurable retention tradeoff. Original-case held-out loss starts at **3.0806**. It ends at **5.9281** after full tuning, while ranks 1, 4, and 16 end at **3.4657**, **3.6637**, and **3.9537** respectively. In this run, stronger uppercase adaptation accompanies greater original-case disruption. We cannot turn that association into a universal law, but we can reject the assumption that parameter-efficient adaptation automatically leaves the old behavior untouched.

The rank analysis answers a different question. Four directions capture 49.58% of the first full-tuned QKV delta's squared magnitude, and truncating that one delta barely changes uppercase loss here. LoRA must instead learn useful directions through its bottleneck from the start. Post-hoc compressibility and constrained optimization are not the same experiment.

Finally, rank-four LoRA reduces trainable parameters and measured AdamW state by roughly 28-fold. That is real trainable-side savings, not a measurement of total memory. One seed, one target choice, one learning rate, and one 120-update budget cannot identify the best LoRA configuration or a universal winner.

The next lab changes the question again: instead of restricting how a dense weight may move, [Lab 3.7](/posts/ml/labs/2026-11-24-lab-3-7-mixture-of-experts/) routes different tokens through different experts and follows both the activations and the gradients.


## Reproduce it

From `labs/ml/llm-internals`, use the existing environment and run `06_full_finetuning_vs_lora.ipynb` from top to bottom. Lab 3.5 supplies `checkpoints/lab35/dense_base.npz`; the notebook loads it for every run.

Artifacts:

- `figures/lab36/adaptation_curves.png` — full and rank-four training-distribution and uppercase held-out curves.
- `figures/lab36/update_rank.png` — singular-value energy for the full and learned rank-four QKV deltas.
- `figures/lab36/rank_sweep.png` — held-out curves for full tuning and ranks 1, 4, and 16.
- `figures/lab36/memory_accounting.png` — measured optimizer-state bytes.
- `checkpoints/lab36/full_tune.npz` — full-tuned weights, traces, first-QKV delta, and spectrum.
- `checkpoints/lab36/lora_rank{1,4,16}.npz` — adapter weights, learned QKV deltas, and traces.
- `checkpoints/lab36/comparison.npz` — the combined rank, memory, original-case, and compression measurements.
- `checkpoints/lab36/manifest.json` — artifact array shapes.

Reading: Hu et al., [*LoRA: Low-Rank Adaptation of Large Language Models*](https://arxiv.org/abs/2106.09685) (ICLR 2022).

