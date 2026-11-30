---
title:  "Lab 3.14 — Where does a gradient spike go?"
date:   2026-11-30T00:00:00+05:30
categories: ["ml"]
tags: ["ml","lab","gpt","training"]
---

# Lab 3.14 — Where does a gradient spike go?

Start with the GPT weights from Lab 3.9. Give AdamW three ordinary batches to build up its moments. On the fourth batch multiply the loss by 100. This manufactures a spike whose cause you know. If clipping divides its gradient by ten, predict whether the QKV weights will also move one tenth as far.

```python
from copy import deepcopy
import matplotlib.pyplot as plt
import numpy as np
import torch
from llm_lab.experiments import adaptation, loads_base, loss, record, show, windows

torch.set_num_threads(1)
base, alphabet = loads_base()
train, starts, _ = adaptation(alphabet)

optimizer = torch.optim.AdamW(base.parameters(), lr=0.001)
for offsets in starts[:3]:
    optimizer.zero_grad()
    loss(base, windows(train, offsets)).backward()
    optimizer.step()
```

## Fork immediately before the spike

Copy the model and optimizer **together** so each new optimizer points to its own copy of the weights and inherits the same moments. In the clipped run intervene on the spike only. Leave the fifth batch ordinary in both runs so you can see what survives. The norm below treats every parameter gradient as part of one vector.

```python
def grad_norm(model):
    norms = [p.grad.norm() for p in model.parameters()]
    return torch.stack(norms).norm().item()

def trace(clip_spike):
    model, opt = deepcopy((base, optimizer))
    weight = model.h[0].attn.c_attn.weight
    rows = []
    for offsets, multiplier in zip(starts[3:5], [100, 1], strict=True):
        opt.zero_grad()
        (multiplier * loss(model, windows(train, offsets))).backward()
        before = grad_norm(model)
        if clip_spike and multiplier == 100:
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        after = grad_norm(model)
        old = weight.detach().clone()
        opt.step()
        state = opt.state[weight]
        rows.append([before, after, (weight.detach() - old).norm().item(),
                     state["exp_avg_sq"].norm().item()])
    return np.array(rows)

raw = trace(False)
clipped = trace(True)
np.testing.assert_allclose(raw[0, 0], clipped[0, 0])
np.testing.assert_allclose(clipped[0, 1], 1, rtol=1e-5)
for name, rows in [("Raw", raw), ("Clipped", clipped)]:
    print(name, "   input norm   applied norm   QKV move   QKV second-moment norm")
    for batch, row in zip(["spike", "next "], rows):
        print(batch, " ".join(f"{value:12.5f}" for value in row))
```

    Raw    input norm   applied norm   QKV move   QKV second-moment norm
    spike    200.24176    200.24176      0.03284      0.02772
    next       1.96948      1.96948      0.02797      0.02769
    Clipped    input norm   applied norm   QKV move   QKV second-moment norm
    spike    200.24176      1.00000      0.04160      0.00001
    next       1.94608      1.94608      0.04044      0.00002


## Read the ratios

Divide each clipped measurement by its partner in the raw run. A ratio of one means the two runs agree on that quantity. The weight move measures the length of a change in one $(96,32)$ matrix. The applied gradient norm covers the entire model. AdamW also divides each coordinate by its own historical scale.

```python
ratios = clipped / raw
fig, axes = plt.subplots(1, 2, figsize=(8, 3), sharey=True)
for ax, row, title in zip(axes, ratios, ["Spike batch", "Next batch"]):
    ax.bar(["Applied grad", "QKV move", "QKV second\nmoment"], row[1:])
    ax.set_yscale("log")
    ax.axhline(1, color="black", linewidth=1)
    ax.set_title(title)
axes[0].set_ylabel("Clipped / raw (log scale)")
show(314, "spike_ratios")
record(314, "spike_trace", raw=raw, clipped=clipped,
       columns=["input_norm", "applied_norm", "qkv_move", "qkv_second_moment_norm"],
       batches=["spike", "next"])
```


    
![png](14_gradient_clipping_5_0.png)
    





    PosixPath('checkpoints/lab314/spike_trace.npz')



Find the row where clipping actually ran. Which column comes closest to one there? On the next batch, both runs see the same text but carry different weights and moments. Their difference measures the combined aftereffect. To isolate optimizer memory alone, what would you have to hold equal before the fifth backward pass?
