---
title:  "Lab 3.15 — Can you account for one GPT update?"
date:   2026-11-30T00:00:00+05:30
categories: ["ml"]
tags: ["ml","lab","gpt","training"]
---

# Lab 3.15 — Can you account for one GPT update?

Read one actual training step from text to a changed weight. You will split five windows into unequal microbatches, check the complete gradient against a single full-batch backward pass, then predict one AdamW weight before calling the optimizer.

```python
from copy import deepcopy
import matplotlib.pyplot as plt
import numpy as np
import torch
from llm_lab.experiments import adaptation, loads_base, loss, record, show, windows

torch.set_num_threads(1)
base, alphabet = loads_base()
train, starts, _ = adaptation(alphabet)
from torch.nn import functional as F

x, y = windows(train, starts[0, :5])
assert torch.equal(x[:, 1:], y[:, :-1])
for label, ids in [("Input ", x), ("Target", y)]:
    print(label, tuple(ids.shape), repr("".join(alphabet[i] for i in ids[0].tolist())))
reference = deepcopy(base)
loss(reference, (x, y)).backward()
```

    Input  (5, 32) 'PROVIDE YOUR BLOCK AND YOUR AXE\n'
    Target (5, 32) 'ROVIDE YOUR BLOCK AND YOUR AXE\nT'


## Give each target one vote

The first microbatch contains two windows and the second contains three. Trace their integer IDs through the model to logits, then sum the token losses and divide by all 160 targets before each backward pass. Autograd adds both contributions into the same gradient buffers. Predict how the first microbatch would be weighted if you averaged two microbatch means equally.

```python
optimizer = torch.optim.AdamW(base.parameters(), lr=0.001, weight_decay=0.01)
optimizer.zero_grad()
for rows in (slice(0, 2), slice(2, 5)):
    logits = base(x[rows])
    targets = y[rows].flatten()
    scores = logits.flatten(0, 1)
    contribution = F.cross_entropy(scores, targets, reduction="sum") / y.numel()
    contribution.backward()
    print(tuple(logits.shape), "->", tuple(scores.shape), "targets", tuple(targets.shape))
errors = []
for p, ref in zip(base.parameters(), reference.parameters(), strict=True):
    torch.testing.assert_close(p.grad, ref.grad, rtol=1e-4, atol=3e-6)
    errors.append((p.grad - ref.grad).abs().max().item())
print("Largest absolute gradient discrepancy:", max(errors))
```

    (2, 32, 65) -> (64, 65) targets (64,)
    (3, 32, 65) -> (96, 65) targets (96,)
    Largest absolute gradient discrepancy: 1.1920928955078125e-07


## Predict a coordinate before calling step

Choose the QKV entry with the largest absolute gradient. The optimizer here starts with empty moments even though the **weights** were trained earlier. On its first update the bias-corrected moments of this coordinate simplify to the applied gradient and its square. Use the first rate from Lab 3.13's eight-update linear warmup. Clip after both backward passes.

```python
weight = base.h[0].attn.c_attn.weight
index = weight.grad.abs().argmax()
old = weight.detach().flatten()[index].item()
before = weight.grad.flatten()[index].item()
global_norm = torch.nn.utils.clip_grad_norm_(base.parameters(), 1.0).item()
applied = weight.grad.flatten()[index].item()
group = optimizer.param_groups[0]
rate = 0.002 / 8
group["lr"] = rate
predicted = old * (1 - rate * group["weight_decay"]) - rate * applied / (abs(applied) + group["eps"])
optimizer.step()
actual = weight.detach().flatten()[index].item()
np.testing.assert_allclose(actual, predicted, rtol=0, atol=1e-7)
assert optimizer.state[weight]["step"].item() == 1
print(f"Pre-clip global norm {global_norm:.5f}; coordinate {before:.5f} -> {applied:.5f}")
print(f"Old {old:.8f}, predicted {predicted:.8f}, observed {actual:.8f}")
```

    Pre-clip global norm 3.00190; coordinate 0.04149 -> 0.01382
    Old -0.07667930, predicted -0.07692910, observed -0.07692910


```python
moves = [predicted - old, actual - old]
plt.figure(figsize=(5, 3))
plt.bar(["Pencil prediction", "Optimizer"], moves)
plt.ylabel("Signed QKV weight change")
show(315, "one_update")
record(315, "update_trace", max_grad_errors=errors, qkv_flat_index=index.item(),
       preclip_norm=global_norm, gradients=[before, applied], rate=rate,
       old=old, predicted=predicted, actual=actual)
```


    
![png](15_one_gpt_update_6_0.png)
    





    PosixPath('checkpoints/lab315/update_trace.npz')



Two checks answer different questions. Agreement across all gradient tensors tests your token weighting and accumulation. Agreement on the selected weight tests the final update for that coordinate. If you resumed with populated optimizer moments, which part of the pencil calculation would you have to replace?
