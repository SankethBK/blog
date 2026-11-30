---
title:  "Lab 3.13 — Does it matter when GPT takes its biggest steps?"
date:   2026-11-30T00:00:00+05:30
categories: ["ml"]
tags: ["ml","lab","training","adamw"]
---

# Lab 3.13 — Does it matter when GPT takes its biggest steps?

Return to the dense checkpoint from Lab 3.9. You have 40 updates to adapt it to uppercase Shakespeare. Would you spend the same learning rate on every batch, or start small, reach a peak, and taper off? Predict which run will move farther on its **first** update. Save your prediction about final held-out loss separately.

```python
from copy import deepcopy
import matplotlib.pyplot as plt
import numpy as np
import torch
from llm_lab.experiments import adaptation, loads_base, loss, record, show, windows

torch.set_num_threads(1)
base, alphabet = loads_base()
train, starts, held = adaptation(alphabet)
batches = starts[:40]
steps = np.arange(1, len(batches) + 1)
warmup = np.linspace(0.00025, 0.002, 8)
decay = np.linspace(warmup[-1], 0.0002, 33)[1:]
scheduled = np.concatenate([warmup, decay])
constant = np.full(len(steps), scheduled.mean())
assert len(scheduled) == len(steps)
np.testing.assert_allclose(scheduled.sum(), constant.sum())
print(f"Constant rate {constant[0]:.6f}. First-step rate ratio {scheduled[0]/constant[0]:.3f}.")
```

    Constant rate 0.001083. First-step rate ratio 0.231.


## Change one scalar before each optimizer step

Both runs load identical weights and start with empty optimizer state. Each training batch contains 32 windows of 32 target characters. Log the loss on the same held-out windows every five updates. On the first update only, measure the length of the change to the first block's packed QKV weight matrix. Its shape is $(96,32)$, and its Frobenius norm is the square root of the sum of all its squared entries.

The schedule changes the rate on the existing optimizer. Creating a fresh optimizer inside the loop would erase the moments you want to carry across batches.

```python
def run(rates):
    model = deepcopy(base)
    optimizer = torch.optim.AdamW(model.parameters(), lr=float(rates[0]), weight_decay=0.01)
    weight = model.h[0].attn.c_attn.weight
    initial_weight = weight.detach().clone()
    with torch.no_grad():
        scores = [loss(model, held).item()]
    for step, (rate, offsets) in enumerate(zip(rates, batches, strict=True), start=1):
        optimizer.param_groups[0]["lr"] = float(rate)
        optimizer.zero_grad()
        loss(model, windows(train, offsets)).backward()
        optimizer.step()
        if step == 1:
            first_move = (weight.detach() - initial_weight).norm().item()
        if step % 5 == 0:
            with torch.no_grad():
                scores.append(loss(model, held).item())
    return np.array(scores), first_move

flat_loss, flat_move = run(constant)
ramp_loss, ramp_move = run(scheduled)
np.testing.assert_allclose(flat_loss[0], ramp_loss[0])
np.testing.assert_allclose(ramp_move / flat_move, scheduled[0] / constant[0], rtol=0.001)
print(f"First QKV move: constant {flat_move:.5f}, scheduled {ramp_move:.5f}")
print(f"Final held-out nats/character: constant {flat_loss[-1]:.4f}, scheduled {ramp_loss[-1]:.4f}")
```

    First QKV move: constant 0.06000, scheduled 0.01386
    Final held-out nats/character: constant 3.1960, scheduled 3.2300


## Read both curves on the same clock

Update zero is the untouched checkpoint. A point at update five measures the model after it has seen five batches. A nat is a unit of loss obtained with natural logarithms. Lower held-out loss means the model assigned the observed next characters higher geometric-mean probability.

```python
eval_steps = np.arange(0, len(steps) + 1, 5)
fig, axes = plt.subplots(2, 1, sharex=True, figsize=(7, 5))
for label, rates, losses in [("Constant", constant, flat_loss),
                             ("Warmup and decay", scheduled, ramp_loss)]:
    axes[0].plot(steps, rates, label=label)
    axes[1].plot(eval_steps, losses, marker="o")
axes[0].legend()
axes[0].set_ylabel("Learning rate")
axes[1].set_ylabel("Held-out nats / character")
axes[1].set_xlabel("Optimizer updates")
show(313, "schedule_comparison")
record(313, "schedule_trace", steps=steps, eval_steps=eval_steps,
       constant=constant, scheduled=scheduled, flat_loss=flat_loss,
       ramp_loss=ramp_loss, first_moves=[flat_move, ramp_move])
```


    
![png](13_learning_rate_schedules_5_0.png)
    





    PosixPath('checkpoints/lab313/schedule_trace.npz')



You could predict the ratio of the first two moves from the rates alone. On the second batch each model already occupies a different point, so even with identical text its gradient can differ. Find the first evaluation where the curves separate. Does the run ahead there also finish ahead? This comparison gives you one checkpoint, batch order, and adaptation budget. To isolate the effect of warmup itself, you would also need to control what happens after the peak.
