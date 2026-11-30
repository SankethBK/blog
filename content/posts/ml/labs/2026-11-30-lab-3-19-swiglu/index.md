---
title:  "Lab 3.19 — Can a second feature change the gain on the first?"
date:   2026-11-30T00:00:00+05:30
categories: ["ml"]
tags: ["ml","lab","transformers"]
---

# Lab 3.19 — Can a second feature change the gain on the first?

Use a single hidden channel. Choose projections so that the first input coordinate supplies the value and the second supplies the gate. Hold the value at two. Predict the hidden output when the gate input is zero, then when it is negative.

```python
import matplotlib.pyplot as plt
import torch
import torch.nn.functional as F
from llm_lab.experiments import record, show

gate = torch.tensor([-2., -1., 0., 1., 2.], requires_grad=True)
value = torch.full_like(gate, 2., requires_grad=True)
hidden = F.silu(gate) * value
hidden.sum().backward()
torch.testing.assert_close(value.grad, F.silu(gate.detach()))
assert hidden[2].item() == 0 and gate.grad[2].item() == 1
print("Gate input | hidden output | derivative w.r.t. value | derivative w.r.t. gate")
print(torch.stack([gate, hidden, value.grad, gate.grad], dim=-1).detach().round(decimals=3))
```

    Gate input | hidden output | derivative w.r.t. value | derivative w.r.t. gate
    tensor([[-2.0000, -0.4770, -0.2380, -0.1820],
            [-1.0000, -0.5380, -0.2690,  0.1450],
            [ 0.0000,  0.0000,  0.0000,  1.0000],
            [ 1.0000,  1.4620,  0.7310,  1.8550],
            [ 2.0000,  3.5230,  1.7620,  2.1820]])


At the middle row the value receives zero gradient from this hidden channel. The gate still receives a gradient because changing a zero gate input slightly would change the output. Now lower the value from two to one and predict which column of derivatives would halve.

```python
plt.plot(gate.detach(), value.grad, "o-", label="Gradient to value")
plt.plot(gate.detach(), gate.grad, "s-", label="Gradient to gate input")
plt.axhline(0, color="gray", linewidth=1)
plt.xlabel("Gate input")
plt.ylabel("Local derivative")
plt.legend()
show(319, "gate_derivatives")
record(319, "gate_trace", gate=gate.detach(), value=value.detach(), hidden=hidden.detach(),
       grad_value=value.grad, grad_gate=gate.grad)
```


    
![png](19_swiglu_3_0.png)
    





    PosixPath('checkpoints/lab319/gate_trace.npz')



The full feed-forward layer runs many such channels side by side, then mixes them through a learned down projection. Count its weights for model width 12 and hidden width 32. Compare with a two-matrix MLP whose hidden width is 48.
