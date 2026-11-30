---
title:  "Lab 3.18 — Which edits can RMSNorm see?"
date:   2026-11-30T00:00:00+05:30
categories: ["ml"]
tags: ["ml","lab","transformers"]
---

# Lab 3.18 — Which edits can RMSNorm see?

Take one token with two features. Multiply both features by three, then try adding three instead. Predict which edit a projection can detect after normalization. Keep gains at one and biases at zero so only the normalization rule changes.

```python
import matplotlib.pyplot as plt
import torch
import torch.nn.functional as F
from llm_lab.experiments import record, show

x = torch.tensor([[1., 3.], [3., 9.], [4., 6.], [2., 2.], [0., 0.]], dtype=torch.float64)
eps = 1e-8
rms = x * torch.rsqrt(x.square().mean(dim=-1, keepdim=True) + eps)
layer = F.layer_norm(x, (2,), eps=eps)
torch.testing.assert_close(rms, F.rms_norm(x, (2,), eps=eps))
torch.testing.assert_close(rms[0], rms[1])
torch.testing.assert_close(layer[0], layer[2])
assert not torch.allclose(rms[0], rms[2])
print("Input, RMSNorm, LayerNorm")
print(torch.cat([x, rms, layer], dim=1).round(decimals=3))
```

    Input, RMSNorm, LayerNorm
    tensor([[ 1.0000,  3.0000,  0.4470,  1.3420, -1.0000,  1.0000],
            [ 3.0000,  9.0000,  0.4470,  1.3420, -1.0000,  1.0000],
            [ 4.0000,  6.0000,  0.7840,  1.1770, -1.0000,  1.0000],
            [ 2.0000,  2.0000,  1.0000,  1.0000,  0.0000,  0.0000],
            [ 0.0000,  0.0000,  0.0000,  0.0000,  0.0000,  0.0000]],
           dtype=torch.float64)


## Give the next projection a question

Use the readout vector $(1,1)$ to ask how much of each normalized row lies along the common offset direction. Predict the readout for the constant row and the zero row. Then look back at the first two columns of the printed table to explain the result.

```python
labels = ["original", "3x", "x + 3", "constant", "zero"]
readout = torch.ones(2, dtype=x.dtype)
positions = torch.arange(len(x))
plt.bar(positions - .2, rms @ readout, .4, label="RMSNorm")
plt.bar(positions + .2, layer @ readout, .4, label="LayerNorm")
plt.xticks(positions, labels)
plt.ylabel("Projected value")
plt.legend()
show(318, "offset_readout")
record(318, "normalized_rows", inputs=x, rms=rms, layer=layer, readout=readout)
```


    
![png](18_rmsnorm_3_0.png)
    





    PosixPath('checkpoints/lab318/normalized_rows.npz')



The readout deliberately points along the direction removed by centering. Try $(1,-1)$ before generalizing from this plot. Which differences can that projection still see?
