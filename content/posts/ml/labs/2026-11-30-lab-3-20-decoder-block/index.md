---
title:  "Lab 3.20 — Can you assemble one causal decoder block?"
date:   2026-11-30T00:00:00+05:30
categories: ["ml"]
tags: ["ml","lab","transformers"]
---

# Lab 3.20 — Can you assemble one causal decoder block?

Use a residual width of eight, four query heads, two KV heads, and four input positions. Random weights suffice because your test is about information flow. Predict which output rows can change when you replace only the third input. Positions are numbered from zero.

```python
import matplotlib.pyplot as plt
import torch
import torch.nn.functional as F
from llm_lab.experiments import record, show

torch.manual_seed(320)
x = torch.randn(4, 8)
def matrix(rows, cols):
    return torch.randn(rows, cols) / rows ** 0.5

wq, wk, wv = matrix(8, 8), matrix(8, 4), matrix(8, 4)
wo = matrix(8, 8)
gate, up, down = matrix(8, 16), matrix(8, 16), matrix(16, 8)

def rotary(heads):
    # Every head has just one coordinate pair, with frequency one.
    angle = torch.arange(len(heads), dtype=heads.dtype)[:, None]
    a, b = heads.unbind(dim=-1)
    return torch.stack([a * angle.cos() - b * angle.sin(),
                        a * angle.sin() + b * angle.cos()], dim=-1)

def block(stream):
    tokens = len(stream)
    z = F.rms_norm(stream, (8,))
    q = rotary((z @ wq).reshape(tokens, 4, 2))
    k = rotary((z @ wk).reshape(tokens, 2, 2))
    v = (z @ wv).reshape(tokens, 2, 2)
    # Expand only for this small reference calculation (Lab 3.17).
    scores = torch.einsum("thd,shd->hts", q, k.repeat_interleave(2, dim=1)) / 2**0.5
    future = torch.ones(tokens, tokens, dtype=torch.bool).triu(1)
    weights = scores.masked_fill(future, -torch.inf).softmax(dim=-1)
    mixed = torch.einsum("hts,shd->thd", weights, v.repeat_interleave(2, dim=1))
    after_attention = stream + mixed.reshape(tokens, 8) @ wo
    z = F.rms_norm(after_attention, (8,))
    output = after_attention + (F.silu(z @ gate) * (z @ up)) @ down
    return after_attention, output
```

## Test the boundary between past and future

First compare each final row with a forward pass on the prefix ending at that row. Then perturb position two and measure the effect at both residual additions. Why can the fourth token move even though its own input stayed fixed?

```python
after, out = block(x)
for end in range(1, len(x) + 1):
    torch.testing.assert_close(block(x[:end])[1][-1], out[end - 1])
edited = x.clone()
edited[2] = -edited[2]
new_after, new_out = block(edited)
attention_change = (after - new_after).norm(dim=-1)
output_change = (out - new_out).norm(dim=-1)
torch.testing.assert_close(output_change[:2], torch.zeros(2))
assert output_change[3] > 1e-5
print("Output change at each position:", output_change.tolist())
positions = torch.arange(len(x))
plt.bar(positions - .2, attention_change, .4, label="After attention")
plt.bar(positions + .2, output_change, .4, label="After MLP")
plt.xticks(positions)
plt.xlabel("Token position")
plt.ylabel("Length of residual change")
plt.legend()
show(320, "causal_edit")
record(320, "block_trace", inputs=x, output=out, edited_output=new_out,
       attention_change=attention_change, output_change=output_change)
```

    Output change at each position: [0.0, 0.0, 5.398195743560791, 2.7256526947021484]



    
![png](20_decoder_block_3_1.png)
    





    PosixPath('checkpoints/lab320/block_trace.npz')



The MLP can change the magnitude of a difference at position three. Trace that difference back to its first opportunity to cross from position two. You can now locate the same boundary in another implementation even when the activation or projection layout changes.
