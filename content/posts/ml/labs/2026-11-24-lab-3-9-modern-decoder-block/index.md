---
title:  "Lab 3.9: What Changes Inside a Modern Decoder Block?"
date:   2026-11-24T00:00:00+05:30
categories: ["ml"]
tags: ["ml","lab","transformer","rmsnorm","swiglu","attention","llm"]
aliases: ["/posts/ml/labs/2026-11-30-lab-3-18-rmsnorm/", "/posts/ml/labs/2026-11-30-lab-3-19-swiglu/", "/posts/ml/labs/2026-11-30-lab-3-20-decoder-block/"]
---

# Lab 3.9: What Changes Inside a Modern Decoder Block?

**LLM internals series.** [Lab 3.8](/posts/ml/labs/2026-11-24-lab-3-8-modernizing-attention/) gave attention two modern interfaces: RoPE supplied relative-position scores, and grouped queries reduced the K/V cache. But attention is only one branch of a decoder block. We still need to normalize its input, write the result back into a residual stream, and transform each token through a feedforward network.

We will replace LayerNorm with RMSNorm and a conventional MLP with SwiGLU, then assemble those pieces with rotary grouped-query attention. The central question is not whether the shapes fit. It is whether we can account for **what each operation preserves, what its gradients can change, and where information may travel**.

**Our claim is that normalization and the gated MLP transform positions independently, while causal attention is the only branch that can carry an edit to a later token.** The residual additions preserve a bypass around both branches. We will test that claim with explicit controls rather than treating a block diagram as proof.

We will investigate in seven stages:

1. Compare RMSNorm and LayerNorm on scale, offset, constant, and zero rows.
2. Verify our RMSNorm rule against PyTorch and inspect which downstream readouts survive.
3. Differentiate one SwiGLU channel and examine the silent-gate case.
4. Match SwiGLU and conventional-MLP parameter budgets before assembling the block.
5. Combine pre-norm residual writes, RoPE, GQA, and SwiGLU into one module.
6. Test prefix invariance, perturb token two, remove attention as a control, and trace the resulting changes.
7. Verify cached decoding for the complete block and save weights, intermediates, gradients, and parity traces.

## 0. Setup: a block small enough to inspect

We use residual width $D=8$, four query heads and two KV heads of width two, and a SwiGLU hidden width $F=21$. Four positions are enough to expose the causal boundary. All model weights are fixed and randomly initialized on CPU; no training result is needed to establish information flow.

The first two sections use float64 for clear numerical checks. The assembled block uses float32, matching the earlier LLM labs.

```python
from copy import deepcopy
import json
import math
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from llm_lab.experiments import record, show

SEED = 39
D = 8
HQ = 4
HKV = 2
DH = D // HQ
GROUP = HQ // HKV
HIDDEN = 21
T = 4

np.random.seed(SEED)
torch.manual_seed(SEED)
torch.set_num_threads(1)

print("PyTorch", torch.__version__, "| device=cpu")
print(f"Block configuration: D={D}, query heads={HQ}, KV heads={HKV}, head width={DH}, hidden={HIDDEN}")
```

    PyTorch 2.9.1 | device=cpu
    Block configuration: D=8, query heads=4, KV heads=2, head width=2, hidden=21


## 1. Which edits survive RMSNorm?

For one token row $x\in\mathbb{R}^D$, RMS normalization without a learned gain is

$$\operatorname{RMSNorm}(x)_i=x_i\left(\frac1D\sum_{j=1}^{D}x_j^2+\epsilon\right)^{-1/2}.$$

The reduction produces one scalar per token. Dividing by it preserves the row's direction while making its mean square approximately one. With $\epsilon>0$, multiplying the row by a positive scalar leaves the normalized result **approximately**, rather than exactly, unchanged.

LayerNorm first subtracts the row mean and then divides by its standard deviation. That extra centering step makes it insensitive to a common offset as well as to positive scale, but it also removes information that a downstream projection could otherwise read.

Use five two-feature rows: $x=(1,3)$, $3x$, $x+(3,3)$, $(2,2)$, and $(0,0)$. Before running the cell, predict three outcomes:

- RMSNorm should nearly agree on the first two rows, but not on the offset row.
- LayerNorm should map the first three rows to approximately the same direction.
- LayerNorm must map the constant row to zero, while RMSNorm maps it to $(1,1)$.

```python
eps = 1e-8
normalization_inputs = torch.tensor(
    [[1., 3.], [3., 9.], [4., 6.], [2., 2.], [0., 0.]], dtype=torch.float64)
rms_rows = normalization_inputs * torch.rsqrt(
    normalization_inputs.square().mean(dim=-1, keepdim=True) + eps)
layer_rows = F.layer_norm(normalization_inputs, (2,), eps=eps)

torch.testing.assert_close(rms_rows, F.rms_norm(normalization_inputs, (2,), eps=eps))
torch.testing.assert_close(rms_rows[0], rms_rows[1])
torch.testing.assert_close(layer_rows[0], layer_rows[1])
torch.testing.assert_close(layer_rows[0], layer_rows[2])
torch.testing.assert_close(layer_rows[3], torch.zeros(2, dtype=torch.float64))
assert not torch.allclose(rms_rows[0], rms_rows[2])

labels = ["original", "3x", "x + 3", "constant", "zero"]
print("Input | RMSNorm | LayerNorm")
for label, source, rms, layer in zip(labels, normalization_inputs, rms_rows, layer_rows):
    print(f"{label:9s} {source.numpy()} -> {rms.numpy().round(6)} | {layer.numpy().round(6)}")

sum_readout = torch.ones(2, dtype=torch.float64)
difference_readout = torch.tensor([1., -1.], dtype=torch.float64)
rms_sum = rms_rows @ sum_readout
layer_sum = layer_rows @ sum_readout
print("Sum readout under RMSNorm:  ", rms_sum.numpy().round(6))
print("Sum readout under LayerNorm:", layer_sum.numpy().round(6))
print("Difference readout under RMSNorm:", (rms_rows @ difference_readout).numpy().round(6))
```

    Input | RMSNorm | LayerNorm
    original  [1. 3.] -> [0.447214 1.341641] | [-1.  1.]
    3x        [3. 9.] -> [0.447214 1.341641] | [-1.  1.]
    x + 3     [4. 6.] -> [0.784465 1.176697] | [-1.  1.]
    constant  [2. 2.] -> [1. 1.] | [0. 0.]
    zero      [0. 0.] -> [0. 0.] | [0. 0.]
    Sum readout under RMSNorm:   [1.788854 1.788854 1.961161 2.       0.      ]
    Sum readout under LayerNorm: [0. 0. 0. 0. 0.]
    Difference readout under RMSNorm: [-0.894427 -0.894427 -0.392232  0.        0.      ]


```python
fig, axes = plt.subplots(1, 2, figsize=(11, 3.8))
positions = np.arange(len(labels))
ax = axes[0]
ax.bar(positions - 0.18, rms_sum, width=0.36, color="#3568a9", label="RMSNorm")
ax.bar(positions + 0.18, layer_sum, width=0.36, color="#b35c44", label="LayerNorm")
ax.set_xticks(positions, labels)
ax.set(ylabel="Projection onto (1, 1)", title="Centering removes the common-offset readout")
ax.legend(frameon=False)

ax = axes[1]
ax.plot(positions, rms_rows[:, 0], "o-", label="RMS coordinate 0")
ax.plot(positions, rms_rows[:, 1], "o-", label="RMS coordinate 1")
ax.plot(positions, layer_rows[:, 0], "x--", label="Layer coordinate 0")
ax.plot(positions, layer_rows[:, 1], "x--", label="Layer coordinate 1")
ax.set_xticks(positions, labels)
ax.set(ylabel="Normalized coordinate", title="The rules preserve different row properties")
ax.legend(frameon=False, fontsize=8, ncol=2)
show(39, "normalization")
```


    
![png](09_modern_decoder_block_5_0.png)
    


The sum projection exposes the distinction. RMSNorm gives $x$ a readout of about $0.447+1.342=1.789$; LayerNorm gives $-1+1=0$. A different projection such as $(1,-1)$ can still distinguish directions after either normalization. The lesson is not that one rule universally preserves “more information,” but that centering removes a specific common-offset subspace.

The epsilon term matters at the zero row: it keeps the denominator finite. The learned gain in a full RMSNorm layer can subsequently scale each normalized coordinate, but it does not restore a mean subtraction that never happened.

## 2. Can a silent SwiGLU channel still learn?

A conventional MLP applies an activation to one hidden projection. SwiGLU creates two projections of the same normalized token. Call one the value $u$ and the other the gate input $g$. One hidden channel emits

$$h=u\,\operatorname{SiLU}(g),\qquad \operatorname{SiLU}(g)=g\sigma(g),$$

where $\sigma$ is the logistic sigmoid. The gate is not constrained to $[0,1]$: SiLU can be negative and can exceed one. This channel can suppress, preserve, reverse, or amplify a value depending on learned weights.

Hold $u=2$ and vary $g$. The two local derivatives are

$$\frac{\partial h}{\partial u}=\operatorname{SiLU}(g),\qquad
\frac{\partial h}{\partial g}=u\left[\sigma(g)+g\sigma(g)(1-\sigma(g))\right].$$

At $g=0$, the output and value derivative are both zero. Yet $\operatorname{SiLU}'(0)=1/2$, so the gate derivative is $2\times1/2=1$. A silent output does not imply a silent learning path to the gate.

```python
gate = torch.tensor([-2., -1., 0., 1., 2.], requires_grad=True)
value = torch.full_like(gate, 2., requires_grad=True)
hidden = F.silu(gate) * value
hidden.sum().backward()

expected_value_grad = F.silu(gate.detach())
sigmoid = gate.detach().sigmoid()
expected_gate_grad = value.detach() * (sigmoid + gate.detach() * sigmoid * (1 - sigmoid))
torch.testing.assert_close(value.grad, expected_value_grad)
torch.testing.assert_close(gate.grad, expected_gate_grad)
assert hidden[2].item() == 0 and value.grad[2].item() == 0
assert gate.grad[2].item() == 1

print("Gate | value | output | d output/d value | d output/d gate")
print(torch.stack([gate, value, hidden, value.grad, gate.grad], dim=-1).detach().numpy().round(6))

swiglu_parameters = 3 * D * HIDDEN
conventional_parameters = 2 * D * (4 * D)
print(f"SwiGLU weights: 3 × {D} × {HIDDEN} = {swiglu_parameters}")
print(f"Two-matrix MLP weights at hidden 4D: 2 × {D} × {4 * D} = {conventional_parameters}")
```

    Gate | value | output | d output/d value | d output/d gate
    [[-2.        2.       -0.476812 -0.238406 -0.181568]
     [-1.        2.       -0.537883 -0.268941  0.144659]
     [ 0.        2.        0.        0.        1.      ]
     [ 1.        2.        1.462117  0.731059  1.855341]
     [ 2.        2.        3.523188  1.761594  2.181568]]
    SwiGLU weights: 3 × 8 × 21 = 504
    Two-matrix MLP weights at hidden 4D: 2 × 8 × 32 = 512


For model width $D$ and hidden width $F$, the up, gate, and down matrices contain $3DF$ bias-free weights. A conventional two-matrix MLP with hidden width $4D$ contains $8D^2$. Matching budgets gives

$$F=\frac{8D}{3}.$$

At $D=8$, that ratio is $21\tfrac13$; we round to $F=21$. SwiGLU therefore uses 504 weights, close to the conventional MLP's 512. Its hidden layer is narrower because each hidden channel costs two input projections rather than one.

The down projection mixes hidden channels **within the same token**. No operation in this MLP reads another position.

```python
fig, axes = plt.subplots(1, 3, figsize=(13, 3.8))
ax = axes[0]
ax.plot(gate.detach(), hidden.detach(), "o-", color="#3568a9")
ax.axhline(0, color="#999999", linewidth=0.8)
ax.set(xlabel="Gate input", ylabel="Channel output", title="The gate can silence or reverse a value")

ax = axes[1]
ax.plot(gate.detach(), value.grad, "o-", label="Derivative to value")
ax.plot(gate.detach(), gate.grad, "s--", label="Derivative to gate")
ax.axhline(0, color="#999999", linewidth=0.8)
ax.scatter([0], [1], color="#252525", zorder=3, label="Silent output, gate gradient 1")
ax.set(xlabel="Gate input", ylabel="Local derivative", title="A silent channel retains a gate gradient")
ax.legend(frameon=False, fontsize=8)

ax = axes[2]
ax.bar([0, 1], [conventional_parameters, swiglu_parameters], color=["#999999", "#3568a9"], width=0.6)
ax.set_xticks([0, 1], ["GELU MLP\nhidden 32", "SwiGLU\nhidden 21"])
ax.set(ylabel="Weight count", title="Three matrices with a smaller hidden width")
for xpos, count in enumerate([conventional_parameters, swiglu_parameters]):
    ax.text(xpos, count + 10, str(count), ha="center")
ax.set_ylim(0, 590)
show(39, "swiglu")
```


    
![png](09_modern_decoder_block_10_0.png)
    


## 3. Assemble the pre-norm residual block

Let $X$ have shape $(B,T,D)$. Let $N$ be RMSNorm, $A$ causal rotary grouped-query attention including its output projection, and $M$ the SwiGLU MLP. The block performs two writes:

$$Z=X+A(N_1(X)),\qquad Y=Z+M(N_2(Z)).$$

```text
X ----+------------------------------> add ----> Z
      |                                ^
      +--> RMSNorm --> RoPE + GQA -----+

Z ----+------------------------------> add ----> Y
      |                                ^
      +--> RMSNorm --> SwiGLU MLP -----+
```

The second normalization reads $Z$, not the original $X$. That dependency allows the MLP to transform information imported by attention. The bypass carries the incoming row around each branch, so branch normalization does not rescale the entire residual stream.

Our attention interface is the one tested in Lab 3.8: four query heads, two compact KV heads, adjacent-pair RoPE, causal masking, and an optional cache. The complete block returns both $Y$ and the intermediate $Z$ so we can locate where an edit first crosses positions.

```python
class RMSNorm(nn.Module):
    def __init__(self, width=D, eps=1e-8):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(width))

    def forward(self, x):
        return F.rms_norm(x, (x.size(-1),), weight=self.weight, eps=self.eps)


class ModernAttention(nn.Module):
    def __init__(self):
        super().__init__()
        self.q_proj = nn.Linear(D, HQ * DH, bias=False)
        self.k_proj = nn.Linear(D, HKV * DH, bias=False)
        self.v_proj = nn.Linear(D, HKV * DH, bias=False)
        self.out_proj = nn.Linear(D, D, bias=False)
        frequencies = 10000.0 ** (-torch.arange(0, DH, 2).float() / DH)
        self.register_buffer("frequencies", frequencies)

    def rotate(self, tensor, positions):
        pairs = tensor.reshape(*tensor.shape[:-1], DH // 2, 2)
        angles = positions.float()[None, None, :, None] * self.frequencies[None, None, None, :]
        cosine, sine = torch.cos(angles), torch.sin(angles)
        even, odd = pairs[..., 0], pairs[..., 1]
        rotated = torch.stack((even * cosine - odd * sine,
                               even * sine + odd * cosine), dim=-1)
        return rotated.reshape_as(tensor)

    def forward(self, x, past=None, position_offset=None):
        batch, length, _ = x.shape
        if position_offset is None:
            position_offset = 0 if past is None else past[0].size(-2)
        positions = position_offset + torch.arange(length)
        query = self.q_proj(x).reshape(batch, length, HQ, DH).transpose(1, 2)
        key = self.k_proj(x).reshape(batch, length, HKV, DH).transpose(1, 2)
        value = self.v_proj(x).reshape(batch, length, HKV, DH).transpose(1, 2)
        query = self.rotate(query, positions)
        key = self.rotate(key, positions)
        if past is not None:
            key = torch.cat((past[0], key), dim=-2)
            value = torch.cat((past[1], value), dim=-2)
        cache = (key, value)
        expanded_key = key.repeat_interleave(GROUP, dim=1)
        expanded_value = value.repeat_interleave(GROUP, dim=1)
        scores = query @ expanded_key.transpose(-1, -2) / math.sqrt(DH)
        if length > 1:
            key_positions = torch.arange(key.size(-2))
            future = key_positions[None, :] > positions[:, None]
            scores = scores.masked_fill(future[None, None], -torch.inf)
        weights = scores.softmax(-1)
        context = (weights @ expanded_value).transpose(1, 2).reshape(batch, length, D)
        return self.out_proj(context), weights, cache, scores


class SwiGLU(nn.Module):
    def __init__(self):
        super().__init__()
        self.up = nn.Linear(D, HIDDEN, bias=False)
        self.gate = nn.Linear(D, HIDDEN, bias=False)
        self.down = nn.Linear(HIDDEN, D, bias=False)

    def forward(self, x):
        return self.down(F.silu(self.gate(x)) * self.up(x))


class ModernBlock(nn.Module):
    def __init__(self):
        super().__init__()
        self.norm_1 = RMSNorm()
        self.attn = ModernAttention()
        self.norm_2 = RMSNorm()
        self.mlp = SwiGLU()

    def forward(self, x, past=None, position_offset=None):
        attention, weights, cache, scores = self.attn(
            self.norm_1(x), past=past, position_offset=position_offset)
        after_attention = x + attention
        output = after_attention + self.mlp(self.norm_2(after_attention))
        return output, after_attention, weights, cache, scores


torch.manual_seed(SEED)
block = ModernBlock()
generator = torch.Generator().manual_seed(390)
block_input = torch.randn(1, T, D, generator=generator)
with torch.inference_mode():
    block_output, after_attention, attention_weights, block_cache, block_scores = block(block_input)

print("Input, after attention, and final output:", block_input.shape, after_attention.shape, block_output.shape)
print("Attention maps:", attention_weights.shape, "| compact K cache:", block_cache[0].shape)
component_counts = {
    "attention": sum(p.numel() for p in block.attn.parameters()),
    "SwiGLU": sum(p.numel() for p in block.mlp.parameters()),
    "two RMSNorm gains": sum(p.numel() for p in block.norm_1.parameters()) + sum(p.numel() for p in block.norm_2.parameters()),
}
print("Parameter counts:", component_counts, "| total", sum(component_counts.values()))
```

    Input, after attention, and final output: torch.Size([1, 4, 8]) torch.Size([1, 4, 8]) torch.Size([1, 4, 8])
    Attention maps: torch.Size([1, 4, 4, 4]) | compact K cache: torch.Size([1, 2, 4, 2])
    Parameter counts: {'attention': 192, 'SwiGLU': 504, 'two RMSNorm gains': 16} | total 712


The assembled block has 712 parameters: 192 in attention, 504 in SwiGLU, and 16 in the two RMSNorm gains. Attention contributes four matrices of sizes $8\times8$, $8\times4$, $8\times4$, and $8\times8$. These counts describe this miniature only. They are useful as a shape check, not as a claim about the optimal proportions of a trained model.

## 4. Where can an edit travel?

First establish **prefix invariance**. For every end position $t$, the last output from a forward pass on `x[:t+1]` must match row $t$ from the full four-position pass. Otherwise the implementation has already violated causality before we perturb anything.

Then negate only input position two, keeping positions 0, 1, and 3 fixed. We predict:

- positions 0 and 1 remain exactly unchanged at both residual additions;
- position 2 can change through its bypass, Q/K/V projections, and local MLP;
- position 3 can change only because its attention row can now read a different key and value at position 2;
- the position-wise MLP cannot introduce a difference at position 3 if its incoming row there is unchanged.

We also build a no-attention control by zeroing only the attention output projection. In that control, position 2 may still change through its residual and MLP paths, but position 3 must remain fixed.

```python
with torch.inference_mode():
    prefix_errors = []
    for end in range(1, T + 1):
        prefix_output = block(block_input[:, :end])[0][:, -1]
        prefix_errors.append((prefix_output - block_output[:, end - 1]).abs().max().item())
    np.testing.assert_array_less(prefix_errors, 2e-6)

    edited_input = block_input.clone()
    edited_input[:, 2] *= -1
    edited_output, edited_after_attention, edited_weights, _, _ = block(edited_input)
    attention_change = (after_attention - edited_after_attention).norm(dim=-1)[0]
    output_change = (block_output - edited_output).norm(dim=-1)[0]
    torch.testing.assert_close(output_change[:2], torch.zeros(2))
    assert output_change[2] > 1e-5 and output_change[3] > 1e-5

    no_attention = deepcopy(block)
    no_attention.attn.out_proj.weight.zero_()
    no_attention_output = no_attention(block_input)[0]
    no_attention_edited = no_attention(edited_input)[0]
    no_attention_change = (no_attention_output - no_attention_edited).norm(dim=-1)[0]
    torch.testing.assert_close(no_attention_change[3], torch.tensor(0.0))

    local_input = after_attention.clone()
    local_input[:, 2] *= -1
    local_original = block.mlp(block.norm_2(after_attention))
    local_edited = block.mlp(block.norm_2(local_input))
    local_change = (local_original - local_edited).norm(dim=-1)[0]
    torch.testing.assert_close(local_change[[0, 1, 3]], torch.zeros(3))

print("Prefix-invariance maximum error by end position:", np.array(prefix_errors))
print("After-attention change by position:", attention_change.numpy())
print("Final-output change by position:   ", output_change.numpy())
print("No-attention control change:        ", no_attention_change.numpy())
print("Position-wise MLP-only change:      ", local_change.numpy())
print("Head 0 attention at position 3, original:", attention_weights[0, 0, 3].numpy().round(6))
print("Head 0 attention at position 3, edited:  ", edited_weights[0, 0, 3].numpy().round(6))
```

    Prefix-invariance maximum error by end position: [1.19209290e-07 0.00000000e+00 5.96046448e-08 0.00000000e+00]
    After-attention change by position: [0.        0.        5.6514783 0.3074554]
    Final-output change by position:    [0.         0.         5.703537   0.32540947]
    No-attention control change:         [0.        0.        5.7079353 0.       ]
    Position-wise MLP-only change:       [0.         0.         0.24792802 0.        ]
    Head 0 attention at position 3, original: [0.414815 0.163258 0.250315 0.171611]
    Head 0 attention at position 3, edited:   [0.44116  0.173627 0.202704 0.18251 ]


The full block passes every prefix check. After the edit, rows 0 and 1 remain exactly fixed while rows 2 and 3 change. The no-attention control isolates the crossing: its later row stays fixed even though the edited token still passes through RMSNorm, the residual bypass, and SwiGLU. The separate MLP-only probe confirms the same local property directly.

At position 3, the query and incoming residual row are unchanged in the full model. Its attention distribution nevertheless changes because one visible key has changed and softmax renormalizes over the whole visible row. This is the precise route by which token two can affect token three.

## 5. Cache the complete block, not just attention

Lab 3.8 tested cached attention outputs. The full block adds two position-wise operations around that cache, so prefill/decode should preserve the same invariant for $Z$ and $Y$ as well.

Prefill positions 0 and 1, then append positions 2 and 3. At each step compare the newest cached after-attention row, final output row, and attention distribution with a full-prefix pass. No previous block output needs caching: later positions require old K/V from attention, while RMSNorm and SwiGLU recompute only for the new row.

```python
with torch.inference_mode():
    past = None
    cache_lengths = []
    cache_output_errors = []
    cache_attention_output_errors = []
    cache_weight_errors = []
    for end in range(2, T + 1):
        new_rows = block_input[:, :2] if end == 2 else block_input[:, end - 1:end]
        cached_output, cached_after, cached_weights, past, _ = block(new_rows, past=past)
        reference_output, reference_after, reference_weights, _, _ = block(block_input[:, :end])
        cache_lengths.append(end)
        cache_output_errors.append((cached_output[:, -1] - reference_output[:, -1]).abs().max().item())
        cache_attention_output_errors.append((cached_after[:, -1] - reference_after[:, -1]).abs().max().item())
        cache_weight_errors.append((cached_weights[:, :, -1] - reference_weights[:, :, -1]).abs().max().item())

np.testing.assert_array_less(cache_output_errors, 2e-6)
np.testing.assert_array_less(cache_attention_output_errors, 2e-6)
np.testing.assert_array_less(cache_weight_errors, 2e-6)
print("Cached block lengths:", cache_lengths)
print("Maximum final-output error:", max(cache_output_errors))
print("Maximum after-attention error:", max(cache_attention_output_errors))
print("Maximum attention-row error:", max(cache_weight_errors))
print("Final compact cache shapes:", past[0].shape, past[1].shape)
```

    Cached block lengths: [2, 3, 4]
    Maximum final-output error: 2.384185791015625e-07
    Maximum after-attention error: 2.384185791015625e-07
    Maximum attention-row error: 1.4901161193847656e-08
    Final compact cache shapes: torch.Size([1, 2, 4, 2]) torch.Size([1, 2, 4, 2])


```python
fig, axes = plt.subplots(1, 3, figsize=(13, 3.8))
positions = np.arange(T)
ax = axes[0]
ax.bar(positions - 0.18, attention_change, width=0.36, color="#3568a9", label="After attention")
ax.bar(positions + 0.18, output_change, width=0.36, color="#b35c44", label="After SwiGLU")
ax.set_xticks(positions)
ax.set(xlabel="Edited sequence position", ylabel="Length of residual change",
       title="Editing position 2 affects only positions 2 and 3")
ax.legend(frameon=False, fontsize=8)

ax = axes[1]
ax.plot(positions, attention_weights[0, 0, 3], "o-", color="#252525", label="Original")
ax.plot(positions, edited_weights[0, 0, 3], "x--", color="#b35c44", label="Edited token 2")
ax.set_xticks(positions)
ax.set(xlabel="Visible key position", ylabel="Attention probability",
       title="The later query reads a changed history")
ax.legend(frameon=False, fontsize=8)

ax = axes[2]
ax.plot(cache_lengths, cache_output_errors, "o-", label="Final output")
ax.plot(cache_lengths, cache_attention_output_errors, "s--", label="After attention")
ax.plot(cache_lengths, cache_weight_errors, "x:", label="Attention rows")
ax.set_xticks(cache_lengths)
ax.set(xlabel="Context length", ylabel="Maximum absolute error", title="Cached and full-prefix blocks agree")
ax.ticklabel_format(axis="y", style="sci", scilimits=(0, 0))
ax.legend(frameon=False, fontsize=8)
show(39, "causal_information_flow")
```


    
![png](09_modern_decoder_block_19_0.png)
    


The cached block matches full-prefix computation within floating-point tolerance. This does not add a second cache for the MLP or normalization. Their work is local to the incoming row, so only attention needs a history.

The information-flow result is structural, but the magnitude of every measured change depends on our fixed weights. SwiGLU can amplify or attenuate a difference; it cannot create a causal path on its own. Likewise, causal masking prevents future-to-past flow, but it does not guarantee that a trained model will use past information well.

## 6. Save and reconstruct the completed block

We save the normalization table, scalar SwiGLU derivatives, assembled weights, prefix and edit traces, no-attention control, local-MLP control, and cached-block parity errors. Reloading the state must reproduce the complete block output and intermediate residual stream.

```python
block_path = record(39, "modern_block",
                    **{name: tensor.detach().numpy() for name, tensor in block.state_dict().items()})
normalization_path = record(39, "normalization_probe", inputs=normalization_inputs.numpy(),
                            rms_rows=rms_rows.numpy(), layer_rows=layer_rows.numpy(),
                            rms_sum=rms_sum.numpy(), layer_sum=layer_sum.numpy(),
                            difference_readout=(rms_rows @ difference_readout).numpy())
swiglu_path = record(39, "swiglu_probe", gate=gate.detach().numpy(), value=value.detach().numpy(),
                     hidden=hidden.detach().numpy(), value_gradient=value.grad.numpy(),
                     gate_gradient=gate.grad.numpy(), expected_value_gradient=expected_value_grad.numpy(),
                     expected_gate_gradient=expected_gate_grad.numpy(),
                     parameter_counts=np.array([conventional_parameters, swiglu_parameters]))
causal_path = record(39, "causal_trace", inputs=block_input.numpy(),
                     edited_inputs=edited_input.numpy(), output=block_output.detach().numpy(),
                     edited_output=edited_output.detach().numpy(),
                     after_attention=after_attention.detach().numpy(),
                     edited_after_attention=edited_after_attention.detach().numpy(),
                     attention_change=attention_change.numpy(), output_change=output_change.numpy(),
                     no_attention_change=no_attention_change.numpy(), local_change=local_change.numpy(),
                     prefix_errors=prefix_errors, original_weights=attention_weights.detach().numpy(),
                     edited_weights=edited_weights.detach().numpy())
cache_path = record(39, "block_cache_trace", cache_lengths=cache_lengths,
                    output_errors=cache_output_errors,
                    after_attention_errors=cache_attention_output_errors,
                    attention_errors=cache_weight_errors,
                    final_keys=past[0].detach().numpy(), final_values=past[1].detach().numpy())

with np.load(block_path) as saved_weights:
    reloaded = ModernBlock()
    reloaded.load_state_dict({name: torch.from_numpy(saved_weights[name]) for name in saved_weights.files})
reloaded_output, reloaded_after, *_ = reloaded(block_input)
torch.testing.assert_close(reloaded_output, block_output)
torch.testing.assert_close(reloaded_after, after_attention)
with np.load(causal_path) as saved_causal:
    np.testing.assert_array_equal(saved_causal["output_change"][:2], [0, 0])
    assert saved_causal["output_change"][3] > 0
    assert saved_causal["no_attention_change"][3] == 0
with np.load(cache_path) as saved_cache:
    assert np.all(saved_cache["output_errors"] < 2e-6)

print("Reloaded block reproduces both residual streams; causal and cache artifacts preserve their checks.")
for entry in json.loads(Path("checkpoints/lab39/manifest.json").read_text()):
    print(f"{entry['name']:20s} arrays={len(entry['arrays']):2d} metrics={entry['metrics']}")
```

    Reloaded block reproduces both residual streams; causal and cache artifacts preserve their checks.
    modern_block         arrays=10 metrics={}
    normalization_probe  arrays= 6 metrics={}
    swiglu_probe         arrays= 8 metrics={}
    causal_trace         arrays=13 metrics={}
    block_cache_trace    arrays= 6 metrics={}


## 7. What the completed block established

**RMSNorm scales without centering.** Positive row scaling nearly cancelled, while a common offset remained visible to a sum projection. LayerNorm removed that projection and mapped a constant row to zero. The PyTorch reference agreed with our explicit rule.

**SwiGLU couples two projections within a token.** At zero gate input, the output and value gradient vanished while the gate gradient remained one. Three matrices gave the gated MLP 504 weights at hidden width 21, close to the 512 weights of a conventional hidden-32 MLP.

**The residual ledger determines where information can go.** Prefix invariance held at every position. Editing token two left earlier rows fixed and changed both the edited row and the later row. Zeroing the attention write removed the later-row change, while a direct MLP probe changed only the edited position. Causal attention was therefore the observed cross-position path; RMSNorm and SwiGLU transformed what each row already contained.

**The whole block retained the cache invariant.** Cached and full-prefix after-attention states, final outputs, and attention rows agreed within floating-point tolerance. Only compact K/V required history.

The ceiling is deliberately narrow. Random fixed weights establish dependencies and implementation identities, not trained quality, stability at scale, or a reason to prefer RMSNorm and SwiGLU universally. A single block also cannot reveal interactions that emerge across a deep stack. But we can now read a modern decoder implementation with a concrete ledger: normalize a row, let causal attention import selected past values, add the bypass, transform the updated row locally, and add again.

The nine-lab restructuring ends here. A natural continuation would be checkpoint conversion or training comparisons for these architectural choices; neither should be inferred from the mechanism checks alone.

**Reading:**
1. Our [RMSNorm note](/posts/ml/2026-11-30-15-rmsnorm/) — the row-wise rule and the common-offset projection.
2. Our [SwiGLU note](/posts/ml/2026-11-30-16-swiglu/) — value–gate coupling and parameter arithmetic.
3. Our [decoder-block note](/posts/ml/2026-11-30-17-assembling-a-decoder-block/) — the two-write residual ledger.
4. Zhang & Sennrich, [*Root Mean Square Layer Normalization*](https://arxiv.org/abs/1910.07467).
5. Shazeer, [*GLU Variants Improve Transformer*](https://arxiv.org/abs/2002.05202).

---

### Reproduce

```bash
cd labs/ml/llm-internals
../mnist-internals/.venv/bin/python -m nbconvert --to notebook --execute --inplace \
    --ExecutePreprocessor.kernel_name=python3 \
    --ExecutePreprocessor.timeout=300 09_modern_decoder_block.ipynb
```

Artifacts: `figures/lab39/` contains normalization comparisons, SwiGLU outputs and derivatives, and causal/cache traces. `checkpoints/lab39/` contains `modern_block.npz`, `normalization_probe.npz`, `swiglu_probe.npz`, `causal_trace.npz`, `block_cache_trace.npz`, and `manifest.json`.
