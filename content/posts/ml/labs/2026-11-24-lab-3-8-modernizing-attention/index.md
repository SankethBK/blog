---
title:  "Lab 3.8: How Do RoPE and Grouped Queries Modernize Cached Attention?"
date:   2026-11-24T00:00:00+05:30
categories: ["ml"]
tags: ["ml","lab","attention","rope","gqa","kv-cache","transformer","llm"]
aliases: ["/posts/ml/labs/2026-11-30-lab-3-16-rotary-positions/", "/posts/ml/labs/2026-11-30-lab-3-17-grouped-queries/"]
---

# Lab 3.8: How Do RoPE and Grouped Queries Modernize Cached Attention?

**LLM internals series.** [Lab 3.7](/posts/ml/labs/2026-11-24-lab-3-7-mixture-of-experts/) replaced one dense MLP with routed experts. We now return to a dense decoder and change the attention layer itself. Two modifications look small in a diagram: rotate query and key coordinates, and let several query heads share key–value heads. Together they alter how position enters a score and what must remain in the KV cache.

[Lab 3.3](/posts/ml/labs/2026-11-24-lab-3-3-decoding/) established a strict cache invariant: avoiding recomputation must not change the mathematical attention output. That gives us a demanding test for both modifications. A rotary cache can silently use the wrong absolute position, while a grouped cache can quietly mix up which query reads which keys.

**Our central claim is that RoPE and grouped-query attention can preserve the same causal-attention interface, but parity alone says nothing about length extrapolation or language quality.** We will test the mechanism and then deliberately cross its boundaries.

We will investigate in seven stages:

1. Rotate one query–key pair by hand and derive why only relative position survives their dot product.
2. Give one head several rotation rates and test which position edits preserve its scores.
3. Build one attention layer with four query heads and two KV heads, with RoPE applied before caching.
4. Compare grouped attention with an explicitly expanded four-head reference.
5. Run prefill and one-token decode, then introduce a position-offset bug that a diagonal-only test would miss.
6. Measure cache and projection sizes, and test whether independently learned MHA heads can be collapsed for free.
7. Save the weights, scores, parity traces, and memory arithmetic needed to reproduce every claim.

## 0. Setup: isolate attention from training

We use a single attention layer on CPU with residual width $D=32$, query-head count $H_q=4$, KV-head count $H_{kv}=2$, and head width $d_h=8$. Thus $H_qd_h=D$. There is no training and no language-model loss: fixed projections make position and routing edits interpretable.

The six-token input is a deterministic random tensor. Token identities have no semantic meaning here; the six positions give us a small cache whose rows and scores we can inspect directly.

```python
from copy import deepcopy
import json
import math
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
from torch import nn

from llm_lab.experiments import record, show

SEED = 38
D = 32
HQ = 4
HKV = 2
DH = D // HQ
GROUP = HQ // HKV
T = 6

np.random.seed(SEED)
torch.manual_seed(SEED)
torch.set_num_threads(1)

generator = torch.Generator().manual_seed(380)
x = torch.randn(1, T, D, generator=generator)

print("PyTorch", torch.__version__, "| device=cpu | dtype", x.dtype)
print("Input:", tuple(x.shape), "| query heads:", HQ, "| KV heads:", HKV, "| head width:", DH)
print("Queries per KV group:", GROUP)
```

    PyTorch 2.9.1 | device=cpu | dtype torch.float32
    Input: (1, 6, 32) | query heads: 4 | KV heads: 2 | head width: 8
    Queries per KV group: 2


## 1. Rotate one pair of coordinates by hand

Take query and key content vectors $q=k=(1,0)^\top$. Their unrotated dot product is 1. A rotation matrix for angle $a$ is

$$R(a)=\begin{bmatrix}\cos a&-\sin a\\\sin a&\cos a\end{bmatrix}.$$

Suppose the angular frequency is $\omega=\pi/2$, so each token position makes a quarter turn. Put the query at position $m=2$ and the key at $n=1$. Then

$$R(2\omega)q=(-1,0)^\top,\qquad R(\omega)k=(0,1)^\top,$$

so the rotated score is 0. Move both tokens forward by one position. The vectors become $(0,-1)^\top$ and $(-1,0)^\top$, and their score is still 0.

This is not a coincidence. Because $R(a)^\top=R(-a)$,

$$(R(m\omega)q)^\top R(n\omega)k
=q^\top R((n-m)\omega)k.$$

The absolute positions disappear from the **query–key score**; their difference remains. Content has not disappeared. At the same separation, a different key vector can produce a different score. Values are not rotated either: position changes which values a query selects, not the value content being mixed.

```python
def rotate_vector(row, angle):
    rotation = np.array([[np.cos(angle), -np.sin(angle)],
                         [np.sin(angle), np.cos(angle)]])
    return rotation @ row

omega = np.pi / 2
q_hand = np.array([1.0, 0.0])
k_hand = np.array([1.0, 0.0])
q_original = rotate_vector(q_hand, 2 * omega)
k_original = rotate_vector(k_hand, omega)
q_shifted = rotate_vector(q_hand, 3 * omega)
k_shifted = rotate_vector(k_hand, 2 * omega)

np.testing.assert_allclose(q_original @ k_original, q_shifted @ k_shifted, atol=1e-12)
np.testing.assert_allclose(np.linalg.norm(q_original), np.linalg.norm(q_hand), atol=1e-12)
print("Position 2 query:", q_original.round(6), "| position 1 key:", k_original.round(6))
print("Shifted +1 query:", q_shifted.round(6), "| shifted +1 key:", k_shifted.round(6))
print("Original and shifted scores:", q_original @ k_original, q_shifted @ k_shifted)

for separation in (1, 5):
    query = rotate_vector(q_hand, 0.0)
    key = rotate_vector(k_hand, separation * omega)
    print(f"One pair, key-query separation {separation}: score={query @ key:.6f}")
```

    Position 2 query: [-1.  0.] | position 1 key: [0. 1.]
    Shifted +1 query: [-0. -1.] | shifted +1 key: [-1.  0.]
    Original and shifted scores: 6.123233995736766e-17 6.123233995736765e-17
    One pair, key-query separation 1: score=0.000000
    One pair, key-query separation 5: score=0.000000


A quarter-turn pair repeats every four positions, so separations 1 and 5 receive the same score contribution. One fast pair is therefore not a complete position code. A head of even width $d_h$ is split into $d_h/2$ independent two-dimensional pairs. Pair $j$ uses

$$\omega_j=10000^{-2j/d_h}.$$

At $d_h=8$, the rates are $1,0.1,0.01,0.001$ radians per position. Fast pairs change noticeably between neighboring tokens; slow pairs carry longer-scale phase differences. The full dot product sums all four pair contributions.

## 2. Which position edits preserve a whole score matrix?

We now use one head of width eight and four fixed query–key content pairs. The positions are initially $0,1,2,3$. A common shift adds 20 to **every** query and key position. A second intervention shifts only the queries.

Before running the cell, predict the outcomes. The common shift should preserve every score. Shifting only one side changes the relative offsets and should not.

The numerical claim is exact within floating-point tolerance, including at positions beyond any hypothetical training window. It is not evidence that a trained model will make good predictions at those positions. Extrapolation quality depends on what the network learned and on the frequencies and attention patterns it uses.

```python
def rotate_rows(rows, positions, frequencies):
    pairs = rows.reshape(len(rows), -1, 2)
    angles = np.asarray(positions)[:, None] * frequencies[None, :]
    even, odd = pairs[..., 0], pairs[..., 1]
    rotated = np.stack((even * np.cos(angles) - odd * np.sin(angles),
                        even * np.sin(angles) + odd * np.cos(angles)), axis=-1)
    return rotated.reshape(rows.shape)

rng = np.random.default_rng(381)
q_content, k_content = rng.normal(size=(2, 4, 8))
positions = np.arange(4)
frequencies = 10000.0 ** (-np.arange(0, 8, 2) / 8)


def score_matrix(query_positions, key_positions):
    queries = rotate_rows(q_content, query_positions, frequencies)
    keys = rotate_rows(k_content, key_positions, frequencies)
    return queries @ keys.T / np.sqrt(8)

scores = score_matrix(positions, positions)
common_shift_scores = score_matrix(positions + 20, positions + 20)
query_only_scores = score_matrix(positions + 20, positions)

np.testing.assert_allclose(scores, common_shift_scores, atol=1e-12)
assert not np.allclose(scores, query_only_scores)
print("Frequencies:", frequencies)
print("Maximum error after shifting Q and K together:", np.abs(scores - common_shift_scores).max())
print("Maximum change after shifting only Q:       ", np.abs(scores - query_only_scores).max())
print("Original final score row: ", scores[-1].round(4))
print("Query-only-shift final row:", query_only_scores[-1].round(4))

far_shift_scores = score_matrix(positions + 10000, positions + 10000)
print("Maximum error after a common 10,000-position shift:", np.abs(scores - far_shift_scores).max())
```

    Frequencies: [1.    0.1   0.01  0.001]
    Maximum error after shifting Q and K together: 4.440892098500626e-16
    Maximum change after shifting only Q:        2.5329937141174854
    Original final score row:  [ 0.4188 -0.2483  0.6656 -0.4154]
    Query-only-shift final row: [-0.3217 -0.4809 -0.2327 -1.4329]
    Maximum error after a common 10,000-position shift: 4.235500838944972e-14


```python
fig, axes = plt.subplots(1, 3, figsize=(13, 3.8))
ax = axes[0]
for vector, color, label, linestyle in (
    (q_original, "#3568a9", "Q at 2", "-"),
    (k_original, "#b35c44", "K at 1", "-"),
    (q_shifted, "#3568a9", "Q shifted +1", "--"),
    (k_shifted, "#b35c44", "K shifted +1", "--"),
):
    ax.arrow(0, 0, vector[0], vector[1], head_width=0.06, length_includes_head=True,
             color=color, linestyle=linestyle, alpha=0.9)
ax.plot([], [], color="#3568a9", label="Query")
ax.plot([], [], color="#b35c44", label="Key")
ax.set(xlim=(-1.25, 1.25), ylim=(-1.25, 1.25), aspect="equal",
       title="A common shift rotates both vectors")
ax.axhline(0, color="#dddddd", linewidth=0.8)
ax.axvline(0, color="#dddddd", linewidth=0.8)
ax.legend(frameon=False, fontsize=8, loc="lower left")

ax = axes[1]
phase_positions = np.arange(64)
for j, frequency in enumerate(frequencies):
    ax.plot(phase_positions, phase_positions * frequency, label=fr"$\omega_{j}={frequency:g}$")
ax.set(xlabel="Token position", ylabel="Rotation angle (radians)",
       title="Four pairs turn at different rates")
ax.legend(frameon=False, fontsize=8)

ax = axes[2]
ax.plot(positions, scores[-1], "o-", color="#252525", label="Original")
ax.plot(positions, common_shift_scores[-1], "x--", color="#3568a9", label="Q and K shifted +20")
ax.plot(positions, query_only_scores[-1], "^:", color="#b35c44", label="Only Q shifted +20")
ax.set(xticks=positions, xlabel="Key position", ylabel="Scaled score",
       title="Only the one-sided shift changes scores")
ax.legend(frameon=False, fontsize=8)
show(38, "rotation_and_positions")
```


    
![png](08_modernizing_attention_8_0.png)
    


The original and common-shift lines coincide. Rotation also preserves each vector's norm, so this intervention changes phase rather than rescaling content. The one-sided query shift breaks the relation and changes the final row.

There is a convention worth making explicit: our implementation rotates **adjacent** coordinate pairs and uses positive angles. Other implementations can pair the two halves of a head or use the opposite sign. These conventions are not interchangeable when loading trained weights, even though each can implement relative-position rotation internally consistently.

## 3. Put RoPE and grouped queries behind one interface

Ordinary multi-head attention gives every query head its own K and V projections. Grouped-query attention (GQA) keeps all four query heads but creates only two K heads and two V heads:

```text
Q0 ----+                         Q2 ----+
       +--> shared K0, V0               +--> shared K1, V1
Q1 ----+                         Q3 ----+

packed widths per token:  Q = 4 × 8 = 32
                          K = 2 × 8 = 16
                          V = 2 × 8 = 16
```

Each query head still computes its own scores and attention distribution. Sharing keys and values does not mean sharing queries or output rows.

For input $X$ of shape $(B,T,D)$, our module performs the following steps:

1. Project to $Q\in\mathbb{R}^{B\times H_q\times T\times d_h}$ and compact $K,V\in\mathbb{R}^{B\times H_{kv}\times T\times d_h}$.
2. Rotate Q and K at positions `offset ... offset + T - 1`.
3. Append compact rotated K/V to the cache.
4. Repeat each KV head for its query group **inside this calculation**, apply the causal mask, and mix values.
5. Join four head outputs and apply the same $(D,D)$ output projection as before.

The explicit repetition is a readable reference, not a claim about an optimized kernel. The cache retains only the compact tensors.

```python
class ModernAttention(nn.Module):
    def __init__(self, width=D, query_heads=HQ, kv_heads=HKV):
        super().__init__()
        assert width % query_heads == 0
        assert query_heads % kv_heads == 0
        self.width = width
        self.query_heads = query_heads
        self.kv_heads = kv_heads
        self.head_width = width // query_heads
        self.group_size = query_heads // kv_heads
        self.q_proj = nn.Linear(width, query_heads * self.head_width, bias=False)
        self.k_proj = nn.Linear(width, kv_heads * self.head_width, bias=False)
        self.v_proj = nn.Linear(width, kv_heads * self.head_width, bias=False)
        self.out_proj = nn.Linear(width, width, bias=False)
        frequencies = 10000.0 ** (-torch.arange(0, self.head_width, 2).float() / self.head_width)
        self.register_buffer("frequencies", frequencies)

    def rotate(self, tensor, positions):
        pairs = tensor.reshape(*tensor.shape[:-1], self.head_width // 2, 2)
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

        query = self.q_proj(x).reshape(batch, length, self.query_heads, self.head_width).transpose(1, 2)
        key = self.k_proj(x).reshape(batch, length, self.kv_heads, self.head_width).transpose(1, 2)
        value = self.v_proj(x).reshape(batch, length, self.kv_heads, self.head_width).transpose(1, 2)
        query = self.rotate(query, positions)
        key = self.rotate(key, positions)

        if past is not None:
            key = torch.cat((past[0], key), dim=-2)
            value = torch.cat((past[1], value), dim=-2)
        compact_cache = (key, value)

        expanded_key = key.repeat_interleave(self.group_size, dim=1)
        expanded_value = value.repeat_interleave(self.group_size, dim=1)
        scores = query @ expanded_key.transpose(-1, -2) / math.sqrt(self.head_width)
        if length > 1:
            key_positions = torch.arange(key.size(-2))
            future = key_positions[None, :] > positions[:, None]
            scores = scores.masked_fill(future[None, None], -torch.inf)
        weights = scores.softmax(dim=-1)
        context = (weights @ expanded_value).transpose(1, 2).reshape(batch, length, self.width)
        return self.out_proj(context), weights, compact_cache, scores


torch.manual_seed(SEED)
model = ModernAttention()
output, weights, cache, full_scores = model(x)
expanded_k = cache[0].repeat_interleave(GROUP, dim=1)
expanded_v = cache[1].repeat_interleave(GROUP, dim=1)
reference_scores = (model.rotate(model.q_proj(x).reshape(1, T, HQ, DH).transpose(1, 2),
                                 torch.arange(T)) @ expanded_k.transpose(-1, -2) / math.sqrt(DH))
reference_scores = reference_scores.masked_fill(torch.ones(T, T).triu(1).bool(), -torch.inf)
reference_weights = reference_scores.softmax(-1)
reference_context = (reference_weights @ expanded_v).transpose(1, 2).reshape(1, T, D)
reference_output = model.out_proj(reference_context)

torch.testing.assert_close(output, reference_output, rtol=2e-5, atol=2e-6)
torch.testing.assert_close(weights, reference_weights, rtol=2e-5, atol=2e-6)
print("Q:", (1, HQ, T, DH), "| compact K/V:", tuple(cache[0].shape), tuple(cache[1].shape))
print("Scores:", tuple(full_scores.shape), "| output:", tuple(output.shape))
print("Maximum grouped-versus-expanded output error:", (output - reference_output).abs().max().item())
print("Attention rows sum to:", weights.sum(-1).min().item(), "to", weights.sum(-1).max().item())
```

    Q: (1, 4, 6, 8) | compact K/V: (1, 2, 6, 8) (1, 2, 6, 8)
    Scores: (1, 4, 6, 6) | output: (1, 6, 32)
    Maximum grouped-versus-expanded output error: 0.0
    Attention rows sum to: 0.9999998807907104 to 1.0000001192092896


The expanded reference gives each of four query heads a physical copy of its group's K/V tensors. Grouped and expanded attention agree within floating-point tolerance. The important equality is conditional: **the copies must be identical**. GQA changes storage and projection widths; it does not approximate each query's attention row with a shared row.

One-token decode has no future token inside its new input, so its query may read the entire cache. Multi-token prefill still uses the causal mask based on absolute query and key positions.

## 4. Four query rows, two histories

Inspect the final token's four attention rows. Query heads 0 and 1 read exactly the same K0/V0; heads 2 and 3 read K1/V1. Their distributions can nevertheless differ because their query projections differ.

As a control, copy query head 0's projection into head 1. These two heads now have the same query, position, keys, and values, so their complete attention rows must match. Heads 2 and 3 need not change.

```python
last_weights = weights[0, :, -1, :].detach().numpy()
print("Final-token attention rows (columns are cached positions 0 through 5):")
for head, row in enumerate(last_weights):
    print(f"Q{head} reads KV{head // GROUP}:", row.round(4))

copied_query_model = deepcopy(model)
with torch.no_grad():
    copied_query_model.q_proj.weight[DH:2 * DH].copy_(copied_query_model.q_proj.weight[:DH])
_, copied_weights, _, _ = copied_query_model(x)
torch.testing.assert_close(copied_weights[:, 0], copied_weights[:, 1])
assert not torch.allclose(copied_weights[:, 0], copied_weights[:, 2])
print("After copying Q0 into Q1, maximum Q0/Q1 row difference:",
      (copied_weights[:, 0] - copied_weights[:, 1]).abs().max().item())


def attention_parameters(kv_heads):
    q = D * HQ * DH
    k = D * kv_heads * DH
    v = D * kv_heads * DH
    out = D * D
    return np.array([q, k, v, out])

mha_parameters = attention_parameters(HQ)
gqa_parameters = attention_parameters(HKV)
print("MHA Q/K/V/out parameters:", mha_parameters.tolist(), "total", mha_parameters.sum())
print("GQA Q/K/V/out parameters:", gqa_parameters.tolist(), "total", gqa_parameters.sum())
print("Attention score rows still computed:", HQ)
```

    Final-token attention rows (columns are cached positions 0 through 5):
    Q0 reads KV0: [0.2    0.1329 0.128  0.1927 0.1344 0.212 ]
    Q1 reads KV0: [0.1972 0.1521 0.1139 0.1255 0.1955 0.2157]
    Q2 reads KV1: [0.1492 0.2372 0.1916 0.1235 0.2043 0.0941]
    Q3 reads KV1: [0.1517 0.213  0.2552 0.1364 0.142  0.1017]
    After copying Q0 into Q1, maximum Q0/Q1 row difference: 0.0
    MHA Q/K/V/out parameters: [1024, 1024, 1024, 1024] total 4096
    GQA Q/K/V/out parameters: [1024, 512, 512, 1024] total 3072
    Attention score rows still computed: 4


```python
fig, axes = plt.subplots(1, 2, figsize=(10.5, 3.8))
ax = axes[0]
image = ax.imshow(last_weights, aspect="auto", vmin=0, vmax=last_weights.max(), cmap="Blues")
ax.set_yticks(range(HQ), [f"Q{h} / KV{h // GROUP}" for h in range(HQ)])
ax.set_xticks(range(T))
ax.set(xlabel="Cached token position", ylabel="Query and shared KV head",
       title="Shared histories, distinct attention rows")
fig.colorbar(image, ax=ax, label="Attention probability")

ax = axes[1]
labels = ["Q", "K", "V", "Output"]
xpos = np.arange(4)
ax.bar(xpos - 0.18, mha_parameters, width=0.36, color="#999999", label="4 KV heads (MHA)")
ax.bar(xpos + 0.18, gqa_parameters, width=0.36, color="#3568a9", label="2 KV heads (GQA)")
ax.set_xticks(xpos, labels)
ax.set(ylabel="Weight count", title="Only K and V projections shrink")
ax.legend(frameon=False, fontsize=8)
show(38, "grouped_attention")
```


    
![png](08_modernizing_attention_15_0.png)
    


The first two rows read one history but attend differently. Copying Q0 into Q1 removes that difference, which confirms that distinct queries—not distinct cached K/V copies—produce the two rows.

At fixed residual width, Q and output projection sizes are unchanged. K and V each fall from $32\times32$ to $32\times16$ weights. This is an architectural parameter reduction, not yet a statement about training quality or serving speed.

## 5. Decode with compact rotated caches

We now prefill positions 0–2, then append one token at a time through position 5. At every step the cached path sees only the newest input row plus past compact K/V. The reference receives the full prefix.

For each newest position $t$, we compare:

- the complete attention output vector of width 32;
- every query head's attention row over all $t+1$ visible positions;
- the compact cache shape and the requirement that old K/V rows remain bitwise unchanged.

A new token's correct position offset is the number of cached positions. RoPE is applied **before** the new K/V rows enter the cache. Values are cached without rotation.

```python
past = None
pre_final_past = None
decode_lengths = []
output_errors = []
attention_errors = []
old_rows_unchanged = []

for end in range(3, T + 1):
    new_rows = x[:, :3] if end == 3 else x[:, end - 1:end]
    previous_past = past
    cached_output, cached_weights, past, cached_scores = model(new_rows, past=past)
    reference_output, reference_weights, _, _ = model(x[:, :end])
    output_error = (cached_output[:, -1] - reference_output[:, -1]).abs().max().item()
    attention_error = (cached_weights[:, :, -1] - reference_weights[:, :, -1]).abs().max().item()
    decode_lengths.append(end)
    output_errors.append(output_error)
    attention_errors.append(attention_error)
    if previous_past is not None:
        unchanged = all(torch.equal(previous, current[:, :, :previous.size(-2)])
                        for previous, current in zip(previous_past, past))
        old_rows_unchanged.append(unchanged)
    if end == T - 1:
        pre_final_past = past

assert all(old_rows_unchanged)
np.testing.assert_array_less(output_errors, 2e-6)
np.testing.assert_array_less(attention_errors, 2e-6)
print("Cached decode lengths:", decode_lengths)
print("Maximum output error:", max(output_errors))
print("Maximum attention-row error:", max(attention_errors))
print("Old compact K/V rows unchanged at every append:", all(old_rows_unchanged))
print("Final compact K/V shapes:", tuple(past[0].shape), tuple(past[1].shape))

correct_output, correct_weights, correct_past, correct_scores = model(x[:, -1:], past=pre_final_past)
reset_output, reset_weights, reset_past, reset_scores = model(
    x[:, -1:], past=pre_final_past, position_offset=0)

reset_self_error = (reset_scores[..., -1] - correct_scores[..., -1]).abs().max().item()
reset_prefix_error = (reset_scores[..., :-1] - correct_scores[..., :-1]).abs().max().item()
reset_weight_error = (reset_weights - correct_weights).abs().max().item()
torch.testing.assert_close(reset_scores[..., -1], correct_scores[..., -1])
assert reset_prefix_error > 1e-3
print("Wrong-offset raw score change at the newest key:", reset_self_error)
print("Wrong-offset raw score change over cached prefix:", reset_prefix_error)
print("Wrong-offset attention-row change:", reset_weight_error)
```

    Cached decode lengths: [3, 4, 5, 6]
    Maximum output error: 7.450580596923828e-08
    Maximum attention-row error: 5.960464477539063e-08
    Old compact K/V rows unchanged at every append: True
    Final compact K/V shapes: (1, 2, 6, 8) (1, 2, 6, 8)
    Wrong-offset raw score change at the newest key: 2.9802322387695312e-08
    Wrong-offset raw score change over cached prefix: 0.4239334166049957
    Wrong-offset attention-row change: 0.08894039690494537


The cached and full-prefix paths agree within floating-point tolerance at every step, and appending never rewrites old compact K/V rows. This is the cache invariant applied to the modernized layer.

The faulty decode tells a subtler story. Restarting the new token at position zero rotates both its query and its own key by the same wrong angle. Their mutual score—the final diagonal entry—therefore remains correct. Scores against older cached keys change, and softmax redistributes the whole row.

**A diagonal-only cache test would pass while the attention distribution was wrong.** The full-prefix comparisons are what establish correctness.

```python
cache_lengths = np.arange(1, 65)


def cache_bytes(layers, batch, length, kv_heads, head_width=DH, element_bytes=4):
    return 2 * layers * batch * length * kv_heads * head_width * element_bytes

local_gqa_bytes = cache_bytes(1, 1, cache_lengths, HKV)
local_mha_bytes = cache_bytes(1, 1, cache_lengths, HQ)
actual_gqa_bytes = sum(tensor.numel() * tensor.element_size() for tensor in past)
assert actual_gqa_bytes == cache_bytes(1, 1, T, HKV)

fig, axes = plt.subplots(1, 3, figsize=(13, 3.8))
ax = axes[0]
ax.plot(decode_lengths, output_errors, "o-", label="Output")
ax.plot(decode_lengths, attention_errors, "x--", label="Attention rows")
ax.set(xticks=decode_lengths, xlabel="Context length", ylabel="Maximum absolute error",
       title="Cached versus full-prefix attention")
ax.ticklabel_format(axis="y", style="sci", scilimits=(0, 0))
ax.legend(frameon=False, fontsize=8)

ax = axes[1]
ax.plot(range(T), correct_scores[0, 0, 0].detach(), "o-", color="#252525", label="Correct offset = 5")
ax.plot(range(T), reset_scores[0, 0, 0].detach(), "x--", color="#b35c44", label="Reset offset = 0")
ax.set(xticks=range(T), xlabel="Key position", ylabel="Raw score, query head 0",
       title="The diagonal survives a wrong offset")
ax.legend(frameon=False, fontsize=8)

ax = axes[2]
ax.plot(cache_lengths, local_mha_bytes / 1024, color="#999999", label="4 KV heads")
ax.plot(cache_lengths, local_gqa_bytes / 1024, color="#3568a9", label="2 KV heads")
ax.scatter([T], [actual_gqa_bytes / 1024], color="#252525", zorder=3, label="Measured at T = 6")
ax.set(xlabel="Cached positions", ylabel="K/V payload (KiB)",
       title="Compact cache grows half as fast")
ax.legend(frameon=False, fontsize=8)
show(38, "cached_decoding")

print("Actual compact K/V payload at six positions:", actual_gqa_bytes, "bytes")
print("Expanded four-head payload at six positions:", cache_bytes(1, 1, T, HQ), "bytes")
```


    
![png](08_modernizing_attention_20_0.png)
    


    Actual compact K/V payload at six positions: 768 bytes
    Expanded four-head payload at six positions: 1536 bytes


For one layer, batch size $B$, cached length $T$, KV heads $H_{kv}$, head width $d_h$, and $s$ bytes per element, keys and values occupy

$$2LBT H_{kv}d_hs\ \text{bytes}.$$

Our six-position GQA cache therefore uses $2\times1\times1\times6\times2\times8\times4=768$ bytes. Four independent KV heads would use 1,536 bytes. This is tensor payload only: allocator overhead, temporary attention scores, model weights, and Python objects are excluded.

GQA does not reduce the number of query heads or remove the $O(T)$ keys read by each new query. It reduces independent K/V storage and K/V projection work. Any wall-clock improvement depends on kernels, hardware, and memory traffic; this tiny CPU experiment does not measure a serving speedup.

## 6. What grouped parity does not prove

Two different propositions are easy to confuse:

1. **Grouped computation equals expanded computation when each expanded KV head is a copy.** We established this exactly.
2. **A trained multi-head model can merge its distinct KV heads without changing its outputs.** This does not follow.

We can test the second proposition directly. Start with a separate four-KV-head MHA layer. Form two new KV heads by averaging heads 0/1 and 2/3, while preserving Q and the output projection. This is a checkpoint conversion, not the grouped architecture trained from the start. Compare its outputs with the original MHA outputs.

As a negative control, expand our grouped layer into four exact KV copies. That conversion should preserve outputs. The contrast separates an indexing identity from a lossy model transformation.

```python
torch.manual_seed(382)
distinct_mha = ModernAttention(kv_heads=4)
collapsed_gqa = ModernAttention(kv_heads=2)
expanded_twin = ModernAttention(kv_heads=4)

with torch.no_grad():
    collapsed_gqa.q_proj.weight.copy_(distinct_mha.q_proj.weight)
    collapsed_gqa.out_proj.weight.copy_(distinct_mha.out_proj.weight)
    for source, target in ((distinct_mha.k_proj, collapsed_gqa.k_proj),
                           (distinct_mha.v_proj, collapsed_gqa.v_proj)):
        by_head = source.weight.reshape(HQ, DH, D)
        target.weight.copy_(by_head.reshape(HKV, GROUP, DH, D).mean(dim=1).reshape(HKV * DH, D))

    expanded_twin.q_proj.weight.copy_(model.q_proj.weight)
    expanded_twin.out_proj.weight.copy_(model.out_proj.weight)
    expanded_twin.k_proj.weight.copy_(model.k_proj.weight.reshape(HKV, 1, DH, D)
                                      .expand(HKV, GROUP, DH, D).reshape(HQ * DH, D))
    expanded_twin.v_proj.weight.copy_(model.v_proj.weight.reshape(HKV, 1, DH, D)
                                      .expand(HKV, GROUP, DH, D).reshape(HQ * DH, D))

mha_output = distinct_mha(x)[0]
collapsed_output = collapsed_gqa(x)[0]
expanded_output = expanded_twin(x)[0]
expanded_error = (model(x)[0] - expanded_output).abs().max().item()
collapse_error = (mha_output - collapsed_output).abs().max().item()
collapse_relative_rmse = ((mha_output - collapsed_output).square().mean().sqrt()
                          / mha_output.square().mean().sqrt()).item()
torch.testing.assert_close(model(x)[0], expanded_output, rtol=2e-5, atol=2e-6)
assert collapse_error > 1e-2
print("Exact-copy expansion maximum output error:", expanded_error)
print("Averaging distinct MHA heads maximum output error:", collapse_error)
print("Averaging distinct MHA heads relative RMSE:", collapse_relative_rmse)
print("This is an activation difference, not a measured language-quality difference.")
```

    Exact-copy expansion maximum output error: 0.0
    Averaging distinct MHA heads maximum output error: 0.5001996159553528
    Averaging distinct MHA heads relative RMSE: 0.6872476935386658
    This is an activation difference, not a measured language-quality difference.


```python
hypothetical = dict(layers=32, batch=1, length=8192, head_width=128, element_bytes=2)
hypothetical_gqa = cache_bytes(kv_heads=8, **hypothetical)
hypothetical_mha = cache_bytes(kv_heads=32, **hypothetical)
print("Hypothetical 32-layer, 8,192-token, FP16/BF16-payload cache:")
print("  32 query heads / 8 KV heads: ", hypothetical_gqa / 2**30, "GiB")
print("  32 query heads / 32 KV heads:", hypothetical_mha / 2**30, "GiB")

fig, axes = plt.subplots(1, 2, figsize=(10.5, 3.8))
ax = axes[0]
per_token_error = (mha_output - collapsed_output)[0].square().mean(-1).sqrt().detach().numpy()
ax.plot(range(T), per_token_error, "o-", color="#b35c44", label="Average distinct KV heads")
ax.axhline(expanded_error, color="#3568a9", linestyle="--", label="Exact-copy expansion, max error")
ax.set(xticks=range(T), xlabel="Token position", ylabel="Output RMSE",
       title="Sharing is exact; collapsing need not be")
ax.legend(frameon=False, fontsize=8)

ax = axes[1]
ax.bar([0, 1], [hypothetical_mha / 2**30, hypothetical_gqa / 2**30],
       color=["#999999", "#3568a9"], width=0.6)
ax.set_xticks([0, 1], ["32 KV heads", "8 KV heads"])
ax.set(ylabel="K/V payload (GiB)", title="Hypothetical 32-layer decode cache")
for xpos, value in enumerate([hypothetical_mha / 2**30, hypothetical_gqa / 2**30]):
    ax.text(xpos, value + 0.08, f"{value:g} GiB", ha="center")
ax.set_ylim(0, hypothetical_mha / 2**30 * 1.18)
show(38, "conversion_and_memory")
```

    Hypothetical 32-layer, 8,192-token, FP16/BF16-payload cache:
      32 query heads / 8 KV heads:  1.0 GiB
      32 query heads / 32 KV heads: 4.0 GiB



    
![png](08_modernizing_attention_24_1.png)
    


The exact-copy expansion preserves outputs. Averaging independently learned heads changes them substantially, so a memory ratio cannot justify that conversion on its own. The GQA paper studies converting multi-head checkpoints with additional training; our fixed-weight average deliberately omits that adaptation.

The larger cache numbers are arithmetic for a **hypothetical** 32-layer model with 8,192 cached positions, head width 128, and two-byte elements. They are not measurements from such a model. They show the consequence of the same formula at a more realistic serving shape.

Two other ceilings remain:

- RoPE supplies relative-position information inside scores. Our common-shift test does not establish reliable prediction beyond a trained context length.
- GQA trained from the start, MHA with repeated KV copies, and an MHA checkpoint collapsed into GQA are different experimental conditions. Attention parity in one condition is not a quality guarantee in another.

## 7. Save and reload the complete mechanism trace

We save the fixed attention weights and all probes that support the argument: hand rotations, common and one-sided position shifts, grouped weights, cache parity errors, wrong-offset scores, checkpoint-conversion outputs, and memory arithmetic. The final check reconstructs the module from its saved state and repeats the full forward pass.

```python
model_path = record(38, "modern_attention",
                    **{name: tensor.detach().numpy() for name, tensor in model.state_dict().items()})
rope_path = record(38, "rope_probes", positions=positions, frequencies=frequencies,
                   q_content=q_content, k_content=k_content, scores=scores,
                   common_shift_scores=common_shift_scores,
                   query_only_scores=query_only_scores,
                   far_shift_scores=far_shift_scores,
                   hand_q_original=q_original, hand_k_original=k_original,
                   hand_q_shifted=q_shifted, hand_k_shifted=k_shifted)
grouped_path = record(38, "grouped_decode", input=x.numpy(), output=output.detach().numpy(),
                      reference_output=reference_output.detach().numpy(),
                      attention_weights=weights.detach().numpy(),
                      copied_query_weights=copied_weights.detach().numpy(),
                      scores=full_scores.detach().numpy(),
                      compact_keys=cache[0].detach().numpy(),
                      compact_values=cache[1].detach().numpy(),
                      mha_parameters=mha_parameters, gqa_parameters=gqa_parameters)
cache_path = record(38, "cache_trace", decode_lengths=decode_lengths,
                    output_errors=output_errors, attention_errors=attention_errors,
                    correct_scores=correct_scores.detach().numpy(),
                    reset_scores=reset_scores.detach().numpy(),
                    correct_weights=correct_weights.detach().numpy(),
                    reset_weights=reset_weights.detach().numpy(),
                    cache_lengths=cache_lengths, local_gqa_bytes=local_gqa_bytes,
                    local_mha_bytes=local_mha_bytes,
                    actual_cache_bytes=np.array(actual_gqa_bytes))
conversion_path = record(38, "conversion_probe", mha_output=mha_output.detach().numpy(),
                         collapsed_output=collapsed_output.detach().numpy(),
                         expanded_output=expanded_output.detach().numpy(),
                         per_token_collapse_rmse=per_token_error,
                         expanded_error=np.array(expanded_error),
                         collapse_error=np.array(collapse_error),
                         collapse_relative_rmse=np.array(collapse_relative_rmse),
                         hypothetical_gqa_bytes=np.array(hypothetical_gqa),
                         hypothetical_mha_bytes=np.array(hypothetical_mha))

with np.load(model_path) as saved_weights:
    reloaded = ModernAttention()
    reloaded.load_state_dict({name: torch.from_numpy(saved_weights[name]) for name in saved_weights.files})
reloaded_output = reloaded(x)[0]
torch.testing.assert_close(reloaded_output, output)
with np.load(cache_path) as saved_cache:
    assert saved_cache["actual_cache_bytes"].item() == 768
    assert np.all(saved_cache["output_errors"] < 2e-6)
with np.load(conversion_path) as saved_conversion:
    assert saved_conversion["collapse_error"].item() > saved_conversion["expanded_error"].item()

print("Reloaded model reproduces the full attention output; saved cache and conversion checks hold.")
for entry in json.loads(Path("checkpoints/lab38/manifest.json").read_text()):
    print(f"{entry['name']:20s} arrays={len(entry['arrays']):2d} metrics={entry['metrics']}")
```

    Reloaded model reproduces the full attention output; saved cache and conversion checks hold.
    modern_attention     arrays= 5 metrics={}
    rope_probes          arrays=12 metrics={}
    grouped_decode       arrays=10 metrics={}
    cache_trace          arrays=11 metrics={}
    conversion_probe     arrays= 9 metrics={}


## 8. What the modernized interface established

**RoPE moves relative position into the query–key dot product.** A common absolute shift left every score unchanged because the rotations canceled down to $n-m$. Multiple coordinate pairs supplied multiple angular rates. Rotating Q and K—not V—was sufficient to change attention selection while leaving mixed content unrotated.

**GQA changes how many K/V histories exist, not how many query rows are computed.** Four query heads attended through two compact KV heads. Explicitly expanding identical KV copies reproduced grouped attention. Distinct queries still produced distinct distributions over their shared history.

**The cache invariant survived both modifications only with the right position and grouping.** Every cached output and attention row matched full-prefix computation within floating-point tolerance, and old compact rows remained unchanged. Restarting a decode token at position zero corrupted prefix scores while preserving its self-score, exposing a test that would have missed the bug.

**The storage reduction is exact; broader claims are not.** Our local cache used 768 rather than 1,536 bytes. GQA reduced K and V projection sizes, but this lab did not benchmark a serving kernel or compare trained language quality. Averaging distinct MHA heads changed outputs, and RoPE score identities did not demonstrate long-context extrapolation.

The attention layer now has relative positions and a compact cache, but its input normalization and feedforward network still come from the older GPT block. [Lab 3.9](/posts/ml/labs/2026-11-24-lab-3-9-modern-decoder-block/) asks what changes when LayerNorm becomes RMSNorm and the gated MLP becomes SwiGLU, then assembles those pieces with RoPE and GQA into a modern decoder block.

**Reading:**
1. Our [rotary-position note](/posts/ml/2026-11-30-13-rotary-positions/) — the coordinate-pair derivation and cache-position connection.
2. Our [grouped-query note](/posts/ml/2026-11-30-14-grouped-query-attention/) — projection widths, head mapping, and cache arithmetic.
3. Su et al., [*RoFormer: Enhanced Transformer with Rotary Position Embedding*](https://arxiv.org/abs/2104.09864) — the rotary formulation and its original evaluation.
4. Ainslie et al., [*GQA: Training Generalized Multi-Query Transformer Models from Existing Multi-Head Attention Checkpoints*](https://arxiv.org/abs/2305.13245) — grouped-query training and checkpoint uptraining.

---

### Reproduce

```bash
cd labs/ml/llm-internals
../mnist-internals/.venv/bin/python -m nbconvert --to notebook --execute --inplace \
    --ExecutePreprocessor.kernel_name=python3 \
    --ExecutePreprocessor.timeout=300 08_modernizing_attention.ipynb
```

Artifacts: `figures/lab38/` contains rotation and position probes, grouped attention rows, cached-decoding checks, and conversion/memory comparisons. `checkpoints/lab38/` contains `modern_attention.npz`, `rope_probes.npz`, `grouped_decode.npz`, `cache_trace.npz`, `conversion_probe.npz`, and `manifest.json`.
