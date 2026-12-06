---
title:  "Lab 3.2: What Does a Second Attention Head Add to a Tiny Decoder?"
date:   2026-11-24T00:00:00+05:30
categories: ["ml"]
tags: ["ml","lab","attention","transformer","llm"]
aliases: ["/posts/ml/labs/2026-11-24-lab-3-6-multi-head-attention/"]
---

# Lab 3.2: What Does a Second Attention Head Add to a Tiny Decoder?

**LLM internals series.** [Lab 3.1](/posts/ml/labs/2026-11-24-lab-3-1-one-head-content-lookup/) taught one attention head to retrieve a digit from the pair whose color matched its query. The requested pair received almost all the weight, and holding that routing fixed while replacing the values changed the answer. We established a content-addressed read, not merely a persuasive heatmap.

That microworld removed two difficulties that language cannot avoid. **Order did not matter**, and only the final position made a prediction. In a language model, every position asks for the next token. The current character is already informative: after `M`, some characters are much more likely than others. If attention cannot improve on that simple count-based prediction, the extra machinery has not earned its place.

```text
Count bigram

current character ─→ one stored row of next-character counts
                     the rest of the prompt is invisible


One-head decoder

R ─→ O ─→ M        token + position vectors
     ↓     ↓
     one causal attention map: where should each query read?
     one set of mixed values:  what should each query receive?
                     ↓
          next-character scores at every position


Two-head decoder

the same 48 features, split into two 24-feature attention jobs

query ─┬─ head 1: 24-dim Q, K, V ─→ 6×6 causal map ─┐
       │                                           ├─ join ─→ output projection
       └─ head 2: 24-dim Q, K, V ─→ 6×6 causal map ─┘
```

This lab asks two connected questions. **Can direct reads from earlier characters improve next-character prediction on held-out Shakespeare? And if we split one attention operation into two, do the heads learn to use the context differently?**

The second claim could easily fail. Two heads might learn nearly identical maps. Either decoder might lose to the bigram. A lower loss from the two-head model would not, by itself, prove that specialization caused the improvement. We will keep those possibilities visible.

1. Turn the Tiny Shakespeare corpus into next-character predictions and fit a smoothed count-bigram baseline.
2. Put causal attention inside one residual decoder block and verify that editing the future cannot change earlier logits.
3. Derive multi-head attention as several head-wise softmaxes, then check the packed implementation against an explicit loop.
4. Train one-head and two-head decoders with identical initial parameters and identical training windows.
5. Compare their predictions on prompts ending in the same character, inspect head-wise routing, and remove each head as an intervention.
6. Save both models and the measured traces, including the parts of the story that remain unresolved.

## 0. Setup

We will stay on CPU with one PyTorch thread. These models contain fewer than 27,000 parameters, so moving work to the M3 Pro's MPS device would add complexity without helping the investigation. One thread also makes the paired training run easier to reproduce. Figures go to `figures/lab32/`; weights and measurements go to `checkpoints/lab32/`.

The corpus is the same Tiny Shakespeare file used in [Lab 2.2](/posts/ml/labs/2026-10-27-lab-2-2-language-model-without-attention/). If it is absent, the next cell downloads the public file. We reserve the final tenth of the text **before** drawing any windows, so no training window can cross into the held-out text.

```python
from copy import deepcopy
import math
from pathlib import Path
import sys
import time
from urllib.request import urlopen

import matplotlib.pyplot as plt
import numpy as np
import torch
from IPython.display import Image, display
from torch import nn
from torch.nn import functional as F

%matplotlib inline
plt.rcParams["figure.dpi"] = 110

sys.path.insert(0, str(Path("../lm-internals").resolve()))
from lm_lab import load_ckpt, manifest, save_ckpt

SEED = 32
T, D = 32, 48
STEPS, BATCH_SIZE = 600, 48
DEVICE = torch.device("cpu")
torch.manual_seed(SEED)
torch.set_num_threads(1)

CKPT = Path("checkpoints/lab32")
FIGS = Path("figures/lab32")
CKPT.mkdir(parents=True, exist_ok=True)
FIGS.mkdir(parents=True, exist_ok=True)


def show_figure(fig, name):
    path = FIGS / f"{name}.png"
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    display(Image(filename=str(path)))


path = Path("../lm-internals/data/tiny-shakespeare.txt")
if not path.exists():
    url = "https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt"
    with urlopen(url, timeout=60) as response:
        text = response.read().decode("utf-8")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
text = path.read_text(encoding="utf-8")

cut = 9 * len(text) // 10
alphabet = sorted(set(text[:cut]))
index = {ch: i for i, ch in enumerate(alphabet)}
ids = torch.tensor([index[ch] for ch in text])
train, test = ids[:cut], ids[cut:]
V = len(alphabet)

print(f"PyTorch {torch.__version__} | device {DEVICE} | seed {SEED}")
print(f"Corpus {len(text):,} characters | train {len(train):,} | test {len(test):,}")
print(f"Vocabulary V={V} | context T={T} | residual width D={D}")
print("Alphabet:", repr("".join(alphabet)))
```

    PyTorch 2.9.1 | device cpu | seed 32
    Corpus 1,115,394 characters | train 1,003,854 | test 111,540
    Vocabulary V=65 | context T=32 | residual width D=48
    Alphabet: "\n !$&',-.3:;?ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz"


## 1. Every position becomes a prediction

Take the five-character snippet `ROMEO`. One training example has input `ROME` and target `OMEO`. At the row containing `M`, the target is `E`; at the row containing `R`, the target is `O`. Shifting the target one place to the left turns one short sequence into four predictions.

```text
input       R       O       M       E
target      O       M       E       O
visible     R       R O     R O M   R O M E
            └─ every row contributes one next-character loss
```

**Teacher forcing** means we supply the real preceding characters at every row rather than feeding the model its own predictions. The causal mask prevents a row from reading the target or any later character, so all rows can be trained in one forward pass without leaking the future.

A window of length $T$ therefore produces a $T\times V$ matrix of logits and $T$ targets. The loss is the mean cross-entropy over all batch elements and positions.

```python
def windows(stream, starts):
    chunk = stream[starts[:, None] + torch.arange(T + 1)]
    return chunk[:, :-1], chunk[:, 1:]


for end in range(1, len("ROMEO")):
    print(f"input {repr('ROMEO'[:end]):8s} → target {repr('ROMEO'[end])}")

example_starts = torch.tensor([0, 100, 200])
example_x, example_y = windows(train, example_starts)
print("\nBatched input:", tuple(example_x.shape), "| targets:", tuple(example_y.shape))
print("First input: ", repr("".join(alphabet[i] for i in example_x[0, :20])))
print("First target:", repr("".join(alphabet[i] for i in example_y[0, :20])))
```

    input 'R'      → target 'O'
    input 'RO'     → target 'M'
    input 'ROM'    → target 'E'
    input 'ROME'   → target 'O'

    Batched input: (3, 32) | targets: (3, 32)
    First input:  'First Citizen:\nBefor'
    First target: 'irst Citizen:\nBefore'


### A baseline that cannot see the earlier context

A **bigram model** conditions only on the current character. For current character $i$ and next character $j$, count the adjacent training pairs $N_{ij}$. Adding one to every count gives

$$P_{\text{bigram}}(j\mid i)=\frac{N_{ij}+1}{\sum_{k=1}^{V}N_{ik}+V}.$$

This is additive smoothing. It ensures that an unseen transition still has finite negative log probability. We evaluate mean $-\log p(\text{observed next character})$, in **nats per character**, on 256 fixed held-out windows. Every model sees the same 8,192 targets. Lower is better; a uniform distribution would score $\log V$.

```python
counts = torch.bincount(train[:-1] * V + train[1:], minlength=V * V).reshape(V, V) + 1
bigram = counts / counts.sum(dim=1, keepdim=True)
eval_starts = torch.linspace(0, len(test) - T - 1, 256).long()
test_x, test_y = windows(test, eval_starts)
bigram_loss = -bigram[test_x, test_y].log().mean().item()
uniform_loss = math.log(V)


def leaders(probabilities, count=5):
    values, indices = probabilities.topk(count)
    return [(repr(alphabet[int(i)]), round(float(p), 4))
            for p, i in zip(values, indices)]


m = index["M"]
print(f"Evaluation targets: {test_y.numel():,}")
print(f"Uniform loss: {uniform_loss:.6f} nats/character")
print(f"Smoothed count-bigram loss: {bigram_loss:.6f} nats/character")
print("Most likely characters after M:", leaders(bigram[m]))
print("Total pair counts after M, including smoothing:", int(counts[m].sum()))
```

    Evaluation targets: 8,192
    Uniform loss: 4.174387 nats/character
    Smoothed count-bigram loss: 2.480740 nats/character
    Most likely characters after M: [("'E'", 0.1687), ("'a'", 0.166), ("'y'", 0.1556), ("'I'", 0.0925), ("'o'", 0.0687)]
    Total pair counts after M, including smoothing: 2680


The bigram is a real baseline trained on every adjacent pair in the training split, not an untrained straw model. But it must return exactly the same distribution after `ROM` and ` AM` because both prompts end in `M`. That is the limitation our decoder can test directly.

## 2. Put one causal head inside a decoder block

Attention is only one component. Each position begins with a learned **token embedding** plus a learned **position embedding**. The first tells the block which character is present; the second distinguishes the same character at different window positions. Unlike Lab 3.1's position-free lookup, this model can represent order explicitly.

The block uses the now-standard **pre-norm residual** arrangement:

$$x\leftarrow x+\operatorname{Attention}(\operatorname{LN}_1(x)),\qquad
x\leftarrow x+\operatorname{MLP}(\operatorname{LN}_2(x)).$$

Layer normalization rescales each position's features before an update. The residual addition carries the original vector forward alongside that update. Attention mixes information **across positions**; the two-layer feedforward network then transforms each position independently with shared weights. A final normalization and linear readout produce one score per vocabulary character at every position.

```text
token ID ─→ token embedding ─┐
position ─→ position embedding ┴─→ x ────────────────╮
                                                      ├─ + ─→ x′ ─────────────╮
x ─→ LayerNorm ─→ causal attention ─→ projection ─────╯                       │
                                                                              ├─ + ─→ logits
x′ ─→ LayerNorm ─→ GELU feedforward network ──────────────────────────────────╯
```

The implementation below allows more than one head, but the one-head case must reduce to the operation we already understand. `attention` returns its weights as well as its projected update so that later interventions use the actual forward path rather than a separate visualization-only implementation.

```python
class TinyDecoder(nn.Module):
    def __init__(self, vocab_size, context_length, width, heads=1):
        super().__init__()
        assert width % heads == 0
        self.heads = heads
        self.token = nn.Embedding(vocab_size, width)
        self.position = nn.Embedding(context_length, width)
        self.norm1 = nn.LayerNorm(width)
        self.qkv = nn.Linear(width, 3 * width)
        self.attn_out = nn.Linear(width, width)
        self.norm2 = nn.LayerNorm(width)
        self.ff = nn.Sequential(
            nn.Linear(width, 2 * width), nn.GELU(), nn.Linear(2 * width, width))
        self.readout = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, vocab_size))

    def attention(self, x, ablate_head=None):
        batch, length, width = x.shape
        q, k, v = (
            t.reshape(batch, length, self.heads, width // self.heads).transpose(1, 2)
            for t in self.qkv(x).chunk(3, dim=-1))
        scores = q @ k.transpose(-1, -2) / math.sqrt(q.size(-1))
        future = torch.ones(length, length, dtype=torch.bool, device=x.device).triu(1)
        weights = scores.masked_fill(future, -torch.inf).softmax(dim=-1)
        mixed = weights @ v
        if ablate_head is not None:
            mixed = mixed.clone()
            mixed[:, ablate_head] = 0
        joined = mixed.transpose(1, 2).reshape(batch, length, width)
        return self.attn_out(joined), weights

    def forward(self, tokens, return_attention=False, ablate_head=None):
        length = tokens.size(1)
        x = self.token(tokens) + self.position(torch.arange(length, device=tokens.device))
        update, weights = self.attention(self.norm1(x), ablate_head)
        x = x + update
        x = x + self.ff(self.norm2(x))
        logits = self.readout(x)
        return (logits, weights) if return_attention else logits


def loss_on(model, inputs=test_x, labels=test_y, ablate_head=None):
    logits = model(inputs, ablate_head=ablate_head)
    return F.cross_entropy(logits.reshape(-1, V), labels.reshape(-1))


torch.manual_seed(SEED)
one_head = TinyDecoder(V, T, D, heads=1)
initial_state = deepcopy(one_head.state_dict())
parameter_count = sum(p.numel() for p in one_head.parameters())
print("Trainable parameters:", f"{parameter_count:,}")
print("Untrained held-out loss:", round(loss_on(one_head).item(), 6))
```

    Trainable parameters: 26,897
    Untrained held-out loss: 4.344054


Before training, change only the last input character in `ROME`. If the causal mask is correct, the first three rows of logits must remain bitwise unchanged. Only the last row may react. This is the same prefix-invariance property from Lab 3.1, now required at every position and through the complete residual block.

```python
probe = torch.tensor([[index[c] for c in "ROME"]])
edited = probe.clone()
edited[0, -1] = index["A"]
with torch.no_grad():
    original_logits, original_weights = one_head(probe, return_attention=True)
    edited_logits = one_head(edited)

torch.testing.assert_close(original_logits[:, :-1], edited_logits[:, :-1], rtol=0, atol=0)
assert not torch.equal(original_logits[:, -1], edited_logits[:, -1])
assert torch.count_nonzero(original_weights.triu(1)) == 0
print("Input", tuple(probe.shape), "→ logits", tuple(original_logits.shape))
print("Attention weights:", tuple(original_weights.shape))
print("Exact change in earlier rows:", (original_logits[:, :-1] - edited_logits[:, :-1]).abs().max().item())
print("Change in final row:", (original_logits[:, -1] - edited_logits[:, -1]).abs().max().item())
```

    Input (1, 4) → logits (1, 4, 65)
    Attention weights: (1, 1, 4, 4)
    Exact change in earlier rows: 0.0
    Change in final row: 1.2534765005111694


The causal test rules out future leakage, but it does not show that earlier context helps. For that we need training and the bigram comparison.

## 3. A second head means a second routing decision

Multi-head attention does **not** concatenate two full-width attention modules. Keep the residual width $D=48$ and use $H=2$ heads. Each head receives $d_h=D/H=24$ query, key, and value features. For head $h$,

$$A^{(h)}=\operatorname{softmax}\!\left(
\operatorname{Mask}\!\left(\frac{Q^{(h)}K^{(h)\top}}{\sqrt{d_h}}\right)\right),
\qquad Y^{(h)}=A^{(h)}V^{(h)}.$$

The head outputs are concatenated back to width 48 and passed through one output projection:

$$\operatorname{MHA}(x)=W_O\,[Y^{(1)}\,;\,Y^{(2)}].$$

The crucial operation is not the reshape. It is that **each head has its own $T\times T$ softmax**. One head could put most of its weight on the previous character while another reads an earlier one. Neither head is forced to specialize, however; both could learn the same map.

```text
packed Q, K, V:  (batch, length, 48) for each of Q, K, V
                         │ reshape and transpose
                         ▼
                  (batch, 2, length, 24)
                         │
                         ├─ head 1 scores: (batch, length, length)
                         └─ head 2 scores: (batch, length, length)
                         │
                  two independent masked softmaxes
                         │
mixed values:     (batch, 2, length, 24)
                         │ transpose and join
                         ▼
                  (batch, length, 48) ─→ output projection
```

For a controlled comparison, reset the random seed before constructing each model. Every parameter tensor has the same shape and receives the same initial values. The models differ only in how those values are used. Note the distinction: **identical parameters do not imply identical initial functions**, because one model performs one softmax over 48-dimensional products and the other performs two softmaxes over 24-dimensional products.

```python
torch.manual_seed(SEED)
two_head = TinyDecoder(V, T, D, heads=2)

for name, value in one_head.state_dict().items():
    torch.testing.assert_close(value, two_head.state_dict()[name], rtol=0, atol=0)
assert sum(p.numel() for p in two_head.parameters()) == parameter_count

with torch.no_grad():
    initial_one_loss = loss_on(one_head).item()
    initial_two_loss = loss_on(two_head).item()
print("Initial parameters are identical:", len(one_head.state_dict()), "tensors checked")
print("Parameter counts:", parameter_count, "in both models")
print(f"Initial held-out losses: one head {initial_one_loss:.6f} | two heads {initial_two_loss:.6f}")
```

    Initial parameters are identical: 18 tensors checked
    Parameter counts: 26897 in both models
    Initial held-out losses: one head 4.344054 | two heads 4.343709


### Check the packed arithmetic against an explicit loop

Reshaping and transposing are easy to get subtly wrong. A wrong head axis could mix features from different heads or apply a mask to the wrong dimension. We will therefore compute the two heads in a plain loop from the same `qkv` projection, concatenate their outputs, and require the result to match the packed forward path.

Use `ROMEO:` as a six-position probe. The loop has no separate weights: it slices exactly the tensors used by the model. Any discrepancy is therefore an implementation error, not a training difference.

```python
head_probe = torch.tensor([[index[c] for c in "ROMEO:"]])
with torch.no_grad():
    x = two_head.token(head_probe) + two_head.position(torch.arange(head_probe.size(1)))
    normalized = two_head.norm1(x)
    q, k, v = two_head.qkv(normalized).chunk(3, dim=-1)
    loop_maps, loop_parts = [], []
    head_width = D // 2
    for h in range(2):
        features = slice(h * head_width, (h + 1) * head_width)
        qh, kh, vh = q[..., features], k[..., features], v[..., features]
        scores = qh @ kh.transpose(-1, -2) / math.sqrt(head_width)
        future = torch.ones(head_probe.size(1), head_probe.size(1), dtype=torch.bool).triu(1)
        weights = scores.masked_fill(future, -torch.inf).softmax(dim=-1)
        loop_maps.append(weights)
        loop_parts.append(weights @ vh)
    loop_update = two_head.attn_out(torch.cat(loop_parts, dim=-1))
    packed_update, packed_maps = two_head.attention(normalized)

torch.testing.assert_close(loop_update, packed_update)
torch.testing.assert_close(torch.stack(loop_maps, dim=1), packed_maps)
assert torch.count_nonzero(packed_maps.triu(1)) == 0
print("Packed Q shape:", tuple(q.shape))
print("One loop-head Q shape:", tuple(qh.shape))
print("Packed attention maps:", tuple(packed_maps.shape))
print("Packed output update:", tuple(packed_update.shape))
print("Maximum loop-versus-packed output error:", (loop_update - packed_update).abs().max().item())
```

    Packed Q shape: (1, 6, 48)
    One loop-head Q shape: (1, 6, 24)
    Packed attention maps: (1, 2, 6, 6)
    Packed output update: (1, 6, 48)
    Maximum loop-versus-packed output error: 0.0


This establishes that packing preserves the intended arithmetic. It does not establish that two heads are useful. In fact, at initialization the held-out losses are almost identical. The empirical question starts now.

## 4. Train the two decoders under the same schedule

We will change one main variable: the number of head-wise softmaxes. Both models start with identical parameter values, use AdamW with learning rate $0.003$, and see the same 600 pre-generated batches of 48 windows. There is no dropout or other per-example randomness. Held-out loss is measured every 50 updates on the same fixed windows used by the bigram.

For the two-head model, we also record how much attention each head assigns to several **lags**: the current position (lag 0), the previous character (lag 1), two characters back, and so on. For a query at position $i$, a key at position $j$ has lag $i-j$. These measurements describe routing; they do not yet tell us what information the values carry.

The one-head schedule deliberately matches the original tiny-decoder lab. As a result, its final checkpoint remains compatible with the saved decoding and cache experiments that follow this lab.

```python
LAG_LABELS = ["0 (self)", "1", "2", "3", "4–7", "8–31"]
positions = torch.arange(T)
lags = positions[:, None] - positions[None, :]
lag_masks = [lags == 0, lags == 1, lags == 2, lags == 3,
             (lags >= 4) & (lags <= 7), lags >= 8]


@torch.no_grad()
def routing_stats(model, inputs):
    _, maps = model(inputs, return_attention=True)
    mass = torch.stack([
        maps[:, :, mask].sum(dim=(0, 2)) / (inputs.size(0) * inputs.size(1))
        for mask in lag_masks], dim=1)
    entropy = -(maps * maps.clamp_min(1e-12).log()).sum(dim=-1)
    normalizer = torch.arange(2, T + 1).log()[None, None, :]
    normalized_entropy = (entropy[:, :, 1:] / normalizer).mean(dim=(0, 2))
    if model.heads == 2:
        map_tv = 0.5 * (maps[:, 0] - maps[:, 1]).abs().sum(dim=-1).mean()
    else:
        map_tv = torch.tensor(float("nan"))
    return mass, normalized_entropy, map_tv


batch_starts = torch.randint(len(train) - T, (STEPS, BATCH_SIZE))
eval_steps = list(range(0, STEPS + 1, 50))
history = {"one": [], "two": []}
routing_mass, routing_entropy, routing_tv = [], [], []
optimizers = [torch.optim.AdamW(model.parameters(), lr=0.003)
              for model in (one_head, two_head)]
start_time = time.perf_counter()

for step in range(STEPS + 1):
    if step % 50 == 0:
        one_head.eval()
        two_head.eval()
        with torch.no_grad():
            history["one"].append(loss_on(one_head).item())
            history["two"].append(loss_on(two_head).item())
            mass, entropy, map_tv = routing_stats(two_head, test_x[:128])
        routing_mass.append(mass.numpy())
        routing_entropy.append(entropy.numpy())
        routing_tv.append(map_tv.item())
        print(f"step {step:3d} | one head {history['one'][-1]:.6f} | "
              f"two heads {history['two'][-1]:.6f}")
    if step == STEPS:
        break
    one_head.train()
    two_head.train()
    x, y = windows(train, batch_starts[step])
    for model, optimizer in zip((one_head, two_head), optimizers):
        optimizer.zero_grad()
        loss_on(model, x, y).backward()
        optimizer.step()

elapsed = time.perf_counter() - start_time
routing_mass = np.stack(routing_mass)
routing_entropy = np.stack(routing_entropy)
routing_tv = np.array(routing_tv)
print(f"Paired training time: {elapsed:.2f} seconds")
```

    step   0 | one head 4.344054 | two heads 4.343709


    step  50 | one head 2.791854 | two heads 2.792503


    step 100 | one head 2.567011 | two heads 2.575152


    step 150 | one head 2.441163 | two heads 2.458021


    step 200 | one head 2.368434 | two heads 2.370877


    step 250 | one head 2.318695 | two heads 2.316056


    step 300 | one head 2.283058 | two heads 2.274344


    step 350 | one head 2.253788 | two heads 2.237257


    step 400 | one head 2.222996 | two heads 2.204057


    step 450 | one head 2.206668 | two heads 2.184298


    step 500 | one head 2.193996 | two heads 2.163329


    step 550 | one head 2.184071 | two heads 2.148464


    step 600 | one head 2.173939 | two heads 2.129031
    Paired training time: 5.01 seconds


The first few evaluation points matter. If two heads were automatically better, the two-head curve would need to dominate from the beginning. Instead, we should look for when the gap appears and whether the routing measurements change over the same run. That temporal pattern can suggest a hypothesis, though it cannot by itself establish causation.

```python
fig, axes = plt.subplots(1, 2, figsize=(11, 3.8), layout="constrained")
ax = axes[0]
ax.plot(eval_steps, history["one"], marker="o", label="One head", color="#3568a9")
ax.plot(eval_steps, history["two"], marker="o", label="Two heads", color="#b35c44")
ax.axhline(bigram_loss, color="#444444", linestyle="--", label="Count bigram")
ax.set(xlabel="Training updates", ylabel="Held-out nats per character",
       title="Prediction loss on the same 8,192 targets", ylim=(2.0, 4.45))
ax.legend(frameon=False)

ax = axes[1]
ax.plot(eval_steps, routing_mass[:, 0, 1], marker="o", color="#3568a9",
        label="Head 1 → previous character")
ax.plot(eval_steps, routing_mass[:, 1, 2], marker="o", color="#b35c44",
        label="Head 2 → two characters back")
ax.set(xlabel="Training updates", ylabel="Mean attention mass",
       title="Two routing preferences emerge", ylim=(0, 0.9))
ax.legend(frameon=False)
show_figure(fig, "training_comparison")

final_one = history["one"][-1]
final_two = history["two"][-1]
print(f"Bigram:   {bigram_loss:.6f} nats/character")
print(f"One head: {final_one:.6f} | improvement over bigram {bigram_loss - final_one:.6f}")
print(f"Two heads:{final_two:.6f} | improvement over bigram {bigram_loss - final_two:.6f}")
print(f"Additional two-head improvement: {final_one - final_two:.6f} nats/character")
```



![png](02_tiny_decoder_21_0.png)



    Bigram:   2.480740 nats/character
    One head: 2.173939 | improvement over bigram 0.306800
    Two heads:2.129031 | improvement over bigram 0.351709
    Additional two-head improvement: 0.044909 nats/character


Both decoders beat the count bigram, so earlier context does help on unseen text. The two-head model eventually achieves the lowest loss, but the additional gain is modest: about **0.045 nats per character** in this run. Early in training it is sometimes slightly worse than the one-head model. The benefit is not an immediate consequence of having two head labels.

The right panel offers a more interesting clue. Head 1 gradually concentrates on lag 1, while Head 2 increasingly uses lag 2. The loss gap appears during the same period. This is consistent with useful division of labor, but it is still a correlation from one training trace. We need prompt-level and intervention evidence before deciding how much of that story to believe.

## 5. Give both models the same final character

Return to `ROM` and ` AM`. A bigram sees only `M`, so its two distributions must be identical. A causal decoder can also read the earlier characters. If its distributions differ, the extra context has changed the computation rather than merely changing a metric averaged over thousands of positions.

We will inspect probabilities but not sample a continuation yet. Sampling introduces a second question—how to turn a distribution into a sequence—and that deserves its own lab.

```python
PROMPTS = ("ROM", " AM")
prompt_probabilities = []
with torch.no_grad():
    for prompt in PROMPTS:
        context = torch.tensor([index[c] for c in prompt])
        distributions = [bigram[context[-1]]]
        distributions += [model(context[None])[0, -1].softmax(dim=-1)
                          for model in (one_head, two_head)]
        prompt_probabilities.append(torch.stack(distributions))
        print("Prompt:", repr(prompt))
        for name, probabilities in zip(("Bigram", "One head", "Two heads"), distributions):
            print(f"  {name:9s}", leaders(probabilities))

prompt_probabilities = torch.stack(prompt_probabilities)
torch.testing.assert_close(prompt_probabilities[0, 0], prompt_probabilities[1, 0], rtol=0, atol=0)
assert not torch.allclose(prompt_probabilities[0, 1], prompt_probabilities[1, 1])
assert not torch.allclose(prompt_probabilities[0, 2], prompt_probabilities[1, 2])
print("\nBigram distributions are exactly equal; both decoders use the earlier context.")
```

    Prompt: 'ROM'
      Bigram    [("'E'", 0.1687), ("'a'", 0.166), ("'y'", 0.1556), ("'I'", 0.0925), ("'o'", 0.0687)]
      One head  [("'E'", 0.6191), ("'I'", 0.2238), ("':'", 0.0573), ("'A'", 0.0342), ("'O'", 0.0124)]
      Two heads [("'E'", 0.5266), ("'I'", 0.2328), ("':'", 0.0845), ("'A'", 0.0652), ("'U'", 0.0177)]
    Prompt: ' AM'
      Bigram    [("'E'", 0.1687), ("'a'", 0.166), ("'y'", 0.1556), ("'I'", 0.0925), ("'o'", 0.0687)]
      One head  [("'E'", 0.4015), ("'I'", 0.3078), ("':'", 0.132), ("'A'", 0.0454), ("'y'", 0.0162)]
      Two heads [("'I'", 0.3951), ("'E'", 0.3767), ("'A'", 0.0498), ("':'", 0.0395), ("'O'", 0.0233)]

    Bigram distributions are exactly equal; both decoders use the earlier context.


The one-head model assigns most probability to `E` after `ROM`, but after ` AM` it shifts substantial mass toward `I` and `:`. The two-head model makes a different contextual read and puts `I` slightly ahead of `E` after ` AM`. These are empirical predictions from this tiny model, not claims about what English requires.

This test establishes that context matters. It does not tell us which head read which position. For that, open the two-head attention maps.

## 6. Inspect the two routing maps

The left heatmap below belongs to Head 1 and the right to Head 2. A row is one query position; a column is a visible key position. The white upper triangle is the masked future. Each row sums to one within a head, not across heads.

Use the maps to form a hypothesis, not to finish the investigation. One six-character prompt cannot establish a general head role, and a bright cell says where information was mixed without identifying what the value vectors represented.

```python
with torch.no_grad():
    _, prompt_maps = two_head(head_probe, return_attention=True)
prompt_maps = prompt_maps[0]
labels = list("ROMEO:")

fig, axes = plt.subplots(1, 2, figsize=(9, 4.1), layout="constrained")
for h, ax in enumerate(axes):
    image = ax.imshow(prompt_maps[h].numpy(), vmin=0, vmax=1, cmap="Blues")
    ax.set_xticks(range(len(labels)), labels)
    ax.set_yticks(range(len(labels)), labels)
    ax.set(xlabel="Key position", ylabel="Query position", title=f"Head {h + 1}")
    for i in range(len(labels)):
        for j in range(i + 1, len(labels)):
            ax.add_patch(plt.Rectangle((j - 0.5, i - 0.5), 1, 1,
                                       facecolor="white", edgecolor="none"))
    for i in range(len(labels)):
        for j in range(i + 1):
            value = prompt_maps[h, i, j].item()
            if value >= 0.01:
                ax.text(j, i, f"{value:.2f}", ha="center", va="center",
                        fontsize=7, color="white" if value > 0.55 else "#1d2d3a")
fig.colorbar(image, ax=axes, shrink=0.85, label="Attention weight")
show_figure(fig, "attention_maps")

for h in range(2):
    print(f"Head {h + 1}, final query ':':")
    for label, weight in zip(labels, prompt_maps[h, -1]):
        print(f"  {label!r}: {weight.item():.4f}")
```



![png](02_tiny_decoder_27_0.png)



    Head 1, final query ':':
      'R': 0.0230
      'O': 0.0259
      'M': 0.0296
      'E': 0.1045
      'O': 0.8028
      ':': 0.0141
    Head 2, final query ':':
      'R': 0.0814
      'O': 0.0695
      'M': 0.5814
      'E': 0.1350
      'O': 0.1089
      ':': 0.0239


The maps show visibly different routing on this prompt. To see whether the difference survives beyond a convenient example, return to the 128 held-out windows measured during training. The lag masses sum to one for each head across all six buckets. We also compute entropy normalized by $\log(\text{number of visible positions})$, excluding the first row where only one choice exists. Lower normalized entropy means more concentrated routing; it does not mean more useful routing by definition.

Finally, compare the two maps with mean total-variation distance,

$$\operatorname{TV}(A^{(1)},A^{(2)})=\frac12\sum_j|A^{(1)}_{ij}-A^{(2)}_{ij}|,$$

averaged over queries and windows. Zero would mean identical maps; one is the maximum for disjoint supports.

```python
initial_mass = torch.from_numpy(routing_mass[0])
final_mass = torch.from_numpy(routing_mass[-1])
initial_entropy = torch.from_numpy(routing_entropy[0])
final_entropy = torch.from_numpy(routing_entropy[-1])

print("Final mean attention mass by lag")
print("Head      " + " ".join(f"{label:>10s}" for label in LAG_LABELS))
for h in range(2):
    print(f"Head {h + 1}   " + " ".join(f"{value:10.4f}" for value in final_mass[h]))
print("\nNormalized routing entropy, initial → trained")
for h in range(2):
    print(f"Head {h + 1}: {initial_entropy[h]:.4f} → {final_entropy[h]:.4f}")
print(f"Between-head map TV distance: {routing_tv[0]:.4f} → {routing_tv[-1]:.4f}")
np.testing.assert_allclose(final_mass.sum(dim=1), torch.ones(2), atol=1e-6)
```

    Final mean attention mass by lag
    Head        0 (self)          1          2          3        4–7       8–31
    Head 1       0.0624     0.8570     0.0131     0.0143     0.0249     0.0283
    Head 2       0.0952     0.2254     0.4218     0.1001     0.0841     0.0734

    Normalized routing entropy, initial → trained
    Head 1: 0.9812 → 0.1672
    Head 2: 0.9849 → 0.5421
    Between-head map TV distance: 0.1590 → 0.6847


The aggregate measurements are much stronger than the single heatmap. In this trained run, Head 1 places roughly **86%** of its average mass on the previous character. Head 2 is less concentrated: about **42%** on the character two positions back and **23%** on the previous character. Their map distance grows substantially from initialization. “Previous character” and “two characters back” are therefore fair descriptions of their **routing preferences**.

They are not complete functional labels. We have not decoded either head's values into human-readable features, and attention can participate in a computation without being the sole cause of the final prediction. The next intervention asks whether the rest of the model actually relies on these different reads.

### Remove one head from the value mixture

For a lesion, set one head's mixed-value output to zero **before** the output projection. Leave its queries, keys, attention weights, and the other head untouched. Then measure held-out loss. This is an off-distribution intervention—the remaining network was not trained with the head missing—but a large loss increase would at least show reliance on the removed pathway.

We will also follow the feature delta through the output projection. Head 1 owns only the first 24 coordinates of the concatenated intermediate vector. If removing it changed only those coordinates, the heads would remain neatly separated. A dense output projection has no reason to respect that boundary.

```python
with torch.no_grad():
    lesion_losses = torch.tensor([
        loss_on(two_head).item(),
        loss_on(two_head, ablate_head=0).item(),
        loss_on(two_head, ablate_head=1).item(),
        loss_on(two_head, ablate_head=[0, 1]).item(),
    ])
    normalized_probe = two_head.norm1(
        two_head.token(head_probe) + two_head.position(torch.arange(head_probe.size(1))))
    full_update, _ = two_head.attention(normalized_probe)
    without_head_1, _ = two_head.attention(normalized_probe, ablate_head=0)
    feature_delta = (full_update - without_head_1)[0, -1]

lesion_names = ["Full model", "Without Head 1", "Without Head 2", "Without both"]
for name, value in zip(lesion_names, lesion_losses):
    print(f"{name:16s} {value:.6f} nats/character")
print("Head-1 lesion delta, norm in first 24 output features: ", feature_delta[:D // 2].norm().item())
print("Head-1 lesion delta, norm in final 24 output features:", feature_delta[D // 2:].norm().item())
assert feature_delta[D // 2:].count_nonzero() > 0

fig, axes = plt.subplots(1, 3, figsize=(12, 3.7), layout="constrained")
x_locations = np.arange(len(LAG_LABELS))
for h, ax in enumerate(axes[:2]):
    ax.bar(x_locations - 0.18, initial_mass[h], width=0.36,
           color="#b9c7d5", label="Initial")
    ax.bar(x_locations + 0.18, final_mass[h], width=0.36,
           color="#3568a9" if h == 0 else "#b35c44", label="Trained")
    ax.set_xticks(x_locations, LAG_LABELS, rotation=30, ha="right")
    ax.set(title=f"Head {h + 1}: attention by lag", ylim=(0, 1))
    ax.set_ylabel("Mean attention mass")
    ax.legend(frameon=False)
axes[2].bar(lesion_names, lesion_losses.numpy(), color=["#555555", "#3568a9", "#b35c44", "#999999"])
axes[2].axhline(bigram_loss, color="#222222", linestyle="--", linewidth=1, label="Count bigram")
axes[2].set(title="Held-out loss after a head lesion", ylabel="Nats per character", ylim=(0, 3.25))
axes[2].tick_params(axis="x", rotation=25)
for label in axes[2].get_xticklabels():
    label.set_ha("right")
axes[2].legend(frameon=False)
show_figure(fig, "head_profiles")
```

    Full model       2.129031 nats/character
    Without Head 1   2.644647 nats/character
    Without Head 2   2.343815 nats/character
    Without both     2.998549 nats/character
    Head-1 lesion delta, norm in first 24 output features:  4.737495422363281
    Head-1 lesion delta, norm in final 24 output features: 4.406626224517822




![png](02_tiny_decoder_32_1.png)



Removing either head damages the model, and removing Head 1 is especially costly in this run. Removing both is worse still. The loss measurements support the claim that both pathways contribute to the trained predictor, although they do not prove that the two heads are irreducibly different computations. A network can be sensitive to removing either of two redundant features too.

The feature-delta check resolves a separate implementation question. Zeroing Head 1's 24-value slice changes output features beyond that slice. The output projection mixes every head into the full residual vector. A head is an intermediate computational pathway, not a private set of residual channels.

## 7. What we established, and what we did not

**A tiny decoder can use earlier characters to improve held-out prediction.** Both attention models beat a smoothed count bigram evaluated on the same targets. The prompt controls make the mechanism visible: the bigram is forced to repeat itself after `M`, while the decoders respond to earlier characters.

**Splitting the head changes the routing operation.** The explicit-loop check rules out a packing error. With the same parameter count, initial values, data order, and optimizer, the two-head model gains a modest additional loss improvement in this run. The gain arrives late rather than automatically.

**The trained heads have measurably different routing preferences.** One is dominated by lag 1; the other distributes much more mass to lag 2. The difference appears over training and survives aggregation over held-out windows. Lesions show that the complete model relies on both pathways.

The ceiling matters:

- This is **one seed, one corpus split, and one small architecture**. It does not establish a universal loss advantage for two heads.
- Lag profiles do not reveal the contents of the value vectors. “Previous-character head” is a routing description, not a complete mechanistic explanation.
- A lesion is an off-distribution intervention. Loss after removal measures reliance, not whether the removed head had a unique or interchangeable role.
- Character-level Shakespeare is a controlled testbed. A 32-character window and learned absolute positions do not solve long-context language modeling.
- Multiple heads provide multiple routing maps; they do not remove the quadratic number of query–key scores within a full sequence.

The next loose thread is the final row of logits. We have compared distributions after a prompt, but a language model must choose one token, append it, and call itself again. [Lab 3.3](/posts/ml/labs/2026-11-24-lab-3-3-decoding/) continues with the saved two-head checkpoint. It first asks how greedy choice, temperature, and top-$p$ sampling turn the same model into different continuations, then uses prefix invariance to build a KV cache and test whether the faster path preserves every distribution.

## 8. Save both models and all the evidence

`tiny_decoder.npz` stores the one-head model under the original filename, so the following decoding and cache labs can reuse it without changing their architecture assumptions. `two_head_decoder.npz` stores the new comparison model. The initial parameters, complete evaluation traces, routing measurements, prompt distributions, and lesion results are saved separately.

```python
def state_arrays(model):
    return {name: value.detach().numpy().copy() for name, value in model.state_dict().items()}


initial_path = save_ckpt(
    CKPT, "decoder_initial", step=0,
    alphabet=np.array(alphabet), context_length=np.array(T), width=np.array(D),
    **{name: value.detach().numpy().copy() for name, value in initial_state.items()})

one_path = save_ckpt(
    CKPT, "tiny_decoder", step=STEPS,
    metrics={"bigram_nats": bigram_loss, "decoder_nats": final_one},
    alphabet=np.array(alphabet), context_length=np.array(T), width=np.array(D), heads=np.array(1),
    **state_arrays(one_head))

two_path = save_ckpt(
    CKPT, "two_head_decoder", step=STEPS,
    metrics={"bigram_nats": bigram_loss, "decoder_nats": final_two,
             "one_head_nats": final_one, "training_seconds": elapsed},
    alphabet=np.array(alphabet), context_length=np.array(T), width=np.array(D), heads=np.array(2),
    **state_arrays(two_head))

trace_path = save_ckpt(
    CKPT, "training_trace", step=STEPS,
    metrics={"bigram_nats": bigram_loss, "one_head_nats": final_one, "two_head_nats": final_two},
    eval_steps=np.array(eval_steps), one_head_loss=np.array(history["one"]),
    two_head_loss=np.array(history["two"]), routing_mass=routing_mass,
    routing_entropy=routing_entropy, routing_tv=routing_tv,
    lag_labels=np.array(LAG_LABELS), batch_starts=batch_starts.numpy())

probe_path = save_ckpt(
    CKPT, "head_probes", step=STEPS,
    prompt_tokens=head_probe.numpy(), prompt_labels=np.array(labels),
    prompt_attention=prompt_maps.numpy(), prompt_names=np.array(PROMPTS),
    prompt_probabilities=prompt_probabilities.numpy(),
    initial_mass=initial_mass.numpy(), final_mass=final_mass.numpy(),
    initial_entropy=initial_entropy.numpy(), final_entropy=final_entropy.numpy(),
    initial_map_tv=np.array(routing_tv[0]), final_map_tv=np.array(routing_tv[-1]),
    lesion_names=np.array(lesion_names), lesion_losses=lesion_losses.numpy(),
    head_1_feature_delta=feature_delta.numpy())
print("Saved five checkpoint files.")
```

    Saved five checkpoint files.


Reload through `tiny_decoder.py`, the same module used by the later inference notebooks. The test compares complete logit tensors for both saved architectures, not just their final losses.

```python
from tiny_decoder import TinyDecoder as ReloadableDecoder

with torch.no_grad():
    expected_logits = [one_head(head_probe), two_head(head_probe)]

for path, expected in zip((one_path, two_path), expected_logits):
    saved = load_ckpt(path)
    restored = ReloadableDecoder(
        len(saved["alphabet"]), int(saved["context_length"]),
        int(saved["width"]), heads=int(saved["heads"]))
    restored.load_state_dict({name: torch.from_numpy(saved[name]) for name in restored.state_dict()})
    restored.eval()
    with torch.no_grad():
        restored_logits = restored(head_probe)
    torch.testing.assert_close(restored_logits, expected, rtol=0, atol=0)
    print(f"{path.name}: reload reproduces {tuple(restored_logits.shape)} logits exactly")

print()
for entry in manifest(CKPT):
    print(f"{entry['name']:18s} arrays={len(entry['arrays']):2d} metrics={entry['metrics']}")
```

    tiny_decoder.npz: reload reproduces (1, 6, 65) logits exactly
    two_head_decoder.npz: reload reproduces (1, 6, 65) logits exactly

    decoder_initial    arrays=21 metrics={}
    tiny_decoder       arrays=22 metrics={'bigram_nats': 2.4807395935058594, 'decoder_nats': 2.1739392280578613}
    two_head_decoder   arrays=22 metrics={'bigram_nats': 2.4807395935058594, 'decoder_nats': 2.129030704498291, 'one_head_nats': 2.1739392280578613, 'training_seconds': 5.007925042009447}
    training_trace     arrays= 8 metrics={'bigram_nats': 2.4807395935058594, 'one_head_nats': 2.1739392280578613, 'two_head_nats': 2.129030704498291}
    head_probes        arrays=14 metrics={}


**Reading:**
1. Vaswani et al., [*Attention Is All You Need*](https://arxiv.org/abs/1706.03762), §3.2.2 — multi-head attention as parallel attention functions followed by concatenation and projection.
2. Our [attention note](/posts/ml/2026-09-20-1-attention-turning-token-vectors-into-context/) — queries, keys, values, and the causal mask.
3. Karpathy's [nanoGPT](https://github.com/karpathy/nanoGPT) — a small GPT implementation; `model.py` contains the same packed QKV and residual-block pattern at a larger scale.

---

### Reproduce

```bash
cd labs/ml/llm-internals
../mnist-internals/.venv/bin/python -m nbconvert --to notebook --execute --inplace \
    --ExecutePreprocessor.kernel_name=python3 \
    --ExecutePreprocessor.timeout=300 02_tiny_decoder.ipynb
```

Artifacts: `figures/lab32/` contains the paired training traces, prompt-level attention maps, aggregate head profiles, and lesion results. `checkpoints/lab32/` contains the shared initial state, one-head and two-head weights, full training traces, prompt probes, and `manifest.json`.
