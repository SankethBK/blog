---
title:  "Lab 3.3: What Changes the Text, and What Only Makes Generation Cheaper?"
date:   2026-11-24T00:00:00+05:30
categories: ["ml"]
tags: ["ml","lab","decoding","kv-cache","transformer","llm"]
aliases: ["/posts/ml/labs/2026-11-24-lab-3-4-kv-cache/"]
---

# Lab 3.3: What Changes the Text, and What Only Makes Generation Cheaper?

**LLM internals series.** [Lab 3.2](/posts/ml/labs/2026-11-24-lab-3-2-tiny-decoder/) ended with a trained two-head decoder. One head mostly read the previous character, the other made substantial use of the character two positions back, and removing either pathway damaged held-out loss. But the model still only produced a row of next-character scores. It had not yet generated a continuation.

Two different questions now appear inside one loop:

```text
prefix → model → next-token logits → decoding rule → chosen token
  ↑                                                        │
  └──────────────── append the chosen token ───────────────┘

Question 1: how do we choose?       greedy, temperature, sampling, top-p
Question 2: how do we run the model? full-prefix recomputation or KV cache
```

**Decoding rules intentionally affect which token enters the text. KV caching must not.** Temperature reshapes a distribution; top-p truncates and renormalizes it; sampling makes a random choice. A cache, by contrast, only avoids recomputing old keys and values. If it changes the mathematical next-token distribution, the implementation is wrong.

That distinction gives us a strong experimental target. It also gives us several ways to fail:

- A temperature experiment might confuse a flatter distribution with a different greedy choice.
- Top-p might delete probability mass without renormalizing the survivors.
- Two generated paths might differ for the wrong reason: the cache rather than the random draw.
- A cached implementation might look correct for one step but drift as the sequence grows.
- Dropping the oldest cached row might fail when the model renumbers positions in a sliding window.

We will test each possibility with the two-head Lab 3.2 checkpoint.

1. Start from one fixed row of logits after `ROM` and calculate temperature odds by hand.
2. Compare theoretical probabilities with observed sample counts, then construct top-p cutoffs exactly.
3. Follow greedy and sampled paths through their first fork and into complete continuations.
4. Implement prefill and one-token decode with a head-aware KV cache.
5. Require cached and uncached paths to agree in attention weights, logits, and generated strings; then measure the work and memory trade-off.
6. Slide the 32-position window and find precisely why naive cache eviction stops being valid.

## 0. Setup: one frozen model, two forward paths

We will use CPU and one PyTorch thread, as in the previous labs. The model is loaded in evaluation mode and never updated. All random draws use explicit local generators, so changing the sampling experiment does not change the model or an implicit global random state.

`next_logits` is the **uncached reference**. It encodes the current prefix, retains at most the most recent 32 characters, runs the complete model, and returns only the final row of logits. Later, `cached` must reproduce that reference without receiving the whole prefix again.

```python
import math
from pathlib import Path
import sys
import time

import matplotlib.pyplot as plt
import numpy as np
import torch
from IPython.display import Image, display

from tiny_decoder import TinyDecoder

%matplotlib inline
plt.rcParams["figure.dpi"] = 110

sys.path.insert(0, str(Path("../lm-internals").resolve()))
from lm_lab import load_ckpt, manifest, save_ckpt

torch.set_num_threads(1)
DEVICE = torch.device("cpu")
CKPT = Path("checkpoints/lab33")
FIGS = Path("figures/lab33")
CKPT.mkdir(parents=True, exist_ok=True)
FIGS.mkdir(parents=True, exist_ok=True)


def show_figure(fig, name):
    path = FIGS / f"{name}.png"
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    display(Image(filename=str(path)))


source = Path("checkpoints/lab32/two_head_decoder.npz")
saved = load_ckpt(source)
alphabet = saved["alphabet"].tolist()
index = {ch: i for i, ch in enumerate(alphabet)}
T = int(saved["context_length"])
D = int(saved["width"])
H = int(saved["heads"])
V = len(alphabet)
model = TinyDecoder(V, T, D, H)
model.load_state_dict({name: torch.from_numpy(saved[name]) for name in model.state_dict()})
model.eval()


@torch.inference_mode()
def next_logits(prefix):
    ids = torch.tensor([[index[ch] for ch in prefix[-T:]]])
    return model(ids)[0, -1]


def leaders(probabilities, count=5):
    values, indices = probabilities.topk(count)
    return [(repr(alphabet[int(i)]), round(float(p), 4))
            for p, i in zip(values, indices)]


logits = next_logits("ROM")
base = logits.softmax(dim=0)
print(f"Loaded {source} | PyTorch {torch.__version__} | device {DEVICE}")
print(f"V={V} | context={T} | width={D} | heads={H} | head width={D // H}")
print("After ROM:", leaders(base))
```

    Loaded checkpoints/lab32/two_head_decoder.npz | PyTorch 2.9.1 | device cpu
    V=65 | context=32 | width=48 | heads=2 | head width=24
    After ROM: [("'E'", 0.5266), ("'I'", 0.2328), ("':'", 0.0845), ("'A'", 0.0652), ("'U'", 0.0177)]


## 1. The model supplies scores, not a decision

For vocabulary character $i$, the final logit is $z_i$. Softmax turns the scores into a categorical distribution:

$$p_i=\frac{e^{z_i}}{\sum_j e^{z_j}}.$$

**Greedy decoding** chooses $\arg\max_i z_i$. It does not need softmax: positive exponentiation and normalization preserve the ordering. **Ancestral sampling** instead draws a character according to $p_i$. Neither operation modifies the model.

A useful way to see what temperature will do is to look at odds rather than all 65 probabilities. For characters E and I,

$$\frac{p_E}{p_I}=e^{z_E-z_I}.$$

The normalizing denominator cancels. At temperature $\tau$, every logit is divided by $\tau$, so the odds become $e^{(z_E-z_I)/\tau}$. If $\tau=0.5$, the original odds should be squared. We can make that prediction before running any sampler.

```python
logit_gap = logits[index["E"]] - logits[index["I"]]
base_odds = base[index["E"]] / base[index["I"]]
pencil_odds = torch.exp(logit_gap / 0.5)
measured_odds = (logits / 0.5).softmax(dim=0)[index["E"]] / (logits / 0.5).softmax(dim=0)[index["I"]]

torch.testing.assert_close(base_odds.log(), logit_gap)
torch.testing.assert_close(measured_odds, pencil_odds)
torch.testing.assert_close(measured_odds, base_odds.square())
print(f"z_E - z_I = {logit_gap.item():.6f}")
print(f"Original E/I odds: {base_odds.item():.6f}")
print(f"Pencil prediction at temperature 0.5: {pencil_odds.item():.6f}")
print(f"Computed E/I odds:                    {measured_odds.item():.6f}")
print("Greedy choice:", repr(alphabet[logits.argmax()]))
```

    z_E - z_I = 0.816347
    Original E/I odds: 2.262220
    Pencil prediction at temperature 0.5: 5.117640
    Computed E/I odds:                    5.117640
    Greedy choice: 'E'


The ratio calculation isolates the operation: temperature changes logit gaps, not the model's stored preferences. Next we will inspect the whole distribution and check whether finite samples follow it.

## 2. Temperature changes sampling frequencies, not the argmax

For positive temperature $\tau$,

$$p_i(\tau)=\frac{e^{z_i/\tau}}{\sum_j e^{z_j/\tau}}.$$

A temperature below 1 enlarges gaps and sharpens the distribution. A temperature above 1 shrinks gaps and flattens it. Multiplying every logit by the same positive $1/\tau$ cannot change which logit is largest, so **greedy decoding has no meaningful temperature setting**.

The bars below are exact probabilities from the model. The dots are frequencies from 1,000 independent draws at each temperature. They should be close, but there is no reason for a finite sample to land exactly on the bars.

```python
temperatures = [0.5, 1.0, 2.0]
rng = torch.Generator().manual_seed(33)
shown = base.topk(5).indices
counts, theoretical = [], []
fig, axes = plt.subplots(1, 3, figsize=(10, 3.5), sharey=True, layout="constrained")
for ax, temperature in zip(axes, temperatures):
    probabilities = (logits / temperature).softmax(dim=0)
    draws = torch.multinomial(probabilities, 1000, replacement=True, generator=rng)
    frequency = torch.bincount(draws, minlength=V)
    counts.append(frequency)
    theoretical.append(probabilities)
    assert probabilities.argmax() == base.argmax()
    x = np.arange(len(shown))
    ax.bar(x, probabilities[shown].numpy(), color="#719ac7", label="Probability")
    ax.scatter(x, (frequency[shown] / 1000).numpy(), color="#252525", label="Observed", zorder=3)
    ax.set_xticks(x, [repr(alphabet[int(i)]) for i in shown])
    ax.set(title=fr"$\tau$ = {temperature:g}", ylim=(0, 1))
    ax.set_xlabel("Character")
axes[0].set_ylabel("Probability or observed frequency")
axes[-1].legend(frameon=False)
show_figure(fig, "temperature")

theoretical = torch.stack(theoretical)
counts = torch.stack(counts)
for temperature, probabilities in zip(temperatures, theoretical):
    print(f"temperature {temperature:g}:", leaders(probabilities))
```



![png](03_decoding_one_checkpoint_7_0.png)



    temperature 0.5: [("'E'", 0.807), ("'I'", 0.1577), ("':'", 0.0208), ("'A'", 0.0124), ("'U'", 0.0009)]
    temperature 1: [("'E'", 0.5266), ("'I'", 0.2328), ("':'", 0.0845), ("'A'", 0.0652), ("'U'", 0.0177)]
    temperature 2: [("'E'", 0.2159), ("'I'", 0.1436), ("':'", 0.0865), ("'A'", 0.076), ("'U'", 0.0396)]


At $\tau=0.5$, E rises from about 0.527 to 0.807. At $\tau=2$, E falls to about 0.216 while lower-ranked characters gain mass. Yet E remains the argmax in all three panels. Temperature changes which alternatives sampling reaches and how often; it does not make greedy decoding more or less adventurous.

Nor does temperature remove the tail. At every finite positive temperature, every finite logit still has nonzero probability. To impose a hard cutoff, we need a separate filtering rule.

## 3. Construct the top-p cutoff by hand

**Top-p**, or nucleus sampling, sorts characters from most to least probable and keeps the shortest prefix whose cumulative probability is at least $p$. The character that crosses the threshold is included. Everything else is set to zero, and the survivors are divided by their remaining mass.

For our `ROM` distribution, E and I together carry only about 0.759 probability. A top-p rule with $p=0.80$ therefore cannot stop after I. It must include the next character, `:`.

After filtering, the model has not changed its mind. We have constructed a **new distribution for the sampler**. At the next generation step, the model again emits a full 65-character distribution and the filter starts over.

```python
ordered, order = base.sort(descending=True)
cumulative = ordered.double().cumsum(dim=0)
for i in range(6):
    print(f"{repr(alphabet[int(order[i])]):5s} p={ordered[i]:.7f}  cumulative={cumulative[i]:.7f}")


def nucleus(probabilities, cutoff):
    if not 0 < cutoff <= 1:
        raise ValueError("cutoff must be in (0, 1]")
    values, indices = probabilities.sort(descending=True)
    total = values.double().cumsum(dim=0)
    size = int(torch.searchsorted(total, cutoff * total[-1])) + 1
    kept = indices[:size]
    result = torch.zeros_like(probabilities)
    result[kept] = probabilities[kept] / probabilities[kept].sum()
    return result


nuclei = {}
for cutoff in (0.80, 0.90):
    filtered = nucleus(base, cutoff)
    nuclei[cutoff] = filtered
    torch.testing.assert_close(filtered.sum(), torch.tensor(1.0))
    assert filtered.count_nonzero() > 0
    print(f"Top-p {cutoff:.2f} after renormalization:",
          leaders(filtered, int(filtered.count_nonzero())))

expected_e = base[index["E"]] / cumulative[2]
torch.testing.assert_close(nuclei[0.80][index["E"]], expected_e.float())
print(f"Hand check for p=0.80: {base[index['E']]:.7f} / {cumulative[2]:.7f} = {expected_e:.7f}")
```

    'E'   p=0.5266196  cumulative=0.5266196
    'I'   p=0.2327888  cumulative=0.7594084
    ':'   p=0.0845067  cumulative=0.8439151
    'A'   p=0.0652286  cumulative=0.9091437
    'U'   p=0.0177300  cumulative=0.9268737
    'O'   p=0.0132074  cumulative=0.9400810
    Top-p 0.80 after renormalization: [("'E'", 0.624), ("'I'", 0.2758), ("':'", 0.1001)]
    Top-p 0.90 after renormalization: [("'E'", 0.5792), ("'I'", 0.2561), ("':'", 0.093), ("'A'", 0.0717)]
    Hand check for p=0.80: 0.5266196 / 0.8439151 = 0.6240196


The $p=0.80$ nucleus contains E, I, and `:`, with total original mass about 0.8439. Dividing E's original probability by that mass gives its new probability, about 0.6240. At $p=0.90$, A must also survive because the first three characters stop just below the threshold.

This also explains why top-p is not a permanent token ban. A character removed after `ROM` can return after `ROME`, where the model has produced a new distribution. Filtering belongs to one selection step only.

## 4. Follow the first fork, then the paths it creates

Now compare greedy decoding with full-distribution ancestral sampling at temperature 1. Both start at `ROM`. As long as their prefixes match, they receive exactly the same logits. At the first different choice, the model has not changed and the cache does not yet exist; only the selection rule and random draw differ.

After appending different characters, the next forward passes receive different inputs. Their next distributions are then **expected** to differ. Keeping those two moments separate prevents us from blaming randomness for a change that actually came from the new context.

```python
prefix = "ROM"
fork_rng = torch.Generator().manual_seed(33)
for step in range(1, 65):
    probabilities = next_logits(prefix).softmax(dim=0)
    greedy = alphabet[probabilities.argmax()]
    sampled = alphabet[torch.multinomial(probabilities, 1, generator=fork_rng).item()]
    if sampled != greedy:
        break
    prefix += greedy
else:
    raise RuntimeError("No fork observed in this seeded run")

branches = [prefix + greedy, prefix + sampled]
before = probabilities
after = torch.stack([next_logits(branch).softmax(dim=0) for branch in branches])
print("Shared prefix:", repr(prefix), "| distribution:", leaders(before))
print("Greedy selected:", repr(greedy), "| sampled selected:", repr(sampled))
for label, branch, distribution in zip(("Greedy", "Sampled"), branches, after):
    print(label, repr(branch), "→", leaders(distribution))
print("First fork at generated character", step)
```

    Shared prefix: 'ROM' | distribution: [("'E'", 0.5266), ("'I'", 0.2328), ("':'", 0.0845), ("'A'", 0.0652), ("'U'", 0.0177)]
    Greedy selected: 'E' | sampled selected: 'I'
    Greedy 'ROME' → [("'N'", 0.473), ("'R'", 0.2552), ("'S'", 0.0842), ("'L'", 0.0769), ("'O'", 0.0268)]
    Sampled 'ROMI' → [("'N'", 0.3496), ("'O'", 0.1919), ("'L'", 0.0871), ("'U'", 0.0853), ("'A'", 0.0487)]
    First fork at generated character 1


The first fork is immediate for this seed: greedy takes E while sampling draws I. Before that choice, both paths had the distribution shown in the first panel below. After the append, `ROME` and `ROMI` produce different distributions in the second and third panels.

The panels use each distribution's own five leading characters. The point is not that N remains a common leader; it is that the complete conditional distributions have moved because the prefix has changed.

```python
fig, axes = plt.subplots(1, 3, figsize=(11, 3.6), layout="constrained")
for ax, title, distribution in zip(
        axes,
        ("Before the fork\nshared prefix ROM", "After greedy E\nprefix ROME", "After sampled I\nprefix ROMI"),
        (before, after[0], after[1])):
    probabilities, indices = distribution.topk(5)
    x = np.arange(5)
    ax.bar(x, probabilities.numpy(), color="#719ac7")
    ax.set_xticks(x, [repr(alphabet[int(i)]) for i in indices])
    ax.set(title=title, ylim=(0, 0.65), xlabel="Character")
axes[0].set_ylabel("Probability")
show_figure(fig, "decoding_fork")
```



![png](03_decoding_one_checkpoint_15_0.png)



Continue each branch for another 63 characters. The greedy path is deterministic; the sampled path continues with the same seeded generator. The uncached reference uses the model's normal sliding 32-character window, so these longer samples also exercise the generation behavior that the cache will later have to treat carefully.

```python
@torch.inference_mode()
def continue_text(prefix, new_characters, sampled=False, rng=None):
    for _ in range(new_characters):
        probabilities = next_logits(prefix).softmax(dim=0)
        token = (torch.multinomial(probabilities, 1, generator=rng).item()
                 if sampled else probabilities.argmax().item())
        prefix += alphabet[token]
    return prefix


continuations = [
    continue_text(branches[0], 63),
    continue_text(branches[1], 63, sampled=True, rng=fork_rng),
]
for label, continuation in zip(("Greedy", "Sampled"), continuations):
    print(label, repr(continuation))
```

    Greedy 'ROMENE:\nWhat the the the the the the the the the the the the the th'
    Sampled 'ROMIRCIO:\nLoth put for my\nLy Ino whaves\nTis, hand deve my telf line'


The greedy path collapses into a repeated `the` loop. The sampled path is more varied, though it remains tiny-character-model text rather than coherent Shakespeare. This single seeded pair is not a quality evaluation. It demonstrates a mechanical distinction: greedy can repeatedly choose a high-probability local transition, while sampling can escape it by selecting another branch.

Nothing here says that higher temperature or more sampling automatically improves text. Those rules act on the model's existing distribution; they cannot add missing knowledge or guarantee a useful sequence-level outcome.

## 5. The next problem: why recompute the entire past?

Our reference generator currently does this:

```text
model(R O M)                 → choose E
model(R O M E)               → choose N
model(R O M E N)             → choose ...
       ↑ ↑ ↑
       old positions processed again at every call
```

The final row is the only logits row used at each step, yet every earlier position passes through embeddings, QKV projections, attention, the feedforward network, and readout again.

Lab 3.2's prefix-invariance test tells us this work is redundant. Causal masking prevents an old position from reading a newly appended token, so its hidden states do not change. At each layer, a future query needs the old positions' **keys and values**, but not their old queries or old attention rows.

For the newest position $t$ in one head,

$$o_t=\operatorname{softmax}\!\left(
\frac{q_tK_{\le t}^{\top}}{\sqrt{d_h}}\right)V_{\le t}.$$

Only $q_t$ is a new query. $K_{\le t}$ contains cached old keys plus $k_t$; $V_{\le t}$ contains cached old values plus $v_t$. The new attention row must still be computed because it depends on $q_t$.

```text
PREFILL: process the prompt in parallel

R O M → full causal forward pass
        ├── final logits for the first choice
        └── K/V for R, O, M

DECODE: process only each chosen token

E → q_E, k_E, v_E → attend to cached R O M + E → next logits
N → q_N, k_N, v_N → attend to cached R O M E + N → next logits
```

A real Transformer keeps a separate K/V cache **at every layer**. Our one-block model needs only one pair, which makes the implementation visible without changing the principle.

## 6. Implement a head-aware KV cache

The cached tensors have shape

$$(B,H,S,d_h)=(\text{batch},\text{heads},\text{stored positions},\text{head width}).$$

For this model, $H=2$ and $d_h=24$. Each head keeps its own keys and values. Joining head outputs and applying the output projection happen only after the new query has attended over its head's complete cache.

Two details carry most of the correctness burden:

- **Position offset:** if the cache holds $S$ old positions, a new token uses position $S$. A prefill with several new tokens uses consecutive positions starting at that offset.
- **Prefill mask:** a multi-token prefill still needs causal masking. A one-token decode has no future positions inside its input, so its new query can read the entire cache.

```python
@torch.inference_mode()
def cached(tokens, past=None):
    batch, length = tokens.shape
    offset = 0 if past is None else past[0].size(2)
    positions = offset + torch.arange(length)
    x = model.token(tokens) + model.position(positions)
    q, k, v = (
        tensor.reshape(batch, length, H, D // H).transpose(1, 2)
        for tensor in model.qkv(model.norm1(x)).chunk(3, dim=-1))
    if past is not None:
        k = torch.cat([past[0], k], dim=2)
        v = torch.cat([past[1], v], dim=2)
    scores = q @ k.transpose(-1, -2) / math.sqrt(D // H)
    future = torch.arange(k.size(2))[None, :] > positions[:, None]
    weights = scores.masked_fill(future, -torch.inf).softmax(dim=-1)
    mixed = weights @ v
    joined = mixed.transpose(1, 2).reshape(batch, length, D)
    x = x + model.attn_out(joined)
    x = x + model.ff(model.norm2(x))
    return model.readout(x), (k, v), weights
```

First test prefill itself on `ROM`. All three logits rows and both heads' full attention maps must agree with the ordinary model. Then append E and check that the first three cached key and value rows are **bitwise unchanged**. Appending a token may extend a cache; it must not rewrite its past.

```python
cache_text = "ROMEO: What light through yonder window breaks?"
cache_ids = torch.tensor([[index[ch] for ch in cache_text]])

prefill_logits, past, prefill_weights = cached(cache_ids[:, :3])
reference_logits, reference_weights = model(cache_ids[:, :3], return_attention=True)
torch.testing.assert_close(prefill_logits, reference_logits)
torch.testing.assert_close(prefill_weights, reference_weights)
old_k, old_v = past[0].clone(), past[1].clone()

extended_logits, extended_past, extended_weights = cached(cache_ids[:, 3:4], past)
torch.testing.assert_close(old_k, extended_past[0][:, :, :3], rtol=0, atol=0)
torch.testing.assert_close(old_v, extended_past[1][:, :, :3], rtol=0, atol=0)
print("Prefill maximum logit error:", (prefill_logits - reference_logits).abs().max().item())
print("Prefill maximum attention error:", (prefill_weights - reference_weights).abs().max().item())
print("K cache after prefill:", tuple(past[0].shape), "→ after E:", tuple(extended_past[0].shape))
print("Old K/V rows exactly preserved: True")
```

    Prefill maximum logit error: 0.0
    Prefill maximum attention error: 0.0
    K cache after prefill: (1, 2, 3, 24) → after E: (1, 2, 4, 24)
    Old K/V rows exactly preserved: True


Prefill agrees exactly in this run. That is useful, but it is only one call. Before measuring a longer trace, close the actual generation loop: use the returned logits to choose a token, feed that token back, and compare complete cached and uncached generated strings.

For this controlled test, generate 24 characters from `ROM`, staying within the 32-position window. Run both greedy and seeded sampling. The cached and uncached samplers receive independently initialized generators with the same seed.

```python
@torch.inference_mode()
def generate_uncached(prefix, new_characters, sampled=False, seed=0):
    rng = torch.Generator().manual_seed(seed)
    for _ in range(new_characters):
        probabilities = next_logits(prefix).softmax(dim=0)
        token = (torch.multinomial(probabilities, 1, generator=rng).item()
                 if sampled else probabilities.argmax().item())
        prefix += alphabet[token]
    return prefix


@torch.inference_mode()
def generate_cached(prefix, new_characters, sampled=False, seed=0):
    rng = torch.Generator().manual_seed(seed)
    tokens = torch.tensor([[index[ch] for ch in prefix]])
    current_logits, current_past, _ = cached(tokens)
    for generated in range(new_characters):
        probabilities = current_logits[0, -1].softmax(dim=0)
        token = (torch.multinomial(probabilities, 1, generator=rng).item()
                 if sampled else probabilities.argmax().item())
        prefix += alphabet[token]
        if generated + 1 < new_characters:
            current_logits, current_past, _ = cached(torch.tensor([[token]]), current_past)
    return prefix


generation_outputs = []
for sampled in (False, True):
    uncached_text = generate_uncached("ROM", 24, sampled=sampled, seed=333)
    cached_text = generate_cached("ROM", 24, sampled=sampled, seed=333)
    assert uncached_text == cached_text
    generation_outputs.append([uncached_text, cached_text])
    print("Sampled" if sampled else "Greedy", "paths match:", uncached_text == cached_text)
    print("  uncached", repr(uncached_text))
    print("  cached  ", repr(cached_text))
```

    Greedy paths match: True
      uncached 'ROMENE:\nWhat the the the th'
      cached   'ROMENE:\nWhat the the the th'
    Sampled paths match: True
      uncached "ROMENCENTING ERS:\n'TATING a"
      cached   "ROMENCENTING ERS:\n'TATING a"


Both complete strings match. The sampling test matters: it checks not only that two paths produce similar logits, but that the same random draws lead to the same accepted tokens through repeated prefill/decode cycles.

Still, matching strings are weaker than checking every intermediate row. A distribution could move without changing the argmax, or two sampling paths could coincidentally make the same choices. We will now inspect every logit and attention row up to the context limit.

## 7. Verify every step, then count what the cache saves

Use the fixed probe beginning `ROMEO:`. Prefill its first three characters, then append one known character at a time until position 32. At each step compare:

- the newest cached logits with the final row from a full-prefix forward pass;
- the newest cached attention row for **both heads** with the corresponding full-model row.

We allow small floating-point differences because the packed operations have different shapes and may reduce operations in a different order. That is ordinary numerical error, not a different mathematical cache rule.

```python
current_logits, current_past, current_weights = cached(cache_ids[:, :3])
logit_errors = []
attention_errors = []
context_lengths = list(range(4, T + 1))

for end in context_lengths:
    current_logits, current_past, current_weights = cached(cache_ids[:, end - 1:end], current_past)
    reference_logits, reference_weights = model(cache_ids[:, :end], return_attention=True)
    logit_error = (current_logits[:, -1] - reference_logits[:, -1]).abs().max().item()
    attention_error = (current_weights[:, :, 0] - reference_weights[:, :, -1]).abs().max().item()
    logit_errors.append(logit_error)
    attention_errors.append(attention_error)
    torch.testing.assert_close(current_logits[:, -1], reference_logits[:, -1], atol=2e-5, rtol=1e-5)
    torch.testing.assert_close(current_weights[:, :, 0], reference_weights[:, :, -1], atol=2e-5, rtol=1e-5)

max_logit_error = max(logit_errors)
max_attention_error = max(attention_errors)
cache_bytes = sum(tensor.numel() * tensor.element_size() for tensor in current_past)
print("Decode steps checked:", len(context_lengths))
print("Maximum logit error:", max_logit_error)
print("Maximum attention-row error:", max_attention_error)
print("Final K/V shapes:", tuple(current_past[0].shape), tuple(current_past[1].shape))
print("Final K/V tensor payload:", cache_bytes, "bytes")
```

    Decode steps checked: 29
    Maximum logit error: 3.0994415283203125e-06
    Maximum attention-row error: 5.960464477539062e-07
    Final K/V shapes: (1, 2, 32, 24) (1, 2, 32, 24)
    Final K/V tensor payload: 12288 bytes


Across 29 appended positions, the largest logit difference is about $3.1\times10^{-6}$ and the largest attention-weight difference is below $10^{-6}$. The cache is not approximating attention with fewer source tokens. Every new query still reads every cached key and value in its visible context.

Now count the work through context length 32. The full-reference path calls the model at lengths $3,4,\ldots,32$. Therefore:

$$\text{full QKV positions}=\sum_{n=3}^{32}n=525,
\qquad \text{cached QKV positions}=32.$$

The cached count is three prefill positions plus one position per decode step. The same position counts apply to the feedforward network and readout.

For attention scores, a full call at length $n$ constructs $n^2$ scores per head. A cached decode constructs only the newest row of $n$ scores; prefill still constructs $3^2$. The totals per head are

$$\text{full}=\sum_{n=3}^{32}n^2=11{,}435,
\qquad \text{cached}=3^2+\sum_{n=4}^{32}n=531.$$

We can also measure local wall time. Treat it as a secondary observation: Python call overhead and this tiny CPU model are not representative of a large GPU decoder, whereas the position and score counts follow directly from the implementation.

```python
lengths = torch.arange(3, T + 1)
full_qkv_positions = int(lengths.sum())
cached_qkv_positions = T
full_scores_per_head = int((lengths ** 2).sum())
cached_scores_per_head = int(3 ** 2 + lengths[1:].sum())


def full_path():
    for end in range(3, T + 1):
        model(cache_ids[:, :end])


def cached_path():
    logits, past, _ = cached(cache_ids[:, :3])
    for end in range(4, T + 1):
        logits, past, _ = cached(cache_ids[:, end - 1:end], past)


full_path()
cached_path()
repeats = 30
timings = []
for function in (full_path, cached_path):
    samples = []
    for _ in range(repeats):
        start = time.perf_counter()
        function()
        samples.append(time.perf_counter() - start)
    timings.append(samples)
timings = np.array(timings)
median_times = np.median(timings, axis=1)

print(f"QKV/FFN/readout positions: full {full_qkv_positions} | cached {cached_qkv_positions} | "
      f"ratio {full_qkv_positions / cached_qkv_positions:.2f}×")
print(f"Attention scores per head: full {full_scores_per_head} | cached {cached_scores_per_head} | "
      f"ratio {full_scores_per_head / cached_scores_per_head:.2f}×")
print(f"Median wall time over {repeats} local runs: full {median_times[0] * 1000:.3f} ms | "
      f"cached {median_times[1] * 1000:.3f} ms | ratio {median_times[0] / median_times[1]:.2f}×")

fig, axes = plt.subplots(1, 3, figsize=(12, 3.7), layout="constrained")
ax = axes[0]
ax.plot(context_lengths, logit_errors, marker="o", label="Logits")
ax.plot(context_lengths, attention_errors, marker="o", label="Attention rows")
ax.axhline(2e-5, color="#444444", linestyle="--", linewidth=1, label="Assertion tolerance")
ax.set(xlabel="Context length", ylabel="Maximum absolute error",
       title="Cached versus full-prefix computation")
ax.ticklabel_format(axis="y", style="sci", scilimits=(0, 0))
ax.legend(frameon=False, fontsize=8)

ax = axes[1]
work_labels = ["Projected positions", "Attention scores\nper head"]
full_work = [full_qkv_positions, full_scores_per_head]
cached_work = [cached_qkv_positions, cached_scores_per_head]
x = np.arange(2)
ax.bar(x - 0.18, full_work, width=0.36, color="#999999", label="Full prefix")
ax.bar(x + 0.18, cached_work, width=0.36, color="#3568a9", label="KV cache")
ax.set_yscale("log")
ax.set_xticks(x, work_labels)
ax.set(ylabel="Operation count, log scale", title="Total work through context length 32")
for xpos, values in ((x - 0.18, full_work), (x + 0.18, cached_work)):
    for xpos_i, value in zip(xpos, values):
        ax.text(xpos_i, value * 1.12, f"{value:,}", ha="center", fontsize=8)
ax.legend(frameon=False)

ax = axes[2]
cache_lengths = np.arange(1, T + 1)
bytes_by_length = 2 * H * (D // H) * cache_lengths * 4
ax.plot(cache_lengths, bytes_by_length / 1024, color="#b35c44")
ax.scatter([T], [cache_bytes / 1024], color="#252525", zorder=3)
ax.set(xlabel="Cached positions", ylabel="K/V payload (KiB)",
       title="Cache memory grows linearly")
show_figure(fig, "cache_trace")
```

    QKV/FFN/readout positions: full 525 | cached 32 | ratio 16.41×
    Attention scores per head: full 11435 | cached 531 | ratio 21.53×
    Median wall time over 30 local runs: full 3.875 ms | cached 2.065 ms | ratio 1.88×




![png](03_decoding_one_checkpoint_30_1.png)



The cache reduces projected positions by about 16.4× and total attention-score construction by about 21.5× in this bounded trace. The local timing printout provides a separate measured observation, not a promised speedup for other models or devices.

The memory bill is exact for the tensor payload. With one block, batch size 1, two heads of width 24, and FP32 values, 32 positions require

$$2\;(\text{K and V})\times32\times2\times24\times4
=12{,}288\ \text{bytes}=12\ \text{KiB}.$$

At fixed total width, $H d_h=D$, so splitting ordinary multi-head attention into more heads does not by itself change this payload. More layers, sequences, positions, or bytes per value multiply it. Model weights, temporary activations, allocator metadata, and Python objects are not included in this count.

The cache also does not make attention constant-time. Each new query still reads $n$ keys, so decode work per step is $O(n)$ and the total across a growing answer remains quadratic in sequence length. What disappears is the repeated full-sequence projection and feedforward work.

## 8. Where naive reuse breaks: slide the window

So far positions never changed. The full reference at length $n$ used positions $0,1,\ldots,n-1$, and the cache used the same numbering. At context length 33, however, `next_logits` keeps only the most recent 32 characters. Its new window renumbers those characters from 0 to 31.

Suppose we simply evict the oldest cached row and append the new token. The retained cached K/V vectors were computed when their tokens occupied positions 1 through 31. The rebuilt sliding window expects those same tokens at positions 0 through 30.

```text
old cache after 32 tokens
token:       A       B       C   ...       X
position:    0       1       2   ...      31

naive eviction + new token Y
token:               B       C   ...       X       Y
stored position:     1       2   ...      31      31
                     └──────── stale positions ───┘

rebuilt 32-token window
token:               B       C   ...       X       Y
expected position:   0       1   ...      30      31
```

The new token's position happens to be 31 in both paths. The retained keys and values are stale. With learned absolute position embeddings, deleting a row does not subtract one from every position already encoded inside the other rows.

The correct reference for this model is to **rebuild the cache from the retained token window**. That costs a new prefill, but it implements the same windowed function as the uncached model.

```python
stale_logits, _, stale_weights = cached(
    cache_ids[:, T:T + 1], tuple(tensor[:, :, 1:] for tensor in current_past))
rebuilt_logits, rebuilt_past, rebuilt_weights = cached(cache_ids[:, 1:T + 1])
reference_logits = model(cache_ids[:, 1:T + 1])

torch.testing.assert_close(rebuilt_logits, reference_logits)
slide_logit_error = (stale_logits[:, -1] - rebuilt_logits[:, -1]).abs().max().item()
slide_attention_error = (stale_weights[:, :, 0] - rebuilt_weights[:, :, -1]).abs().max().item()
rebuild_error = (rebuilt_logits - reference_logits).abs().max().item()
print("Rebuilt-window maximum logit error:", rebuild_error)
print("Naive-eviction maximum logit error:", slide_logit_error)
print("Naive-eviction maximum attention-row error:", slide_attention_error)
print("Naive eviction leaders:  ", leaders(stale_logits[0, -1].softmax(dim=0)))
print("Rebuilt window leaders:", leaders(rebuilt_logits[0, -1].softmax(dim=0)))
```

    Rebuilt-window maximum logit error: 0.0
    Naive-eviction maximum logit error: 0.6953530311584473
    Naive-eviction maximum attention-row error: 0.9068920612335205
    Naive eviction leaders:   [("'t'", 0.1435), ("'a'", 0.113), ("'h'", 0.0797), ("'s'", 0.0642), ("'i'", 0.0602)]
    Rebuilt window leaders: [("'t'", 0.1512), ("'a'", 0.1053), ("'s'", 0.0696), ("'h'", 0.0661), ("'i'", 0.0567)]


Naive eviction changes the logits by about 0.695 and the attention rows by as much as 0.907. Rebuilding the retained window restores exact agreement with the ordinary model in this run.

Notice that both stale and rebuilt paths still rank `t` first. **A matching argmax would not have validated the cache.** The distribution underneath it moved substantially. This is why the earlier every-logit checks were necessary.

This failure does not mean KV caches inherently expire after 32 tokens. It identifies this model's learned-position and sliding-window convention as the boundary. A model designed with a different positional or attention scheme needs its own cache-position rules; it cannot inherit this implementation by assumption.

## 9. Save the complete decoding and cache traces

The decoding artifact stores the exact probabilities, observed counts, sorted cumulative mass, nuclei, fork distributions, and generated continuations. The cache artifact stores every parity error, work count, local timing sample, memory measurement, end-to-end generation outputs, and sliding-window failure.

No new model weights are needed. Both paths use `checkpoints/lab32/two_head_decoder.npz`.

```python
decoding_path = save_ckpt(
    CKPT, "decoding_trace", step=None,
    metrics={"draws_per_temperature": 1000, "fork_step": step,
             "source_heads": H, "context_length": T},
    alphabet=np.array(alphabet), temperatures=np.array(temperatures),
    probabilities=theoretical.numpy(), counts=counts.numpy(),
    sorted_indices=order.numpy(), sorted_probabilities=ordered.numpy(),
    cumulative=cumulative.numpy(), nucleus_80=nuclei[0.80].numpy(),
    nucleus_90=nuclei[0.90].numpy(), branches=np.array(branches),
    before=before.numpy(), after=after.numpy(), continuations=np.array(continuations))

cache_path = save_ckpt(
    CKPT, "cache_trace", step=None,
    metrics={"max_logit_error": max_logit_error,
             "max_attention_error": max_attention_error,
             "slide_logit_error": slide_logit_error,
             "slide_attention_error": slide_attention_error,
             "full_qkv_positions": full_qkv_positions,
             "cached_qkv_positions": cached_qkv_positions,
             "full_scores_per_head": full_scores_per_head,
             "cached_scores_per_head": cached_scores_per_head,
             "cache_bytes": cache_bytes},
    context_lengths=np.array(context_lengths), logit_errors=np.array(logit_errors),
    attention_errors=np.array(attention_errors), timings=timings,
    median_times=median_times, cache_lengths=cache_lengths,
    bytes_by_length=bytes_by_length, k_cache_shape=np.array(current_past[0].shape),
    v_cache_shape=np.array(current_past[1].shape),
    generation_outputs=np.array(generation_outputs),
    naive_slide_logits=stale_logits[0, -1].numpy(),
    rebuilt_slide_logits=rebuilt_logits[0, -1].numpy(),
    naive_slide_weights=stale_weights[0, :, 0].numpy(),
    rebuilt_slide_weights=rebuilt_weights[0, :, -1].numpy())

reloaded_decoding = load_ckpt(decoding_path)
reloaded_cache = load_ckpt(cache_path)
assert (reloaded_decoding["counts"].sum(axis=1) == 1000).all()
np.testing.assert_allclose(reloaded_decoding["probabilities"].sum(axis=1), 1, atol=1e-6)
np.testing.assert_allclose(reloaded_decoding["nucleus_80"].sum(), 1, atol=1e-6)
assert np.all(reloaded_cache["generation_outputs"][:, 0] == reloaded_cache["generation_outputs"][:, 1])
print("Reloaded artifacts preserve sampling counts, normalized distributions, and matching generation paths.")
for entry in manifest(CKPT):
    print(f"{entry['name']:16s} arrays={len(entry['arrays']):2d} metrics={entry['metrics']}")
```

    Reloaded artifacts preserve sampling counts, normalized distributions, and matching generation paths.
    decoding_trace   arrays=13 metrics={'draws_per_temperature': 1000, 'fork_step': 1, 'source_heads': 2, 'context_length': 32}
    cache_trace      arrays=14 metrics={'max_logit_error': 3.0994415283203125e-06, 'max_attention_error': 5.960464477539062e-07, 'slide_logit_error': 0.6953530311584473, 'slide_attention_error': 0.9068920612335205, 'full_qkv_positions': 525, 'cached_qkv_positions': 32, 'full_scores_per_head': 11435, 'cached_scores_per_head': 531, 'cache_bytes': 12288}


## 10. What the two paths established

**Decoding changes the accepted branch.** Temperature changed sampling frequencies without changing the argmax. Top-p removed and renormalized probability mass at one position. The first random choice turned `ROM` into `ROMI` rather than `ROME`, after which the model itself supplied a new conditional distribution.

**Caching changes the forward computation, not the model's mathematical output.** Prefill and repeated one-token decode matched full-prefix attention rows and logits within floating-point tolerance. Complete greedy and seeded-sampling strings also matched. The cache stored K/V for two heads, preserved old rows exactly, reduced redundant work, and grew linearly in memory.

**The boundary was positional, not mysterious.** Naive eviction failed when the model's sliding window renumbered retained tokens. Rebuilding that window restored agreement. Checking only the final greedy character would have missed the error.

The honest ceiling is narrow but clear:

- These measurements cover one tiny character model on CPU, not a serving benchmark for large GPU models.
- One seeded sampled continuation demonstrates reproducibility and branching, not a universal quality advantage.
- Exact cache reuse assumes unchanged weights, tokens, positions, batch membership, and model state. Quantized caches or approximate attention introduce different questions.
- Our one-block cache generalizes structurally to one K/V pair per layer, but a multi-layer implementation must actually store and reuse each layer's own pair.

We have also reached the edge of the character alphabet. Every character occupied one embedding row here, which made the loop easy to inspect but is not how GPT-2 represents text. [Lab 3.4](/posts/ml/labs/2026-11-24-lab-3-4-gpt2-from-text-to-logits/) picks up that next problem: follow bytes and learned merges into token IDs, then test whether our decoder can reproduce GPT-2's hidden states and logits.

**Reading:**
1. Our [decoding-strategies note](/posts/ml/2026-11-21-5-decoding-strategies-from-logits-to-a-generated-answer/) — the broader greedy, top-k, top-p, and beam-search landscape.
2. Our [KV-cache note](/posts/ml/2026-11-10-4-kv-cache-making-autoregressive-generation-practical/) — per-layer prefill/decode, memory scaling, and production cache variants.
3. Holtzman et al., [*The Curious Case of Neural Text Degeneration*](https://arxiv.org/abs/1904.09751) — nucleus sampling and the motivation for truncating unreliable probability mass.

---

### Reproduce

```bash
cd labs/ml/llm-internals
../mnist-internals/.venv/bin/python -m nbconvert --to notebook --execute --inplace \
    --ExecutePreprocessor.kernel_name=python3 \
    --ExecutePreprocessor.timeout=300 03_decoding_one_checkpoint.ipynb
```

Artifacts: `figures/lab33/` contains the temperature comparison, first-fork distributions, cache parity, work counts, and memory trace. `checkpoints/lab33/` contains `decoding_trace.npz`, `cache_trace.npz`, and `manifest.json`.
