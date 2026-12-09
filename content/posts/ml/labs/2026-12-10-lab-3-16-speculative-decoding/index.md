---
title:  "Lab 3.16: When Does Speculation Actually Pay?"
date:   2026-12-10T00:00:00+05:30
categories: ["ml"]
tags: ["ml","lab","inference","speculative-decoding","kv-cache","performance","llm"]
---

# Lab 3.16: When Does Speculation Actually Pay?

**LLM internals series.** [Lab 3.15](/posts/ml/labs/2026-12-10-lab-3-15-paged-attention/) changed cache layout without changing the attention result. The [speculative-decoding note](/posts/ml/2026-11-21-6-speculative-decoding-verifying-several-tokens-in-parallel/) changes a different decision: several draft tokens enter one target verification pass, and only an accepted prefix survives.

We will test three distinct claims:

1. The categorical accept/residual rule preserves the target distribution, both algebraically and in a seeded sampling run.
2. Greedy target verification can roll rejected suffixes out of a real tiny-GPT cache while preserving the ordinary greedy trajectory.
3. Proposal length and draft quality change accepted tokens per target pass, but fewer target calls need not mean fewer total model calls.

A poor-draft configuration is part of the experiment. Target-call counts and synthetic costs are not wall-clock measurements; a production speedup still depends on target verification cost, draft cost, hardware, and batching.

## 0. Start with one categorical round

Let the target and draft distributions be

$$p=(0.6,0.3,0.1),\qquad q=(0.3,0.4,0.3).$$

A drafted token $x$ is accepted with probability

$$\min\left(1,rac{p(x)}{q(x)}
ight).$$

On rejection, sample the residual distribution proportional to $\max(p-q,0)$. The total acceptance probability is $\sum_x\min(p(x),q(x))$, which is 0.7 here. The residual puts all mass on token zero.

```python
from pathlib import Path
import math

import matplotlib.pyplot as plt
import numpy as np
import torch

from llm_lab.experiments import loads_base, record, show

SEED = 316
rng = np.random.default_rng(SEED)
torch.manual_seed(SEED)
torch.set_num_threads(1)
p = np.array([0.6, 0.3, 0.1])
q = np.array([0.3, 0.4, 0.3])
acceptance_mass = np.minimum(p, q).sum()
residual = np.maximum(p - q, 0)
residual /= residual.sum()
per_token_acceptance = np.minimum(1.0, p / q)
print("per-token acceptance probabilities:", per_token_acceptance)
print("total acceptance probability:", acceptance_mass)
print("rejection residual:", residual)
assert np.isclose(acceptance_mass, 0.7)
assert np.array_equal(residual, np.array([1.0, 0.0, 0.0]))
```

    per-token acceptance probabilities: [1.         0.75       0.33333333]
    total acceptance probability: 0.7
    rejection residual: [1. 0. 0.]


## 1. Prove the output law before sampling

Condition on output token $y$. It can arise in two disjoint ways:

- draft $y$ and accept it, contributing $\min(p_y,q_y)$;
- reject any draft and draw $y$ from the residual, contributing $(1-a)\,\operatorname{residual}_y$.

Their sum is exactly $p_y$. We verify that identity numerically, then run 100,000 independent speculative tokens and 100,000 direct target draws. Matching sample frequencies are noisy evidence; the algebraic identity is the exact statement.

```python
def speculative_token(rng):
    token = int(rng.choice(len(p), p=q))
    if rng.random() < per_token_acceptance[token]:
        return token, True
    return int(rng.choice(len(p), p=residual)), False

exact_output = np.minimum(p, q) + (1 - acceptance_mass) * residual
exact_identity_error = float(np.max(np.abs(exact_output - p)))
sample_count = 100_000
speculative_samples = np.empty(sample_count, dtype=np.int64)
accepted = np.empty(sample_count, dtype=bool)
for position in range(sample_count):
    speculative_samples[position], accepted[position] = speculative_token(rng)
direct_samples = rng.choice(len(p), size=sample_count, p=p)
speculative_frequency = np.bincount(speculative_samples, minlength=len(p)) / sample_count
direct_frequency = np.bincount(direct_samples, minlength=len(p)) / sample_count
frequency_tv = 0.5 * np.abs(speculative_frequency - direct_frequency).sum()
spec_target_tv = 0.5 * np.abs(speculative_frequency - p).sum()
empirical_acceptance = float(accepted.mean())
print("exact output law:", exact_output, "identity error:", exact_identity_error)
print("direct frequency:    ", direct_frequency)
print("speculative frequency:", speculative_frequency)
print("acceptance frequency:", accepted.mean())
print("direct/speculative total-variation distance:", frequency_tv)
print("speculative/target total-variation distance:", spec_target_tv)
assert exact_identity_error < 1e-15
assert spec_target_tv < 0.01

x = np.arange(len(p))
fig, ax = plt.subplots(figsize=(7.5, 3.8))
width = 0.25
ax.bar(x - width, p, width, label="target p")
ax.bar(x, direct_frequency, width, label="direct samples")
ax.bar(x + width, speculative_frequency, width, label="speculative samples")
ax.set_xticks(x, [f"token {token}" for token in x])
ax.set_ylabel("probability / frequency")
ax.legend()
ax.grid(axis="y", alpha=0.25)
show(316, "distribution_preservation")
```

    exact output law: [0.6 0.3 0.1] identity error: 1.1102230246251565e-16
    direct frequency:     [0.6002  0.30125 0.09855]
    speculative frequency: [0.59669 0.30207 0.10124]
    acceptance frequency: 0.70114
    direct/speculative total-variation distance: 0.0035099999999999437
    speculative/target total-variation distance: 0.0033099999999999657



    
![png](16_speculative_decoding_4_1.png)
    


## 2. Put a real target model's cache on paper

Load the fixed tiny GPT. A verification pass appends all $\gamma$ candidates to a copy of the target cache. If candidate $i$ is the first rejection:

- candidates before $i$ remain accepted;
- the target's own greedy token at $i$ is emitted instead;
- the cache is truncated to prompt length plus the accepted-prefix length;
- verification logits at $i$ already predict that target replacement.

The emitted replacement has not yet been fed back into the cache. This is the same “last emitted token awaits the next input” convention as ordinary cached decoding.

```python
model, alphabet = loads_base()
model.eval()
for parameter in model.parameters():
    parameter.requires_grad_(False)
index = {character: position for position, character in enumerate(alphabet)}
prompt = torch.tensor([[index[character] for character in "First Citizen:\n"]])

def forward_cache(ids, caches=None):
    offset = 0 if caches is None else caches[0][0].size(-2)
    length = ids.size(1)
    x = model.wte(ids) + model.wpe(torch.arange(offset, offset + length)).unsqueeze(0)
    updated = []
    for layer, block in enumerate(model.h):
        normalized = block.ln_1(x)
        batch, _, width = normalized.shape
        heads = block.attn.heads
        head_width = width // heads
        q, k, v = (tensor.reshape(batch, length, heads, head_width).transpose(1, 2)
                   for tensor in block.attn.c_attn(normalized).chunk(3, dim=-1))
        if caches is not None:
            k = torch.cat([caches[layer][0], k], dim=-2)
            v = torch.cat([caches[layer][1], v], dim=-2)
        scores = q @ k.transpose(-1, -2) / math.sqrt(head_width)
        query_positions = torch.arange(offset, offset + length)[:, None]
        key_positions = torch.arange(offset + length)[None, :]
        scores = scores.masked_fill(key_positions > query_positions, -torch.inf)
        mixed = scores.softmax(-1) @ v
        x = x + block.attn.c_proj(mixed.transpose(1, 2).reshape(batch, length, width))
        x = x + block.mlp(block.ln_2(x))
        updated.append((k, v))
    return torch.nn.functional.linear(model.ln_f(x), model.wte.weight)[0], updated

prompt_logits, prompt_cache = forward_cache(prompt)
ordinary_candidates = []
logits = prompt_logits
cache = prompt_cache
for position in range(4):
    token = int(logits[-1].argmax())
    ordinary_candidates.append(token)
    logits, cache = forward_cache(torch.tensor([[token]]), cache)
print("ordinary greedy candidates:", ordinary_candidates,
      repr("".join(alphabet[token] for token in ordinary_candidates)))
print("prompt cache length:", prompt_cache[0][0].size(-2))
```

    ordinary greedy candidates: [1, 58, 1, 52] ' t n'
    prompt cache length: 15


```python
def verify_greedy(candidates):
    candidates = torch.tensor([candidates])
    verification_logits, raw_cache = forward_cache(candidates, prompt_cache)
    distributions = torch.cat([prompt_logits[-1:], verification_logits[:-1]], dim=0)
    accepted = 0
    emitted = []
    for position, candidate in enumerate(candidates[0].tolist()):
        target_token = int(distributions[position].argmax())
        if candidate == target_token:
            accepted += 1
            emitted.append(candidate)
        else:
            emitted.append(target_token)
            break
    if accepted == len(candidates[0]):
        emitted.append(int(verification_logits[-1].argmax()))
    retained = prompt.size(1) + accepted
    rolled_cache = [(k[:, :, :retained].clone(), v[:, :, :retained].clone()) for k, v in raw_cache]
    next_distribution = verification_logits[-1] if accepted == len(candidates[0]) else distributions[accepted]
    return emitted, accepted, next_distribution, rolled_cache, raw_cache

rejected_candidates = list(ordinary_candidates)
rejected_candidates[2] = (rejected_candidates[2] + 1) % len(alphabet)
emitted, accepted, next_logits, rolled_cache, raw_cache = verify_greedy(rejected_candidates)
reference_logits, reference_cache = forward_cache(torch.tensor([ordinary_candidates[:accepted]]), prompt_cache)
cache_errors = [float(torch.max(torch.abs(old - new))) for (old_k, old_v), (new_k, new_v)
                in zip(reference_cache, rolled_cache) for old, new in ((old_k, new_k), (old_v, new_v))]
replacement_logit_error = float(torch.max(torch.abs(reference_logits[-1] - next_logits)))
print("modified candidate trace:", rejected_candidates)
print("emitted target-equivalent tokens:", emitted)
print("accepted candidates before replacement:", accepted)
print("raw/rolled-back cache lengths:", raw_cache[0][0].size(-2), rolled_cache[0][0].size(-2))
print("cache parity errors:", cache_errors)
print("replacement-logit parity error:", replacement_logit_error)
assert emitted == ordinary_candidates[:3]
assert max(cache_errors) < 1e-5
assert replacement_logit_error < 1e-5
```

    modified candidate trace: [1, 58, 2, 52]
    emitted target-equivalent tokens: [1, 58, 1]
    accepted candidates before replacement: 2
    raw/rolled-back cache lengths: 19 17
    cache parity errors: [0.0, 0.0, 2.384185791015625e-07, 2.384185791015625e-07]
    replacement-logit parity error: 1.430511474609375e-06


```python
all_accept_emitted, all_accept_count, _, all_accept_cache, all_accept_raw = verify_greedy(ordinary_candidates)
all_accept_reference_logits, all_accept_reference = forward_cache(torch.tensor([ordinary_candidates]), prompt_cache)
all_accept_error = max(float(torch.max(torch.abs(old - new)))
                       for layer in range(len(model.h))
                       for old, new in ((all_accept_reference[layer][0], all_accept_cache[layer][0]),
                                        (all_accept_reference[layer][1], all_accept_cache[layer][1])))
print("all-accept emitted count:", len(all_accept_emitted), "accepted candidates:", all_accept_count)
print("all-accept cache length:", all_accept_cache[0][0].size(-2))
print("all-accept cache parity error:", all_accept_error)
assert all_accept_emitted == ordinary_candidates + [int(all_accept_reference_logits[-1].argmax())]
assert all_accept_error < 1e-5
```

    all-accept emitted count: 5 accepted candidates: 4
    all-accept cache length: 19
    all-accept cache parity error: 0.0


## 3. Sweep draft quality and proposal length

Now isolate round economics with an eight-token target distribution. A quality control $lpha$ moves the draft from uniform ($lpha=0$) to exact ($lpha=1$):

$$q_lpha=(1-lpha)u+lpha p.$$

Every proposal position uses the same $p$ and $q_lpha$. For each $\gamma\in\{1,2,4,8\}$ and $lpha$, simulate 5,000 rounds. A round performs one target verification and $\gamma$ sequential draft calls. It emits its accepted prefix plus one target token, including the bonus token when all candidates are accepted.

For acceptance mass $a=\sum_x\min(p_x,q_x)$, the exact expected emitted count is

$$\mathbb E[T]=\sum_{j=0}^{\gamma}a^j.$$

The simulation checks this arithmetic. It does not assign equal wall time to every model call.

```python
vocabulary = 8
target = rng.dirichlet(np.full(vocabulary, 0.7))
uniform = np.full(vocabulary, 1 / vocabulary)
qualities = np.array([0.0, 0.25, 0.5, 0.75, 1.0])
gammas = np.array([1, 2, 4, 8])
sweep_rows = []
for quality in qualities:
    draft = (1 - quality) * uniform + quality * target
    mass = np.minimum(target, draft).sum()
    for gamma in gammas:
        round_count = 5_000
        emitted_counts = np.empty(round_count, dtype=np.int64)
        accepted_counts = np.empty(round_count, dtype=np.int64)
        acceptance = np.minimum(1.0, target / draft)
        for round_index in range(round_count):
            proposals = rng.choice(vocabulary, size=gamma, p=draft)
            accepted_count = 0
            for token in proposals:
                if rng.random() < acceptance[token]:
                    accepted_count += 1
                else:
                    break
            accepted_counts[round_index] = accepted_count
            emitted_counts[round_index] = accepted_count + 1
        expected = float(np.sum(mass ** np.arange(gamma + 1)))
        mean_emitted = float(emitted_counts.mean())
        sweep_rows.append({"quality": quality, "gamma": gamma, "acceptance_mass": mass,
                           "mean_accepted": float(accepted_counts.mean()),
                           "mean_emitted": mean_emitted, "expected_emitted": expected,
                           "target_calls_per_token": 1 / mean_emitted,
                           "draft_calls_per_token": gamma / mean_emitted,
                           "total_calls_per_token": (gamma + 1) / mean_emitted,
                           "target_positions_per_token": gamma / mean_emitted})
print("maximum expected/observed emitted-count difference:",
      max(abs(row["mean_emitted"] - row["expected_emitted"]) for row in sweep_rows))
for row in sweep_rows:
    if row["gamma"] == 4:
        print({key: round(value, 5) if isinstance(value, float) else value for key, value in row.items()})
```

    maximum expected/observed emitted-count difference: 0.045384734161273865
    {'quality': np.float64(0.0), 'gamma': np.int64(4), 'acceptance_mass': np.float64(0.58806), 'mean_accepted': 1.252, 'mean_emitted': 2.252, 'expected_emitted': 2.25683, 'target_calls_per_token': 0.44405, 'draft_calls_per_token': np.float64(1.7762), 'total_calls_per_token': np.float64(2.22025), 'target_positions_per_token': np.float64(1.7762)}
    {'quality': np.float64(0.25), 'gamma': np.int64(4), 'acceptance_mass': np.float64(0.69105), 'mean_accepted': 1.7004, 'mean_emitted': 2.7004, 'expected_emitted': 2.72665, 'target_calls_per_token': 0.37032, 'draft_calls_per_token': np.float64(1.48126), 'total_calls_per_token': np.float64(1.85158), 'target_positions_per_token': np.float64(1.48126)}
    {'quality': np.float64(0.5), 'gamma': np.int64(4), 'acceptance_mass': np.float64(0.79403), 'mean_accepted': 2.2798, 'mean_emitted': 3.2798, 'expected_emitted': 3.32266, 'target_calls_per_token': 0.3049, 'draft_calls_per_token': np.float64(1.21959), 'total_calls_per_token': np.float64(1.52448), 'target_positions_per_token': np.float64(1.21959)}
    {'quality': np.float64(0.75), 'gamma': np.int64(4), 'acceptance_mass': np.float64(0.89702), 'mean_accepted': 3.069, 'mean_emitted': 4.069, 'expected_emitted': 4.07087, 'target_calls_per_token': 0.24576, 'draft_calls_per_token': np.float64(0.98304), 'total_calls_per_token': np.float64(1.2288), 'target_positions_per_token': np.float64(0.98304)}
    {'quality': np.float64(1.0), 'gamma': np.int64(4), 'acceptance_mass': np.float64(1.0), 'mean_accepted': 4.0, 'mean_emitted': 5.0, 'expected_emitted': 5.0, 'target_calls_per_token': 0.2, 'draft_calls_per_token': np.float64(0.8), 'total_calls_per_token': np.float64(1.0), 'target_positions_per_token': np.float64(0.8)}


```python
fig, axes = plt.subplots(1, 2, figsize=(11, 4))
for quality in qualities:
    group = [row for row in sweep_rows if row["quality"] == quality]
    axes[0].plot(gammas, [row["target_calls_per_token"] for row in group], "o-", label=f"alpha={quality}")
    axes[1].plot(gammas, [row["total_calls_per_token"] for row in group], "o-", label=f"alpha={quality}")
for ax in axes:
    ax.axhline(1.0, color="black", linestyle="--", linewidth=1)
    ax.set_xticks(gammas)
    ax.set_xlabel("proposal length gamma")
    ax.grid(alpha=0.25)
axes[0].set_ylabel("target calls / emitted token")
axes[1].set_ylabel("(target + draft) calls / emitted token")
axes[0].legend(fontsize=8)
show(316, "proposal_cost_sweep")
```


    
![png](16_speculative_decoding_11_0.png)
    


## 4. When could fewer target calls become a speedup?

Let $V_\gamma$ be target verification cost and $c$ be one draft call's cost, both measured in units of ordinary one-token target decoding. With mean emitted count $E$, an idealized cost per token is

$$rac{V_\gamma+\gamma c}{E}.$$

If we optimistically set $V_\gamma=1$, speculation beats ordinary decoding only when

$$c<rac{E-1}{\gamma}.$$

For $\gamma=4$ and acceptance mass $a=0.8$, $E=3.3616$, so this threshold is $c<0.5904$. But a four-position target verification may itself cost more than one-position decoding, especially as batch size grows. The sweep's “total calls” is therefore not a latency prediction.

```python
example_gamma = 4
example_a = 0.8
example_e = float(np.sum(example_a ** np.arange(example_gamma + 1)))
example_threshold = (example_e - 1) / example_gamma
print("example expected tokens per target verification:", example_e)
print("target calls per token:", 1 / example_e)
print("naive total calls per token:", (example_gamma + 1) / example_e)
print("draft-cost threshold under V_gamma=1:", example_threshold)
record(316, "categorical_distribution", target=p, draft=q,
       per_token_acceptance=per_token_acceptance, acceptance_mass=np.array(acceptance_mass),
       residual=residual, exact_output=exact_output, exact_identity_error=np.array(exact_identity_error),
       direct_frequency=direct_frequency, speculative_frequency=speculative_frequency,
       empirical_acceptance=np.array(empirical_acceptance), sample_total_variation=np.array(spec_target_tv))
record(316, "greedy_cache_rollback", ordinary_candidates=np.array(ordinary_candidates),
       rejected_candidates=np.array(rejected_candidates), emitted=np.array(emitted),
       accepted_count=np.array(accepted), raw_cache_length=np.array(raw_cache[0][0].size(-2)),
       rolled_cache_length=np.array(rolled_cache[0][0].size(-2)),
       cache_errors=np.array(cache_errors), replacement_logit_error=np.array(replacement_logit_error),
       all_accept_emitted=np.array(all_accept_emitted), all_accept_cache_error=np.array(all_accept_error))
record(316, "proposal_sweep", quality=np.array([row["quality"] for row in sweep_rows]),
       gamma=np.array([row["gamma"] for row in sweep_rows]),
       acceptance_mass=np.array([row["acceptance_mass"] for row in sweep_rows]),
       mean_accepted=np.array([row["mean_accepted"] for row in sweep_rows]),
       mean_emitted=np.array([row["mean_emitted"] for row in sweep_rows]),
       expected_emitted=np.array([row["expected_emitted"] for row in sweep_rows]),
       target_calls_per_token=np.array([row["target_calls_per_token"] for row in sweep_rows]),
       draft_calls_per_token=np.array([row["draft_calls_per_token"] for row in sweep_rows]),
       total_calls_per_token=np.array([row["total_calls_per_token"] for row in sweep_rows]),
       target_positions_per_token=np.array([row["target_positions_per_token"] for row in sweep_rows]))
record(316, "cost_threshold", gamma=np.array(example_gamma), acceptance_mass=np.array(example_a),
       expected_emitted=np.array(example_e), draft_cost_threshold=np.array(example_threshold))
print("saved four NPZ artifacts in checkpoints/lab316")
print("figures:", sorted(path.name for path in Path("figures/lab316").glob("*.png")))
```

    example expected tokens per target verification: 3.3616000000000006
    target calls per token: 0.29747739171822934
    naive total calls per token: 1.4873869585911468
    draft-cost threshold under V_gamma=1: 0.5904000000000001
    saved four NPZ artifacts in checkpoints/lab316
    figures: ['distribution_preservation.png', 'proposal_cost_sweep.png']


## 5. Conclusions and limits

The categorical rule preserves $p$ exactly: its numerical output-law error is below $10^{-15}$, and 100,000 sampled outputs agree with the target up to sampling noise. The real target-model control accepts two candidates, rejects a modified third, emits the ordinary greedy replacement, and restores every cached tensor and replacement logit within $2	imes10^{-6}$ maximum absolute error. The all-accept control emits five tokens after four accepted candidates with numerical cache parity.

The sweep shows the economic boundary directly. Better drafts and longer proposals reduce target calls, but sequential draft calls can make total model calls exceed ordinary decoding. This lab does not measure wall time, use an independently trained draft model, prove per-seed equality for stochastic sampling, or implement distributed target verification. Exactness and speed remain separate claims.
