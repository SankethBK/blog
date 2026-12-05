---
title:  "Lab 3.1: Can One Attention Head Learn to Look Up an Answer?"
date:   2026-11-24T00:00:00+05:30
categories: ["ml"]
tags: ["ml","lab","attention","transformer","llm"]
---

# Lab 3.1: Can One Attention Head Learn to Look Up an Answer?

**LLM internals series.** [Lab 2.3](/posts/ml/labs/2026-10-27-lab-2-3-gates-as-memory-engineering/) ended with a working memory conveyor: chosen LSTM channels held their forget gates near 1 while information crossed 150 blank positions. The cell solved a transport problem. But why should the answer have to ride through every intermediate state at all?

Attention offers a different move. Keep the earlier positions available, let the current position construct a **query**, and retrieve from whichever earlier **key** matches it. The path from a useful token to the answer no longer has to pass through every token in between.

```text
Lab 2.x: carry the past forward

red=8 → state → state → state → ASK-blue → answer
          the digit must survive every transition

Lab 3.1: leave the past in place and read it

red=8   ───────────────╮
blue=2  ───────────────┼─→ weighted read at ASK-blue → 2
green=0 ───────────────╯
                       query and keys decide the weights
```

Our question is not whether a neural network can memorize color–digit prompts. It is whether **one attention head can learn content-addressed retrieval**: match a query to the right key, read that position's value, and do so on held-out combinations and reordered prompts.

The claim could fail in instructive ways. A model might average every value instead of selecting one. It might answer from the query token's position rather than its content. Attention weights might look selective without carrying the information that determines the answer. We will test those alternatives rather than treat a heatmap as proof.

1. Compute one causal-attention row by hand and locate exactly where the future is excluded.
2. Build a tiny lookup language with held-out combinations and a query-only control.
3. Train one head, then inspect both its predictions and its query–key geometry.
4. Edit the query, the requested value, a distractor, and the pair order to separate **where to read** from **what is read**.
5. Give the head an ambiguous lookup and find where the simple retrieval story stops.

## 0. Setup

We will use PyTorch on CPU. The model is small enough that this is faster and simpler than moving tensors to the MPS device on the M3 Pro; CPU also keeps the hand-check comparisons away from backend-specific attention kernels. Everything is seeded, the figures are exported as PNGs, and the weights and measurements are saved under `checkpoints/lab31/`.

```python
from copy import deepcopy
import math
from pathlib import Path
import sys

import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
import numpy as np
import torch
from IPython.display import Image, display
from torch import nn
from torch.nn import functional as F

%matplotlib inline
plt.rcParams["figure.dpi"] = 110

sys.path.insert(0, str(Path("../lm-internals").resolve()))
from lm_lab import load_ckpt, manifest, save_ckpt

SEED = 31
torch.manual_seed(SEED)
torch.set_num_threads(1)
DEVICE = torch.device("cpu")
CKPT = Path("checkpoints/lab31")
FIGS = Path("figures/lab31")
CKPT.mkdir(parents=True, exist_ok=True)
FIGS.mkdir(parents=True, exist_ok=True)


def show_figure(fig, name):
    path = FIGS / f"{name}.png"
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    display(Image(filename=str(path)))


print(f"PyTorch {torch.__version__} | device {DEVICE} | seed {SEED}")
```

    PyTorch 2.9.1 | device cpu | seed 31


## 1. One row of attention, without training

For token position $i$, attention starts with three projections of its input vector $x_i$:

$$q_i=x_iW_Q,\qquad k_i=x_iW_K,\qquad v_i=x_iW_V.$$

The names describe three roles. The **query** says what this position is looking for. A **key** advertises what a position can be found by. A **value** is the information that position sends if we read it. All three matrices are learned later; for now we will choose simple ones.

The calculation for one query row is

$$s_{ij}=\frac{q_i^\top k_j}{\sqrt{d_k}},\qquad
a_{ij}=\operatorname{softmax}_j(s_{ij}),\qquad
y_i=\sum_{j\le i}a_{ij}v_j.$$

In **causal** attention, positions $j>i$ are masked before softmax. That ordering matters: replacing a future score with $-\infty$ makes its exponential zero, so a future token receives exactly zero weight rather than merely a small weight.

```text
Q, K ─→ QKᵀ / √dₖ ─→ mask future ─→ softmax rows ─→ weights A ─┐
                                                               ├─→ A V = output
V ─────────────────────────────────────────────────────────────┘
```

Use four tokens with two coordinates each. Set $Q=K=X$, and let the value projection double the first coordinate and quadruple the second. For the second token, $q=[0,1]$. Its visible keys are $[1,0]$ and $[0,1]$, so the scaled scores are $0$ and $1/\sqrt{2}$.

Writing $r=e^{1/\sqrt{2}}$, the two nonzero attention weights are $1/(1+r)$ and $r/(1+r)$. The first two value vectors are $[2,0]$ and $[0,4]$, so the output should be

$$\left[\frac{2}{1+r},\frac{4r}{1+r}\right]\approx[0.6605,2.6790].$$

The remaining two positions must contribute nothing.

```python
def causal_attention(q, k, v):
    length = q.size(-2)
    future = torch.ones(length, length, dtype=torch.bool, device=q.device).triu(1)
    scores = q @ k.transpose(-2, -1) / math.sqrt(q.size(-1))
    weights = scores.masked_fill(future, -torch.inf).softmax(dim=-1)
    return weights @ v, weights, scores


x = torch.tensor([[1., 0.], [0., 1.], [1., 1.], [-1., 1.]], dtype=torch.float64)
value_projection = torch.diag(torch.tensor([2., 4.], dtype=x.dtype))
out, weights, scores = causal_attention(x, x, x @ value_projection)

r = math.exp(1 / math.sqrt(2))
expected = torch.tensor([2 / (1 + r), 4 * r / (1 + r)], dtype=x.dtype)
torch.testing.assert_close(out[1], expected)
assert torch.count_nonzero(weights.triu(1)) == 0
torch.testing.assert_close(weights.sum(dim=-1), torch.ones(len(x), dtype=x.dtype))

print("Token rows X:\n", x)
print("\nSecond query's raw scores:", scores[1].tolist())
print("Second query's causal weights:", weights[1].tolist())
print("Second query's mixed value:", out[1].tolist())
print("Pencil prediction:          ", expected.tolist())
```

    Token rows X:
     tensor([[ 1.,  0.],
            [ 0.,  1.],
            [ 1.,  1.],
            [-1.,  1.]], dtype=torch.float64)

    Second query's raw scores: [0.0, 0.7071067811865475, 0.7071067811865475, 0.7071067811865475]
    Second query's causal weights: [0.33023845067334306, 0.6697615493266569, 0.0, 0.0]
    Second query's mixed value: [0.6604769013466861, 2.6790461973066275]
    Pencil prediction:           [0.6604769013466862, 2.6790461973066275]


The two matrix multiplications do different jobs. $QK^\top$ constructs a new **routing decision** for this input. Multiplying by $V$ then transports a mixture of existing vectors. Neither the routing weights nor the output is a fixed property of a token in isolation.

Before moving on, change only the last input token. With fixed projections, every output before the last position should stay identical. This is **prefix invariance**, and it will become the reason a decoder can reuse past keys and values during generation.

```python
edited = x.clone()
edited[-1] = torch.tensor([2., -3.], dtype=x.dtype)
edited_out, edited_weights, _ = causal_attention(edited, edited, edited @ value_projection)

torch.testing.assert_close(out[:-1], edited_out[:-1])
assert not torch.allclose(out[-1], edited_out[-1])
print("Largest change in the first three outputs:", (out[:-1] - edited_out[:-1]).abs().max().item())
print("Last output before:", out[-1].tolist())
print("Last output after: ", edited_out[-1].tolist())
```

    Largest change in the first three outputs: 0.0
    Last output before: [-0.6864115059743341, 3.7416606454136145]
    Last output after:  [3.99901370482932, -11.993979114211925]


## 2. A tiny language where retrieval is the whole task

Here is one prompt:

```text
red=8  blue=2  green=0  ASK-blue  →  2
```

Each color–digit pair is **one token**. This is a deliberate simplification: the token supplies both a key that can match `ASK-blue` and a value that contains the digit. The final query token has no positional embedding. If the model needs the blue digit, it has to recover it from the pair tokens rather than from a fixed slot.

The answer changes when we permute the pairs. Every color can hold every digit, and the loss is computed only at the query position. Chance is $1/10$.

For a generalization test, hold out every triple whose three digits sum to a multiple of five. All six pair orders and all three queries for those triples are held out too. This does not introduce unseen tokens: every individual color–digit pair still occurs in training. What is new at test time is the **combination**.

```python
COLORS = ("red", "blue", "green")
ORDERS = torch.tensor([[0, 1, 2], [0, 2, 1], [1, 0, 2],
                       [1, 2, 0], [2, 0, 1], [2, 1, 0]])
TRIPLES = torch.cartesian_prod(*(torch.arange(10) for _ in COLORS))
held_out = TRIPLES.sum(dim=-1) % 5 == 0
training_triples = TRIPLES[~held_out]
test_triples = TRIPLES[held_out]


def make_prompts(digits, orders, queries):
    pairs = 10 * orders + digits.gather(1, orders)
    tokens = torch.cat([pairs, (30 + queries)[:, None]], dim=1)
    targets = digits.gather(1, queries[:, None]).squeeze(1)
    return tokens, targets


def source_positions(orders, queries):
    return (orders == queries[:, None]).to(torch.int64).argmax(dim=1)


def token_label(token):
    token = int(token)
    if token >= 30:
        return f"ASK-{COLORS[token - 30]}"
    return f"{COLORS[token // 10]}={token % 10}"


def prompt_text(tokens):
    return " ".join(token_label(token) for token in tokens)


case = torch.cartesian_prod(torch.arange(len(test_triples)),
                            torch.arange(len(ORDERS)), torch.arange(len(COLORS)))
test_digits = test_triples[case[:, 0]]
test_orders = ORDERS[case[:, 1]]
test_queries = case[:, 2]
test_tokens, test_targets = make_prompts(test_digits, test_orders, test_queries)
test_sources = source_positions(test_orders, test_queries)

train_case = torch.cartesian_prod(torch.arange(len(training_triples)),
                                  torch.arange(len(ORDERS)), torch.arange(len(COLORS)))
train_tokens, train_targets = make_prompts(
    training_triples[train_case[:, 0]], ORDERS[train_case[:, 1]], train_case[:, 2])

training_pair_tokens = make_prompts(
    training_triples, ORDERS[0].expand(len(training_triples), -1),
    torch.zeros(len(training_triples), dtype=torch.long))[0][:, :3].flatten()
assert set(training_pair_tokens.tolist()) == set(range(30))
assert len(test_tokens) == 3600
for color in range(3):
    counts = torch.bincount(test_targets[test_queries == color], minlength=10)
    assert torch.equal(counts, torch.full((10,), 120))

print(f"Training triples: {len(training_triples)} | held-out triples: {len(test_triples)}")
print(f"Exhaustive held-out prompts: {len(test_tokens):,}")
print("Example:", prompt_text(test_tokens[0]), "→", test_targets[0].item())
print("Each queried color has 120 examples of every target digit (20 per pair order).")
```

    Training triples: 800 | held-out triples: 200
    Exhaustive held-out prompts: 3,600
    Example: red=0 blue=0 green=0 ASK-red → 0
    Each queried color has 120 examples of every target digit (20 per pair order).


The balanced target counts matter. `ASK-blue` alone cannot predict a digit: for each query color, every answer occurs exactly twenty times per pair order in the test set, or 120 times across all six orders. A model that cannot read across positions therefore has no statistical shortcut on this evaluation.

We will compare four systems:

- **Untrained head:** the same architecture before fitting.
- **Query-only control:** trained on exactly the same batches, but its readout receives only the final token's value projection. Its key and value parameters exist, yet no information can travel from a pair token to the answer.
- **Uniform-mixing ablation:** take the trained attention model, replace its final weighted read with a plain average of all value vectors, and keep the trained readout fixed. This tests how much the trained model depends on selective routing; it is not a separately trained competitor.
- **Learned attention:** the full model.

```python
class LookupHead(nn.Module):
    def __init__(self):
        super().__init__()
        self.embedding = nn.Embedding(33, 16)
        self.query = nn.Linear(16, 16, bias=False)
        self.key = nn.Linear(16, 16, bias=False)
        self.value = nn.Linear(16, 16, bias=False)
        self.readout = nn.Linear(16, 10)

    def forward(self, tokens, mode="attention"):
        x = self.embedding(tokens)
        values = self.value(x)
        if mode == "attention":
            mixed, weights, _ = causal_attention(self.query(x), self.key(x), values)
            final = mixed[:, -1]
        elif mode == "uniform":
            final = values.mean(dim=1)
            weights = None
        elif mode == "query":
            final = values[:, -1]
            weights = None
        else:
            raise ValueError(mode)
        return self.readout(final), weights[:, -1] if weights is not None else None


def accuracy(model, tokens, targets, mode="attention"):
    model.eval()
    with torch.no_grad():
        logits, _ = model(tokens, mode=mode)
    return (logits.argmax(dim=-1) == targets).float().mean().item()


model = LookupHead()
query_only = LookupHead()
query_only.load_state_dict(model.state_dict())
initial_state = {name: tensor.detach().numpy().copy()
                 for name, tensor in model.state_dict().items()}
initial_accuracy = accuracy(model, test_tokens, test_targets)
print(f"Untrained held-out accuracy: {initial_accuracy:.2%}")
```

    Untrained held-out accuracy: 11.17%


## 3. Training the read — and a model that cannot read

Both trainable runs start from identical weights and see the same 300 batches in the same order. Each batch has 128 prompts, and both use Adam with learning rate $0.01$. The only architectural difference is whether the final readout receives the attention mixture or just the query token's own value.

Every fifty updates we evaluate all 3,600 held-out prompts. This is a tiny microworld, so exhaustive evaluation is cheap and removes sampling noise from the comparison.

```python
def make_training_batches(steps=300, batch_size=128):
    generator = torch.Generator().manual_seed(3101)
    batches = []
    for _ in range(steps):
        digits = training_triples[torch.randint(len(training_triples), (batch_size,), generator=generator)]
        orders = ORDERS[torch.randint(len(ORDERS), (batch_size,), generator=generator)]
        queries = torch.randint(len(COLORS), (batch_size,), generator=generator)
        batches.append(make_prompts(digits, orders, queries))
    return batches


def fit(model, mode, batches):
    optimizer = torch.optim.Adam(model.parameters(), lr=0.01)
    losses = []
    eval_steps = list(range(0, len(batches) + 1, 50))
    test_accuracy = []
    model.train()
    for step in range(len(batches) + 1):
        if step % 50 == 0:
            score = accuracy(model, test_tokens, test_targets, mode=mode)
            test_accuracy.append(score)
            print(f"{mode:9s} step {step:3d}: held-out accuracy {score:.2%}")
            model.train()
        if step == len(batches):
            break
        tokens, targets = batches[step]
        logits, _ = model(tokens, mode=mode)
        loss = F.cross_entropy(logits, targets)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        losses.append(loss.item())
    return {"loss": np.array(losses), "eval_steps": np.array(eval_steps),
            "test_accuracy": np.array(test_accuracy)}


training_batches = make_training_batches()
history = fit(model, "attention", training_batches)
query_history = fit(query_only, "query", training_batches)
```

    attention step   0: held-out accuracy 11.17%
    attention step  50: held-out accuracy 99.67%
    attention step 100: held-out accuracy 100.00%
    attention step 150: held-out accuracy 100.00%
    attention step 200: held-out accuracy 100.00%
    attention step 250: held-out accuracy 100.00%
    attention step 300: held-out accuracy 100.00%
    query     step   0: held-out accuracy 10.00%
    query     step  50: held-out accuracy 10.00%
    query     step 100: held-out accuracy 10.00%
    query     step 150: held-out accuracy 10.00%
    query     step 200: held-out accuracy 10.00%


    query     step 250: held-out accuracy 10.00%
    query     step 300: held-out accuracy 10.00%


```python
learned_accuracy = accuracy(model, test_tokens, test_targets)
train_accuracy = accuracy(model, train_tokens, train_targets)
query_accuracy = accuracy(query_only, test_tokens, test_targets, mode="query")
query_train_accuracy = accuracy(query_only, train_tokens, train_targets, mode="query")

model.eval()
with torch.no_grad():
    uniform_logits, _ = model(test_tokens, mode="uniform")
uniform_accuracy = (uniform_logits.argmax(dim=-1) == test_targets).float().mean().item()

assert learned_accuracy > 0.99
assert query_accuracy < 0.11
assert learned_accuracy > uniform_accuracy + 0.2

print(f"Learned attention — train {train_accuracy:.2%}, held out {learned_accuracy:.2%}")
print(f"Query-only control — train {query_train_accuracy:.2%}, held out {query_accuracy:.2%}")
print(f"Trained head with uniform mixing instead — held out {uniform_accuracy:.2%}")
print("Chance is 10.00%.")

fig, axes = plt.subplots(1, 2, figsize=(11, 3.8), layout="constrained")
axes[0].plot(np.arange(1, len(history["loss"]) + 1), history["loss"], label="Attention")
axes[0].plot(np.arange(1, len(query_history["loss"]) + 1), query_history["loss"], label="Query only")
axes[0].set(yscale="log", xlabel="Training update", ylabel="Batch cross-entropy")
axes[0].legend()
axes[1].plot(history["eval_steps"], 100 * history["test_accuracy"], marker="o", label="Attention")
axes[1].plot(query_history["eval_steps"], 100 * query_history["test_accuracy"], marker="o", label="Query only")
axes[1].scatter([300], [100 * uniform_accuracy], marker="x", s=80, color="darkorange",
                label="Uniform-mixing ablation")
axes[1].axhline(10, color="black", linestyle="--", linewidth=1, label="Chance")
axes[1].set(xlabel="Training update", ylabel="Held-out accuracy (%)", ylim=(0, 103))
axes[1].legend()
show_figure(fig, "lookup_training")
```

    Learned attention — train 100.00%, held out 100.00%
    Query-only control — train 10.00%, held out 10.00%
    Trained head with uniform mixing instead — held out 41.33%
    Chance is 10.00%.




![png](01_one_head_content_lookup_13_1.png)



The query-only control stays at chance on both training and test prompts. That is the useful negative result: a powerful optimizer cannot recover a digit that never reaches the loss-facing representation. The architecture must provide a path across positions.

Uniform mixing does better than chance, so we should not claim that averaging destroys every trace of the digits. The trained readout still receives a sum containing all of them, and the held-out construction creates regularities it can exploit. But it remains far behind selective attention. Replacing one input-dependent weighted read with one fixed average destroys most of the trained solution.

The full head also generalizes to the held-out combinations. That rules out memorizing only the 800 complete training triples, though it does not yet tell us **how** the head routes a query. For that, we need to open the scores.

## 4. Where does the head look?

Start with the same held-out prompt before and after training:

```text
red=8  blue=2  green=0  ASK-blue
```

If the head has learned content lookup, `ASK-blue` should develop a high score for the key belonging to `blue=2`, wherever that pair occurs. We will print the final row's raw scaled scores and its attention weights. We will also measure the fraction of attention mass placed on the requested pair across the entire test set.

```python
probe_digits = torch.tensor([[8, 2, 0]])
probe_orders = ORDERS[0:1]
probe_queries = torch.tensor([1])
probe_tokens, probe_targets = make_prompts(probe_digits, probe_orders, probe_queries)

untrained = LookupHead()
untrained.load_state_dict({name: torch.from_numpy(array) for name, array in initial_state.items()})
with torch.no_grad():
    _, before_weights = untrained(probe_tokens)
    probe_logits, after_weights = model(probe_tokens)
    embedded = model.embedding(probe_tokens)
    projected_q = model.query(embedded)
    projected_k = model.key(embedded)
    scaled_scores = (projected_q @ projected_k.transpose(-2, -1) / 4)[0, -1]

with torch.no_grad():
    test_logits, test_weights = model(test_tokens)
requested_mass = test_weights.gather(1, test_sources[:, None]).squeeze(1)
top_source_accuracy = (test_weights.argmax(dim=1) == test_sources).float().mean().item()

print("Held-out prompt:", prompt_text(probe_tokens[0]))
for position, label in enumerate(prompt_text(probe_tokens[0]).split()):
    print(f"{label:10s} score {scaled_scores[position]:8.3f} | "
          f"weight before {before_weights[0, position]:.3f} → after {after_weights[0, position]:.3f}")
print(f"Prediction: {probe_logits.argmax(dim=-1).item()} | target: {probe_targets.item()}")
print(f"Mean attention mass on the requested pair: {requested_mass.mean().item():.4f}")
print(f"Requested pair is the largest-weight source: {top_source_accuracy:.2%}")
```

    Held-out prompt: red=8 blue=2 green=0 ASK-blue
    red=8      score   -6.364 | weight before 0.163 → after 0.000
    blue=2     score    5.607 | weight before 0.355 → after 1.000
    green=0    score   -3.986 | weight before 0.206 → after 0.000
    ASK-blue   score   -3.331 | weight before 0.276 → after 0.000
    Prediction: 2 | target: 2
    Mean attention mass on the requested pair: 0.9986
    Requested pair is the largest-weight source: 100.00%


A second view removes the prompt entirely. Compute one query vector for each of the three `ASK` tokens and one key for each of the thirty pair tokens. The heatmap below is their scaled dot product. The outlined ten-column block in each row contains the keys for the requested color.

This is the geometry training had to create: a query for blue does not need to become similar to the raw embedding of `blue=2`; the **learned query projection** and **learned key projection** need to make their transformed vectors align.

```python
with torch.no_grad():
    ask_queries = model.query(model.embedding(torch.arange(30, 33)))
    pair_keys = model.key(model.embedding(torch.arange(30)))
    query_key_scores = ask_queries @ pair_keys.T / 4

fig, ax = plt.subplots(figsize=(13, 3.2), layout="constrained")
limit = query_key_scores.abs().max().item()
image = ax.imshow(query_key_scores, aspect="auto", cmap="RdBu_r", vmin=-limit, vmax=limit)
ax.set_xticks(range(30), [f"{color[0]}{digit}" for color in COLORS for digit in range(10)])
ax.set_xlabel("Pair key (r = red, b = blue, g = green)")
ax.set_yticks(range(3), [f"ASK-{color}" for color in COLORS])
for row in range(3):
    ax.add_patch(Rectangle((10 * row - 0.5, row - 0.5), 10, 1,
                           fill=False, edgecolor="black", linewidth=1.5))
fig.colorbar(image, ax=ax, label="Scaled query–key score")
show_figure(fig, "query_key_geometry")

matching_mask = torch.zeros(3, 30, dtype=torch.bool)
for row in range(3):
    matching_mask[row, 10 * row:10 * (row + 1)] = True
print(f"Mean score on requested-color keys: {query_key_scores[matching_mask].mean():.3f}")
print(f"Mean score on all other keys:       {query_key_scores[~matching_mask].mean():.3f}")
```



![png](01_one_head_content_lookup_18_0.png)



    Mean score on requested-color keys: 8.685
    Mean score on all other keys:       -4.066


This is more specific than “the network paid attention to the right token.” The query and key projections have organized thirty tokens into a geometry where the three requested-color groups score differently. The value projection and readout still have to turn the selected position into a digit; a high attention weight alone does not establish that part.

## 5. Change the address, the payload, and the order

Attention weights are suggestive measurements, not causal explanations. To test the mechanism, we intervene on the prompt and watch both the weights and the answer.

Consider five held-out cases:

1. **Original:** ask for blue.
2. **Switch query:** keep every pair fixed, but ask for red.
3. **Edit requested digit:** change only `blue=2` to `blue=7`.
4. **Edit distractor:** change `red=8` to `red=3`, leaving the requested blue pair fixed.
5. **Permute pairs:** put `blue=2` first instead of second, without changing its digit.

Adding five modulo ten to an edited triple keeps it in the held-out split. Before reading the output, predict which edits should move the attention pattern, which should move the answer, and which can do both.

```python
scenario_names = ["Original", "Switch query", "Edit requested digit", "Edit distractor", "Permute pairs"]
scenario_digits = torch.tensor([[8, 2, 0], [8, 2, 0], [8, 7, 0], [3, 2, 0], [8, 2, 0]])
scenario_queries = torch.tensor([1, 0, 1, 1, 1])
scenario_orders = ORDERS[0].expand(5, -1).clone()
scenario_orders[-1] = torch.tensor([1, 0, 2])
scenario_tokens, scenario_targets = make_prompts(scenario_digits, scenario_orders, scenario_queries)
assert (scenario_digits.sum(dim=-1) % 5 == 0).all()

with torch.no_grad():
    scenario_logits, scenario_weights = model(scenario_tokens)
scenario_predictions = scenario_logits.argmax(dim=-1)
assert torch.equal(scenario_predictions, scenario_targets)

for name, tokens, prediction, target in zip(scenario_names, scenario_tokens,
                                            scenario_predictions, scenario_targets):
    print(f"{name:20s} {prompt_text(tokens):38s} → {prediction.item()} (target {target.item()})")

fig, axes = plt.subplots(2, 3, figsize=(13, 6.5), layout="constrained")
rows = [("Before training", probe_tokens[0], before_weights[0], None)]
rows += [(name, tokens, weights, prediction.item()) for name, tokens, weights, prediction
         in zip(scenario_names, scenario_tokens, scenario_weights, scenario_predictions)]
for ax, (label, tokens, weights, prediction) in zip(axes.flat, rows):
    ax.bar(range(len(tokens)), weights.numpy(), color="#3568a9")
    ax.set_xticks(range(len(tokens)), [token_label(token) for token in tokens], rotation=25, ha="right")
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("Attention weight")
    title = label if prediction is None else f"{label} · predicted {prediction}"
    ax.set_title(title, loc="left")
show_figure(fig, "query_attention")
```

    Original             red=8 blue=2 green=0 ASK-blue          → 2 (target 2)
    Switch query         red=8 blue=2 green=0 ASK-red           → 8 (target 8)
    Edit requested digit red=8 blue=7 green=0 ASK-blue          → 7 (target 7)
    Edit distractor      red=3 blue=2 green=0 ASK-blue          → 2 (target 2)
    Permute pairs        blue=2 red=8 green=0 ASK-blue          → 2 (target 2)




![png](01_one_head_content_lookup_21_1.png)



The comparisons separate two jobs:

- **Switching the query changes the address.** The stored pairs are untouched, but a different position becomes relevant.
- **Editing the requested digit changes the payload at that address.** The answer follows the new digit.
- **Editing a distractor leaves the requested payload intact.** Some weights may move because every pair token participates in both key and value calculations; a weight change by itself therefore does not imply an answer change.
- **Permuting the pairs tests content against slot.** The model has no positional embedding, and the trained read follows the requested color to its new position.

We can make the payload interpretation sharper with one surgical intervention. Take the **original prompt's attention weights**, but mix the **value vectors from the requested-digit edit**. Routing is held fixed; only the information being routed changes. If values carry the answer, this should still produce 7.

```python
with torch.no_grad():
    edited_values = model.value(model.embedding(scenario_tokens[2:3]))
    fixed_routing_mix = torch.einsum("bj,bjd->bd", scenario_weights[0:1], edited_values)
    fixed_routing_logits = model.readout(fixed_routing_mix)

full_edit_prediction = scenario_predictions[2].item()
fixed_routing_prediction = fixed_routing_logits.argmax(dim=-1).item()
assert full_edit_prediction == fixed_routing_prediction == 7
print("Original routing weights:", scenario_weights[0].tolist())
print("Full requested-digit edit →", full_edit_prediction)
print("Original weights + edited values →", fixed_routing_prediction)
```

    Original routing weights: [6.3204543039319105e-06, 0.9997943043708801, 6.815475353505462e-05, 0.00013126025442034006]
    Full requested-digit edit → 7
    Original weights + edited values → 7


That last check is deliberately stronger than reading a bright square off a heatmap. With the original routing held fixed, replacing the values is sufficient to change the answer from 2 to 7. The learned head is not merely highlighting a token: it is transporting information from that token.

There is still a limitation in our task design. Because `blue=2` and `blue=7` are different input tokens, an ordinary prompt edit can change both the key and the value. The surgical intervention isolates the downstream value path, but it does not show that training created independent, human-readable “color” and “digit” subspaces. Our simple lookup language does not justify that stronger claim.

## 6. What happens when the lookup has no unique answer?

So far every query has exactly one matching key. Give the trained head two blue pairs instead:

```text
blue=2  red=8  blue=8  ASK-blue
```

There is no correct symbolic lookup here. The useful prediction is mechanical: if both keys match, softmax will divide attention between them, and the output will be a **mixture of values**. A linear readout over that mixture need not return “2 or 8”; it can assign high probability to some other digit.

Our learned keys depend on the whole pair token, including its digit, so “same color” does not guarantee identical scores. These two blue keys happen to have nearby scores in the geometry above. That should produce substantial weight on both positions, though not necessarily an exact 50/50 split.

```python
duplicate_tokens = torch.tensor([[12, 8, 18, 31]])
with torch.no_grad():
    duplicate_logits, duplicate_weights = model(duplicate_tokens)
    duplicate_probabilities = duplicate_logits.softmax(dim=-1)[0]
    embedded_duplicate = model.embedding(duplicate_tokens)
    duplicate_values = model.value(embedded_duplicate)
    duplicate_scores = (model.query(embedded_duplicate) @ model.key(embedded_duplicate).transpose(-2, -1) / 4)[0, -1]
    manual_mix = torch.einsum("bj,bjd->bd", duplicate_weights, duplicate_values)
    manual_logits = model.readout(manual_mix)
torch.testing.assert_close(duplicate_logits, manual_logits)

print("Prompt:", prompt_text(duplicate_tokens[0]))
for label, score, weight in zip(prompt_text(duplicate_tokens[0]).split(), duplicate_scores, duplicate_weights[0]):
    print(f"{label:10s} score {score:7.3f} | attention {weight:.4f}")
leaders = duplicate_probabilities.topk(3)
print("Top three digits:", [(int(index), round(float(probability), 4))
                            for probability, index in zip(leaders.values, leaders.indices)])
print("The readout sees one mixed value vector, not two separately labeled answers.")
```

    Prompt: blue=2 red=8 blue=8 ASK-blue
    blue=2     score   5.607 | attention 0.5221
    red=8      score  -6.364 | attention 0.0000
    blue=8     score   5.519 | attention 0.4778
    ASK-blue   score  -3.331 | attention 0.0001
    Top three digits: [(8, 0.6791), (2, 0.1986), (5, 0.0782)]
    The readout sees one mixed value vector, not two separately labeled answers.


This is not a buggy attention implementation. Weighted averaging is the operation. When the query is ambiguous, one head has no built-in way to return two independent values as two distinct objects. Multiple heads and later layers can represent richer combinations, but this single-head microworld cannot tell us how a large model resolves ambiguity in language.

It is worth stating the other boundaries too:

- **This task intentionally removes order.** That is useful for isolating content lookup, but real language depends on positions. The next decoder will need position information.
- **One successful head is not one understood head in GPT-2.** We designed a problem where retrieval is the only route to low loss. Real attention heads can perform many operations, and a heatmap alone will not identify them.
- **Direct reads shorten the path; they do not make context free.** Computing all query–key pairs still grows quadratically during a full prefill, and generation needs a way to store past keys and values.
- **The result is task-specific.** Perfect held-out accuracy establishes learned lookup in this microworld, not general language understanding.

## 7. Save the evidence and reload the model

Save the initial and trained weights separately, along with the complete training traces, control measurements, query–key scores, and prompt interventions. Reloading the trained state must reproduce every scenario logit, not merely the final accuracy.

```python
final_state = {name: tensor.detach().numpy().copy() for name, tensor in model.state_dict().items()}
metrics = {
    "initial_test_accuracy": initial_accuracy,
    "train_accuracy": train_accuracy,
    "test_accuracy": learned_accuracy,
    "query_only_train_accuracy": query_train_accuracy,
    "query_only_test_accuracy": query_accuracy,
    "uniform_ablation_test_accuracy": uniform_accuracy,
    "requested_attention_mass": requested_mass.mean().item(),
    "requested_top_source_accuracy": top_source_accuracy,
}
save_ckpt(CKPT, "lookup_initial", step=0, **initial_state)
trained_path = save_ckpt(
    CKPT, "lookup_trained", step=len(training_batches), metrics=metrics,
    train_loss=history["loss"], query_train_loss=query_history["loss"],
    eval_steps=history["eval_steps"], test_accuracy_trace=history["test_accuracy"],
    query_test_accuracy_trace=query_history["test_accuracy"],
    token_labels=np.array([token_label(i) for i in range(33)]), **final_state)
save_ckpt(
    CKPT, "lookup_probes", step=len(training_batches),
    scenario_names=np.array(scenario_names), scenario_tokens=scenario_tokens.numpy(),
    scenario_targets=scenario_targets.numpy(), scenario_predictions=scenario_predictions.numpy(),
    scenario_weights=scenario_weights.numpy(), query_key_scores=query_key_scores.numpy(),
    requested_attention_mass=requested_mass.numpy(), duplicate_tokens=duplicate_tokens.numpy(),
    duplicate_weights=duplicate_weights.numpy(), duplicate_probabilities=duplicate_probabilities.numpy(),
    duplicate_scores=duplicate_scores.numpy(), fixed_routing_logits=fixed_routing_logits.numpy())

saved = load_ckpt(trained_path)
restored = LookupHead()
restored.load_state_dict({name: torch.from_numpy(saved[name]) for name in restored.state_dict()})
restored.eval()
with torch.no_grad():
    restored_logits, _ = restored(scenario_tokens)
torch.testing.assert_close(restored_logits, scenario_logits)
print("Reloaded checkpoint reproduces all intervention logits.")
for entry in manifest(CKPT):
    print(f"{entry['name']:16s} arrays={len(entry['arrays']):2d} metrics={entry['metrics']}")
```

    Reloaded checkpoint reproduces all intervention logits.
    lookup_initial   arrays= 6 metrics={}
    lookup_trained   arrays=12 metrics={'initial_test_accuracy': 0.11166666448116302, 'train_accuracy': 1.0, 'test_accuracy': 1.0, 'query_only_train_accuracy': 0.10000000149011612, 'query_only_test_accuracy': 0.10000000149011612, 'uniform_ablation_test_accuracy': 0.41333332657814026, 'requested_attention_mass': 0.9986335039138794, 'requested_top_source_accuracy': 1.0}
    lookup_probes    arrays=12 metrics={}


## 8. What we actually established

**The central result is a change in how memory is accessed.** The recurrent models carried information through a sequence of states. Here, the query reaches the relevant earlier position through a content-dependent weight. Training made that operation work on held-out digit combinations and across pair orders.

**The controls earned the interpretation.** The query-only model stayed at chance because no pair information could reach its readout. Uniform averaging retained some information but lost most of the trained solution. The requested pair received nearly all of the attention mass, and prompt edits moved the answer in the ways a lookup mechanism predicts. Holding routing fixed while replacing values provided the final causal check.

**The honest ceiling is just as important.** This is a position-free, single-query task with one fused token per color–digit pair. It demonstrates retrieval, not language understanding, and the duplicate-key case exposes the weighted-mixture assumption underneath the clean lookup story.

The next question is no longer “can one head answer one query?” It is “can this operation become part of a language model, where **every position** predicts the next token and order matters?” [Lab 3.2](/posts/ml/labs/2026-11-24-lab-3-2-tiny-decoder/) puts the causal head inside a tiny decoder, adds token and position embeddings, and tests it against a count-bigram baseline on Shakespeare.

**Reading:**
1. Vaswani et al., [*Attention Is All You Need*](https://arxiv.org/abs/1706.03762) — §3.2 for scaled dot-product attention; the recurrent path-length motivation is in §4.
2. Our [attention note](/posts/ml/2026-09-20-1-attention-turning-token-vectors-into-context/) — the general query, key, value mechanism with a worked example.

---

### Reproduce

```bash
cd labs/ml/llm-internals
../mnist-internals/.venv/bin/jupyter nbconvert --to notebook --execute --inplace \
    --ExecutePreprocessor.kernel_name=python3 01_one_head_content_lookup.ipynb
```

Artifacts: `figures/lab31/` contains the training comparison, query–key geometry, and prompt-intervention plots. `checkpoints/lab31/` contains initial and trained weights, all measured traces and probes, and `manifest.json`.
