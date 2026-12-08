---
title:  "Lab 3.7: Where Do Tokens and Gradients Go in a Mixture of Experts?"
date:   2026-11-24T00:00:00+05:30
categories: ["ml"]
tags: ["ml","lab","mixture-of-experts","routing","transformer","llm"]
aliases: ["/posts/ml/labs/2026-11-24-lab-3-12-mixture-of-experts/"]
---

# Lab 3.7: Where Do Tokens and Gradients Go in a Mixture of Experts?

**LLM internals series.** [Lab 3.6](/posts/ml/labs/2026-11-24-lab-3-6-full-finetuning-vs-lora/) constrained *how* a dense weight could change. We now change the computation graph itself. The final block's shared MLP becomes four expert MLPs, and a router chooses one expert for each token position.

A sparse model can have many expert parameters while using only one expert for a token. But that statement leaves three harder questions unanswered. Which tokens take which path? Can a non-differentiable expert choice still train the router and selected expert? And if every expert receives some tokens, have the experts actually learned different functions?

**Our central claim is that routing, load balancing, and specialization are separate claims.** Hard assignments tell us where tokens go. An auxiliary loss can change those assignments. Neither proves that the active experts have become meaningfully different.

We will investigate in six stages:

1. Dispatch token rows through a top-one router and follow task and auxiliary gradients.
2. Measure the output change caused by gate scaling before any training.
3. Compare balancing coefficients 0, 0.01, 0.1, and 1 under identical initialization and batches.
4. Track hard expert loads, soft router probabilities, active experts, and held-out task loss.
5. Inspect character-level routing and test whether permuting token–expert assignments changes the loss.
6. Measure which expert weights moved and distinguish sparse activation from total parameter count.


## 0. Setup: replace only the final MLP

We return to `dense_base.npz` from Lab 3.5 and the same uppercase adaptation data used in Lab 3.6. The earlier blocks remain frozen. Only the four new experts and their router receive task-training updates.

Every expert starts as an exact copy of the dense final MLP. Every model uses the same router initialization, 120 training windows, learning rate 0.002, and evaluation windows. The controlled variable is the balancing coefficient.


```python
from copy import deepcopy
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
from torch import nn

from llm_lab.experiments import adaptation, loads_base, loss, record, show, windows

SEED = 34
LR = 0.002
E = 4
COEFFICIENTS = (0.0, 0.01, 0.1, 1.0)
FOCUS = 1.0

torch.manual_seed(SEED)
torch.set_num_threads(1)

base, alphabet = loads_base()
train, schedule, held = adaptation(alphabet)
eval_steps = list(range(0, 121, 20))

print("PyTorch", torch.__version__, "| device=cpu | updates:", len(schedule))
print("Dense parameters:", sum(p.numel() for p in base.parameters()))
print("Held-out input/target shapes:", held[0].shape, held[1].shape)
print("Dense uppercase held loss:", loss(base, held).item())

```

    PyTorch 2.9.1 | device=cpu | updates: 120
    Dense parameters: 28576
    Held-out input/target shapes: torch.Size([128, 32]) torch.Size([128, 32])
    Dense uppercase held loss: 4.791465759277344


## 1. Route rows, not whole sequences

For input hidden states of shape $(B,T,D)$, flatten the batch and position axes into $N=BT$ rows. The router computes:

$$P=\operatorname{softmax}(ZR+b)\in\mathbb{R}^{N\times E},$$

where $Z$ has shape $(N,D)$ and $E=4$. For each row $n$, top-one routing chooses:

$$r_n=\arg\max_i P_{n,i},\qquad g_n=\max_iP_{n,i}.$$

The output is:

$$y_n=g_n\,\operatorname{Expert}_{r_n}(z_n).$$

We compute every expert only on the rows assigned to it, then scatter the outputs back into their original order. No tokens are dropped in this small implementation; there is no capacity limit.

The hard `argmax` has no useful derivative with respect to router logits. The task loss can still train the router through the selected probability $g_n$. The selected expert also receives a task gradient, while an expert with no assigned rows receives none.

### The balancing term uses two different measurements

Let $f_i$ be the fraction of rows **hard-assigned** to expert $i$, and let $\bar P_i$ be its mean **soft probability** over all rows. We use the Switch-style term:

$$L_{\mathrm{balance}}=E\sum_{i=1}^{E}f_i\bar P_i.$$

The total training objective is $L_{\mathrm{task}}+\lambda L_{\mathrm{balance}}$. Hard counts do not backpropagate through the routing choice; the auxiliary gradient flows through $\bar P_i$. A large coefficient encourages lower soft probability on heavily used experts.

A value near 1 is compatible with uniform hard and soft loads, but it is not a complete proof of balanced behavior. For example, uniform soft probabilities combined with collapsed hard assignments also produce 1. We will therefore log counts and probabilities separately.


```python
class Experts(nn.Module):
    def __init__(self, mlp):
        super().__init__()
        self.experts = nn.ModuleList(deepcopy(mlp) for _ in range(E))
        self.router = nn.Linear(mlp.c_fc.in_features, E)
        self.route_override = None

    def forward(self, x):
        rows = x.reshape(-1, x.size(-1))
        probs = self.router(rows).softmax(-1)
        gates, selected = probs.max(-1)
        route = selected if self.route_override is None else self.route_override
        out = torch.zeros_like(rows)
        self.counts = route.bincount(minlength=E)
        fraction = self.counts / route.numel()
        self.balance = E * (fraction * probs.mean(0)).sum()
        self.probs = probs
        self.selected = selected
        for i, expert in enumerate(self.experts):
            mask = route == i
            if mask.any():
                out[mask] = expert(rows[mask]) * gates[mask, None]
        return out.reshape_as(x)


def make_moe():
    model, _ = loads_base()
    model.requires_grad_(False)
    torch.manual_seed(SEED)
    model.h[-1].mlp = Experts(model.h[-1].mlp).requires_grad_(True)
    return model


probe = make_moe()
layer = probe.h[-1].mlp
with torch.inference_mode():
    initial_moe_loss = loss(probe, held).item()
print("Initial MoE uppercase held loss:", initial_moe_loss)
print("Total/trainable MoE parameters:",
      sum(p.numel() for p in probe.parameters()),
      sum(p.numel() for p in probe.parameters() if p.requires_grad))

probe.zero_grad(set_to_none=True)
main = loss(probe, held)
main.backward()
print("Training-batch routes:", layer.counts.tolist())
print("Experts with task gradients:",
      [expert.c_fc.weight.grad is not None for expert in layer.experts])
print("Task router gradient norm:", layer.router.weight.grad.norm().item())
print("Counts require gradient:", layer.counts.requires_grad,
      "| balance requires gradient:", layer.balance.requires_grad)

probe.zero_grad(set_to_none=True)
main = loss(probe, held)
layer.balance.backward()
print("Experts with balance-only gradients:",
      [expert.c_fc.weight.grad is not None for expert in layer.experts])
print("Balance-only router gradient norm:", layer.router.weight.grad.norm().item())

```

    Initial MoE uppercase held loss: 5.144969463348389
    Total/trainable MoE parameters: 53764 33540
    Training-batch routes: [737, 1076, 2283, 0]
    Experts with task gradients: [True, True, True, False]
    Task router gradient norm: 0.8441093564033508
    Counts require gradient: False | balance requires gradient: True
    Experts with balance-only gradients: [False, False, False, False]
    Balance-only router gradient norm: 2.307121992111206


Gate scaling changes the initial residual update even though all four experts are copies: the selected expert output is multiplied by a probability below 1. The dense and initial MoE losses therefore need not agree. Both training comparisons inherit exactly the same gated starting point, so this is a measured architectural intervention rather than a hidden training difference.

The gradient probe separates the paths. Task loss reaches the router through the gate and reaches only selected experts. The balancing term reaches the router through soft probabilities but does not differentiate through expert weights or hard counts.


## 2. Train four balancing coefficients under one fork

Each run starts from a fresh copy of the base, identical copied experts, and an identically seeded router. Every 20 updates we evaluate the uppercase held-out set and record:

- task loss without the auxiliary term;
- hard token counts and mean soft probabilities per expert;
- the balancing term;
- how many experts receive at least one token.

The training loss is $L_{\mathrm{task}}+\lambda L_{\mathrm{balance}}$, but the plotted score remains task loss alone. This prevents a larger auxiliary coefficient from winning merely by changing what is being measured.


```python
def fit_moe(coefficient):
    model = make_moe()
    layer = model.h[-1].mlp
    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=LR)
    scores, balances, counts, probabilities = [], [], [], []
    for step, starts in enumerate(schedule):
        if step % 20 == 0:
            with torch.inference_mode():
                scores.append(loss(model, held).item())
                balances.append(layer.balance.item())
                counts.append(layer.counts.numpy().copy())
                probabilities.append(layer.probs.mean(0).numpy().copy())
        optimizer.zero_grad()
        main = loss(model, windows(train, starts))
        (main + coefficient * layer.balance).backward()
        optimizer.step()
    with torch.inference_mode():
        scores.append(loss(model, held).item())
        balances.append(layer.balance.item())
        counts.append(layer.counts.numpy().copy())
        probabilities.append(layer.probs.mean(0).numpy().copy())
    trace = {
        "scores": np.array(scores),
        "balances": np.array(balances),
        "counts": np.array(counts),
        "probabilities": np.array(probabilities),
    }
    trace["active"] = (trace["counts"] > 0).sum(1)
    assert np.all(trace["counts"].sum(1) == held[0].numel())
    return model, trace


models, traces = {}, {}
for coefficient in COEFFICIENTS:
    model, trace = fit_moe(coefficient)
    models[coefficient] = model
    traces[coefficient] = trace
    print(f"Coefficient {coefficient:4.2f}: held={trace['scores'][-1]:.6f}",
          f"balance={trace['balances'][-1]:.6f}",
          f"loads={trace['counts'][-1].tolist()}",
          f"mean probabilities={np.round(trace['probabilities'][-1], 4).tolist()}")

initial_counts = np.stack([traces[c]["counts"][0] for c in COEFFICIENTS])
assert np.all(initial_counts == initial_counts[0])

```

    Coefficient 0.00: held=3.630230 balance=3.909623 loads=[0, 0, 4096, 0] mean probabilities=[0.0044999998062849045, 0.01590000092983246, 0.977400004863739, 0.002099999925121665]


    Coefficient 0.01: held=3.632501 balance=3.887341 loads=[0, 0, 4096, 0] mean probabilities=[0.0052999998442828655, 0.020400000736117363, 0.9718000292778015, 0.002400000113993883]


    Coefficient 0.10: held=3.656568 balance=1.521080 loads=[1, 1984, 2111, 0] mean probabilities=[0.17980000376701355, 0.38440001010894775, 0.3765000104904175, 0.059300001710653305]


    Coefficient 1.00: held=3.623471 balance=1.000767 loads=[1022, 989, 1056, 1029] mean probabilities=[0.2578999996185303, 0.2224999964237213, 0.24040000140666962, 0.2791999876499176]


```python
fig, axes = plt.subplots(1, 2, figsize=(11, 3.8))
for coefficient, color in zip(COEFFICIENTS, ("#252525", "#86a860", "#3568a9", "#b35c44"), strict=True):
    trace = traces[coefficient]
    axes[0].plot(eval_steps, trace["scores"], marker="o", color=color,
                 label=f"λ={coefficient}")
    axes[1].plot(eval_steps, trace["active"], marker="o", color=color,
                 label=f"λ={coefficient}")
axes[0].set(xlabel="Updates", ylabel="Task nats per character",
            title="Held-out task loss, auxiliary term excluded")
axes[1].set(xlabel="Updates", ylabel="Experts receiving tokens",
            title="Hard assignments on held-out windows", yticks=range(1, 5))
for ax in axes:
    ax.legend()
show(37, "routing_training")

fig, axes = plt.subplots(2, 2, figsize=(10, 7), sharey=True)
for ax, coefficient in zip(axes.flat, COEFFICIENTS, strict=True):
    trace = traces[coefficient]
    hard = trace["counts"][-1]
    soft = trace["probabilities"][-1] * held[0].numel()
    x = np.arange(E)
    ax.bar(x - 0.18, hard, width=0.36, label="Hard token count", color="#3568a9")
    ax.bar(x + 0.18, soft, width=0.36, label="Soft probability mass", color="#86a860")
    ax.set_title(f"λ={coefficient} | balance={trace['balances'][-1]:.3f}")
    ax.set_xticks(x, [f"E{i}" for i in range(E)])
    ax.set_xlabel("Expert")
for ax in axes[:, 0]:
    ax.set_ylabel("Tokens or probability-equivalent tokens")
axes[0, 0].legend()
fig.tight_layout()
show(37, "load_balance")

```


    
![png](07_mixture_of_experts_8_0.png)
    



    
![png](07_mixture_of_experts_8_1.png)
    


Coefficients 0 and 0.01 collapse onto expert 2, which receives all 4,096 held-out tokens. Coefficient 0.1 produces two dominant experts plus a single token on expert 0. Coefficient 1 reaches nearly uniform hard loads: **[1022, 989, 1056, 1029]**, with a balance value of 1.0008.

The final task losses are close: 3.6302 and 3.6325 for the collapsed runs, 3.6566 at coefficient 0.1, and **3.6235** at coefficient 1. Balancing does not impose a large task-loss cost in this run, and coefficient 1 happens to be slightly best. A few thousandths of a nat in one seeded trace do not establish that larger coefficients generally improve language modeling.


Hard load is not the whole router state. An expert can receive no hard assignments while retaining substantial soft probability, which means it is close enough to matter under a changed router. Conversely, a high hard load with high soft mass is exactly the pattern the balancing penalty discourages.

The next question is deliberately stronger than “did more experts activate?” For the coefficient-0.1 model, we will inspect which characters it routes and then permute the hard assignments **without changing expert loads or the selected gate values**. If assignments are functionally important, destroying their token alignment should change task loss.


## 3. Do active experts actually specialize?

Routing different characters to different experts would be evidence of input-dependent usage, not necessarily different learned computations. We therefore use three observations together:

1. **Character-route counts:** which input characters each expert receives on held-out windows. The router sees contextual hidden states, not just character IDs, so these distributions need not be deterministic lookup rules.
2. **Route-permutation lesions:** randomly permute the selected expert indices across token rows. Each permutation preserves every expert's total hard load. The gate remains the probability of the originally selected expert, so only token–expert alignment changes.
3. **Expert-update and output distances:** since every expert began with the same MLP weights, parameter deltas tell us which moved. Evaluating all experts on the same final-router inputs tells us whether their functions have diverged.

Semantic specialization would require a richer causal account than a character histogram. The lesion is our more direct test of whether the learned assignment matters to the language-model objective.


```python
focus_model = models[FOCUS]
focus_layer = focus_model.h[-1].mlp
with torch.inference_mode():
    normal_loss = loss(focus_model, held).item()
route = focus_layer.selected.detach().clone()
ids = held[0].reshape(-1)

char_route = np.zeros((E, len(alphabet)), dtype=np.int64)
for expert in range(E):
    char_route[expert] = torch.bincount(ids[route == expert], minlength=len(alphabet)).numpy()

frequency = char_route.sum(0)
top_indices = np.argsort(frequency)[-12:]
top_counts = char_route[:, top_indices]
top_fraction = np.divide(
    top_counts, focus_layer.counts.numpy()[:, None],
    out=np.zeros_like(top_counts, dtype=float),
    where=focus_layer.counts.numpy()[:, None] != 0,
)

def char_label(ch):
    return {" ": "␣", "\n": "\\n", "\t": "\\t"}.get(ch, ch)


print("Most frequent characters by expert:")
for expert in range(E):
    if focus_layer.counts[expert] == 0:
        print(f"E{expert}: inactive")
        continue
    order = np.argsort(char_route[expert])[-8:][::-1]
    summary = [(char_label(alphabet[i]), int(char_route[expert, i])) for i in order]
    print(f"E{expert}:", summary)

permutation_losses = []
generator = torch.Generator().manual_seed(370)
for _ in range(8):
    permuted = route[torch.randperm(route.numel(), generator=generator)]
    assert torch.equal(permuted.bincount(minlength=E), route.bincount(minlength=E))
    focus_layer.route_override = permuted
    with torch.inference_mode():
        permutation_losses.append(loss(focus_model, held).item())
focus_layer.route_override = None
with torch.inference_mode():
    restored_loss = loss(focus_model, held).item()
assert np.isclose(normal_loss, restored_loss)

captured = {}
def capture_input(module, args):
    captured["rows"] = args[0].detach().reshape(-1, args[0].size(-1))

handle = focus_layer.register_forward_pre_hook(capture_input)
with torch.inference_mode():
    loss(focus_model, held)
handle.remove()
with torch.inference_mode():
    expert_outputs = torch.stack([expert(captured["rows"]) for expert in focus_layer.experts])
output_rms = np.zeros((E, E))
for i in range(E):
    for j in range(E):
        output_rms[i, j] = (expert_outputs[i] - expert_outputs[j]).square().mean().sqrt().item()

reference = base.h[-1].mlp
expert_deltas = []
for expert in focus_layer.experts:
    pieces = []
    for parameter, original in zip(expert.parameters(), reference.parameters(), strict=True):
        pieces.append((parameter.detach() - original.detach()).reshape(-1))
    expert_deltas.append(torch.cat(pieces))
expert_delta_norms = np.array([delta.norm().item() for delta in expert_deltas])

print("Normal loss:", normal_loss)
print("Permuted-route losses:", np.round(permutation_losses, 6).tolist())
print("Permutation mean/std:", np.mean(permutation_losses), np.std(permutation_losses))
print("Expert update norms:", expert_delta_norms)
print("Pairwise expert output RMS on identical inputs:\n", np.round(output_rms, 6))

fig = plt.figure(figsize=(13, 4))
grid = fig.add_gridspec(1, 3, width_ratios=(1.5, 1, 1))
ax = fig.add_subplot(grid[0, 0])
image = ax.imshow(top_fraction, aspect="auto", cmap="Blues", vmin=0)
ax.set_xticks(range(len(top_indices)), [char_label(alphabet[i]) for i in top_indices])
ax.set_yticks(range(E), [f"E{i}" for i in range(E)])
ax.set(xlabel="Input character", ylabel="Expert", title="Within-expert character fractions")
fig.colorbar(image, ax=ax, fraction=0.046)
ax = fig.add_subplot(grid[0, 1])
ax.bar(["Normal", "Permuted\nmean"], [normal_loss, np.mean(permutation_losses)], color=["#3568a9", "#b35c44"])
ax.set(ylabel="Uppercase held-out task loss", title="Same loads, shuffled assignments")
ax = fig.add_subplot(grid[0, 2])
ax.bar(range(E), expert_delta_norms, color="#719ac7")
ax.set_xticks(range(E), [f"E{i}" for i in range(E)])
ax.set(xlabel="Expert", ylabel="Parameter delta norm", title="Distance from shared initialization")
fig.tight_layout()
show(37, "specialization")

```

    Most frequent characters by expert:
    E0: [('E', 243), ('O', 222), ('H', 193), ('N', 78), ('T', 44), ('M', 38), ('L', 36), ('A', 32)]
    E1: [('␣', 607), ('R', 80), ('I', 70), ('U', 48), ('W', 41), ('M', 41), ('B', 37), ('T', 26)]
    E2: [('A', 216), ('S', 198), ('\\n', 152), ('N', 102), ('E', 91), (',', 79), (':', 49), ('P', 34)]
    E3: [('T', 214), ('I', 167), ('L', 76), ('R', 69), ('C', 68), ('Y', 67), ('D', 57), ('U', 49)]
    Normal loss: 3.6234707832336426
    Permuted-route losses: [3.939808, 3.944322, 3.928523, 3.916705, 3.941135, 3.917753, 3.930964, 3.951753]
    Permutation mean/std: 3.9338704347610474 0.011771350430466973
    Expert update norms: [7.60853386 5.87047195 6.46192265 7.15128326]
    Pairwise expert output RMS on identical inputs:
     [[ 0.       20.555201 10.556695  9.937491]
     [20.555201  0.       14.697131 18.871998]
     [10.556695 14.697131  0.        9.237522]
     [ 9.937491 18.871998  9.237522  0.      ]]



    
![png](07_mixture_of_experts_12_1.png)
    


The lesion has a large effect. Normal held-out task loss is **3.6235**; eight load-preserving permutations average **3.9339**, with standard deviation 0.0118. Every permutation is worse than the normal route. The loss difference therefore cannot be explained by changed expert loads or gate values. This token–expert alignment matters for the learned model.

The routing histograms show clear but imperfect preferences. Expert 1 receives 607 of the 989 rows routed to it as spaces, while expert 0 frequently receives E, O, and H; expert 2 receives A, S, and newlines; expert 3 receives T and I. These are contextual correlations, not deterministic character rules or clean semantic job descriptions.

All four expert update norms are nonzero, ranging from 5.87 to 7.61. On identical final-router inputs, pairwise output RMS distances are also nonzero throughout. Together with the lesion, this supports **functional non-interchangeability** in this checkpoint. It does not prove that the router found an optimal partition or that an expert owns a human-interpretable skill.


## 4. What is sparse about this model?

All four experts exist in memory and, in this experiment, all four are trainable. But each token evaluates only one expert MLP. Let $P_{\mathrm{dense\ final}}$ be the dense final MLP's parameter count. The total MoE replaces it with $4P_{\mathrm{dense\ final}}$ plus a router. The active expert path contains only one of those MLP copies.

This is sparse **activation**, not a reduction in stored parameters. It is also not automatically a wall-clock speedup in our CPU implementation: boolean row selection, four Python-level expert branches, and scatter operations have their own costs. Distributed expert parallelism would add communication between devices, which this lab does not simulate.


```python
dense_final = sum(p.numel() for p in base.h[-1].mlp.parameters())
one_expert = sum(p.numel() for p in focus_layer.experts[0].parameters())
router = sum(p.numel() for p in focus_layer.router.parameters())
total = sum(p.numel() for p in focus_model.parameters())
trainable = sum(p.numel() for p in focus_model.parameters() if p.requires_grad)
active = sum(p.numel() for p in base.parameters()) - dense_final + one_expert + router

print("Dense final MLP:", dense_final, "| one expert:", one_expert, "| router:", router)
print("Total MoE parameters:", total, "| trainable here:", trainable)
print("Parameters on one token's expert path:", active)

record(
    37, "routing_comparison",
    coefficients=np.array(COEFFICIENTS), steps=np.array(eval_steps),
    scores=np.stack([traces[c]["scores"] for c in COEFFICIENTS]),
    balances=np.stack([traces[c]["balances"] for c in COEFFICIENTS]),
    counts=np.stack([traces[c]["counts"] for c in COEFFICIENTS]),
    probabilities=np.stack([traces[c]["probabilities"] for c in COEFFICIENTS]),
    active=np.stack([traces[c]["active"] for c in COEFFICIENTS]),
    dense_initial_loss=loss(base, held).item(), moe_initial_loss=initial_moe_loss,
    total_parameters=total, trainable_parameters=trainable, active_parameters=active,
)

for coefficient in COEFFICIENTS:
    label = str(coefficient).replace(".", "p")
    model = models[coefficient]
    trace = traces[coefficient]
    record(
        37, f"moe_coeff_{label}",
        coefficient=coefficient, steps=np.array(eval_steps),
        scores=trace["scores"], balances=trace["balances"], counts=trace["counts"],
        probabilities=trace["probabilities"], active=trace["active"],
        **{k: v.detach() for k, v in model.named_parameters() if v.requires_grad},
    )

record(
    37, "specialization",
    coefficient=FOCUS, char_route=char_route, top_indices=top_indices,
    top_counts=top_counts, top_fraction=top_fraction,
    normal_loss=normal_loss, permutation_losses=np.array(permutation_losses),
    output_rms=output_rms, expert_delta_norms=expert_delta_norms,
    alphabet=np.array(alphabet),
)

for path in sorted(Path("checkpoints/lab37").glob("*.npz")):
    print(path, f"({path.stat().st_size:,} bytes)")

```

    Dense final MLP: 8352 | one expert: 8352 | router: 132
    Total MoE parameters: 53764 | trainable here: 33540
    Parameters on one token's expert path: 28708
    checkpoints/lab37/moe_coeff_0p0.npz (141,668 bytes)
    checkpoints/lab37/moe_coeff_0p01.npz (141,668 bytes)
    checkpoints/lab37/moe_coeff_0p1.npz (141,668 bytes)
    checkpoints/lab37/moe_coeff_1p0.npz (141,668 bytes)
    checkpoints/lab37/routing_comparison.npz (5,236 bytes)
    checkpoints/lab37/specialization.npz (6,024 bytes)


The measured counts make the distinction concrete. The dense final MLP has 8,352 parameters. Replacing it with four experts and a router raises total model parameters from 28,576 to **53,764**, of which **33,540** are trainable in this frozen-base experiment. Yet one token's selected expert path contains **28,708** parameters, only 132 more than the dense model's active path.

Sparse activation therefore coexists with a larger parameter store. It does not imply a smaller checkpoint or an automatic CPU speedup.


## 5. What the experiment establishes

Top-one dispatch creates two distinct gradient paths. Task loss trains selected experts and can train the router through the selected soft gate. The balancing term trains soft router probabilities without differentiating through hard counts or expert weights. Multiplying by that gate also changes the initial model: dense held-out loss is 4.7915, while the untrained MoE starts at 5.1450 despite copied experts.

Without balancing, or with coefficient 0.01, the router collapses onto one expert. Coefficient 0.1 leaves two dominant experts and a third with only one held-out token. Coefficient 1 balances all four nearly uniformly and reaches the slightly lowest task loss in this run. The small score differences do not establish a general coefficient ranking.

The fully active experts are not interchangeable. Shuffling assignments while preserving loads and gates raises mean loss by about 0.31 nats per character. Character-route preferences and nonzero output distances help describe that difference, but they do not supply semantic labels or prove optimal routing.

Finally, sparse activation is not parameter efficiency. The model stores 53,764 parameters and trains 33,540 of them here, while a token's selected path contains 28,708. The experiment includes no token dropping, distributed communication, alternative routing rule, or second initialization, so its systems and scaling conclusions stop there.

The next lab returns to a dense decoder and changes the attention interface itself: [Lab 3.8](/posts/ml/labs/2026-11-24-lab-3-8-modernizing-attention/) uses rotary positions to alter how scores encode distance and grouped queries to change how many key–value heads must be stored.

Reading: Fedus, Zoph & Shazeer, [*Switch Transformers: Scaling to Trillion Parameter Models with Simple and Efficient Sparsity*](https://www.jmlr.org/papers/v23/21-0998.html) (JMLR 2022).


## Reproduce it

From `labs/ml/llm-internals`, execute `07_mixture_of_experts.ipynb` sequentially with the existing environment. The notebook loads Lab 3.5's `checkpoints/lab35/dense_base.npz` for every run.

Artifacts:

- `figures/lab37/routing_training.png` — held-out task loss and active-expert counts across training.
- `figures/lab37/load_balance.png` — final hard loads and soft probability mass for every coefficient.
- `figures/lab37/specialization.png` — character-route fractions, route-permutation lesion, and expert-update norms.
- `checkpoints/lab37/routing_comparison.npz` — all coefficient traces and parameter counts.
- `checkpoints/lab37/moe_coeff_*.npz` — trainable expert and router weights for each coefficient.
- `checkpoints/lab37/specialization.npz` — character routes, permutation losses, output distances, and update norms.
- `checkpoints/lab37/manifest.json` — artifact array shapes.

