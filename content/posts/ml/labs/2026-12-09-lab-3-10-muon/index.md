---
title:  "Lab 3.10: What Does Muon Change About a Matrix Update?"
date:   2026-12-09T00:00:00+05:30
categories: ["ml"]
tags: ["ml","lab","training","optimization","muon","svd","llm"]
---

# Lab 3.10: What Does Muon Change About a Matrix Update?

**LLM internals series, Milestone 2.** The [nanochat source reading](/posts/ml/2026-11-30-18-reading-nanochat/) established that hidden transformer matrices use Muon while embeddings, the output head, and scalars use AdamW. It also exposed a gap in our account: a scalar AdamW calculation cannot explain a matrix-coupled Muon write.

We will follow one matrix gradient through momentum, orthogonalization, variance reduction, and cautious decay. Then we will run a small controlled training comparison.

1. Compute the exact polar factor with an SVD and predict its singular values.
2. Verify that quintic iterations preserve singular directions while transforming singular values.
3. Reproduce nanochat's single-matrix update, including Polar Express, row equilibration, renormalization, variance reduction, and cautious decay.
4. Route a miniature GPT's parameters without accidentally sending embeddings to Muon.
5. Compare Muon and AdamW from identical initial weights and batches, then inspect the first update's spectrum.

The mechanism claim is precise: **for a full-rank matrix, the exact polar factor keeps its singular directions and replaces every singular value by one.** Nanochat does not compute that factor exactly. Its finite iteration and later scaling are separate approximations and adaptations. The training claim is deliberately weaker: this experiment reports two traces on one synthetic problem, not a general optimizer ranking.

## 0. Setup: keep exact and approximate operations separate

We use float64 for the matrix-mechanism checks and float32 for training, all on CPU with one PyTorch thread. The helper `llm_lab/training.py` contains only a minimal Muon and a readable single-matrix equivalent of nanochat's pinned fused update. It has no distributed communication.

```python
from copy import deepcopy
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
from torch import nn

from llm_lab.experiments import record, show
from llm_lab.gpt import GPT
from llm_lab.training import (
    Muon, POLAR_EXPRESS_COEFFICIENTS, nanochat_muon_update, orthogonalize,
)

SEED = 310
np.random.seed(SEED)
torch.manual_seed(SEED)
torch.set_num_threads(1)

print("PyTorch", torch.__version__, "| device=cpu")
print("Polar Express stages:", len(POLAR_EXPRESS_COEFFICIENTS))
```

    PyTorch 2.9.1 | device=cpu
    Polar Express stages: 5


## 1. What does orthogonalizing a matrix mean?

Take a gradient-derived matrix $G\in\mathbb R^{r\times c}$ with reduced SVD

$$G=U\Sigma V^\top.$$

When $G$ has full rank $\min(r,c)$, its **polar factor** is $UV^\top$. The factors $U$ and $V^\top$ supply the same singular directions; only the diagonal stretches are replaced. For a tall full-column-rank matrix,

$$(UV^\top)^\top(UV^\top)=VU^\top UV^\top=I_c.$$

Thus the result has orthonormal columns. A wide full-row-rank matrix instead has orthonormal rows. The Frobenius norm in either case is $\sqrt{\min(r,c)}$ because the squared norm is the sum of squared singular values.

Use a fixed $3\times3$ matrix with very unequal singular values. Before running the cell, predict which of these quantities survive: singular directions, singular values, overall scale, and rank.

```python
G = torch.tensor([
    [1.0, 0.2, 0.0],
    [0.01, 0.05, 0.1],
    [0.0, 0.02, 0.03],
], dtype=torch.float64)
U, singular_values, Vt = torch.linalg.svd(G)
polar = U @ Vt

reconstruction_error = (U @ torch.diag(singular_values) @ Vt - G).abs().max()
column_orthogonality_error = (polar.T @ polar - torch.eye(3, dtype=torch.float64)).abs().max()
scaled_polar = torch.linalg.svd(17 * G)[0] @ torch.linalg.svd(17 * G)[2]
scale_invariance_error = (scaled_polar - polar).abs().max()

torch.testing.assert_close(U @ torch.diag(singular_values) @ Vt, G)
torch.testing.assert_close(polar.T @ polar, torch.eye(3, dtype=torch.float64), atol=1e-12, rtol=1e-12)
torch.testing.assert_close(scaled_polar, polar, atol=1e-12, rtol=1e-12)

print("G =\n", G.numpy())
print("singular values:", singular_values.numpy())
print("polar factor UV^T =\n", polar.numpy().round(6))
print("polar singular values:", torch.linalg.svdvals(polar).numpy())
print(f"max reconstruction error: {reconstruction_error.item():.3e}")
print(f"max column-orthogonality error: {column_orthogonality_error.item():.3e}")
print(f"max error after scaling G by 17: {scale_invariance_error.item():.3e}")
print("Frobenius norms, G and polar:", G.norm().item(), polar.norm().item())
```

    G =
     [[1.   0.2  0.  ]
     [0.01 0.05 0.1 ]
     [0.   0.02 0.03]]
    singular values: [1.02000254 0.11607086 0.00473003]
    polar factor UV^T =
     [[ 0.981538  0.190535 -0.016697]
     [-0.010698  0.141853  0.98983 ]
     [-0.190966  0.971377 -0.141273]]
    polar singular values: [1. 1. 1.]
    max reconstruction error: 1.110e-16
    max column-orthogonality error: 8.882e-16
    max error after scaling G by 17: 6.661e-16
    Frobenius norms, G and polar: 1.0265963179361204 1.7320508075688776


The exact operation is scale-invariant for a positive scalar: $17G$ has singular values $17\sigma_i$, and replacing them by one removes that common factor. This is unlike multiplying the gradient by 17 in ordinary SGD.

There is an important boundary. A zero singular value supplies no direction that the SVD can amplify into a meaningful new direction. The finite iteration maps zero to zero. The polar factor used here therefore assumes full rank; rank-deficient and zero matrices need a convention for the missing subspace, not a promise that orthogonalization creates information.

```python
zero = torch.zeros(3, 2, dtype=torch.float64)
zero_result = orthogonalize(zero)
rank_deficient = torch.tensor([[1., 2.], [2., 4.], [3., 6.]], dtype=torch.float64)
rank_result = orthogonalize(rank_deficient)

print("zero input ->", zero_result.numpy())
print("rank-deficient singular values before:", torch.linalg.svdvals(rank_deficient).numpy())
print("rank-deficient singular values after: ", torch.linalg.svdvals(rank_result).numpy())
assert torch.count_nonzero(zero_result) == 0
assert torch.linalg.svdvals(rank_result)[-1] < 1e-12
```

    zero input -> [[0. 0.]
     [0. 0.]
     [0. 0.]]
    rank-deficient singular values before: [8.36660027e+00 4.77448860e-16]
    rank-deficient singular values after:  [7.08392988e-01 3.26085881e-17]


## 2. How can matrix multiplication approximate the polar factor?

A quintic Newton–Schulz step is

$$X_{k+1}=aX_k+b(X_kX_k^\top)X_k+c(X_kX_k^\top)^2X_k.$$

For a wide matrix, substitute $X_k=US_kV^\top$:

$$X_{k+1}=U\left(aS_k+bS_k^3+cS_k^5\right)V^\top.$$

The singular vectors remain fixed. Every singular value independently follows the scalar polynomial

$$f(x)=ax+bx^3+cx^5.$$

A tall matrix uses the transpose-oriented form in the implementation, but the same singular-value statement holds. Initial normalization makes the largest singular value slightly less than one. The classic Muon coefficients $(3.4445,-4.7750,2.0315)$ emphasize rapid growth near zero; five steps produce an approximation, not an exact $UV^\top$.

We can check the polynomial prediction against the full matrix iteration, rather than inferring the mechanism from the name “orthogonalize.”

```python
classic_coefficients = ((3.4445, -4.7750, 2.0315),) * 5
X0 = G / (G.norm() * 1.01 + 1e-6)
initial_singular_values = torch.linalg.svdvals(X0)
expected = initial_singular_values.clone()
iterations = [X0]
for a, b, c in classic_coefficients:
    X = iterations[-1]
    A = X @ X.T
    iterations.append(a * X + (b * A + c * A @ A) @ X)
    expected = a * expected + b * expected**3 + c * expected**5

ns5 = orthogonalize(G, coefficients=classic_coefficients)
observed = torch.linalg.svdvals(ns5)
expected_sorted = torch.sort(expected, descending=True).values
polynomial_error = (observed - expected_sorted).abs().max()
polar_error = (ns5 - polar).abs().max()

torch.testing.assert_close(ns5, iterations[-1])
torch.testing.assert_close(observed, expected_sorted, atol=1e-10, rtol=1e-10)
print("stage | singular values, sorted descending")
for stage, matrix in enumerate(iterations):
    print(stage, torch.linalg.svdvals(matrix).numpy().round(6))
print(f"max polynomial-prediction error: {polynomial_error.item():.3e}")
print(f"max entry error from exact polar after five steps: {polar_error.item():.6f}")
print(f"Frobenius norm after five steps: {ns5.norm().item():.6f}; exact polar: {polar.norm().item():.6f}")
```

    stage | singular values, sorted descending
    0 [0.983739 0.111944 0.004562]
    1 [0.714275 0.378929 0.015713]
    2 [1.097936 1.061288 0.054104]
    3 [0.703195 0.682911 0.185608]
    4 [1.133252 1.111098 0.60924 ]
    5 [1.189252 0.751075 0.717501]
    max polynomial-prediction error: 8.882e-16
    max entry error from exact polar after five steps: 0.277411
    Frobenius norm after five steps: 1.579000; exact polar: 1.732051


```python
fig, axes = plt.subplots(1, 2, figsize=(11, 3.8))
ax = axes[0]
for index in range(3):
    ax.plot([torch.linalg.svdvals(x)[index].item() for x in iterations], "o-", label=f"singular value {index + 1}")
ax.axhline(1, color="black", linewidth=0.8, linestyle="--", label="exact polar target")
ax.set(xlabel="quintic iteration", ylabel="singular value", title="Directions stay fixed; stretches evolve")
ax.legend(frameon=False, fontsize=8)

grid = torch.linspace(0, 1, 300, dtype=torch.float64)
curve = grid
for a, b, c in classic_coefficients:
    curve = a * curve + b * curve**3 + c * curve**5
ax = axes[1]
ax.plot(grid, curve, color="#3568a9", label="five composed scalar maps")
ax.plot(grid, grid, color="#999999", linestyle="--", label="identity")
ax.axhline(1, color="black", linewidth=0.8, linestyle=":")
ax.set(xlabel="initial normalized singular value", ylabel="value after five steps", title="A finite iteration does not snap every value to one")
ax.legend(frameon=False, fontsize=8)
show(310, "orthogonalization")
```


    
![png](10_muon_matrix_updates_9_0.png)
    


## 3. Reproduce nanochat's single-matrix write

Nanochat's pinned update has more machinery than the minimal definition above. On one rank, for one matrix, it performs:

```text
gradient G
   → momentum buffer B ← (1−μ)G + μB
   → Nesterov-like update N ← (1−μ)G + μB
   → row equilibration
   → five Polar Express stages
   → Frobenius-norm renormalization to √min(r,c)
   → factored second-moment scaling
   → cautious weight decay and the parameter write
```

The first two formulas look identical when written generically, but they mean different assignments: the first updates persistent state $B$; the second reads that updated buffer to construct $N$. On a fresh buffer, both reduce to $G$.

Polar Express uses a different coefficient at each stage. Row equilibration first gives every row the same norm, $\lVert X\rVert_F/\sqrt r$. Renormalization then fixes the output norm even when the finite iteration did not reach exact semi-orthogonality. These are three distinct interventions.

Let $P$ be the renormalized polar output. For a tall matrix, nanochat computes column means $q_j=r^{-1}\sum_iP_{ij}^2$. It updates a second-moment buffer $V_j$ with retention $\beta_2$, scales each column by approximately $V_j^{-1/2}$, and applies one global factor that preserves the pre-scaling norm $\lVert P\rVert_F$. Thus variance reduction changes **relative column scales**, not the final global Frobenius norm.

Finally, cautious decay applies only where $U_{ij}W_{ij}\ge0$: the update direction agrees with the parameter sign. The gradient-derived subtraction itself happens everywhere.

```python
parameter = torch.tensor([
    [0.20, -0.10],
    [0.30, 0.40],
    [-0.50, 0.20],
    [0.10, -0.30],
], dtype=torch.float64)
gradient = torch.tensor([
    [0.04, 0.01],
    [-0.02, 0.03],
    [0.01, -0.05],
    [0.02, 0.01],
], dtype=torch.float64)
previous_momentum = torch.full_like(parameter, 0.01)
previous_second = torch.full((4, 1), 0.002, dtype=torch.float64)

expected_momentum = previous_momentum.lerp(gradient, 0.1)
expected_nesterov = gradient.lerp(expected_momentum, 0.9)
row_source = expected_nesterov.clone()
row_target = row_source.norm() / row_source.shape[0] ** 0.5
equilibrated = row_source * row_target / row_source.norm(dim=-1, keepdim=True)

observed_parameter = parameter.clone()
observed_momentum = previous_momentum.clone()
observed_second = previous_second.clone()
trace = nanochat_muon_update(
    observed_parameter, gradient, observed_momentum, observed_second,
    lr=0.01, momentum=0.9, weight_decay=0.1, beta2=0.9,
)

torch.testing.assert_close(observed_momentum, expected_momentum)
torch.testing.assert_close(trace["polar"].norm(), torch.tensor(2 ** 0.5, dtype=torch.float64), atol=1e-10, rtol=1e-10)
torch.testing.assert_close(trace["scaled_update"].norm(), trace["polar"].norm(), atol=1e-10, rtol=1e-10)
assert not trace["decay_mask"].all()

expected_write = trace["before"] - trace["effective_lr"] * (
    trace["scaled_update"] + 0.1 * trace["before"] * trace["decay_mask"])
torch.testing.assert_close(observed_parameter, expected_write)

print("updated momentum =\n", observed_momentum.numpy().round(6))
print("row norms before equilibration:", row_source.norm(dim=-1).numpy().round(6))
print("row norms after equilibration: ", equilibrated.norm(dim=-1).numpy().round(6))
print("polar singular values:", torch.linalg.svdvals(trace["polar"]).numpy().round(6))
print("polar Frobenius norm:", trace["polar"].norm().item())
print("column means after polar:", trace["current_mean"].flatten().numpy())
print("second-moment buffer:", observed_second.flatten().numpy())
print("scaled update =\n", trace["scaled_update"].numpy().round(6))
print("cautious decay mask =\n", trace["decay_mask"].numpy().astype(int))
print("parameter before =\n", parameter.numpy())
print("parameter after  =\n", observed_parameter.numpy().round(6))
print("effective learning rate:", trace["effective_lr"].item())
```

    updated momentum =
     [[0.013 0.01 ]
     [0.007 0.012]
     [0.01  0.004]
     [0.011 0.01 ]]
    row norms before equilibration: [0.018614 0.014454 0.010098 0.015544]
    row norms after equilibration:  [0.014992 0.014992 0.014992 0.014992]
    polar singular values: [1.104323 0.883443]
    polar Frobenius norm: 1.4142135623730951
    column means after polar: [0.1942804  0.28998404 0.32078424 0.19495132]
    second-moment buffer: [0.02122804 0.0307984  0.03387842 0.02129513]
    scaled update =
     [[ 0.6029    0.358715]
     [ 0.062149  0.708853]
     [ 0.67003  -0.245461]
     [ 0.518387  0.472846]]
    cautious decay mask =
     [[1 0]
     [1 1]
     [0 0]
     [1 0]]
    parameter before =
     [[ 0.2 -0.1]
     [ 0.3  0.4]
     [-0.5  0.2]
     [ 0.1 -0.3]]
    parameter after  =
     [[ 0.191191 -0.105073]
     [ 0.298697  0.38941 ]
     [-0.509476  0.203471]
     [ 0.092527 -0.306687]]
    effective learning rate: 0.01414213515818119


This is an exact implementation check against the readable equations, not a bit-for-bit test of nanochat's compiled kernel. The real kernel may execute in BF16 and communicate sharded tensors; this witness runs in float64 on one matrix. It establishes the state transitions and arithmetic path, not hardware-level parity.

The singular values after renormalization need not be one. Their squares sum to $\min(r,c)=2$, but finite Polar Express stages leave them unequal. Likewise, variance reduction is not AdamW: its second moment has one value per row or column, and it acts after matrix orthogonalization.

```python
fig, axes = plt.subplots(1, 3, figsize=(13, 3.6))
ax = axes[0]
ax.bar(["before", "after"], [row_source.norm().item(), equilibrated.norm().item()], color=["#999999", "#3568a9"])
ax.set(ylabel="whole-matrix Frobenius norm", title="Row equilibration preserves global scale")
ax = axes[1]
im = ax.imshow(trace["polar"], cmap="RdBu_r", vmin=-1, vmax=1)
ax.set(title="After five Polar Express stages", xlabel="column", ylabel="row")
fig.colorbar(im, ax=ax, fraction=0.046)
ax = axes[2]
im = ax.imshow(trace["scaled_update"], cmap="RdBu_r")
ax.set(title="After factored variance reduction", xlabel="column", ylabel="row")
fig.colorbar(im, ax=ax, fraction=0.046)
show(310, "nanochat_update")
```


    
![png](10_muon_matrix_updates_13_0.png)
    


## 4. Which parameters should use which optimizer?

“Two-dimensional” is not a sufficient routing rule. Muon is intended for hidden linear maps, not every parameter that happens to be a matrix. Our miniature GPT ties its token embedding and output head, so that table goes to AdamW. Position embeddings, normalization gains and biases, and attention or MLP biases also go to AdamW. Only two-dimensional weights inside `transformer.h` go to our minimal Muon.

This is a pedagogical grouping, not an exact copy of nanochat's untied model. We will print every route so no parameter silently takes the wrong path.

```python
routing_model = GPT(vocab=65, context=32, width=32, heads=4, layers=2)
muon_parameters, adamw_parameters = [], []
for name, parameter in routing_model.named_parameters():
    destination = "Muon" if name.startswith("h.") and name.endswith("weight") and parameter.ndim == 2 else "AdamW"
    (muon_parameters if destination == "Muon" else adamw_parameters).append(parameter)
    print(f"{name:28s} {str(tuple(parameter.shape)):12s} -> {destination}")

routed = muon_parameters + adamw_parameters
assert len(routed) == len(list(routing_model.parameters()))
assert len({id(p) for p in routed}) == len(routed)
assert not any(p is routing_model.wte.weight for p in muon_parameters)
print("Muon matrices:", len(muon_parameters), "| AdamW tensors:", len(adamw_parameters))
print("Muon state per matrix: 1 momentum buffer; AdamW state per scalar tensor: 2 moment buffers")
```

    wte.weight                   (65, 32)     -> AdamW
    wpe.weight                   (32, 32)     -> AdamW
    h.0.ln_1.weight              (32,)        -> AdamW
    h.0.ln_1.bias                (32,)        -> AdamW
    h.0.attn.c_attn.weight       (96, 32)     -> Muon
    h.0.attn.c_attn.bias         (96,)        -> AdamW
    h.0.attn.c_proj.weight       (32, 32)     -> Muon
    h.0.attn.c_proj.bias         (32,)        -> AdamW
    h.0.ln_2.weight              (32,)        -> AdamW
    h.0.ln_2.bias                (32,)        -> AdamW
    h.0.mlp.c_fc.weight          (128, 32)    -> Muon
    h.0.mlp.c_fc.bias            (128,)       -> AdamW
    h.0.mlp.c_proj.weight        (32, 128)    -> Muon
    h.0.mlp.c_proj.bias          (32,)        -> AdamW
    h.1.ln_1.weight              (32,)        -> AdamW
    h.1.ln_1.bias                (32,)        -> AdamW
    h.1.attn.c_attn.weight       (96, 32)     -> Muon
    h.1.attn.c_attn.bias         (96,)        -> AdamW
    h.1.attn.c_proj.weight       (32, 32)     -> Muon
    h.1.attn.c_proj.bias         (32,)        -> AdamW
    h.1.ln_2.weight              (32,)        -> AdamW
    h.1.ln_2.bias                (32,)        -> AdamW
    h.1.mlp.c_fc.weight          (128, 32)    -> Muon
    h.1.mlp.c_fc.bias            (128,)       -> AdamW
    h.1.mlp.c_proj.weight        (32, 128)    -> Muon
    h.1.mlp.c_proj.bias          (32,)        -> AdamW
    ln_f.weight                  (32,)        -> AdamW
    ln_f.bias                    (32,)        -> AdamW
    Muon matrices: 8 | AdamW tensors: 20
    Muon state per matrix: 1 momentum buffer; AdamW state per scalar tensor: 2 moment buffers


## 5. Does orthogonalization change a training trajectory?

Use a tiny two-linear-layer network on a fixed synthetic regression problem. Both optimizers receive:

- the same initial weights;
- the same full training batch at every step;
- the same float32 operations and loss;
- only hidden matrices, so neither run needs embedding or scalar exceptions.

We choose Muon rate 0.01 and AdamW rate 0.003 as one workable configuration, not the result of a fair exhaustive hyperparameter search. Full-batch training removes data-order randomness. Held-out inputs come from the same synthetic generator, so this measures interpolation to fresh inputs from a known process—not language-model generalization.

Before reading the curves, record the limitation: **different rates and matrix geometry can produce different trajectories without establishing which optimizer is better in general.**

```python
def make_teacher_and_data():
    generator = torch.Generator().manual_seed(311)
    teacher = nn.Sequential(
        nn.Linear(12, 24, bias=False), nn.GELU(), nn.Linear(24, 8, bias=False),
    )
    with torch.no_grad():
        for layer in (teacher[0], teacher[2]):
            layer.weight.mul_(0.35)
    train_x = torch.randn(384, 12, generator=generator)
    held_x = torch.randn(256, 12, generator=generator)
    with torch.no_grad():
        train_y = teacher(train_x)
        held_y = teacher(held_x)
    return train_x, train_y, held_x, held_y

def student():
    torch.manual_seed(312)
    model = nn.Sequential(
        nn.Linear(12, 24, bias=False), nn.GELU(), nn.Linear(24, 8, bias=False),
    )
    with torch.no_grad():
        for layer in (model[0], model[2]):
            layer.weight.mul_(0.5)
    return model

def mean_squared_error(model, x, y):
    return (model(x) - y).square().mean()

train_x, train_y, held_x, held_y = make_teacher_and_data()
initial = student()
models = {"Muon": deepcopy(initial), "AdamW": deepcopy(initial)}
optimizers = {
    "Muon": Muon(models["Muon"].parameters(), lr=0.01, momentum=0.9),
    "AdamW": torch.optim.AdamW(models["AdamW"].parameters(), lr=0.003),
}

train_curves = {name: [] for name in models}
held_curves = {name: [] for name in models}
for step in range(151):
    for name, model in models.items():
        if step % 5 == 0:
            with torch.no_grad():
                train_curves[name].append(mean_squared_error(model, train_x, train_y).item())
                held_curves[name].append(mean_squared_error(model, held_x, held_y).item())
        if step == 150:
            continue
        optimizers[name].zero_grad()
        mean_squared_error(model, train_x, train_y).backward()
        optimizers[name].step()

for name in models:
    print(f"{name:6s} initial train={train_curves[name][0]:.6f} final train={train_curves[name][-1]:.6f} "
          f"initial held={held_curves[name][0]:.6f} final held={held_curves[name][-1]:.6f}")
    assert train_curves[name][-1] < train_curves[name][0]
    assert held_curves[name][-1] < held_curves[name][0]
```

    Muon   initial train=0.002474 final train=0.000004 initial held=0.002295 final held=0.000004
    AdamW  initial train=0.002474 final train=0.000015 initial held=0.002295 final held=0.000018


To inspect the mechanism behind those traces, restart both models and take exactly one step. The learned weight delta is $W_1-W_0$, which includes the negative optimizer update. Compare its singular values with the raw gradient's. We are inspecting the actual parameter change, not merely the orthogonalized direction returned by a helper.

```python
one_step_models = {"Muon": deepcopy(initial), "AdamW": deepcopy(initial)}
one_step_optimizers = {
    "Muon": Muon(one_step_models["Muon"].parameters(), lr=0.01, momentum=0.9),
    "AdamW": torch.optim.AdamW(one_step_models["AdamW"].parameters(), lr=0.003),
}
first_update_spectra = {}
for name, model in one_step_models.items():
    before = deepcopy(model[0].weight.detach())
    one_step_optimizers[name].zero_grad()
    loss_value = mean_squared_error(model, train_x, train_y)
    loss_value.backward()
    raw_gradient_singular_values = torch.linalg.svdvals(model[0].weight.grad)
    one_step_optimizers[name].step()
    delta = model[0].weight.detach() - before
    first_update_spectra[name] = torch.linalg.svdvals(delta)
    print(name, "first-layer update singular values:", first_update_spectra[name].numpy().round(6))
print("raw gradient singular values:", raw_gradient_singular_values.numpy().round(6))
```

    Muon first-layer update singular values: [0.015978 0.015686 0.014919 0.014806 0.014671 0.014491 0.012633 0.010803
     0.010355 0.010088 0.009738 0.009654]
    AdamW first-layer update singular values: [0.033234 0.020384 0.018114 0.015055 0.013653 0.010989 0.008065 0.007387
     0.006278 0.004993 0.004318 0.002935]
    raw gradient singular values: [5.095e-03 2.272e-03 1.852e-03 1.340e-03 1.087e-03 7.580e-04 6.500e-04
     4.830e-04 2.950e-04 1.840e-04 1.220e-04 8.000e-05]


```python
steps = np.arange(0, 151, 5)
fig, axes = plt.subplots(1, 3, figsize=(14, 3.8))
colors = {"Muon": "#3568a9", "AdamW": "#b35c44"}
for name in models:
    axes[0].plot(steps, train_curves[name], label=name, color=colors[name])
    axes[1].plot(steps, held_curves[name], label=name, color=colors[name])
axes[0].set(xlabel="optimizer step", ylabel="mean squared error", yscale="log", title="Fixed synthetic training batch")
axes[1].set(xlabel="optimizer step", ylabel="mean squared error", yscale="log", title="Fresh inputs from the same generator")
axes[0].legend(frameon=False)
for name, spectrum in first_update_spectra.items():
    axes[2].plot(np.arange(1, len(spectrum) + 1), spectrum, "o-", label=name, color=colors[name])
axes[2].plot(np.arange(1, len(raw_gradient_singular_values) + 1), raw_gradient_singular_values,
             "x--", color="black", label="raw gradient")
axes[2].set(xlabel="singular-direction index", ylabel="singular value", yscale="log", title="First-layer change after one update")
axes[2].legend(frameon=False, fontsize=8)
show(310, "controlled_training")
```


    
![png](10_muon_matrix_updates_20_0.png)
    


The curves establish that both configurations learn this teacher and that their trajectories differ. They do **not** establish a general speed or quality advantage. A different learning-rate grid, model, batch schedule, or task could change the ordering. The spectrum is the more direct evidence for the mechanism: Muon's matrix transformation couples directions, while AdamW's coordinate-wise moments do not preserve the raw matrix's singular directions in the same way.

Also note what AdamW's first update does not look like. It is not simply a scaled raw gradient: bias-corrected first-step Adam is approximately sign-scaled per coordinate, and matrix products can still produce a nontrivial spectrum afterward.

## 6. Save the evidence and state the ceiling

```python
record(
    310, "orthogonalization",
    gradient=G.numpy(), left_vectors=U.numpy(), singular_values=singular_values.numpy(),
    right_vectors_t=Vt.numpy(), exact_polar=polar.numpy(),
    ns_iterations=torch.stack(iterations).numpy(), ns5=ns5.numpy(),
    ns5_singular_values=observed.numpy(),
)
record(
    310, "nanochat_single_matrix",
    parameter_before=trace["before"].detach().numpy(), gradient=gradient.detach().numpy(),
    momentum_before=previous_momentum.numpy(), momentum_after=observed_momentum.numpy(),
    second_before=previous_second.numpy(), second_after=observed_second.numpy(),
    polar=trace["polar"].numpy(), scaled_update=trace["scaled_update"].numpy(),
    decay_mask=trace["decay_mask"].numpy(), parameter_after=observed_parameter.numpy(),
    effective_lr=trace["effective_lr"].numpy(),
)
record(
    310, "controlled_training",
    steps=steps, muon_train=np.array(train_curves["Muon"]),
    adamw_train=np.array(train_curves["AdamW"]),
    muon_held=np.array(held_curves["Muon"]), adamw_held=np.array(held_curves["AdamW"]),
    raw_gradient_singular_values=raw_gradient_singular_values.numpy(),
    muon_first_update_singular_values=first_update_spectra["Muon"].numpy(),
    adamw_first_update_singular_values=first_update_spectra["AdamW"].numpy(),
    muon_final_first_layer=models["Muon"][0].weight.detach().numpy(),
    adamw_final_first_layer=models["AdamW"][0].weight.detach().numpy(),
)
print(json.dumps(json.loads(Path("checkpoints/lab310/manifest.json").read_text()), indent=2))
```

    [
      {
        "name": "orthogonalization",
        "step": null,
        "time": "2026-12-09 12:39:45",
        "metrics": {},
        "arrays": {
          "gradient": [
            3,
            3
          ],
          "left_vectors": [
            3,
            3
          ],
          "singular_values": [
            3
          ],
          "right_vectors_t": [
            3,
            3
          ],
          "exact_polar": [
            3,
            3
          ],
          "ns_iterations": [
            6,
            3,
            3
          ],
          "ns5": [
            3,
            3
          ],
          "ns5_singular_values": [
            3
          ]
        }
      },
      {
        "name": "nanochat_single_matrix",
        "step": null,
        "time": "2026-12-09 12:39:45",
        "metrics": {},
        "arrays": {
          "parameter_before": [
            4,
            2
          ],
          "gradient": [
            4,
            2
          ],
          "momentum_before": [
            4,
            2
          ],
          "momentum_after": [
            4,
            2
          ],
          "second_before": [
            4,
            1
          ],
          "second_after": [
            4,
            1
          ],
          "polar": [
            4,
            2
          ],
          "scaled_update": [
            4,
            2
          ],
          "decay_mask": [
            4,
            2
          ],
          "parameter_after": [
            4,
            2
          ],
          "effective_lr": []
        }
      },
      {
        "name": "controlled_training",
        "step": null,
        "time": "2026-12-09 12:39:45",
        "metrics": {},
        "arrays": {
          "steps": [
            31
          ],
          "muon_train": [
            31
          ],
          "adamw_train": [
            31
          ],
          "muon_held": [
            31
          ],
          "adamw_held": [
            31
          ],
          "raw_gradient_singular_values": [
            12
          ],
          "muon_first_update_singular_values": [
            12
          ],
          "adamw_first_update_singular_values": [
            12
          ],
          "muon_final_first_layer": [
            24,
            12
          ],
          "adamw_final_first_layer": [
            24,
            12
          ]
        }
      }
    ]


## Conclusion

We can now account for the distinction that the nanochat reading left open:

- The exact polar factor preserves singular directions and replaces nonzero singular values by one.
- Quintic iterations apply scalar polynomials to singular values while preserving singular directions; finite stages only approximate the polar factor.
- Nanochat additionally equilibrates rows, uses staged Polar Express coefficients, restores the ideal polar norm, applies factored variance reduction, and masks weight decay cautiously.
- Hidden matrices and embedding/output parameters need explicit optimizer routing.
- On this one synthetic task, both configurations improved training and held-out error. The traces are evidence about this setup, not a universal ranking.

What we still have not done is train a language model through a complete, resumable data pipeline. Before that, we need to decide how text becomes tokens, how documents share a context window, and which chat tokens receive loss. [Lab 3.11](/posts/ml/labs/2026-12-09-lab-3-11-data-and-supervision/) picks up that boundary.

**Reproduce:** run `10_muon_matrix_updates.ipynb` top to bottom from `labs/ml/llm-internals/`. Figures are in `figures/lab310/`; matrices, spectra, traces, and final weights are in `checkpoints/lab310/` with `manifest.json`.

**Reading:** Keller Jordan, [Muon](https://kellerjordan.github.io/posts/muon/); Amsel et al., [Polar Express](https://arxiv.org/abs/2505.16932); the [pinned nanochat optimizer](https://github.com/karpathy/nanochat/blob/92d63d4e8bb4df75c3b71618f31ddde2378b2bcd/nanochat/optim.py).
