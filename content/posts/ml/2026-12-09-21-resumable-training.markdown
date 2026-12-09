---
title: "Resumable Training: What State Does One More Update Need?"
date: 2026-12-09T00:04:00+05:30
description: "Train a tiny GPT with accumulation, clipping and AdamW, then distinguish exact checkpoint resume from a weights-only restart and account for training-state memory."
categories: ["ml"]
tags: ["ml", "training", "checkpoints", "adamw", "mixed-precision", "distributed"]
---

# Resumable Training: What State Does One More Update Need?

The [data-and-supervision note]({{< relref "posts/ml/2026-12-09-20-data-and-supervision.markdown" >}}) fixed the examples and targets. [Lab 3.12]({{< relref "posts/ml/labs/2026-12-09-lab-3-12-resumable-training" >}}) now trains a small GPT for 120 updates and interrupts it conceptually after update 40.

What must we save so update 40 is the next update of the **same run**, rather than the first update of a new run from trained weights?

```text
model weights                 ─┐
optimizer moments and steps   ─┤
next schedule position        ─┤
next data-order position      ─┼──► update 40 → ... → update 119
random-number state           ─┤
fixed model/data configuration ─┘
```

The lab's claim is deliberately strong and local: on this deterministic CPU run, restoring all relevant state should reproduce every later loss record, final parameter, and checked logit **bitwise**. A weights-only restart should not.

That claim can fail on another system. Distributed reduction order, nondeterministic kernels, dropout consumption, and external streaming state complicate exact reproduction. We will not turn one CPU parity result into a universal guarantee.

---

## 1. Freeze a complete small training configuration

The model is the familiar GPT-2-shaped miniature:

| quantity | value |
|---|---:|
| vocabulary | 65 characters |
| context | 32 positions |
| residual width | 32 |
| heads | 4 |
| blocks | 2 |
| trainable parameters | 28,576 |
| optimizer updates | 120 |
| windows per update | 8 |
| tokens per update | $8\times32=256$ |
| total training tokens | 30,720 |

The corpus is Tiny Shakespeare, split by character position into 80% training, 10% validation, and 10% test. The alphabet is built from training characters only. Test remains unevaluated until [Lab 3.13]({{< relref "posts/ml/labs/2026-12-09-lab-3-13-evaluation-and-scaling" >}}).

All training uses float32 on one CPU thread. AdamW has a peak learning rate of $0.0003$, ten warmup updates, then cosine decay to 10% of peak. Global gradient norm is clipped to 1 after accumulation.

A seeded generator precomputes starting positions with shape

$$(120,2,4).$$

There are 120 updates, two microbatches per update, and four windows per microbatch. Data order is now explicit state. It does not depend on how many random draws happened before an interruption.

---

## 2. Accumulate the objective before clipping or stepping

Each microbatch has four windows of 32 targets, so it contains 128 target positions. Both microbatches have equal size. If their mean losses are $\mathcal L_1$ and $\mathcal L_2$, backpropagate

$$\frac{\mathcal L_1}{2}\quad\text{and}\quad\frac{\mathcal L_2}{2}$$

at the same weights. The accumulated gradient corresponds to

$$\mathcal L=\frac{\mathcal L_1+\mathcal L_2}{2},$$

the mean over all 256 targets.

For unequal microbatches, equal averaging would be wrong. Each loss sum would instead need division by the total target count, as derived in the [one-GPT-update note]({{< relref "posts/ml/2026-11-30-12-one-gpt-update.markdown" >}}).

The lab compares update zero against a full-batch twin:

| check | observed discrepancy |
|---|---:|
| full loss 22.014818192 versus accumulated loss 22.014816284 | about $1.9\times10^{-6}$ in displayed loss |
| largest gradient-entry difference | $3.576\times10^{-7}$ |
| largest post-AdamW parameter difference | $1.565\times10^{-7}$ |
| largest post-step logit difference | $5.722\times10^{-6}$ |

This is numerical agreement within the lab's tolerances, not bitwise identity. Different backward reduction orders can change floating-point sums.

After all microbatch backward passes, clip the complete gradient once and take one optimizer step. Clipping each microbatch independently would transform a different set of tensors.

---

## 3. Identify what the next update actually reads

Suppose updates 0–39 have finished. Update 40 needs more than the current model.

### Model state

Weights determine forward activations and logits. Loading them is enough for inference, but not enough to reconstruct optimization history.

### Optimizer state

AdamW stores a first and second moment per parameter coordinate and a step counter per parameter in this PyTorch run. Those values affect bias correction and the adaptive direction. Muon would also require matrix momentum and any factored second-moment state.

### Schedule position

The learning-rate function reads the update index. Restoring weights while restarting the schedule at zero would apply warmup again. Saving only the current learning rate is also insufficient if the future schedule depends on the absolute update index.

### Data position

The next update must read `training_starts[40]`, not repeat update zero or skip ahead. In this lab the complete precomputed schedule is saved. A streaming loader would instead need file, shard, row, epoch, and shuffle state.

### Runtime state

Random-number state matters for dropout, sampling, stochastic data transforms, and any future random draws. This model has no dropout and its batches are precomputed, but the checkpoint still saves PyTorch's CPU RNG state defensively.

Configuration binds all of these together: vocabulary, alphabet, context, width, heads, layers, and schedule settings must describe the same run.

---

## 4. Save at the boundary between updates

The checkpoint is written after update 39 and contains `next_step = 40`. That convention removes ambiguity: update 40 has not yet run.

The saved artifact contains:

```text
model state_dict
optimizer state_dict
next_step
training_starts
validation_starts
model configuration and alphabet
PyTorch CPU RNG state
learning-rate settings
```

Resume constructs a fresh model and optimizer, loads both state dictionaries, restores the schedule and RNG, and calls the same training function from update 40 through 119.

The observed result is exact:

- every post-checkpoint loss and gradient-norm record is bitwise equal;
- every final state-dict tensor is bitwise equal;
- final logits on the fixed witness batch are bitwise equal;
- maximum final parameter difference is 0.

This establishes that the saved state was sufficient for this execution path. It does not prove that every field is necessary. The next control isolates one important family.

---

## 5. A weights-only restart is a different trajectory

For the negative control, load update 40's model weights but create fresh AdamW state. Keep the same remaining batches and learning-rate schedule.

At the first control update, the forward loss is initially identical because the weights and batch match. After the optimizer write, the trajectories diverge: old moments are absent, and bias correction restarts.

By the end:

| measurement | uninterrupted/restored | weights-only |
|---|---:|---:|
| final validation loss | 11.969504 | 12.473247 |
| maximum final parameter difference from uninterrupted | 0 | 0.00536599 |
| maximum final logit difference from uninterrupted | 0 | 1.351879 |

The weights-only run still improves. It may be a perfectly useful initialization. It simply does not reproduce the interrupted run.

This distinction is more informative than a plot in which two losses both continue downward. Exact resume is a state-equivalence claim, not a subjective judgment about whether training looks healthy.

---

## 6. Account for training-state memory

For $P$ float32 parameters, the main persistent training tensors require:

| tensor family | bytes |
|---|---:|
| weights | $4P$ |
| gradients | $4P$ |
| AdamW first moments | $4P$ |
| AdamW second moments | $4P$ |
| subtotal | $16P$ |

At $P=28,576$:

- weights: 114,304 bytes;
- gradients: 114,304 bytes;
- two moments: 228,608 bytes;
- subtotal: 457,216 bytes.

PyTorch also stores one float32 step tensor per parameter: 28 tensors costing 112 bytes. The complete optimizer tensor state is therefore 228,720 bytes. Separating the counters keeps the $16P$ formula precise rather than hiding the discrepancy.

This is not peak memory. It excludes activations, temporary backward buffers, allocator overhead, communication buffers, and checkpoint serialization. Activations depend on batch, context, architecture, and whether activations are recomputed during backward.

### Idealized ZeRO-2 arithmetic

Across $W$ data-parallel ranks, ordinary replication stores weights, gradients, and optimizer moments on every rank. An ideal ZeRO-2-style arrangement replicates weights but shards gradients and optimizer state:

$$4P+\frac{12P}{W}\quad\text{bytes per rank}.$$

At $W=4$, the miniature's hypothetical lower-bound arithmetic gives

$$4P+3P=7P=200,032\text{ bytes per rank}.$$

No distributed ranks were launched. This is ideal memory arithmetic, not a measured nanochat result. Real sharding rules, small-parameter exceptions, padding, communication buffers, and activations change the total.

---

## 7. Keep mixed precision and accumulation separate

FP16 and BF16 make different numerical tradeoffs:

| dtype | approximate maximum | smallest normal | machine epsilon |
|---|---:|---:|---:|
| FP16 | $6.55\times10^4$ | $6.10\times10^{-5}$ | $9.77\times10^{-4}$ |
| BF16 | $3.39\times10^{38}$ | $1.18\times10^{-38}$ | $7.81\times10^{-3}$ |

The lab casts $10^{-8}$ from float32. FP16 rounds it to zero; BF16 retains a small positive value. FP16 offers more mantissa precision near representable values, while BF16 offers much wider exponent range.

FP16 loss scaling multiplies the loss before backward to move small gradients into range, then unscales them before the optimizer update. BF16 often avoids that scaler, but its coarser mantissa does not make every operation equally accurate.

These mechanisms are independent:

```text
gradient accumulation: which examples contribute to the mathematical objective
loss scaling:          how gradient values are represented numerically
gradient clipping:     how the accumulated gradient's global norm is bounded
```

The capstone stayed in float32. Its dtype probe does not verify mixed-precision speed or nanochat's compiled kernels.

### Throughput and FLOPs are measurements of a different kind

The uninterrupted run took 0.671 seconds on this CPU for 30,720 training tokens. That is a real elapsed-time measurement for a very small model, not a benchmark that transfers to another machine.

The lab also reports a rough $6PT$ calculation using all parameters, about 5.267 GFLOP. It does not report MFU: no calibrated device peak was measured, and the simple rule omits implementation-specific work. Lab 3.13 uses the more conventional non-embedding parameter count for its scaling budget, giving 4.695 GFLOP. The different numerators are labeled rather than silently mixed.

---

## 8. Summary and boundaries

- Equal microbatch means can be averaged before backward; unequal microbatches need target-count weighting.
- Clip once after accumulation and step once after clipping.
- Exact resume needs model, optimizer, schedule, data-order, configuration, and relevant runtime state.
- In this CPU run, restoring that state reproduced every later record and final tensor bitwise.
- Fresh AdamW moments produced a different trajectory from the same update-40 weights and data.
- Weights, gradients, and AdamW moments account for $16P$ bytes before activations; step counters and runtime buffers are additional.
- ZeRO sharding and mixed precision require separate arithmetic and experiments. Neither was benchmarked here.

### Exercises

1. Two microbatches contain 128 and 256 targets. Write the scalar loss contributions that reproduce the full-batch mean.
2. Why should clipping wait until all microbatch backward passes finish?
3. A checkpoint stores weights and the current learning rate but not the absolute update index. What can go wrong with a future cosine schedule?
4. Why does restoring weights give identical initial logits but not identical later AdamW updates?
5. Which optimizer buffers would a Muon resume need in addition to model weights?
6. Why is `next_step = 40` less ambiguous than “checkpoint at update 40” without a convention?
7. For $P=10^6$ float32 parameters, calculate weights, gradients, moments, and their $16P$ subtotal.
8. Under ideal ZeRO-2 arithmetic with $W=8$, what is the per-rank total before activations?
9. Why can two correct accumulation orders produce small floating-point differences while exact resume can still be bitwise on one fixed execution path?
10. Why are loss scaling and gradient accumulation not interchangeable?

### Where this leads

The training state is now correct, and validation loss has decreased. But the final model is still unevaluated on test. A correct trajectory does not imply a good model.

[Continue to evaluation and scaling]({{< relref "posts/ml/2026-12-09-22-evaluation-and-scaling.markdown" >}}), where the selected checkpoint's negative result becomes as important as its improving curve.

**Reading:**

- PyTorch documentation, [`AdamW`](https://pytorch.org/docs/stable/generated/torch.optim.AdamW.html) and [automatic mixed precision](https://pytorch.org/docs/stable/amp.html).
- Rajbhandari et al., [*ZeRO: Memory Optimizations Toward Training Trillion Parameter Models*](https://arxiv.org/abs/1910.02054).
- Karpathy, [*nanochat* checkpoint manager](https://github.com/karpathy/nanochat/blob/92d63d4e8bb4df75c3b71618f31ddde2378b2bcd/nanochat/checkpoint_manager.py) at revision `92d63d4`.
