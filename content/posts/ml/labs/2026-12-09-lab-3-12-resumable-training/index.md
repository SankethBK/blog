---
title:  "Lab 3.12: What Must We Save to Resume the Same Training Run?"
date:   2026-12-09T00:00:00+05:30
categories: ["ml"]
tags: ["ml","lab","training","checkpoints","adamw","mixed-precision","llm"]
---

# Lab 3.12: What Must We Save to Resume the Same Training Run?

**LLM internals series.** [Lab 3.11](/posts/ml/labs/2026-12-09-lab-3-11-data-and-supervision/) fixed the data transformations and target boundaries. We can now train a small base model. The next claim to test is easy to gloss over: “we resumed from a checkpoint.”

Does that mean loading weights for inference, or continuing the same optimization trajectory?

We will investigate in seven stages:

1. Build a character-level train/validation/test split and a fixed data order.
2. Verify unequal-work accumulation against a full-batch twin.
3. Train the miniature GPT for 120 updates with gradient accumulation, clipping, AdamW, and a schedule.
4. Save model, optimizer, schedule, data-order, and runtime state at update 40.
5. Restore that checkpoint and compare every final parameter and logit with the uninterrupted run.
6. Start a weights-only control with a fresh optimizer and measure how the trajectory changes.
7. Account for parameter and optimizer memory, dtype range, elapsed time, and approximate training FLOPs.

The central claim is falsifiable: **if the checkpoint contains all state that this deterministic CPU run reads, the restored and uninterrupted runs should finish with identical parameters and logits.** A weights-only restart is not expected to satisfy that check. Bitwise parity on this CPU does not promise bitwise parity across hardware or distributed kernels.

## 0. Setup: a complete but tiny base-training run

We reuse the two-block GPT from Lab 3.5: vocabulary size determined from the training split, context $T=32$, width $D=32$, four heads, and two blocks. Everything runs in float32 on CPU with one thread.

The corpus is Tiny Shakespeare. We use the first 80% for training, the next 10% for validation, and the final 10% for a test set that remains untouched until Lab 3.13. The alphabet is built from training characters only; an assertion ensures later splits contain no unknown character.

```python
from copy import deepcopy
import json
import math
from pathlib import Path
import time

import matplotlib.pyplot as plt
import numpy as np
import torch
from torch.nn import functional as F

from llm_lab.experiments import corpus, loss, record, show, windows
from llm_lab.gpt import GPT

SEED = 312
CONTEXT = 32
WIDTH = 32
HEADS = 4
LAYERS = 2
TOTAL_STEPS = 120
RESUME_STEP = 40
MICROBATCH = 4
MICROBATCHES = 2
BATCH = MICROBATCH * MICROBATCHES

np.random.seed(SEED)
torch.manual_seed(SEED)
torch.set_num_threads(1)

text = corpus()
train_end = 8 * len(text) // 10
validation_end = 9 * len(text) // 10
train_text = text[:train_end]
validation_text = text[train_end:validation_end]
test_text = text[validation_end:]
alphabet = sorted(set(train_text))
assert set(validation_text + test_text) <= set(alphabet)
index = {character: position for position, character in enumerate(alphabet)}
encode = lambda part: torch.tensor([index[character] for character in part], dtype=torch.long)
train_ids = encode(train_text)
validation_ids = encode(validation_text)
test_ids = encode(test_text)

configuration = dict(vocab=len(alphabet), context=CONTEXT, width=WIDTH, heads=HEADS, layers=LAYERS)
torch.manual_seed(SEED)
initial_model = GPT(**configuration)
parameter_count = sum(parameter.numel() for parameter in initial_model.parameters())

print("PyTorch", torch.__version__, "| device=cpu | dtype=float32")
print("characters:", len(text), "| train/validation/test:", len(train_ids), len(validation_ids), len(test_ids))
print("configuration:", configuration)
print("trainable parameters:", parameter_count)
```

    PyTorch 2.9.1 | device=cpu | dtype=float32
    characters: 1115394 | train/validation/test: 892315 111539 111540
    configuration: {'vocab': 65, 'context': 32, 'width': 32, 'heads': 4, 'layers': 2}
    trainable parameters: 28576


## 1. Freeze data order and validation windows

Each optimizer update sees eight windows, split into two microbatches of four. Precompute every window's starting position with one seeded generator. This makes data order explicit state rather than an accidental consequence of how many random draws happened before an interruption.

Validation uses 64 evenly spaced windows from the validation split. Test IDs are stored but not evaluated in this notebook.

```python
schedule_generator = torch.Generator().manual_seed(SEED + 1)
training_starts = torch.randint(
    len(train_ids) - CONTEXT - 1,
    (TOTAL_STEPS, MICROBATCHES, MICROBATCH),
    generator=schedule_generator,
)
validation_starts = torch.linspace(0, len(validation_ids) - CONTEXT - 1, 64).long()
validation_batch = windows(validation_ids, validation_starts, length=CONTEXT)

assert training_starts.shape == (120, 2, 4)
assert len(torch.unique(training_starts.reshape(120, -1), dim=1)) == 120
print("training start schedule:", tuple(training_starts.shape))
print("first update starts:\n", training_starts[0])
print("validation batch shapes:", tuple(validation_batch[0].shape), tuple(validation_batch[1].shape))
print("tokens per optimizer update:", BATCH * CONTEXT)
```

    training start schedule: (120, 2, 4)
    first update starts:
     tensor([[730800,  36888, 809825,  51543],
            [691905, 387453, 358477, 451484]])
    validation batch shapes: (64, 32) (64, 32)
    tokens per optimizer update: 256


## 2. Verify accumulation before trusting the training loop

For two equally sized microbatches, divide each mean loss by two before backward. Their gradients then sum to the full-batch mean objective, up to floating-point reduction order. No optimizer step occurs between microbatches.

Use update zero's eight windows and compare with a twin that performs one full-batch backward pass. Then step both fresh AdamW optimizers and compare the resulting parameters and logits.

```python
def learning_rate(step):
    warmup = 10
    if step < warmup:
        return 0.0003 * (step + 1) / warmup
    progress = (step - warmup) / (TOTAL_STEPS - warmup)
    return 0.0003 * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * progress)))

def set_learning_rate(optimizer, step):
    for group in optimizer.param_groups:
        group["lr"] = learning_rate(step)

accumulated_model = deepcopy(initial_model)
full_model = deepcopy(initial_model)
full_x, full_y = windows(train_ids, training_starts[0].reshape(-1), length=CONTEXT)

for parameter in accumulated_model.parameters():
    parameter.grad = None
micro_losses = []
for starts in training_starts[0]:
    micro_loss = loss(accumulated_model, windows(train_ids, starts, length=CONTEXT))
    micro_losses.append(micro_loss.detach())
    (micro_loss / MICROBATCHES).backward()

full_loss = loss(full_model, (full_x, full_y))
full_loss.backward()
gradient_error = max(
    (left.grad - right.grad).abs().max().item()
    for left, right in zip(accumulated_model.parameters(), full_model.parameters())
)
loss_error = abs(sum(micro_losses).item() / MICROBATCHES - full_loss.item())

accumulated_optimizer = torch.optim.AdamW(accumulated_model.parameters(), lr=learning_rate(0))
full_optimizer = torch.optim.AdamW(full_model.parameters(), lr=learning_rate(0))
accumulated_optimizer.step()
full_optimizer.step()
parameter_error = max(
    (left - right).abs().max().item()
    for left, right in zip(accumulated_model.parameters(), full_model.parameters())
)
with torch.no_grad():
    logit_error = (accumulated_model(full_x) - full_model(full_x)).abs().max().item()

print(f"full-batch loss: {full_loss.item():.9f}")
print(f"two-microbatch loss: {sum(micro_losses).item() / MICROBATCHES:.9f}")
print(f"max gradient discrepancy: {gradient_error:.3e}")
print(f"max post-step parameter discrepancy: {parameter_error:.3e}")
print(f"max post-step logit discrepancy: {logit_error:.3e}")
assert gradient_error < 1e-6
assert parameter_error < 2e-7
assert logit_error < 1e-5
```

    full-batch loss: 22.014818192
    two-microbatch loss: 22.014816284
    max gradient discrepancy: 3.576e-07
    max post-step parameter discrepancy: 1.565e-07
    max post-step logit discrepancy: 5.722e-06


The check isolates the accumulation arithmetic. Later training also clips once after all microbatch backward passes. Clipping each microbatch independently would apply a different transformation.

## 3. Define the complete training-state boundary

The training function reads:

- current model parameters;
- AdamW's two moments and step counters;
- the next update index, which determines the scheduled learning rate;
- the precomputed data-start schedule;
- fixed validation windows;
- runtime random state, saved defensively even though this model has no dropout and data order is precomputed.

At update 40, save all of these to `checkpoints/lab312/resume_step40.pt`. Model snapshots at updates 0, 40, 80, and 120 will support later evaluation. The checkpoint is a local artifact and is loaded with `weights_only=False` because it intentionally contains optimizer and runtime objects, not just tensors.

```python
checkpoint_path = Path("checkpoints/lab312/resume_step40.pt")
checkpoint_path.parent.mkdir(parents=True, exist_ok=True)

def evaluate(model):
    model.eval()
    with torch.no_grad():
        value = loss(model, validation_batch).item()
    model.train()
    return value

def training_segment(model, optimizer, first_step, last_step, starts, snapshots=None):
    train_trace = []
    validation_trace = []
    for step in range(first_step, last_step + 1):
        if step == last_step:
            if snapshots is not None:
                snapshots[step] = deepcopy(model.state_dict())
            break
        if step % 10 == 0:
            validation_trace.append((step, evaluate(model)))
        if snapshots is not None and step in (0, 40, 80):
            snapshots[step] = deepcopy(model.state_dict())
        set_learning_rate(optimizer, step)
        optimizer.zero_grad()
        micro_losses = []
        for microbatch_starts in starts[step]:
            micro_loss = loss(model, windows(train_ids, microbatch_starts, length=CONTEXT))
            micro_losses.append(micro_loss.detach())
            (micro_loss / MICROBATCHES).backward()
        gradient_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()
        train_trace.append((step, sum(micro_losses).item() / MICROBATCHES, gradient_norm.item()))
        if step + 1 == RESUME_STEP and first_step == 0:
            torch.save({
                "model": model.state_dict(),
                "optimizer": optimizer.state_dict(),
                "next_step": step + 1,
                "training_starts": starts,
                "validation_starts": validation_starts,
                "configuration": configuration,
                "alphabet": alphabet,
                "torch_rng_state": torch.get_rng_state(),
                "learning_rate_settings": {"peak": 0.0003, "warmup": 10, "total_steps": TOTAL_STEPS},
            }, checkpoint_path)
    return train_trace, validation_trace

print("checkpoint path:", checkpoint_path)
print("peak learning rate:", learning_rate(9), "| final scheduled rate:", learning_rate(119))
print("snapshot steps: 0, 40, 80, 120")
```

    checkpoint path: checkpoints/lab312/resume_step40.pt
    peak learning rate: 0.0003 | final scheduled rate: 3.0055053968194452e-05
    snapshot steps: 0, 40, 80, 120


## 4. Run uninterrupted training and save the interruption point

```python
uninterrupted_model = deepcopy(initial_model)
uninterrupted_optimizer = torch.optim.AdamW(uninterrupted_model.parameters(), lr=0.0003)
uninterrupted_snapshots = {}

start_time = time.perf_counter()
uninterrupted_train, uninterrupted_validation = training_segment(
    uninterrupted_model, uninterrupted_optimizer, 0, TOTAL_STEPS,
    training_starts, uninterrupted_snapshots,
)
elapsed_seconds = time.perf_counter() - start_time

assert checkpoint_path.exists()
assert sorted(uninterrupted_snapshots) == [0, 40, 80, 120]
print(f"elapsed seconds: {elapsed_seconds:.3f}")
print(f"training tokens: {TOTAL_STEPS * BATCH * CONTEXT}")
print(f"mean tokens/second: {TOTAL_STEPS * BATCH * CONTEXT / elapsed_seconds:.1f}")
print("first train record:", uninterrupted_train[0])
print("last train record: ", uninterrupted_train[-1])
print("validation trace:", uninterrupted_validation)
assert uninterrupted_validation[-1][1] < uninterrupted_validation[0][1]
```

    elapsed seconds: 0.671
    training tokens: 30720
    mean tokens/second: 45783.7
    first train record: (0, 22.014816284179688, 5.789271831512451)
    last train record:  (119, 12.139219284057617, 6.673393249511719)
    validation trace: [(0, 21.29053497314453), (10, 20.743894577026367), (20, 19.69290542602539), (30, 18.55303382873535), (40, 17.354923248291016), (50, 16.164194107055664), (60, 15.048548698425293), (70, 14.089125633239746), (80, 13.330288887023926), (90, 12.776700973510742), (100, 12.40044116973877), (110, 12.151033401489258)]


```python
train_steps = np.array([entry[0] for entry in uninterrupted_train])
train_losses = np.array([entry[1] for entry in uninterrupted_train])
gradient_norms = np.array([entry[2] for entry in uninterrupted_train])
validation_steps = np.array([entry[0] for entry in uninterrupted_validation])
validation_losses = np.array([entry[1] for entry in uninterrupted_validation])
rates = np.array([learning_rate(step) for step in train_steps])

fig, axes = plt.subplots(1, 3, figsize=(14, 3.7))
axes[0].plot(train_steps, train_losses, color="#999999", alpha=0.55, label="accumulated train batch")
axes[0].plot(validation_steps, validation_losses, "o-", color="#3568a9", label="fixed validation windows")
axes[0].axvline(40, color="black", linestyle="--", linewidth=0.8, label="checkpoint")
axes[0].set(xlabel="optimizer update", ylabel="cross-entropy", title="One uninterrupted base-training trace")
axes[0].legend(frameon=False, fontsize=8)
axes[1].plot(train_steps, gradient_norms, color="#b35c44")
axes[1].axhline(1, color="black", linestyle="--", linewidth=0.8)
axes[1].set(xlabel="optimizer update", ylabel="pre-clip global norm", title="Clip once after accumulation")
axes[2].plot(train_steps, rates, color="#3568a9")
axes[2].axvline(40, color="black", linestyle="--", linewidth=0.8)
axes[2].set(xlabel="optimizer update", ylabel="learning rate", title="Warmup, then cosine decay")
show(312, "base_training")
```


    
![png](12_resumable_training_12_0.png)
    


## 5. Restore and require exact trajectory parity

Construct a fresh model and optimizer, then load the checkpoint. Restore the data schedule and next update index. Continue from update 40 through update 120 with the same function.

Compare:

1. the post-checkpoint loss records;
2. every final state-dict tensor;
3. final logits on a fixed batch;
4. the selected data starts.

These are stronger checks than “the resumed loss continued decreasing.”

```python
restored_checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
restored_model = GPT(**restored_checkpoint["configuration"])
restored_model.load_state_dict(restored_checkpoint["model"])
restored_optimizer = torch.optim.AdamW(restored_model.parameters(), lr=0.0003)
restored_optimizer.load_state_dict(restored_checkpoint["optimizer"])
torch.set_rng_state(restored_checkpoint["torch_rng_state"])
restored_starts = restored_checkpoint["training_starts"]
assert restored_checkpoint["next_step"] == RESUME_STEP
assert torch.equal(restored_starts, training_starts)

restored_train, restored_validation = training_segment(
    restored_model, restored_optimizer,
    restored_checkpoint["next_step"], TOTAL_STEPS, restored_starts,
)

restored_records_match = np.array_equal(
    np.array(uninterrupted_train[RESUME_STEP:]), np.array(restored_train))
final_parameter_error = max(
    (uninterrupted_model.state_dict()[name] - restored_model.state_dict()[name]).abs().max().item()
    for name in uninterrupted_model.state_dict()
)
all_parameters_bitwise_equal = all(
    torch.equal(uninterrupted_model.state_dict()[name], restored_model.state_dict()[name])
    for name in uninterrupted_model.state_dict()
)
with torch.no_grad():
    uninterrupted_logits = uninterrupted_model(full_x)
    restored_logits = restored_model(full_x)
logits_bitwise_equal = torch.equal(uninterrupted_logits, restored_logits)

print("post-checkpoint records bitwise equal:", restored_records_match)
print("all final parameters bitwise equal:", all_parameters_bitwise_equal)
print("final logits bitwise equal:", logits_bitwise_equal)
print("max final parameter error:", final_parameter_error)
print("restored validation trace:", restored_validation)
assert restored_records_match
assert all_parameters_bitwise_equal
assert logits_bitwise_equal
```

    post-checkpoint records bitwise equal: True
    all final parameters bitwise equal: True
    final logits bitwise equal: True
    max final parameter error: 0.0
    restored validation trace: [(40, 17.354923248291016), (50, 16.164194107055664), (60, 15.048548698425293), (70, 14.089125633239746), (80, 13.330288887023926), (90, 12.776700973510742), (100, 12.40044116973877), (110, 12.151033401489258)]


For this deterministic run, equality is exact. The checkpoint restored more than a useful initialization: it restored the trajectory. That conclusion is bounded by our execution assumptions. Distributed reduction order, nondeterministic kernels, hardware changes, dropout RNG consumption, and an external streaming loader can require additional state or still prevent bitwise reproduction.

## 6. Use weights-only restart as a negative control

Return to update 40's weights but create a fresh AdamW optimizer. Keep the same remaining batches and learning-rate schedule. This isolates optimizer-state loss while holding data order fixed.

The new run may still learn. The question is whether it reproduces the uninterrupted run, not whether its final loss is acceptable.

```python
weights_only_model = GPT(**configuration)
weights_only_model.load_state_dict(uninterrupted_snapshots[RESUME_STEP])
weights_only_optimizer = torch.optim.AdamW(weights_only_model.parameters(), lr=0.0003)
weights_only_train, weights_only_validation = training_segment(
    weights_only_model, weights_only_optimizer, RESUME_STEP, TOTAL_STEPS, training_starts,
)

weights_only_parameter_error = max(
    (uninterrupted_model.state_dict()[name] - weights_only_model.state_dict()[name]).abs().max().item()
    for name in uninterrupted_model.state_dict()
)
with torch.no_grad():
    weights_only_logit_error = (uninterrupted_logits - weights_only_model(full_x)).abs().max().item()
final_uninterrupted_validation = evaluate(uninterrupted_model)
final_weights_only_validation = evaluate(weights_only_model)

print(f"max final parameter difference from uninterrupted: {weights_only_parameter_error:.6f}")
print(f"max final logit difference from uninterrupted: {weights_only_logit_error:.6f}")
print(f"final validation, uninterrupted: {final_uninterrupted_validation:.9f}")
print(f"final validation, weights-only:  {final_weights_only_validation:.9f}")
assert weights_only_parameter_error > 0
assert weights_only_logit_error > 0
```

    max final parameter difference from uninterrupted: 0.005366
    max final logit difference from uninterrupted: 1.351879
    final validation, uninterrupted: 11.969504356
    final validation, weights-only:  12.473246574


```python
resume_train = np.array(restored_train)
control_train = np.array(weights_only_train)
fig, axes = plt.subplots(1, 2, figsize=(11, 3.8))
axes[0].plot(train_steps, train_losses, color="#999999", alpha=0.4, label="before checkpoint")
axes[0].plot(resume_train[:, 0], resume_train[:, 1], color="#3568a9", label="restored (overlaps uninterrupted)")
axes[0].plot(control_train[:, 0], control_train[:, 1], color="#b35c44", alpha=0.8, label="weights-only, fresh AdamW")
axes[0].axvline(40, color="black", linestyle="--", linewidth=0.8)
axes[0].set(xlabel="optimizer update", ylabel="train batch loss", title="Fresh moments change later updates")
axes[0].legend(frameon=False, fontsize=8)
control_validation = np.array(weights_only_validation)
restored_validation_array = np.array(restored_validation)
axes[1].plot(restored_validation_array[:, 0], restored_validation_array[:, 1], "o-", color="#3568a9", label="restored")
axes[1].plot(control_validation[:, 0], control_validation[:, 1], "s--", color="#b35c44", label="weights-only")
axes[1].set(xlabel="optimizer update", ylabel="validation loss", title="A useful restart is still a different trajectory")
axes[1].legend(frameon=False, fontsize=8)
show(312, "resume_comparison")
```


    
![png](12_resumable_training_18_0.png)
    


## 7. Account for memory, precision, and work

For $P$ float32 parameters, a simple AdamW training state needs:

```text
weights:          4P bytes
gradients:        4P bytes
first moments:    4P bytes
second moments:   4P bytes
total:           16P bytes, before activations and temporary buffers
```

This is an accounting lower bound, not measured peak process memory. Activations depend on batch, context, architecture, and implementation. Checkpoint serialization can also include duplicate or metadata storage.

For an idealized data-parallel ZeRO-2 comparison across $W$ ranks, replicated weights cost $4P$ bytes per rank while perfectly sharded gradients and moments cost $12P/W$. That gives $4P+12P/W$ per rank before activations and communication buffers. We have not launched distributed ranks; this is arithmetic, not a measurement of nanochat.

```python
weight_bytes = sum(parameter.numel() * parameter.element_size() for parameter in uninterrupted_model.parameters())
gradient_bytes = sum(parameter.numel() * parameter.element_size() for parameter in uninterrupted_model.parameters())
moment_bytes = sum(
    tensor.numel() * tensor.element_size()
    for state in uninterrupted_optimizer.state.values()
    for name, tensor in state.items()
    if torch.is_tensor(tensor) and name in ("exp_avg", "exp_avg_sq")
)
step_state_bytes = sum(
    tensor.numel() * tensor.element_size()
    for state in uninterrupted_optimizer.state.values()
    for name, tensor in state.items()
    if torch.is_tensor(tensor) and name == "step"
)
optimizer_state_bytes = moment_bytes + step_state_bytes
ideal_single_rank_bytes = 16 * parameter_count
ideal_zero2_four_rank_bytes = 4 * parameter_count + 12 * parameter_count // 4

print(f"weights: {weight_bytes:,} bytes")
print(f"gradients: {gradient_bytes:,} bytes")
print(f"AdamW moments: {moment_bytes:,} bytes")
print(f"AdamW step counters: {step_state_bytes:,} bytes")
print(f"weights + gradients + moments: {weight_bytes + gradient_bytes + moment_bytes:,} bytes")
print(f"including step counters: {weight_bytes + gradient_bytes + optimizer_state_bytes:,} bytes")
print(f"16P accounting: {ideal_single_rank_bytes:,} bytes")
print(f"idealized ZeRO-2 at four ranks: {ideal_zero2_four_rank_bytes:,} bytes per rank")
print(f"serialized resume checkpoint: {checkpoint_path.stat().st_size:,} bytes")
assert weight_bytes + gradient_bytes + moment_bytes == ideal_single_rank_bytes

approximate_flops = 6 * parameter_count * TOTAL_STEPS * BATCH * CONTEXT
print(f"6 × parameters × tokens approximation: {approximate_flops / 1e9:.3f} GFLOP")
print(f"approximate achieved rate: {approximate_flops / elapsed_seconds / 1e9:.3f} GFLOP/s")
print("MFU: not reported; no calibrated device peak and the 6N rule omits implementation-specific work")
```

    weights: 114,304 bytes
    gradients: 114,304 bytes
    AdamW moments: 228,608 bytes
    AdamW step counters: 112 bytes
    weights + gradients + moments: 457,216 bytes
    including step counters: 457,328 bytes
    16P accounting: 457,216 bytes
    idealized ZeRO-2 at four ranks: 200,032 bytes per rank
    serialized resume checkpoint: 390,959 bytes
    6 × parameters × tokens approximation: 5.267 GFLOP
    approximate achieved rate: 7.850 GFLOP/s
    MFU: not reported; no calibrated device peak and the 6N rule omits implementation-specific work


The $6NT$ rule approximates dense parameter matmul work for a forward and backward pass, where $N$ is non-embedding parameter count in the usual large-model estimate. Here we deliberately use all $P$ for a rough local order-of-magnitude calculation and do not call it exact. Attention scores, embeddings, normalization, activation checkpointing, and kernel efficiency complicate the count.

### FP16 and BF16 solve different range problems

FP16 has more mantissa precision near its representable values but a small exponent range. BF16 keeps a much wider exponent range with fewer mantissa bits. Inspect the formats and cast a small positive gradient-like value into each. This is a dtype probe, not a mixed-precision training benchmark.

```python
small_value = torch.tensor([1e-8], dtype=torch.float32)
fp16_value = small_value.half()
bf16_value = small_value.bfloat16()

for dtype in (torch.float32, torch.float16, torch.bfloat16):
    info = torch.finfo(dtype)
    print(f"{str(dtype):16s} max={info.max:.6e} smallest_normal={info.smallest_normal:.6e} eps={info.eps:.6e}")
print("small fp32 value:", small_value.item())
print("after fp16 cast:", fp16_value.float().item())
print("after BF16 cast:", bf16_value.float().item())
assert fp16_value.item() == 0
assert bf16_value.float().item() > 0
```

    torch.float32    max=3.402823e+38 smallest_normal=1.175494e-38 eps=1.192093e-07
    torch.float16    max=6.550400e+04 smallest_normal=6.103516e-05 eps=9.765625e-04
    torch.bfloat16   max=3.389531e+38 smallest_normal=1.175494e-38 eps=7.812500e-03
    small fp32 value: 9.99999993922529e-09
    after fp16 cast: 0.0
    after BF16 cast: 1.0011717677116394e-08


FP16 loss scaling multiplies loss before backward so small gradients move into a more representable range, then unscales them before the optimizer update. BF16 often avoids that scaler because of its exponent range, but its coarser mantissa does not make every operation equally accurate. Neither mechanism is gradient accumulation: accumulation changes how examples contribute to the objective; loss scaling changes numerical representation.

This capstone remained float32, so it does not claim to verify nanochat's mixed-precision kernel behavior.

## 8. Save model snapshots, traces, and checkpoint metadata

```python
for step, state in uninterrupted_snapshots.items():
    record(
        312, f"model_step{step}", alphabet=np.array(alphabet),
        **{name: tensor.detach().numpy() for name, tensor in state.items()},
    )
record(
    312, "training_trace",
    train_steps=train_steps, train_losses=train_losses, gradient_norms=gradient_norms,
    learning_rates=rates, validation_steps=validation_steps, validation_losses=validation_losses,
    training_starts=training_starts.numpy(), validation_starts=validation_starts.numpy(),
    elapsed_seconds=np.array(elapsed_seconds), approximate_flops=np.array(approximate_flops),
    weight_bytes=np.array(weight_bytes), gradient_bytes=np.array(gradient_bytes),
    optimizer_state_bytes=np.array(optimizer_state_bytes), moment_bytes=np.array(moment_bytes),
    step_state_bytes=np.array(step_state_bytes),
)
record(
    312, "resume_comparison",
    uninterrupted_post40=np.array(uninterrupted_train[RESUME_STEP:]),
    restored_post40=np.array(restored_train), weights_only_post40=np.array(weights_only_train),
    restored_validation=np.array(restored_validation), weights_only_validation=np.array(weights_only_validation),
    final_parameter_error=np.array(final_parameter_error),
    weights_only_parameter_error=np.array(weights_only_parameter_error),
    weights_only_logit_error=np.array(weights_only_logit_error),
    final_uninterrupted_validation=np.array(final_uninterrupted_validation),
    final_weights_only_validation=np.array(final_weights_only_validation),
)
manifest_path = Path("checkpoints/lab312/manifest.json")
manifest = json.loads(manifest_path.read_text())
manifest = [entry for entry in manifest if entry["name"] != "resume_step40.pt"]
manifest.append({
    "name": "resume_step40.pt", "step": RESUME_STEP,
    "bytes": checkpoint_path.stat().st_size,
    "contents": ["model", "optimizer", "next_step", "training_starts", "validation_starts",
                 "configuration", "alphabet", "torch_rng_state", "learning_rate_settings"],
})
manifest_path.write_text(json.dumps(manifest, indent=2))
print(json.dumps(manifest, indent=2))
```

    [
      {
        "name": "model_step0",
        "step": null,
        "time": "2026-12-09 12:30:34",
        "metrics": {},
        "arrays": {
          "alphabet": [
            65
          ],
          "wte.weight": [
            65,
            32
          ],
          "wpe.weight": [
            32,
            32
          ],
          "h.0.ln_1.weight": [
            32
          ],
          "h.0.ln_1.bias": [
            32
          ],
          "h.0.attn.c_attn.weight": [
            96,
            32
          ],
          "h.0.attn.c_attn.bias": [
            96
          ],
          "h.0.attn.c_proj.weight": [
            32,
            32
          ],
          "h.0.attn.c_proj.bias": [
            32
          ],
          "h.0.ln_2.weight": [
            32
          ],
          "h.0.ln_2.bias": [
            32
          ],
          "h.0.mlp.c_fc.weight": [
            128,
            32
          ],
          "h.0.mlp.c_fc.bias": [
            128
          ],
          "h.0.mlp.c_proj.weight": [
            32,
            128
          ],
          "h.0.mlp.c_proj.bias": [
            32
          ],
          "h.1.ln_1.weight": [
            32
          ],
          "h.1.ln_1.bias": [
            32
          ],
          "h.1.attn.c_attn.weight": [
            96,
            32
          ],
          "h.1.attn.c_attn.bias": [
            96
          ],
          "h.1.attn.c_proj.weight": [
            32,
            32
          ],
          "h.1.attn.c_proj.bias": [
            32
          ],
          "h.1.ln_2.weight": [
            32
          ],
          "h.1.ln_2.bias": [
            32
          ],
          "h.1.mlp.c_fc.weight": [
            128,
            32
          ],
          "h.1.mlp.c_fc.bias": [
            128
          ],
          "h.1.mlp.c_proj.weight": [
            32,
            128
          ],
          "h.1.mlp.c_proj.bias": [
            32
          ],
          "ln_f.weight": [
            32
          ],
          "ln_f.bias": [
            32
          ]
        }
      },
      {
        "name": "model_step40",
        "step": null,
        "time": "2026-12-09 12:30:34",
        "metrics": {},
        "arrays": {
          "alphabet": [
            65
          ],
          "wte.weight": [
            65,
            32
          ],
          "wpe.weight": [
            32,
            32
          ],
          "h.0.ln_1.weight": [
            32
          ],
          "h.0.ln_1.bias": [
            32
          ],
          "h.0.attn.c_attn.weight": [
            96,
            32
          ],
          "h.0.attn.c_attn.bias": [
            96
          ],
          "h.0.attn.c_proj.weight": [
            32,
            32
          ],
          "h.0.attn.c_proj.bias": [
            32
          ],
          "h.0.ln_2.weight": [
            32
          ],
          "h.0.ln_2.bias": [
            32
          ],
          "h.0.mlp.c_fc.weight": [
            128,
            32
          ],
          "h.0.mlp.c_fc.bias": [
            128
          ],
          "h.0.mlp.c_proj.weight": [
            32,
            128
          ],
          "h.0.mlp.c_proj.bias": [
            32
          ],
          "h.1.ln_1.weight": [
            32
          ],
          "h.1.ln_1.bias": [
            32
          ],
          "h.1.attn.c_attn.weight": [
            96,
            32
          ],
          "h.1.attn.c_attn.bias": [
            96
          ],
          "h.1.attn.c_proj.weight": [
            32,
            32
          ],
          "h.1.attn.c_proj.bias": [
            32
          ],
          "h.1.ln_2.weight": [
            32
          ],
          "h.1.ln_2.bias": [
            32
          ],
          "h.1.mlp.c_fc.weight": [
            128,
            32
          ],
          "h.1.mlp.c_fc.bias": [
            128
          ],
          "h.1.mlp.c_proj.weight": [
            32,
            128
          ],
          "h.1.mlp.c_proj.bias": [
            32
          ],
          "ln_f.weight": [
            32
          ],
          "ln_f.bias": [
            32
          ]
        }
      },
      {
        "name": "model_step80",
        "step": null,
        "time": "2026-12-09 12:30:34",
        "metrics": {},
        "arrays": {
          "alphabet": [
            65
          ],
          "wte.weight": [
            65,
            32
          ],
          "wpe.weight": [
            32,
            32
          ],
          "h.0.ln_1.weight": [
            32
          ],
          "h.0.ln_1.bias": [
            32
          ],
          "h.0.attn.c_attn.weight": [
            96,
            32
          ],
          "h.0.attn.c_attn.bias": [
            96
          ],
          "h.0.attn.c_proj.weight": [
            32,
            32
          ],
          "h.0.attn.c_proj.bias": [
            32
          ],
          "h.0.ln_2.weight": [
            32
          ],
          "h.0.ln_2.bias": [
            32
          ],
          "h.0.mlp.c_fc.weight": [
            128,
            32
          ],
          "h.0.mlp.c_fc.bias": [
            128
          ],
          "h.0.mlp.c_proj.weight": [
            32,
            128
          ],
          "h.0.mlp.c_proj.bias": [
            32
          ],
          "h.1.ln_1.weight": [
            32
          ],
          "h.1.ln_1.bias": [
            32
          ],
          "h.1.attn.c_attn.weight": [
            96,
            32
          ],
          "h.1.attn.c_attn.bias": [
            96
          ],
          "h.1.attn.c_proj.weight": [
            32,
            32
          ],
          "h.1.attn.c_proj.bias": [
            32
          ],
          "h.1.ln_2.weight": [
            32
          ],
          "h.1.ln_2.bias": [
            32
          ],
          "h.1.mlp.c_fc.weight": [
            128,
            32
          ],
          "h.1.mlp.c_fc.bias": [
            128
          ],
          "h.1.mlp.c_proj.weight": [
            32,
            128
          ],
          "h.1.mlp.c_proj.bias": [
            32
          ],
          "ln_f.weight": [
            32
          ],
          "ln_f.bias": [
            32
          ]
        }
      },
      {
        "name": "model_step120",
        "step": null,
        "time": "2026-12-09 12:30:34",
        "metrics": {},
        "arrays": {
          "alphabet": [
            65
          ],
          "wte.weight": [
            65,
            32
          ],
          "wpe.weight": [
            32,
            32
          ],
          "h.0.ln_1.weight": [
            32
          ],
          "h.0.ln_1.bias": [
            32
          ],
          "h.0.attn.c_attn.weight": [
            96,
            32
          ],
          "h.0.attn.c_attn.bias": [
            96
          ],
          "h.0.attn.c_proj.weight": [
            32,
            32
          ],
          "h.0.attn.c_proj.bias": [
            32
          ],
          "h.0.ln_2.weight": [
            32
          ],
          "h.0.ln_2.bias": [
            32
          ],
          "h.0.mlp.c_fc.weight": [
            128,
            32
          ],
          "h.0.mlp.c_fc.bias": [
            128
          ],
          "h.0.mlp.c_proj.weight": [
            32,
            128
          ],
          "h.0.mlp.c_proj.bias": [
            32
          ],
          "h.1.ln_1.weight": [
            32
          ],
          "h.1.ln_1.bias": [
            32
          ],
          "h.1.attn.c_attn.weight": [
            96,
            32
          ],
          "h.1.attn.c_attn.bias": [
            96
          ],
          "h.1.attn.c_proj.weight": [
            32,
            32
          ],
          "h.1.attn.c_proj.bias": [
            32
          ],
          "h.1.ln_2.weight": [
            32
          ],
          "h.1.ln_2.bias": [
            32
          ],
          "h.1.mlp.c_fc.weight": [
            128,
            32
          ],
          "h.1.mlp.c_fc.bias": [
            128
          ],
          "h.1.mlp.c_proj.weight": [
            32,
            128
          ],
          "h.1.mlp.c_proj.bias": [
            32
          ],
          "ln_f.weight": [
            32
          ],
          "ln_f.bias": [
            32
          ]
        }
      },
      {
        "name": "training_trace",
        "step": null,
        "time": "2026-12-09 12:30:34",
        "metrics": {},
        "arrays": {
          "train_steps": [
            120
          ],
          "train_losses": [
            120
          ],
          "gradient_norms": [
            120
          ],
          "learning_rates": [
            120
          ],
          "validation_steps": [
            12
          ],
          "validation_losses": [
            12
          ],
          "training_starts": [
            120,
            2,
            4
          ],
          "validation_starts": [
            64
          ],
          "elapsed_seconds": [],
          "approximate_flops": [],
          "weight_bytes": [],
          "gradient_bytes": [],
          "optimizer_state_bytes": [],
          "moment_bytes": [],
          "step_state_bytes": []
        }
      },
      {
        "name": "resume_comparison",
        "step": null,
        "time": "2026-12-09 12:30:34",
        "metrics": {},
        "arrays": {
          "uninterrupted_post40": [
            80,
            3
          ],
          "restored_post40": [
            80,
            3
          ],
          "weights_only_post40": [
            80,
            3
          ],
          "restored_validation": [
            8,
            2
          ],
          "weights_only_validation": [
            8,
            2
          ],
          "final_parameter_error": [],
          "weights_only_parameter_error": [],
          "weights_only_logit_error": [],
          "final_uninterrupted_validation": [],
          "final_weights_only_validation": []
        }
      },
      {
        "name": "resume_step40.pt",
        "step": 40,
        "bytes": 390959,
        "contents": [
          "model",
          "optimizer",
          "next_step",
          "training_starts",
          "validation_starts",
          "configuration",
          "alphabet",
          "torch_rng_state",
          "learning_rate_settings"
        ]
      }
    ]


## Conclusion

The capstone established a complete small training path:

- Eight-window updates were reconstructed from two four-window microbatches, with close full-batch gradient and post-step agreement.
- The model improved on fixed validation windows over 120 updates.
- A checkpoint at update 40 restored model, optimizer, schedule, data order, and runtime state.
- The restored run reproduced every later loss record, final parameter, and checked logit bitwise on this CPU.
- A weights-only restart with fresh AdamW moments produced a different trajectory, even though it used the same remaining data.
- Weights, gradients, and AdamW moments were accounted for exactly at $16P$ bytes before activations, with per-parameter step counters measured separately; elapsed time and approximate work were separated from unmeasured distributed and MFU claims.

The remaining question is whether these loss numbers mean what we think they mean. [Lab 3.13](/posts/ml/labs/2026-12-09-lab-3-13-evaluation-and-scaling/) will load the untouched test split, convert token loss to bits per byte, compare checkpoints, generate text, and examine parameter/token/FLOP budgets.

**Reproduce:** run `12_resumable_training.ipynb` from `labs/ml/llm-internals/`. The resumable checkpoint is `checkpoints/lab312/resume_step40.pt`; model snapshots and measured traces are NPZ files in the same directory. Figures are in `figures/lab312/`.

**Reading:** PyTorch [AdamW state](https://pytorch.org/docs/stable/generated/torch.optim.AdamW.html), [automatic mixed precision](https://pytorch.org/docs/stable/amp.html), and Rajbhandari et al., [ZeRO: Memory Optimizations Toward Training Trillion Parameter Models](https://arxiv.org/abs/1910.02054).
