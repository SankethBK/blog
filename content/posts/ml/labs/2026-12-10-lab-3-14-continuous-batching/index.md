---
title:  "Lab 3.14: Who Gets the Next Decoder Iteration?"
date:   2026-12-10T00:00:00+05:30
categories: ["ml"]
tags: ["ml","lab","inference","continuous-batching","kv-cache","llm"]
---

# Lab 3.14: Who Gets the Next Decoder Iteration?

**LLM internals series.** [Lab 3.3](/posts/ml/labs/2026-11-24-lab-3-3-decoding/) verified cached decoding for one checkpoint. The [continuous-batching note](/posts/ml/2026-11-24-7-continuous-batching/) then left a systems question: when requests arrive and finish at different times, who occupies the next batch?

We will build a readable CPU reference and ask:

1. Can padded prefill and variable-length cached decode preserve each request's attention boundary?
2. Do fixed and continuous batching produce the same greedy tokens for the same per-request output lengths?
3. Where do their request timelines and logical-latency metrics differ?
4. What changes when KV-token capacity, rather than the batch-slot count, limits admission?

The claim to test is narrow: **continuous batching can replace a finished request without waiting for its former batchmates, while leaving request outputs unchanged.** It could fail through cache mix-ups, padding contamination, or an admission rule that accidentally changes the workload. Logical iterations are scheduling units, not measured seconds; this tiny CPU model does not establish GPU serving throughput.

## 0. Load a fixed checkpoint and define the request trace

Use the Tiny Shakespeare base from Lab 3.5. Weights never change. Each request supplies an arrival iteration, a prompt, and a fixed number of greedy output tokens. Fixed output lengths make the scheduling workload comparable; no request has an early-stop rule.

```python
from dataclasses import dataclass, field
from pathlib import Path
import math

import matplotlib.pyplot as plt
import numpy as np
import torch
from IPython.display import Markdown, display

from llm_lab.experiments import loads_base, record, show

SEED = 314
np.random.seed(SEED)
torch.manual_seed(SEED)
torch.set_num_threads(1)
model, alphabet = loads_base()
model.eval()
for parameter in model.parameters():
    parameter.requires_grad_(False)
index = {character: position for position, character in enumerate(alphabet)}
encode = lambda text: [index[character] for character in text]
decode = lambda ids: "".join(alphabet[position] for position in ids)

def display_table(rows):
    if not rows:
        display(Markdown("(empty)"))
        return
    columns = list(rows[0])
    table_lines = ["| " + " | ".join(columns) + " |", "|" + "|".join(["---"] * len(columns)) + "|"]
    table_lines += ["| " + " | ".join(str(row[column]) for column in columns) + " |" for row in rows]
    display(Markdown(chr(10).join(table_lines)))

@dataclass(frozen=True)
class Request:
    name: str
    arrival: int
    prompt_text: str
    output_len: int

    @property
    def prompt(self):
        return encode(self.prompt_text)

@dataclass
class State:
    request: Request
    generated: list = field(default_factory=list)
    caches: list = field(default_factory=list)
    next_logits: torch.Tensor | None = None
    token_iterations: list = field(default_factory=list)

requests = [
    Request("A", 0, "First Citizen:\n", 6),
    Request("B", 0, "KING:\n", 2),
    Request("C", 2, "Friends, Romans", 5),
    Request("D", 3, "Second Citizen:\n", 4),
    Request("E", 6, "BRUTUS:\n", 4),
]
assert all(len(request.prompt) + request.output_len <= 32 for request in requests)
print("device: CPU; parameters:", sum(parameter.numel() for parameter in model.parameters()))
for request in requests:
    print(request.name, "arrival", request.arrival, "prompt tokens", len(request.prompt), "outputs", request.output_len)
```

    device: CPU; parameters: 28576
    A arrival 0 prompt tokens 15 outputs 6
    B arrival 0 prompt tokens 6 outputs 2
    C arrival 2 prompt tokens 15 outputs 5
    D arrival 3 prompt tokens 16 outputs 4
    E arrival 6 prompt tokens 8 outputs 4


## 1. Implement padded prefill with request and causal masks

For each attention layer, a real query may read only earlier positions **in its own prompt**. Right padding is never a valid key. We compute all rows together, then slice each request's K/V cache back to its true prompt length.

This is deliberately not an optimized kernel. Its purpose is to expose the mask and cache shapes.

```python
def qkv(attention, x):
    batch, length, width = x.shape
    heads = attention.heads
    head_width = width // heads
    q, k, v = (tensor.reshape(batch, length, heads, head_width).transpose(1, 2)
               for tensor in attention.c_attn(x).chunk(3, dim=-1))
    return q, k, v

def prefill_batch(prompt_rows):
    lengths = [len(row) for row in prompt_rows]
    longest = max(lengths)
    ids = torch.zeros(len(prompt_rows), longest, dtype=torch.long)
    valid = torch.zeros(len(prompt_rows), longest, dtype=torch.bool)
    for row, prompt, length in zip(ids, prompt_rows, lengths):
        row[:length] = torch.tensor(prompt)
    for row, length in zip(valid, lengths):
        row[:length] = True

    x = model.wte(ids) + model.wpe(torch.arange(longest))
    caches = []
    for block in model.h:
        normalized = block.ln_1(x)
        q, k, v = qkv(block.attn, normalized)
        scores = q @ k.transpose(-1, -2) / math.sqrt(q.size(-1))
        causal = torch.ones(longest, longest, dtype=torch.bool).triu(1)
        allowed = valid[:, None, None, :] & ~causal
        mixed = scores.masked_fill(~allowed, -torch.inf).softmax(-1) @ v
        x = x + block.attn.c_proj(mixed.transpose(1, 2).reshape(*x.shape))
        x = x + block.mlp(block.ln_2(x))
        caches.append((k, v))
    logits = torch.nn.functional.linear(model.ln_f(x), model.wte.weight)
    next_logits = torch.stack([logits[row, length - 1] for row, length in enumerate(lengths)])
    per_request = [[(k[row:row + 1, :, :length].clone(), v[row:row + 1, :, :length].clone())
                    for k, v in caches] for row, length in enumerate(lengths)]
    return next_logits, per_request

def initial_state(request):
    state = State(request)
    state.next_logits, all_caches = prefill_batch([request.prompt])
    state.next_logits = state.next_logits[0]
    state.caches = all_caches[0]
    return state

reference_states = [initial_state(request) for request in requests[:2]]
batched_logits, batched_caches = prefill_batch([request.prompt for request in requests[:2]])
prefill_errors = [float((batched_logits[row] - state.next_logits).abs().max())
                  for row, state in enumerate(reference_states)]
print("batched prefill shape:", tuple(batched_logits.shape))
print("cache shapes:", [(tuple(k.shape), tuple(v.shape)) for k, v in batched_caches[0]])
print("maximum logit error versus separate prefill:", prefill_errors)
assert max(prefill_errors) < 1e-5
```

    batched prefill shape: (2, 65)
    cache shapes: [((1, 4, 15, 8), (1, 4, 15, 8)), ((1, 4, 15, 8), (1, 4, 15, 8))]
    maximum logit error versus separate prefill: [1.430511474609375e-06, 1.1920928955078125e-06]


## 2. Decode different cache lengths without sharing requests

At decode, every active request contributes one new token. We temporarily right-pad the concatenated past and new K/V tensors to the longest active context. The key mask uses each request's true length; caches stored in the states remain unpadded.

The negative control removes only that request-boundary mask. Padded keys then enter the softmax denominator and corrupt the shorter request's logits.

```python
def decode_batch(states, respect_boundaries=True):
    tokens = torch.tensor([state.generated[-1] for state in states]).reshape(-1, 1)
    positions = torch.tensor([state.caches[0][0].size(-2) for state in states])
    x = model.wte(tokens) + model.wpe(positions).unsqueeze(1)
    updated = [[] for _ in states]
    for layer, block in enumerate(model.h):
        normalized = block.ln_1(x)
        q, new_k, new_v = qkv(block.attn, normalized)
        past_lengths = [state.caches[layer][0].size(-2) for state in states]
        longest = max(past_lengths) + 1
        keys = torch.zeros(len(states), q.size(1), longest, q.size(-1))
        values = torch.zeros_like(keys)
        valid = torch.zeros(len(states), longest, dtype=torch.bool)
        for row, (state, past) in enumerate(zip(states, past_lengths)):
            old_k, old_v = state.caches[layer]
            full_k = torch.cat([old_k, new_k[row:row + 1]], dim=-2)
            full_v = torch.cat([old_v, new_v[row:row + 1]], dim=-2)
            keys[row:row + 1, :, :past + 1] = full_k
            values[row:row + 1, :, :past + 1] = full_v
            valid[row, :past + 1] = True
            updated[row].append((full_k, full_v))
        scores = q @ keys.transpose(-1, -2) / math.sqrt(q.size(-1))
        if respect_boundaries:
            scores = scores.masked_fill(~valid[:, None, None, :], -torch.inf)
        mixed = scores.softmax(-1) @ values
        x = x + block.attn.c_proj(mixed.transpose(1, 2).reshape(*x.shape))
        x = x + block.mlp(block.ln_2(x))
    return torch.nn.functional.linear(model.ln_f(x), model.wte.weight)[:, 0], updated

# Start both requests with the same first greedy token, then compare batched and separate decode.
probe_states = [initial_state(request) for request in requests[:2]]
for state in probe_states:
    state.generated.append(int(state.next_logits.argmax()))
separate_logits = []
for state in probe_states:
    logits, caches = decode_batch([state])
    separate_logits.append(logits[0])
separate_logits = torch.stack(separate_logits)
masked_logits, _ = decode_batch(probe_states)
unmasked_logits, _ = decode_batch(probe_states, respect_boundaries=False)
masked_error = float((masked_logits - separate_logits).abs().max())
boundary_control_error = float((unmasked_logits - separate_logits).abs().max())
print("masked decode maximum error:", masked_error)
print("removed request mask maximum error:", boundary_control_error)
print("masked next tokens:", torch.argmax(masked_logits, dim=-1).tolist())
print("unmasked next tokens:", torch.argmax(unmasked_logits, dim=-1).tolist())
assert masked_error < 1e-5
assert boundary_control_error > 1e-4
```

    masked decode maximum error: 1.5795230865478516e-06
    removed request mask maximum error: 1.1000051498413086
    masked next tokens: [58, 53]
    unmasked next tokens: [58, 52]


## 3. Give both schedulers the same model operations

Admission runs prefill and produces the first pending logits. Every occupied slot then emits one greedy token. Survivors share a cached decode to prepare the following iteration.

- **Fixed batching** admits a new group only when every active request has finished.
- **Continuous batching** fills free slots at every iteration.
- Both use the same prompt ordering, model calls, output lengths, and greedy rule.
- A new request's prefill is separate from the survivor decode for readability; we do not claim a fused prefill/decode kernel.

An optional capacity counts current cached prompt/generated tokens. There is no preemption or eviction.

```python
def cache_tokens(state):
    if not state.caches:
        return len(state.request.prompt)
    return state.caches[0][0].size(-2)

def run_engine(policy, max_slots=2, token_capacity=None):
    assert policy in {"fixed", "continuous"}
    waiting = sorted(requests, key=lambda request: (request.arrival, request.name))
    active, completed, trace = [], [], []
    iteration = 0
    while len(completed) < len(requests):
        available = [request for request in waiting if request.arrival <= iteration]
        if not active and not available:
            iteration = min(request.arrival for request in waiting)
            continue
        admitted = []
        if active and policy == "fixed":
            available = []
        for request in list(available):
            if len(active) >= max_slots:
                break
            used = sum(cache_tokens(state) for state in active)
            if token_capacity is not None and used + len(request.prompt) > token_capacity:
                continue
            active.append(State(request))
            waiting.remove(request)
            admitted.append(request.name)
        if not active:
            iteration += 1
            continue
        if admitted:
            new_states = active[-len(admitted):]
            logits, caches = prefill_batch([state.request.prompt for state in new_states])
            for row, state in enumerate(new_states):
                state.next_logits = logits[row]
                state.caches = caches[row]
        for state in active:
            token = int(state.next_logits.argmax())
            state.generated.append(token)
            state.token_iterations.append(iteration)
        finished = [state for state in active if len(state.generated) == state.request.output_len]
        survivors = [state for state in active if len(state.generated) < state.request.output_len]
        if survivors:
            logits, caches = decode_batch(survivors)
            for row, state in enumerate(survivors):
                state.next_logits = logits[row]
                state.caches = caches[row]
        trace.append({"iteration": iteration, "active": [state.request.name for state in active],
                      "batch_size": len(active), "admitted": admitted,
                      "kv_tokens_after": sum(cache_tokens(state) for state in survivors),
                      "finished": [state.request.name for state in finished]})
        completed.extend(finished)
        active = survivors
        iteration += 1
    return completed, trace

def sequential_reference():
    outputs = {}
    for request in requests:
        state = initial_state(request)
        for step in range(request.output_len):
            state.generated.append(int(state.next_logits.argmax()))
            if step + 1 < request.output_len:
                logits, caches = decode_batch([state])
                state.next_logits = logits[0]
                state.caches = caches[0]
        outputs[request.name] = list(state.generated)
    return outputs

reference_outputs = sequential_reference()
fixed_states, fixed_trace = run_engine("fixed")
continuous_states, continuous_trace = run_engine("continuous")

def outputs_of(states):
    return {state.request.name: state.generated for state in states}

fixed_outputs = outputs_of(fixed_states)
continuous_outputs = outputs_of(continuous_states)
assert fixed_outputs == reference_outputs
assert continuous_outputs == reference_outputs
print("all greedy outputs match the independent reference")
for name in reference_outputs:
    print(name, repr(decode(reference_outputs[name])))
print("fixed makespan:", fixed_trace[-1]["iteration"] + 1)
print("continuous makespan:", continuous_trace[-1]["iteration"] + 1)
```

    all greedy outputs match the independent reference
    A ' t n t'
    B ' o'
    C ' t n '
    D '  s '
    E ' s h'
    fixed makespan: 15
    continuous makespan: 11


## 4. Read the request timelines

B finishes before A. Continuous batching admits C as soon as its arrival and a free slot coincide; fixed batching leaves B's slot empty until A finishes. The saved trace exposes admissions and completions so this explanation can be checked rather than inferred from aggregate throughput.

```python
def printable_trace(trace):
    return [{key: ",".join(value) if isinstance(value, list) else value for key, value in row.items()}
            for row in trace]

print("FIXED")
display_table(printable_trace(fixed_trace))
print("CONTINUOUS")
display_table(printable_trace(continuous_trace))
```

    FIXED



| iteration | active | batch_size | admitted | kv_tokens_after | finished |
|---|---|---|---|---|---|
| 0 | A,B | 2 | A,B | 23 |  |
| 1 | A,B | 2 |  | 17 | B |
| 2 | A | 1 |  | 18 |  |
| 3 | A | 1 |  | 19 |  |
| 4 | A | 1 |  | 20 |  |
| 5 | A | 1 |  | 0 | A |
| 6 | C,D | 2 | C,D | 33 |  |
| 7 | C,D | 2 |  | 35 |  |
| 8 | C,D | 2 |  | 37 |  |
| 9 | C,D | 2 |  | 19 | D |
| 10 | C | 1 |  | 0 | C |
| 11 | E | 1 | E | 9 |  |
| 12 | E | 1 |  | 10 |  |
| 13 | E | 1 |  | 11 |  |
| 14 | E | 1 |  | 0 | E |


    CONTINUOUS



| iteration | active | batch_size | admitted | kv_tokens_after | finished |
|---|---|---|---|---|---|
| 0 | A,B | 2 | A,B | 23 |  |
| 1 | A,B | 2 |  | 17 | B |
| 2 | A,C | 2 | C | 34 |  |
| 3 | A,C | 2 |  | 36 |  |
| 4 | A,C | 2 |  | 38 |  |
| 5 | A,C | 2 |  | 19 | A |
| 6 | C,D | 2 | D | 17 | C |
| 7 | D,E | 2 | E | 27 |  |
| 8 | D,E | 2 |  | 29 |  |
| 9 | D,E | 2 |  | 11 | D |
| 10 | E | 1 |  | 0 | E |


```python
def request_metrics(states, makespan):
    rows = []
    for state in states:
        times = np.array(state.token_iterations)
        gaps = np.diff(times)
        rows.append({"request": state.request.name, "arrival": state.request.arrival,
                     "first_token": int(times[0]), "last_token": int(times[-1]),
                     "ttft_iterations": int(times[0] - state.request.arrival + 1),
                     "mean_itl_iterations": float(gaps.mean()) if len(gaps) else 0.0,
                     "e2e_iterations": int(times[-1] - state.request.arrival + 1),
                     "output_tokens": len(times)})
    total = sum(row["output_tokens"] for row in rows)
    return rows, total / makespan

fixed_metrics, fixed_rate = request_metrics(fixed_states, fixed_trace[-1]["iteration"] + 1)
continuous_metrics, continuous_rate = request_metrics(continuous_states, continuous_trace[-1]["iteration"] + 1)
comparison = [{"request": fixed["request"],
               "ttft_fixed": fixed["ttft_iterations"],
               "ttft_continuous": continuous["ttft_iterations"],
               "e2e_fixed": fixed["e2e_iterations"],
               "e2e_continuous": continuous["e2e_iterations"]}
              for fixed, continuous in zip(fixed_metrics, continuous_metrics)]
display_table(comparison)
print("mean TTFT (logical iterations):", np.mean([row["ttft_iterations"] for row in fixed_metrics]),
      np.mean([row["ttft_iterations"] for row in continuous_metrics]))
print("mean end-to-end latency:", np.mean([row["e2e_iterations"] for row in fixed_metrics]),
      np.mean([row["e2e_iterations"] for row in continuous_metrics]))
print("output tokens per logical iteration:", fixed_rate, continuous_rate)
```


| request | ttft_fixed | ttft_continuous | e2e_fixed | e2e_continuous |
|---|---|---|---|---|
| B | 1 | 1 | 2 | 2 |
| A | 1 | 1 | 6 | 6 |
| D | 4 | 1 | 7 | 5 |
| C | 5 | 4 | 9 | 7 |
| E | 6 | 2 | 9 | 5 |


    mean TTFT (logical iterations): 3.4 1.8
    mean end-to-end latency: 6.6 5.0
    output tokens per logical iteration: 1.4 1.9090909090909092


```python
fig, axes = plt.subplots(2, 1, figsize=(10, 6), sharex=True)
colors = {name: color for name, color in zip("ABCDE", plt.cm.Set2.colors)}
for ax, states, trace, title in [(axes[0], fixed_states, fixed_trace, "Fixed batching"),
                                 (axes[1], continuous_states, continuous_trace, "Continuous batching")]:
    for row, state in enumerate(states):
        times = state.token_iterations
        ax.scatter(times, [row] * len(times), s=55, color=colors[state.request.name], zorder=3)
        ax.plot([state.request.arrival, times[-1]], [row, row], alpha=0.2, color=colors[state.request.name])
    ax.set_yticks(range(len(states)), [state.request.name for state in states])
    ax.set_title(title)
    ax.grid(axis="x", alpha=0.25)
axes[1].set_xlabel("logical engine iteration; one dot per emitted token")
show(314, "request_timelines")
```


    
![png](14_continuous_batching_12_0.png)
    


## 5. Separate batch slots from KV-token capacity

A slot count does not describe bytes. Two long prompts can fill a cache while short prompts leave room. We repeat the exact workload with two slots and capacities of 26 or 32 tokens, then sweep slot counts without a capacity limit. These token counts are a readable proxy for payload, not a full allocator's byte accounting.

```python
capacity_states = {}
capacity_traces = {}
for capacity in (26, 32):
    states, trace = run_engine("continuous", max_slots=2, token_capacity=capacity)
    assert outputs_of(states) == reference_outputs
    capacity_states[capacity] = states
    capacity_traces[capacity] = trace
    metrics, rate = request_metrics(states, trace[-1]["iteration"] + 1)
    print("capacity", capacity, "makespan", trace[-1]["iteration"] + 1,
          "maximum simultaneous requests", max(row["batch_size"] for row in trace),
          "mean TTFT", np.mean([row["ttft_iterations"] for row in metrics]))
    print([(row["iteration"], row["active"], row["admitted"]) for row in trace])
```

    capacity 26 makespan 15 maximum simultaneous requests 2 mean TTFT 3.4
    [(0, ['A', 'B'], ['A', 'B']), (1, ['A', 'B'], []), (2, ['A'], []), (3, ['A'], []), (4, ['A'], []), (5, ['A'], []), (6, ['C', 'E'], ['C', 'E']), (7, ['C', 'E'], []), (8, ['C', 'E'], []), (9, ['C', 'E'], []), (10, ['C'], []), (11, ['D'], ['D']), (12, ['D'], []), (13, ['D'], []), (14, ['D'], [])]
    capacity 32 makespan 11 maximum simultaneous requests 2 mean TTFT 1.8
    [(0, ['A', 'B'], ['A', 'B']), (1, ['A', 'B'], []), (2, ['A', 'C'], ['C']), (3, ['A', 'C'], []), (4, ['A', 'C'], []), (5, ['A', 'C'], []), (6, ['C', 'E'], ['E']), (7, ['E', 'D'], ['D']), (8, ['E', 'D'], []), (9, ['E', 'D'], []), (10, ['D'], [])]


```python
sweep_rows = []
for slots in (1, 2, 3):
    for policy in ("fixed", "continuous"):
        states, trace = run_engine(policy, max_slots=slots)
        assert outputs_of(states) == reference_outputs
        metrics, rate = request_metrics(states, trace[-1]["iteration"] + 1)
        sweep_rows.append({"policy": policy, "slots": slots,
                           "makespan": trace[-1]["iteration"] + 1,
                           "mean_ttft": np.mean([row["ttft_iterations"] for row in metrics]),
                           "mean_e2e": np.mean([row["e2e_iterations"] for row in metrics]),
                           "tokens_per_iteration": rate})
sweep = sweep_rows
display_table(sweep)
fig, axes = plt.subplots(1, 2, figsize=(10, 3.6))
for policy in ("fixed", "continuous"):
    group = [row for row in sweep if row["policy"] == policy]
    axes[0].plot([row["slots"] for row in group], [row["tokens_per_iteration"] for row in group], "o-", label=policy)
    axes[1].plot([row["slots"] for row in group], [row["mean_ttft"] for row in group], "o-", label=policy)
axes[0].set_ylabel("output tokens / logical iteration")
axes[1].set_ylabel("mean TTFT / logical iterations")
for ax in axes:
    ax.set_xlabel("maximum active requests")
    ax.set_xticks((1, 2, 3))
    ax.legend()
    ax.grid(alpha=0.25)
show(314, "slot_and_latency_sweep")
```


| policy | slots | makespan | mean_ttft | mean_e2e | tokens_per_iteration |
|---|---|---|---|---|---|
| fixed | 1 | 21 | 7.6 | 10.8 | 1.0 |
| continuous | 1 | 21 | 7.6 | 10.8 | 1.0 |
| fixed | 2 | 15 | 3.4 | 6.6 | 1.4 |
| continuous | 2 | 11 | 1.8 | 5.0 | 1.9090909090909092 |
| fixed | 3 | 11 | 2.4 | 5.6 | 1.9090909090909092 |
| continuous | 3 | 10 | 1.0 | 4.2 | 2.1 |



    
![png](14_continuous_batching_15_1.png)
    


## 6. Save the evidence and state the boundary

Save request definitions, exact generated IDs, complete traces, parity controls, metrics, and capacity results. The NPZ files contain numeric and Unicode arrays only; they can be loaded with `allow_pickle=False`.

On this trace, fixed batching needs 15 logical iterations and continuous batching 11. Mean TTFT falls from 3.4 to 1.8 iterations, while logical output throughput rises from 1.4 to about 1.909 tokens per iteration. A 26-token capacity prevents C from replacing B and restores the 15-iteration schedule; 32 tokens admits C. These are measured properties of the scripted scheduler, not universal speedup factors.

This experiment establishes output-equivalent scheduling for the tested trace. It does not establish a latency improvement in seconds, optimal fairness, production preemption, fused prefill/decode execution, or performance on a GPU. The next systems question is underneath admission: where do these variable-length K/V tensors live?

```python
request_names = np.array([request.name for request in requests])
arrivals = np.array([request.arrival for request in requests], dtype=np.int64)
prompt_texts = np.array([request.prompt_text for request in requests])
output_lengths = np.array([request.output_len for request in requests], dtype=np.int64)
generated_ids = np.full((len(request_names), max(output_lengths)), -1, dtype=np.int64)
for row, name in enumerate(request_names):
    generated_ids[row, :len(reference_outputs[name])] = reference_outputs[name]
generated_text = np.array([decode(reference_outputs[name]) for name in request_names])

def flat_trace(trace, label):
    return {"iterations": np.array([row["iteration"] for row in trace], dtype=np.int64),
            "batch_sizes": np.array([row["batch_size"] for row in trace], dtype=np.int64),
            "kv_tokens": np.array([row["kv_tokens_after"] for row in trace], dtype=np.int64),
            "active": np.array([",".join(row["active"]) for row in trace]),
            "admitted": np.array([",".join(row["admitted"]) for row in trace]),
            "finished": np.array([",".join(row["finished"]) for row in trace]),
            "policy": np.array(label)}

record(314, "workload_and_outputs", request_names=request_names, arrivals=arrivals,
       prompt_texts=prompt_texts, output_lengths=output_lengths,
       generated_ids=generated_ids, generated_text=generated_text)
record(314, "fixed_trace", **flat_trace(fixed_trace, "fixed"))
record(314, "continuous_trace", **flat_trace(continuous_trace, "continuous"))
record(314, "request_metrics", request_names=request_names,
       fixed_ttft=np.array([row["ttft_iterations"] for row in fixed_metrics]),
       continuous_ttft=np.array([row["ttft_iterations"] for row in continuous_metrics]),
       fixed_e2e=np.array([row["e2e_iterations"] for row in fixed_metrics]),
       continuous_e2e=np.array([row["e2e_iterations"] for row in continuous_metrics]),
       fixed_tokens_per_iteration=np.array(fixed_rate),
       continuous_tokens_per_iteration=np.array(continuous_rate))
record(314, "attention_controls", prefill_errors=np.array(prefill_errors),
       masked_decode_error=np.array(masked_error),
       removed_request_mask_error=np.array(boundary_control_error))
record(314, "capacity_and_slot_sweep", capacities=np.array([26, 32]),
       capacity_makespans=np.array([trace[-1]["iteration"] + 1 for trace in capacity_traces.values()]),
       policy=np.array([row["policy"] for row in sweep]),
       slots=np.array([row["slots"] for row in sweep]),
       makespan=np.array([row["makespan"] for row in sweep]),
       mean_ttft=np.array([row["mean_ttft"] for row in sweep]),
       mean_e2e=np.array([row["mean_e2e"] for row in sweep]),
       tokens_per_iteration=np.array([row["tokens_per_iteration"] for row in sweep]))
print("saved six NPZ artifacts in checkpoints/lab314")
print("figures:", sorted(path.name for path in Path("figures/lab314").glob("*.png")))
```

    saved six NPZ artifacts in checkpoints/lab314
    figures: ['request_timelines.png', 'slot_and_latency_sweep.png']

