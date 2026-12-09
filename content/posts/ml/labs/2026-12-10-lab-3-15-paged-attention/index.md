---
title:  "Lab 3.15: Where Does the Next Token's KV Block Live?"
date:   2026-12-10T00:00:00+05:30
categories: ["ml"]
tags: ["ml","lab","inference","paged-attention","kv-cache","memory","llm"]
---

# Lab 3.15: Where Does the Next Token's KV Block Live?

**LLM internals series.** [Lab 3.14](/posts/ml/labs/2026-12-10-lab-3-14-continuous-batching/) changed request membership while preserving greedy outputs. Its capacity rule counted tokens but assumed that memory could be described by one number. The [PagedAttention note](/posts/ml/2026-11-24-8-paged-attention/) asks the allocator's question: can a request's logical cache grow across noncontiguous physical blocks?

We will test four claims:

1. A block table can reconstruct exactly the same K/V sequence as a flat cache.
2. Attention through that reconstruction matches the flat-cache result; a wrong block order does not.
3. Prefix forks can share full blocks, and copy-on-write prevents one fork from changing another.
4. Random append/release traces preserve flat-cache parity and recycle blocks without double frees.

The implementation is a float64 NumPy reference, not a fused attention kernel. Gathering blocks into a readable tensor does not measure PagedAttention's production speed; it isolates the mapping and ownership invariants.

## 0. Define a tiny physical pool

Use four token slots per block, two attention heads, and head width three. Every slot holds one K and one V vector, so the pool has shape

$$\texttt{[physical block, slot, head, head width, K/V]}.$$

The free list is intentionally non-sequential. A request's logical position is

$$\texttt{block index}=\lfloor t/4\rfloor,\qquad
\texttt{slot}=t\bmod4.$$

```python
from pathlib import Path
import math

import matplotlib.pyplot as plt
import numpy as np

from llm_lab.experiments import record, show

SEED = 315
rng = np.random.default_rng(SEED)
BLOCK_SIZE = 4
HEADS = 2
WIDTH = 3

class PagedCache:
    def __init__(self, block_count, block_size=BLOCK_SIZE):
        self.block_count = block_count
        self.block_size = block_size
        self.pool = np.zeros((block_count, block_size, HEADS, WIDTH, 2))
        self.free = list(reversed(range(block_count)))
        self.tables = {}
        self.lengths = {}
        self.references = np.zeros(block_count, dtype=np.int64)

    def _allocate_block(self):
        if not self.free:
            raise MemoryError("no free physical KV block")
        block = self.free.pop(0)
        assert self.references[block] == 0
        self.references[block] = 1
        return block

    def append(self, name, key, value):
        key = np.asarray(key, dtype=np.float64)
        value = np.asarray(value, dtype=np.float64)
        assert key.shape == value.shape == (HEADS, WIDTH)
        if name not in self.tables:
            if not self.free:
                raise MemoryError("no block for a new request")
            self.tables[name] = []
            self.lengths[name] = 0
        length = self.lengths[name]
        if length % self.block_size == 0:
            self.tables[name].append(self._allocate_block())
        else:
            last = self.tables[name][-1]
            if self.references[last] > 1:
                replacement = self._allocate_block()
                self.pool[replacement] = self.pool[last]
                self.references[last] -= 1
                self.tables[name][-1] = replacement
        block = self.tables[name][-1]
        slot = length % self.block_size
        self.pool[block, slot, :, :, 0] = key
        self.pool[block, slot, :, :, 1] = value
        self.lengths[name] = length + 1

    def fork(self, parent, child):
        assert parent in self.tables and child not in self.tables
        self.tables[child] = list(self.tables[parent])
        self.lengths[child] = self.lengths[parent]
        for block in self.tables[child]:
            self.references[block] += 1

    def read(self, name):
        length = self.lengths[name]
        blocks = [self.pool[block] for block in self.tables[name]]
        joined = np.concatenate(blocks, axis=0)[:length]
        return joined[:, :, :, 0].copy(), joined[:, :, :, 1].copy()

    def release(self, name):
        for block in self.tables.pop(name):
            self.references[block] -= 1
            assert self.references[block] >= 0
            if self.references[block] == 0:
                self.free.append(block)
        del self.lengths[name]

    @property
    def allocated_blocks(self):
        return self.block_count - len(self.free)

    def assert_invariants(self):
        assert set(self.tables) == set(self.lengths)
        assert np.all(self.references >= 0)
        for name, table in self.tables.items():
            expected = max(1, math.ceil(self.lengths[name] / self.block_size))
            assert len(table) == expected
            assert len(set(table)) == len(table)
            for block in table:
                assert self.references[block] >= 1
        for block in range(self.block_count):
            assert (block in self.free) == (self.references[block] == 0)

print("pool shape per six-block allocator:", (6, BLOCK_SIZE, HEADS, WIDTH, 2))
print("logical position 11 -> block", 11 // BLOCK_SIZE, "slot", 11 % BLOCK_SIZE)
```

    pool shape per six-block allocator: (6, 4, 2, 3, 2)
    logical position 11 -> block 2 slot 3


## 1. Build a noncontiguous layout and compare attention

Interleave appends for A, B, and C. A's ten tokens cross three blocks whose physical IDs need not be adjacent. Keep independent flat arrays as ground truth.

For one new query per head, scaled dot-product attention is

$$\operatorname{softmax}\left(\frac{q_hK_h^\top}{\sqrt d}\right)V_h.$$

The paged path gathers logical blocks in table order and then calls the same attention function. A deliberately reversed table supplies the negative control.

```python
cache = PagedCache(8)
flat = {name: ([], []) for name in "ABC"}
length_plan = {"A": 10, "B": 3, "C": 6}
for step in range(max(length_plan.values())):
    for name in "ABC":
        if step < length_plan[name]:
            key = rng.normal(size=(HEADS, WIDTH))
            value = rng.normal(size=(HEADS, WIDTH))
            cache.append(name, key, value)
            flat[name][0].append(key)
            flat[name][1].append(value)
cache.assert_invariants()

query = rng.normal(size=(HEADS, WIDTH))
output_projection = rng.normal(size=(HEADS * WIDTH, 5)) / math.sqrt(HEADS * WIDTH)

def attention(keys, values):
    outputs = []
    for head in range(HEADS):
        scores = query[head] @ keys[:, head].T / math.sqrt(WIDTH)
        probabilities = np.exp(scores - scores.max())
        probabilities /= probabilities.sum()
        outputs.append(probabilities @ values[:, head])
    return np.concatenate(outputs)

def projected_attention(keys, values):
    return attention(keys, values) @ output_projection

parity_errors = []
for name in "ABC":
    paged_k, paged_v = cache.read(name)
    flat_k = np.stack(flat[name][0])
    flat_v = np.stack(flat[name][1])
    assert np.array_equal(paged_k, flat_k)
    assert np.array_equal(paged_v, flat_v)
    parity_errors.append(np.max(np.abs(projected_attention(paged_k, paged_v) -
                                      projected_attention(flat_k, flat_v))))

original_table = list(cache.tables["A"])
cache.tables["A"] = list(reversed(original_table))
wrong_k, wrong_v = cache.read("A")
wrong_error = np.max(np.abs(projected_attention(wrong_k, wrong_v) -
                            projected_attention(np.stack(flat["A"][0]), np.stack(flat["A"][1]))))
cache.tables["A"] = original_table
print("block tables:", cache.tables)
print("logical lengths:", cache.lengths)
print("flat/paged projected-attention errors:", parity_errors)
print("reversed A block-table error:", wrong_error)
assert max(parity_errors) == 0.0
assert wrong_error > 1e-3
```

    block tables: {'A': [7, 4, 2], 'B': [6], 'C': [5, 3]}
    logical lengths: {'A': 10, 'B': 3, 'C': 6}
    flat/paged projected-attention errors: [np.float64(0.0), np.float64(0.0), np.float64(0.0)]
    reversed A block-table error: 0.47550251098564394


```python
fig, ax = plt.subplots(figsize=(11, 4.2))
colors = {"A": "#66c2a5", "B": "#fc8d62", "C": "#8da0cb", "free": "#eeeeee"}
owner = np.full((cache.block_count, BLOCK_SIZE), "free", dtype=object)
for name, table in cache.tables.items():
    for logical_block, physical_block in enumerate(table):
        start = logical_block * BLOCK_SIZE
        stop = min(start + BLOCK_SIZE, cache.lengths[name])
        owner[physical_block, :stop - start] = name
for block in range(cache.block_count):
    for slot in range(BLOCK_SIZE):
        name = owner[block, slot]
        ax.add_patch(plt.Rectangle((slot, cache.block_count - block - 1), 1, 1,
                                   facecolor=colors[name], edgecolor="white"))
        if name != "free":
            logical = cache.tables[name].index(block) * BLOCK_SIZE + slot
            ax.text(slot + 0.5, cache.block_count - block - 0.5, f"{name}{logical}",
                    ha="center", va="center", fontsize=10)
ax.set_xlim(0, BLOCK_SIZE)
ax.set_ylim(0, cache.block_count)
ax.set_xticks(np.arange(BLOCK_SIZE) + 0.5, [f"slot {slot}" for slot in range(BLOCK_SIZE)])
ax.set_yticks(np.arange(cache.block_count) + 0.5,
              [f"physical {block}" for block in reversed(range(cache.block_count))])
ax.set_title("Labels show request and logical token position")
ax.set_aspect("equal")
show(315, "physical_block_layout")
```


    
![png](15_paged_attention_5_0.png)
    


## 2. Fork a prefix and force copy-on-write

A six-token parent occupies a full first block and a half-full second block. Forking increments both blocks' reference counts without copying payload. Appending to the child must **not** write into the shared half-full block: the child receives a private copy of that block, while the full prefix block remains shared.

The parent and child then grow different suffixes. We check their exact original prefix, divergent suffixes, reference counts, and final block release.

```python
sharing = PagedCache(4)
parent_k, parent_v = [], []
for position in range(6):
    key = np.full((HEADS, WIDTH), 10 + position, dtype=np.float64)
    value = np.full((HEADS, WIDTH), 100 + position, dtype=np.float64)
    sharing.append("parent", key, value)
    parent_k.append(key)
    parent_v.append(value)
sharing.fork("parent", "child")
initial_parent = sharing.read("parent")
refs_after_fork = sharing.references.copy()
sharing.append("child", np.full((HEADS, WIDTH), 77.0), np.full((HEADS, WIDTH), 88.0))
refs_after_child_append = sharing.references.copy()
parent_after_child = sharing.read("parent")
child_after_append = sharing.read("child")
assert np.array_equal(parent_after_child[0], initial_parent[0])
assert np.array_equal(parent_after_child[1], initial_parent[1])
assert np.array_equal(child_after_append[0][:6], initial_parent[0])
assert np.all(child_after_append[0][6] == 77)
print("parent/child tables after fork and child append:", sharing.tables)
print("references after fork:", refs_after_fork)
print("references after child append:", refs_after_child_append)
print("parent length after child append:", sharing.lengths["parent"])
sharing.append("parent", np.full((HEADS, WIDTH), 55.0), np.full((HEADS, WIDTH), 66.0))
assert np.all(sharing.read("parent")[0][6] == 55)
assert np.all(sharing.read("child")[0][6] == 77)
sharing.release("parent")
sharing.release("child")
sharing.assert_invariants()
print("allocated blocks after both releases:", sharing.allocated_blocks)
assert sharing.allocated_blocks == 0
```

    parent/child tables after fork and child append: {'parent': [3, 2], 'child': [3, 1]}
    references after fork: [0 0 2 2]
    references after child append: [0 1 1 2]
    parent length after child append: 6
    allocated blocks after both releases: 0


## 3. Stress append, release, reuse, and exhaustion

Run 160 seeded events on a 12-block pool. New and surviving requests receive random K/V vectors; releases return their blocks to the free list. After every successful event, compare every active paged cache with its flat reference. If allocation fails, record the rejection and require the allocator state to remain valid.

This stress test does not include prefix forks; those have separate ownership checks above. A separate two-block test below forces exhaustion even if the random trace leaves capacity unused.

```python
stress = PagedCache(12)
references = {}
stress_rows = []
parity_max = 0.0
rejections = 0
for event in range(160):
    action = "append"
    if references and rng.random() < 0.22:
        action = "release"
    if action == "release":
        name = str(rng.choice(list(references)))
        stress.release(name)
        del references[name]
    else:
        available_names = [name for name in "WXYZ" if name not in references]
        if available_names and (not references or rng.random() < 0.3):
            name = available_names[0]
        else:
            name = str(rng.choice(list(references)))
        key = rng.normal(size=(HEADS, WIDTH))
        value = rng.normal(size=(HEADS, WIDTH))
        try:
            stress.append(name, key, value)
            references.setdefault(name, ([], []))
            references[name][0].append(key)
            references[name][1].append(value)
        except MemoryError:
            rejections += 1
            action = "rejected append"
    stress.assert_invariants()
    for name, (keys, values) in references.items():
        paged_k, paged_v = stress.read(name)
        parity_max = max(parity_max,
                         float(np.max(np.abs(paged_k - np.stack(keys)))),
                         float(np.max(np.abs(paged_v - np.stack(values)))))
    stress_rows.append({"event": event, "action": action,
                        "active_requests": len(references),
                        "logical_tokens": sum(len(values[0]) for values in references.values()),
                        "allocated_blocks": stress.allocated_blocks,
                        "rejections": rejections})
print("events:", len(stress_rows), "rejected appends:", rejections)
print("maximum stress parity error:", parity_max)
print("final active requests:", list(references), "allocated blocks:", stress.allocated_blocks)
for name in list(references):
    stress.release(name)
stress.assert_invariants()
assert stress.allocated_blocks == 0
assert parity_max == 0.0
print("all remaining blocks released without leaks")
```

    events: 160 rejected appends: 0
    maximum stress parity error: 0.0
    final active requests: ['W'] allocated blocks: 2
    all remaining blocks released without leaks


```python
exhaustion = PagedCache(2)
for position in range(8):
    exhaustion.append("full", np.full((HEADS, WIDTH), float(position)),
                      np.full((HEADS, WIDTH), float(-position)))
before = (dict(exhaustion.tables), list(exhaustion.free), exhaustion.references.copy(), exhaustion.pool.copy())
exhaustion_rejected = False
try:
    exhaustion.append("full", np.ones((HEADS, WIDTH)), np.ones((HEADS, WIDTH)))
except MemoryError as error:
    exhaustion_rejected = True
    print("forced exhaustion:", error)
assert exhaustion_rejected
assert exhaustion.tables == before[0] and exhaustion.free == before[1]
assert np.array_equal(exhaustion.references, before[2])
assert np.array_equal(exhaustion.pool, before[3])
assert exhaustion.lengths["full"] == 8
exhaustion.assert_invariants()
exhaustion.release("full")
print("failed append changed no table, payload, reference count, or length")
```

    forced exhaustion: no free physical KV block
    failed append changed no table, payload, reference count, or length


```python
fig, axes = plt.subplots(2, 1, figsize=(10, 5.5), sharex=True)
events = [row["event"] for row in stress_rows]
axes[0].plot(events, [row["logical_tokens"] for row in stress_rows], label="logical tokens")
axes[0].plot(events, [row["active_requests"] for row in stress_rows], label="active requests")
axes[1].plot(events, [row["allocated_blocks"] for row in stress_rows], color="#8da0cb")
axes[1].axhline(12, color="black", linestyle="--", linewidth=1, label="physical capacity")
axes[1].set_ylabel("allocated blocks")
axes[1].set_xlabel("seeded allocator event")
axes[0].legend()
axes[1].legend()
for ax in axes:
    ax.grid(alpha=0.25)
show(315, "allocator_stress_trace")
```


    
![png](15_paged_attention_11_0.png)
    


## 4. Account for reservation, allocation, and payload separately

For three requests of lengths 10, 3, and 6, compare:

- a contiguous reservation for 16 tokens per request;
- four-slot physical blocks actually allocated by the paged layout;
- exact logical K/V payload.

Use BF16-sized elements (two bytes), two heads, and width three. This arithmetic excludes block tables, allocator metadata, and alignment. Paging reduces stranded reservation in this example; it does not shrink the 19-token payload or prove a wall-clock improvement.

```python
lengths = np.array([10, 3, 6])
reserved_tokens = np.full(3, 16)
allocated_tokens = np.array([len(cache.tables[name]) * BLOCK_SIZE for name in "ABC"])
bytes_per_token = HEADS * WIDTH * 2 * 2
memory_rows = [{"quantity": "contiguous 16-token reservations", "tokens_or_slots": int(reserved_tokens.sum()),
                "bytes": int(reserved_tokens.sum() * bytes_per_token)},
               {"quantity": "paged allocated slots", "tokens_or_slots": int(allocated_tokens.sum()),
                "bytes": int(allocated_tokens.sum() * bytes_per_token)},
               {"quantity": "exact logical payload", "tokens_or_slots": int(lengths.sum()),
                "bytes": int(lengths.sum() * bytes_per_token)}]
for row in memory_rows:
    print(row)
print("paged internal empty slots:", int((allocated_tokens - lengths).sum()))
print("block-table entries:", sum(len(cache.tables[name]) for name in "ABC"))
fig, ax = plt.subplots(figsize=(8, 3.8))
ax.bar([row["quantity"] for row in memory_rows], [row["bytes"] for row in memory_rows],
       color=["#fc8d62", "#8da0cb", "#66c2a5"])
ax.set_ylabel("K/V bytes (excluding metadata)")
ax.tick_params(axis="x", rotation=12)
show(315, "memory_accounting")
```

    {'quantity': 'contiguous 16-token reservations', 'tokens_or_slots': 48, 'bytes': 1152}
    {'quantity': 'paged allocated slots', 'tokens_or_slots': 24, 'bytes': 576}
    {'quantity': 'exact logical payload', 'tokens_or_slots': 19, 'bytes': 456}
    paged internal empty slots: 5
    block-table entries: 6



    
![png](15_paged_attention_13_1.png)
    


## 5. Save artifacts and conclusions

Save block tables, parity controls, prefix-sharing witnesses, the full stress trace, and memory arithmetic. All NPZ arrays load without pickle.

A occupies noncontiguous blocks 7, 4, and 2. The layout and stress runs have zero reconstruction error, and projected attention is bitwise equal after gathering. Reversing A's block table changes the projected result by about 0.476 in maximum absolute error. Copy-on-write preserves the parent's six tokens and returns all physical blocks after release. The random trace needed no rejection; the forced two-block test rejected a ninth token without changing allocator state.

For the 10/3/6-token example, contiguous maximum-length reservations hold 48 token slots, paged allocation holds 24, and exact payload is 19. Five allocated slots remain internally empty. These are correctness and accounting results—not evidence that this NumPy gather is a fast attention kernel, that fragmentation is eliminated, or that admission always succeeds.

```python
max_blocks = max(len(table) for table in cache.tables.values())
tables = np.full((3, max_blocks), -1, dtype=np.int64)
for row, name in enumerate("ABC"):
    tables[row, :len(cache.tables[name])] = cache.tables[name]
record(315, "layout_and_parity", request_names=np.array(list("ABC")), tables=tables,
       lengths=np.array([cache.lengths[name] for name in "ABC"]),
       parity_errors=np.array(parity_errors), reversed_table_error=np.array(wrong_error),
       owner_labels=owner.astype(str))
record(315, "prefix_copy_on_write", parent_prefix_keys=initial_parent[0],
       parent_after_child_keys=parent_after_child[0], child_keys=child_after_append[0],
       references_after_fork=refs_after_fork,
       references_after_child_append=refs_after_child_append)
record(315, "stress_trace", event=np.array([row["event"] for row in stress_rows]),
       action=np.array([row["action"] for row in stress_rows]),
       active_requests=np.array([row["active_requests"] for row in stress_rows]),
       logical_tokens=np.array([row["logical_tokens"] for row in stress_rows]),
       allocated_blocks=np.array([row["allocated_blocks"] for row in stress_rows]),
       rejections=np.array([row["rejections"] for row in stress_rows]),
       maximum_parity_error=np.array(parity_max),
       forced_exhaustion_rejected=np.array(exhaustion_rejected))
record(315, "memory_accounting", quantities=np.array([row["quantity"] for row in memory_rows]),
       tokens_or_slots=np.array([row["tokens_or_slots"] for row in memory_rows]),
       bytes=np.array([row["bytes"] for row in memory_rows]),
       paged_internal_empty_slots=np.array((allocated_tokens - lengths).sum()))
print("saved four NPZ artifacts in checkpoints/lab315")
print("figures:", sorted(path.name for path in Path("figures/lab315").glob("*.png")))
```

    saved four NPZ artifacts in checkpoints/lab315
    figures: ['allocator_stress_trace.png', 'memory_accounting.png', 'physical_block_layout.png']

