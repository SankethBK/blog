---
title:  "PagedAttention: Where Does the Next Token's Cache Go?"
date:   2026-11-24T00:01:00+05:30
categories: ["ml"]
tags: ["ml", "language-models", "transformers", "inference", "serving", "kv-cache", "paged-attention"]
---

# PagedAttention: Where Does the Next Token's Cache Go?

The [continuous-batching note](/posts/ml/2026-11-24-7-continuous-batching) let requests enter and leave at every engine iteration. That solved a scheduling problem, but it made the memory manager's life harder. A finishes and releases its KV cache. B keeps decoding, so its cache keeps growing. C is waiting with a new prompt. Where exactly does C's cache go?

The obvious approach is to give each request one contiguous GPU buffer, perhaps sized for its maximum possible sequence length. But generation lengths differ, maximum lengths can be much larger than actual lengths, and requests finish in an unpredictable order. The GPU can end up with enough free memory in total and still have no suitable place for the next request.

**PagedAttention** divides the KV cache into fixed-size blocks. A request's blocks are consecutive from the request's point of view, but they can live anywhere in physical GPU memory. A small **block table** translates each logical block number to a physical block.

```text
request's view:     logical 0   logical 1   logical 2
                        │           │           │
block table:            ▼           ▼           ▼
GPU cache pool:     physical 4  physical 0  physical 5
```

The attention formula does not change. The positions do not change. The keys and values do not become smaller. What changes is the address translation between a token's logical history and the physical memory holding its K/V tensors.

That one indirection lets a serving system allocate cache space on demand, reuse finished requests' memory without compacting everything else, and even share immutable prefixes between requests.

---

## 1. Why contiguous KV cache becomes awkward

Start with a deliberately tiny GPU cache containing room for **24 token positions**. Each position in this drawing represents all the key and value storage one token needs across the model. Group the positions into six blocks of four so the addresses are easy to read.

Before A finishes, A and B each occupy eight positions:

```text
physical block         0       1       2       3       4       5
                   ┌───────┬───────┬───────┬───────┬───────┬───────┐
before A finishes  │A A A A│A A A A│B B B B│B B B B│. . . .│. . . .│
                   └───────┴───────┴───────┴───────┴───────┴───────┘

                   ┌───────┬───────┬───────┬───────┬───────┬───────┐
after A finishes   │. . . .│. . . .│B B B B│B B B B│. . . .│. . . .│
                   └───────┴───────┴───────┴───────┴───────┴───────┘
```

There are now 16 free token positions. C's prompt contains 10 tokens, so there is enough free memory by count.

But B is sitting in the middle. The free positions form two separate runs:

```text
free run 1: physical blocks 0 and 1 → 8 positions
free run 2: physical blocks 4 and 5 → 8 positions
```

If C requires one contiguous 10-position buffer, neither run is large enough. This is **external fragmentation**: free memory exists, but its arrangement prevents the requested allocation.

The allocator could move B's tensors to join the free regions, but that means copying a growing cache at every layer and updating every reference to it. Doing this repeatedly for many active requests would turn memory management into a substantial data-movement problem.

### Reserving the maximum length creates a second waste

Suppose we avoid repeated allocation by reserving each request's maximum possible length on arrival. If A has used only 8 positions in a 16-position reservation, the other 8 positions cannot be given to B or C.

```text
A's contiguous reservation
A A A A A A A A . . . . . . . .
└──── used ───┘ └── reserved ─┘
```

Those unused positions may become useful if A grows. Until then, they are stranded inside A's allocation. This is **internal fragmentation**: memory owned by a request but not currently holding useful cache data.

The two problems push in opposite directions:

- allocate only what is currently needed, and the next growth may lack adjacent space;
- reserve the entire possible future, and much of the GPU can sit unused.

Paging removes the requirement that logical adjacency must mean physical adjacency.

---

## 2. Give each request a logical block sequence

Choose a block size $b=4$ tokens. C's 10-token prompt needs:

$$\left\lceil\frac{10}{4}\right\rceil=3\text{ logical blocks}$$

The first two blocks are full. The third contains two valid tokens and two unused positions that C can grow into.

Assign C physical blocks 0, 1, and 4. B remains exactly where it was.

```text
C's logical block        0       1       2
C's block table          0       1       4

physical block           0       1       2       3       4       5
                     ┌───────┬───────┬───────┬───────┬───────┬───────┐
contents             │C C C C│C C C C│B B B B│B B B B│C C . .│. . . .│
                     └───────┴───────┴───────┴───────┴───────┴───────┘
C token indices       0 1 2 3 4 5 6 7                 8 9
```

C sees one ordinary logical sequence:

```text
logical token positions   │0 1 2 3│4 5 6 7│8 9│
logical block             │   0   │   1   │ 2 │
physical block            │   0   │   1   │ 4 │
```

The physical block numbers are not monotonic, and they do not need to be. The block table $P_C$ stores the mapping:

$$P_C=[0,1,4]$$

For a zero-based logical token position $t$, compute:

$$j=\left\lfloor\frac{t}{b}\right\rfloor,\qquad o=t\bmod b$$

Here $j$ is the logical block index and $o$ is the offset inside that block. The physical location is:

$$\text{location}(t)=(P_C[j],o)$$

For C's token at logical position $t=9$:

$$j=\left\lfloor\frac{9}{4}\right\rfloor=2,\qquad o=9\bmod4=1$$

So the token lives at physical block $P_C[2]=4$, offset 1.

### Physical storage is not positional encoding

This distinction is worth making explicit. C's token is still at **sequence position 9**. If the model uses RoPE or another positional mechanism, it must receive position 9.

Physical block 4 and offset 1 merely say where the key and value are stored. Feeding 4 or 1 to the positional encoding would change the model's attention scores.

```text
logical position 9 ──→ positional computation for token 9
        │
        └─→ block table → physical block 4, offset 1 ──→ K/V storage
```

The same logical-to-physical mapping can be used at every Transformer layer, while each layer keeps its own K and V tensors.

---

## 3. Grow without finding a bigger contiguous buffer

C's next two generated tokens occupy positions 10 and 11. Both fit in physical block 4:

```text
C's block table:   [0, 1, 4]
physical block 4:  │ C│ C│ C│ C│
logical position:  │ 8│ 9│10│11│
```

Position 12 needs a fourth logical block. Physical block 5 is free, so append 5 to C's block table:

```text
C's block table:   [0, 1, 4, 5]
physical block 5:  │ C│ .│ .│ .│
logical position:  │12│  │  │  │
```

No old token moves. Blocks 0, 1, and 4 stay in place. The allocator changes only the table and writes the new K/V entries into the newly assigned block.

If B had already taken block 5, C could have used any other free block. If no block were free, paging could not manufacture memory: the scheduler would have to wait, preempt work, swap state elsewhere, or apply another resource policy. Those are system choices, not properties of the attention equation.

When C finishes, its physical blocks return to a free-block list. Another request can use them in any order. B never needs to move merely because C arrived, grew, or left.

```mermaid
flowchart LR
    N["new token position"] --> F{"current logical block<br/>has a free offset?"}
    F -->|"yes"| W["write K/V into that physical block"]
    F -->|"no"| A["allocate any free physical block"]
    A --> T["append its number to the request's block table"]
    T --> W
    W --> D["continue decode"]
```

This is why paging fits continuous batching so naturally. Request membership changes at iteration boundaries; cache ownership can change in block-sized units at the same boundaries.

---

## 4. How attention reads scattered blocks

A block table solves storage, but the attention kernel must be able to read that storage correctly.

Take one layer and one KV head with head width $h$. Conceptually, the physical key pool has shape:

$$(N_{\text{blocks}},b,h)$$

The value pool has the same shape. An actual implementation may arrange the axes differently for memory coalescing, but the three logical indices are still physical block, offset, and feature.

C currently has 10 valid positions. Its logical key and value matrices are therefore:

$$K_C,V_C\in\mathbb{R}^{10\times h}$$

For a current query $q_C$ of shape $(1,h)$, ordinary cached attention is:

$$o_C=\operatorname{softmax}\left(\frac{q_CK_C^\top}{\sqrt h}\right)V_C$$

The paged kernel reconstructs this logical operation block by block. With $P_C=[0,1,4]$, the score work splits into pieces of shapes:

```text
logical block 0 → physical block 0 → 4 scores
logical block 1 → physical block 1 → 4 scores
logical block 2 → physical block 4 → 2 valid scores
                                      2 unused slots ignored
```

The two unused slots in the final block are not part of C's sequence. They must not contribute keys, values, or probability mass.

### There is still only one softmax

The three score pieces cannot be normalized independently. All 10 tokens compete for the same attention probability mass.

Let $s_i=q_Ck_i^\top/\sqrt h$ be the scaled score for logical token $i$, and let $v_i$ be its value. Choose a common numerical-stability shift:

$$m=\max_{0\leq i<10}s_i$$

Conceptually, the kernel can accumulate:

$$N=\sum_{i=0}^{9}e^{s_i-m}v_i,\qquad Z=\sum_{i=0}^{9}e^{s_i-m}$$

and return:

$$o_C=\frac{N}{Z}$$

The sums can be partitioned across physical blocks. Add the block numerators, add the block denominators, and divide once. This gives the ordinary attention output without first copying all of C's keys and values into a contiguous matrix.

Real kernels often use an online-softmax variant, maintaining and rescaling a running maximum, numerator, and denominator as tiles arrive. That changes the evaluation order, not the logical attention operation.

The crucial invariant is:

```text
same logical tokens + same positions + same K/V values
                          ↓
paged and contiguous attention compute the same mathematical result
```

Differences in floating-point summation order can produce small numerical differences. A different context, an included unused slot, or a wrong position ID is a bug rather than an unavoidable cost of paging.

---

## 5. What does one block cost?

From the [KV-cache note](/posts/ml/2026-11-10-4-kv-cache-making-autoregressive-generation-practical), one token requires K and V storage at every layer and every KV head.

Let:

- $L$ be the number of layers;
- $H_{\text{kv}}$ be the number of KV heads per layer;
- $d_{\text{head}}$ be the width of each head;
- $e$ be the bytes per cached scalar;
- $b$ be the block size in tokens.

Aggregated across the model, a full block costs approximately:

$$\text{block bytes}=2LbH_{\text{kv}}d_{\text{head}}e$$

The leading 2 pays for keys and values.

Use the same settings as the KV-cache note, plus 16-token blocks:

```text
layers          L = 32
KV heads        Hₖᵥ = 8
head dimension  d_head = 128
dtype           FP16, e = 2 bytes
block size      b = 16 tokens
```

Then:

$$2\times32\times16\times8\times128\times2
=2{,}097{,}152\text{ bytes}
=2\text{ MiB}$$

This is a model-wide accounting view. Physically, those bytes are distributed across the layers' key and value tensors.

If only 6 positions in C's final block are valid, 10 positions are temporarily unused. At this block size, that unused tail accounts for:

$$\frac{10}{16}\times2\text{ MiB}=1.25\text{ MiB}$$

C can grow into that space. Another independent request cannot use it while C owns the block. Paging has replaced potentially large internal fragmentation with at most one partially used final block per request, plus metadata.

### Choosing the block size

Block size controls a practical trade-off:

| smaller blocks | larger blocks |
|---|---|
| less unused space in the final block | more possible unused space in the final block |
| more blocks and block-table entries for the same context | fewer blocks and table entries |
| more address translations and smaller contiguous reads | longer contiguous reads within each block |
| finer-grained sharing and allocation | coarser sharing and allocation |

The best size depends on the kernel, hardware, workload, and cache layout. Paging does not make block size irrelevant; it makes the waste bounded and the placement flexible.

---

## 6. The operating-system analogy—and its limits

The names come from virtual memory:

| virtual memory | PagedAttention |
|---|---|
| virtual page | logical KV block |
| physical frame | physical KV block |
| page table | block table |
| page number + offset | logical block number + token offset |

In both systems, the user of a logical address does not need the backing storage to be physically contiguous.

But PagedAttention is not automatically demand paging from disk. The physical blocks normally live in GPU memory. Moving caches to CPU memory or storage is a separate mechanism with its own latency and bandwidth costs.

Nor does paging change the model's context window. A model trained or configured for 8,192 positions does not gain a 100,000-token context merely because its cache can be stored in scattered blocks. Memory management and the model's supported positions are separate constraints.

---

## 7. Shared prefixes can share physical blocks

The block table creates another opportunity. Suppose requests D and E begin with exactly the same prompt and use the same model. Their prompt K/V tensors are identical, so their block tables can initially reference the same physical blocks instead of storing two copies.

```text
logical block index    0   1
D's block table        0   1
E's block table        0   1
                       ↓   ↓
physical block         0   1
reference count        2   2
```

This is useful for parallel sampling, beam-like branches, shared system prompts, and other workloads with common prefixes.

The shared blocks must be treated as immutable. If D's next write would modify a block that E still references, the allocator can use **copy-on-write**:

1. allocate a private block for D;
2. copy the shared block's valid contents;
3. update D's block table;
4. perform D's write in the private copy;
5. decrement the old block's reference count.

If the shared prompt's last block is already full, D and E can simply allocate different new blocks for their divergent tokens. The earlier full blocks remain shared.

Releasing memory now requires reference counting or equivalent ownership tracking. A physical block is reusable only when no live request references it. Prefix sharing is an additional benefit of the representation, not a requirement for basic PagedAttention.

---

## 8. Put the scheduler and allocator back together

Continuous batching and PagedAttention cooperate at every iteration boundary:

```text
scheduler                              cache manager
─────────                              ─────────────
admit C                     ───────→   allocate C's prompt blocks
schedule C's next decode    ───────→   ensure room for its next K/V entries
remove finished A           ───────→   release A's unshared blocks
pause or admit work         ←───────   report available blocks
```

A scheduler can now reason in two related units:

- **work:** how many token positions should this iteration process?
- **storage:** how many physical blocks will those positions occupy?

During prefill, the manager allocates blocks as prompt chunks arrive. During decode, most tokens fit into an existing final block; crossing a block boundary requires another allocation. On completion, unshared blocks return to the free pool.

This separation is the useful architecture. The scheduler does not need to search for a request-sized contiguous gap. The allocator does not need to know which request deserves the next GPU iteration. They communicate through capacity and ownership.

If the free pool becomes empty, PagedAttention has still done its job: it made all genuinely free blocks usable. The remaining choice is a scheduling or memory-policy decision, such as delaying admission, preempting and later recomputing a request, or swapping its state. Different engines implement different policies.

---

## 9. What PagedAttention does not do

### It does not reduce the K/V data itself

A token still needs keys and values at every applicable layer and KV head. The valid entries occupy the same number of scalars. Techniques such as GQA, MQA, KV-cache quantization, or a shorter visible context attack the storage requirement differently.

### It does not remove all fragmentation

External fragmentation is handled at block granularity because any free block can back any logical block. Internal fragmentation remains in the final partial block, and block tables and other metadata consume memory too.

### It does not make attention asymptotically cheaper

A decode query still attends over its visible history. Reading $n$ cached positions still costs attention work proportional to $n$, even if those positions arrive through several block-table lookups.

### It does not guarantee admission or infinite growth

A long prompt can still exhaust the free-block pool. Active requests can still grow into the remaining capacity. Paging improves utilization; it does not repeal memory limits.

### It does not change the model or decoding rule

The weights, causal mask, logical token positions, next-token distribution, and stopping conditions remain request-specific. PagedAttention is a cache layout and kernel mechanism, not a retrained architecture or a new sampling algorithm.

### It does not require continuous batching, but complements it

A single long-running request can benefit from on-demand block allocation. Continuous batching makes the allocation pattern much more dynamic, which is where the benefits become especially visible.

---

## 10. Summary

- Contiguous KV-cache allocation suffers when requests have unpredictable lengths and lifetimes. Free memory can be fragmented externally between requests or stranded internally inside maximum-length reservations.
- PagedAttention divides cache storage into fixed-size token blocks. Each request owns a logical block sequence and a block table mapping it to arbitrary physical blocks.
- A logical position $t$ maps to logical block $\lfloor t/b\rfloor$ and offset $t\bmod b$. Physical storage addresses never replace the token's position in the model.
- Cache growth appends a physical block number to the table; old K/V entries do not need to move. Finished requests return their unshared blocks to the free pool.
- The attention kernel gathers scores and values through the table. Unused slots are ignored, and all valid logical tokens participate in one softmax.
- Paging bounds most internal waste to the final partial block. Block size trades that waste against metadata, address translation, and contiguous-read length.
- Shared immutable prefixes can reference the same physical blocks. Divergence uses private allocations or copy-on-write, and release requires ownership tracking.
- PagedAttention manages memory; continuous batching schedules work. Together they let a serving system use both GPU compute and KV-cache capacity more effectively without changing the model's mathematical output.

---

## 11. Exercises — reasoning only

1. In the six-block example, why can C use physical blocks 0, 1, and 4 but not a single contiguous 10-position region? Distinguish the total free space from the largest free run.
2. C's block table is $[0,1,4]$ and $b=4$. Find the physical location of logical tokens 3, 4, 8, and 9. Which positions must be used for positional encoding?
3. C grows from 11 to 13 cached tokens. What changes in its block table, and which old K/V entries need to be copied?
4. Why would applying softmax independently in each physical block give the wrong attention output? What should be shared across the block calculations?
5. C's last block contains two valid tokens and two unused slots. What could go wrong if the kernel includes all four slots without masking their validity?
6. Using the 32-layer, 8-KV-head, 128-wide, FP16 example, calculate the model-wide memory in one 16-token block. How does that change if the block size becomes 8?
7. Why do smaller blocks reduce internal fragmentation but not necessarily improve end-to-end serving performance?
8. Two requests share a full prompt block. Why can they both read it safely, and why must one request copy it before modifying a shared partial block?
9. A GPU has 100 free physical blocks in arbitrarily scattered locations. A new request needs 120 blocks for its prompt. Can PagedAttention admit it without freeing or moving work? Why is scatter no longer the main issue?
10. Explain why PagedAttention neither increases a model's maximum supported context length nor reduces the number of valid K/V scalars.
11. Which serving problem belongs to continuous batching, and which belongs to PagedAttention: choosing who runs next, or locating where that request's next K/V entries live?
12. Why is moving a KV block from GPU to CPU memory not implied merely by calling the mechanism "paging"?

---

## 12. What comes next

The inference notes have now changed the execution around a fixed model: reuse old K/V entries, choose tokens with a decoding rule, verify speculative proposals, schedule many requests continuously, and store their caches in pages. None of these steps needs to update a weight.

Return to the [language-model training note](/posts/ml/2026-09-20-3-training-a-language-model-end-to-end), where backpropagation produces a gradient for every parameter. Once that gradient arrives, what history does the optimizer retain, and how does it decide the size and direction of the next weight change?

Start with [From SGD to Adam]({{< relref "posts/ml/2026-11-24-optimizers-from-sgd-to-adam.markdown" >}}), where we turn one gradient into a weight update and work out what changes when the optimizer remembers earlier batches.

**Reading:**

- Kwon et al., [*Efficient Memory Management for Large Language Model Serving with PagedAttention*](https://arxiv.org/abs/2309.06180) (SOSP 2023) — the block-based KV-cache layout, PagedAttention kernel, sharing, and the vLLM serving system.

---

## Performance note: Are scattered KV blocks slower to read?

C's block table is `[0, 1, 4]`. After reading block 1, the kernel needs block 4. But the GPU can still read efficiently **within** each block. Suppose a warp loads 32 adjacent 4-byte values from a 32-byte-aligned address inside block 4. On NVIDIA GPUs with compute capability 6.0 or higher, those loads can be served by four 32-byte transactions. Put the same aligned values in block 2 and the transaction count for that load stays the same. This is [CUDA memory coalescing]({{< relref "posts/gpu/2026-08-30-3-cuda-memory-coalescing.markdown" >}}). The hardware groups nearby addresses requested by the warp in the same load. [NVIDIA CUDA Best Practices Guide](https://docs.nvidia.com/cuda/cuda-c-best-practices-guide/#coalesced-access-to-global-memory)

Read-ahead asks a different question. Can we start the *next* load before we need its data? A contiguous layout can compute that address directly. A paged kernel can look up block 4 ahead of time, but it still needs that table entry before it can issue the load. For the same token history, smaller blocks mean more entries to look up and less data to work through at each address.

The original vLLM paper measured **20–26% higher attention-kernel latency** than FasterTransformer in its microbenchmark. That comparison includes block-table lookups, extra branches, and variable-length handling, so it gives us the cost of that implementation as a whole. In the paper's serving benchmarks, lower KV-cache waste let vLLM batch more requests and achieve higher throughput even with the slower attention kernel. [PagedAttention paper, §§6–7](https://arxiv.org/html/2309.06180#S7.SS1)
