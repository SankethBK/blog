---
title: "Prefill and Decode: When Does a Model Wait for Memory?"
date: 2026-12-09T00:00:00+05:30
description: "Derive arithmetic intensity for a linear layer, compare prompt processing with cached token generation, and connect memory traffic to batching, KV caches, speculation, and serving metrics."
categories: ["ml"]
tags: ["ml", "inference", "performance", "memory-bandwidth", "kv-cache", "llm"]
---

# Prefill and Decode: When Does a Model Wait for Memory?

[Evaluation and scaling]({{< relref "posts/ml/2026-12-09-22-evaluation-and-scaling.markdown" >}}) closed the training milestone with a weak but fully inspectable checkpoint. We could account for its parameters, data, updates, and held-out loss. The next question no longer concerns changing those weights: what limits how quickly a fixed model serves requests?

It is tempting to answer with FLOPs. But a processor can finish arithmetic and still wait for the next weight or cached vector to arrive. The central comparison is therefore between **work performed and bytes moved**:

```text
prompt tokens → prefill: many positions share one weight read
                     │
                     ▼
               initial KV cache
                     │
                     ▼
next token     → decode: few positions reuse the full model
                     │
                     ▼
append K/V; read the growing cache on the next iteration
```

The key quantity is **arithmetic intensity**, the ratio of arithmetic work to memory traffic. It gives us a lower-bound performance model, not a latency oracle. All numerical timings below are hypothetical arithmetic, not measurements from this machine.

---

## 1. Start with one linear layer

Let a linear layer have

- input $X\in\mathbb R^{M\times D}$;
- weight $W\in\mathbb R^{D\times D}$;
- output $Y=XW\in\mathbb R^{M\times D}$.

Here $M$ is the number of token positions presented together. It may combine batch and sequence dimensions. Ignoring bias, each output requires approximately $D$ multiply–accumulate pairs, conventionally counted as two FLOPs:

$$C\approx2MD^2.$$

The weight contains $D^2$ elements. If each element occupies $s$ bytes and one pass reads it once, weight traffic is

$$A_W=D^2s.$$

The arithmetic intensity with respect to **weight traffic alone** is

$$I_W=\frac{C}{A_W}=\frac{2M}{s}.$$

The square matrix size cancels. Reusing a weight across more rows raises arithmetic intensity without changing the weight tensor.

For BF16 or FP16, $s=2$, so this simplified ratio is just $M$ FLOPs per weight byte. One decoded row has $I_W\approx1$; 32 rows have $I_W\approx32$.

This is not total arithmetic intensity. Activations must be read and written, caches and normalization have traffic, and real kernels have finite caches and overhead. The cancellation is useful precisely because it exposes weight reuse, not because it accounts for the whole model.

---

## 2. A hypothetical bandwidth calculation

Suppose a fixed dense model has three billion parameters, all stored in two-byte format. Reading its weights once requires approximately

$$A_W=3\times10^9\times2=6\text{ GB}.$$

For one next-token iteration, approximate matrix-multiply work by

$$C\approx2P=6\times10^9\text{ FLOP}.$$

Now imagine a device with a peak of 100 TFLOP/s and memory bandwidth of 1 TB/s. These are deliberately round hypothetical values:

$$t_{C}=\frac{6\times10^9}{100\times10^{12}}
=0.06\text{ ms},$$

$$t_{A}=\frac{6\times10^9\text{ bytes}}{10^{12}\text{ bytes/s}}
=6\text{ ms}.$$

The weight-transfer lower bound is 100 times larger than the compute lower bound. Adding arithmetic units cannot remove that six-millisecond transfer estimate.

If 32 independent requests are decoded together and weights are read once for the batch, approximate work becomes $32C$ while the same six GB of weights is reused:

$$t_C(32)=32(0.06)=1.92\text{ ms},
\qquad t_A(32)=6\text{ ms}.$$

The simplified model is still transfer-limited. At 512 rows, the compute estimate becomes 30.72 ms while the weight estimate remains six ms, so compute can no longer be ignored.

A real serving result can differ because of cache residency, kernel efficiency, activation traffic, KV reads, scheduling, and device peaks that depend on dtype. This example explains why **decode batching can improve throughput without making every request finish sooner**.

---

## 3. The roofline is a lower bound, not a forecast

Let $C$ be work in FLOPs, $A$ be traffic in bytes, $R$ be peak compute in FLOP/s, and $B$ be achievable bandwidth in bytes/s. An idealized lower bound is

$$t\ge\max\left(\frac{C}{R},\frac{A}{B}\right).$$

Equivalently, attainable compute cannot exceed

$$\min(R,BI),$$

where $I=C/A$. The **machine balance** $R/B$ separates two regimes:

- If $I<R/B$, bandwidth limits the idealized rate.
- If $I>R/B$, compute limits it.
- Near the boundary, both matter.

Our hypothetical device has balance

$$\frac{100\times10^{12}}{10^{12}}=100\text{ FLOP/byte}.$$

The one-row BF16 linear estimate $I_W=1$ lies far below it. But a production roofline must include all relevant traffic and use a defensible peak for the actual kernel. A weight-only calculation can diagnose reuse; it cannot predict tokens per second.

**Memory-bound does not mean “no arithmetic is happening,” and compute-bound does not mean memory is irrelevant.** They identify the larger idealized constraint.

---

## 4. Prefill presents many positions at once

Given a prompt of length $T$, prefill evaluates all $T$ positions and creates their key and value tensors. A linear layer receives approximately $M=BT$ rows for batch $B$. Its weight-only intensity becomes

$$I_W\approx\frac{2BT}{s}.$$

For one BF16 prompt of length 512, this ratio is approximately 512 FLOP/byte, far above the one-row decode value. Long prompt processing can therefore reuse weights much more effectively, although its activation and attention work also grow.

Causal self-attention adds position-dependent work. For full multi-head attention with residual width $D=Hd$, the two products $QK^\top$ and $AV$ cost approximately

$$C_{\text{attention}}\approx4BHT^2d=4BT^2D$$

before applying the causal mask. Exploiting triangular structure removes roughly half, not the quadratic dependence on $T$.

Prefill is not automatically compute-bound. Short prompts, normalization, embedding operations, and implementation overhead may still be limited elsewhere. The useful distinction is that prefill presents many positions together; decode usually presents one new position per active request.

---

## 5. Decode reuses weights but grows the KV working set

With a [KV cache]({{< relref "posts/ml/2026-11-10-4-kv-cache-making-autoregressive-generation-practical.markdown" >}}), a new token computes only its own query, key, and value. Attention reads earlier K/V rather than recomputing earlier hidden states.

For one request with $S$ cached positions, grouped-query attention with $H_{KV}$ KV heads and head width $d$ stores, per layer,

$$2SH_{KV}d\text{ elements}.$$

Across $L$ layers, batch $B$, and $s$ bytes per element, ideal payload is

$$A_{KV}=2LBSH_{KV}ds.$$

For $L=2$, $B=3$, $S=128$, $H_{KV}=2$, $d=64$, and $s=2$:

$$A_{KV}=2(2)(3)(128)(2)(64)(2)
=393{,}216\text{ bytes}=384\text{ KiB}.$$

Growing $S$ increases both cached attention work and bytes read. Batching can amortize model-weight reads across requests, but it does **not** merge their KV caches: each request has different context and attention boundaries.

This produces two distinct pressure points:

1. enough memory to admit all active KV state;
2. enough bandwidth to read model and cache state each iteration.

[PagedAttention]({{< relref "posts/ml/2026-11-24-8-paged-attention.markdown" >}}) improves allocation of that state. It does not reduce the K/V payload itself or remove attention's growth with context length.

---

## 6. What each optimization changes

The performance model separates mechanisms that are often grouped under “faster inference.”

| mechanism | primary resource or decision it changes | what it does not guarantee |
|---|---|---|
| continuous batching | which requests share each model iteration | lower latency for every request |
| paged allocation | where KV blocks live and when they can be reused | fewer attention FLOPs or bytes per token |
| speculative decoding | how many drafted positions one target pass verifies | a win when drafting and rejection are expensive |
| KV-cache quantization | bytes used to represent cached K/V | unchanged activations, logits, or text |

[Continuous batching]({{< relref "posts/ml/2026-11-24-7-continuous-batching.markdown" >}}) can keep more rows in a decode iteration as requests arrive and finish. Long prefills still compete with those decodes for the same engine. Chunked prefill limits how much prompt work occupies one iteration; disaggregated serving assigns prefill and decode to separate resources. Both are scheduling designs, not free computation.

[Speculative decoding]({{< relref "posts/ml/2026-11-21-6-speculative-decoding-verifying-several-tokens-in-parallel.markdown" >}}) changes a target iteration from one row per request to several proposed positions. That can improve weight reuse and accept several tokens in one pass. The target still verifies the whole proposal, the draft model has its own cost, and rejected suffixes do not become output. Exact distribution preservation and wall-clock improvement are separate claims.

Quantization attacks a different term: the byte width $s$. It can reduce traffic and capacity requirements, but unlike exact scheduling or exact speculation, it generally changes numerical results.

---

## 7. Measure a workload, not an iteration count

A serving experiment needs an arrival process and request shapes. Two workloads with the same total tokens can behave differently: one may contain many long prompts; another may contain short prompts with long generations.

The metrics answer different questions:

- **Time to first token (TTFT):** queueing plus prompt processing before the first output token.
- **Inter-token latency (ITL):** gaps between subsequent output tokens.
- **End-to-end latency:** arrival to final token.
- **Output throughput:** generated tokens per unit time across completed or active requests.
- **Goodput:** work meeting a stated service objective, such as a latency percentile bound.

Averages can hide a request stranded behind a long prefill. We should retain per-request timelines, report percentiles where sample sizes support them, and separate warmup from timed runs.

Most importantly, simulated iterations are not seconds. A discrete-event simulator can expose admission and scheduling behavior if its cost model is stated. It cannot establish GPU throughput. Real timing requires synchronized measurements on the target device, fixed clocks and software where possible, and enough repetitions to expose variability.

---

## 8. Summary

- Arithmetic intensity compares FLOPs with bytes moved; FLOPs alone do not identify the bottleneck.
- For a square linear layer, weight-only intensity is $2M/s$: presenting more rows improves weight reuse.
- Prefill presents a prompt's positions together; cached decode usually presents one new position per request.
- Decode reuses model weights across a batch but must retain and read request-specific KV state.
- Paged allocation manages memory layout, continuous batching manages iteration membership, and speculation changes target verification work.
- Roofline arithmetic supplies lower bounds under explicit assumptions, not measured latency.
- TTFT, ITL, throughput, and end-to-end latency can pull scheduling decisions in different directions.

### Exercises

1. A $D\times D$ BF16 linear layer receives 64 rows. Using only weight traffic, estimate FLOPs, bytes, and arithmetic intensity.
2. Why does that intensity remain unchanged when $D$ doubles?
3. On a device with balance 80 FLOP/byte, would the simplified one-row and 64-row BF16 cases be bandwidth- or compute-limited?
4. A three-billion-parameter BF16 model decodes a batch of eight. Under the one-weight-read model, estimate weight traffic and matrix work.
5. Derive the KV payload for $L=32$, $B=4$, $S=2048$, $H_{KV}=8$, $d=128$, and $s=2$.
6. Why does continuous batching not merge two requests' KV caches?
7. Why can paged allocation reduce stranded memory without changing the ideal K/V payload?
8. Why can a long prompt improve weight reuse while still taking a long time to process?
9. A scheduler doubles output throughput but worsens TTFT for long prompts. Is it strictly better?
10. Which additional measurements are needed before attributing a real speedup to memory-bandwidth savings?

### Where this leads

We can now state what a scheduler is allowed to change and what evidence would establish an improvement. Lab 3.14 begins with request membership: fixed batches versus continuous batches on the same workload, with output equivalence checked before scheduling metrics.

The later PagedAttention and speculative-decoding labs then change memory layout and target verification without silently turning toy costs into hardware claims.

**Reading:**

- Williams, Waterman, and Patterson, [*Roofline: An Insightful Visual Performance Model for Multicore Architectures*](https://doi.org/10.1145/1498765.1498785).
- Kwon et al., [*Efficient Memory Management for Large Language Model Serving with PagedAttention*](https://arxiv.org/abs/2309.06180).
- Leviathan, Kalman, and Matias, [*Fast Inference from Transformers via Speculative Decoding*](https://arxiv.org/abs/2211.17192).
