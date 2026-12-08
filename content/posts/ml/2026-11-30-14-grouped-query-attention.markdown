---
title: "Grouped-query attention — How many keys does one token need?"
date: 2026-11-30T00:04:00+05:30
description: "Map four query heads onto two KV heads, verify grouped attention against exact copies, and count the cache bytes for decoding."
categories: ["ml"]
tags: ["ml", "attention", "gqa", "kv-cache"]
---

# Grouped-Query Attention: How Many Keys Does One Token Need?

The [rotary-position note]({{< relref "posts/ml/2026-11-30-13-rotary-positions.markdown" >}}) left us with rotated keys ready to cache. Our miniature GPT gives each of its four query heads a private key and value projection. Every token therefore contributes four keys and four values to each layer's cache.

But old queries are not cached. Only new queries arrive during decoding, and each one reads stored keys and values. That asymmetry raises a question:

**Could we keep all four query heads but store only two sets of keys and values?**

Grouped-query attention (GQA) does exactly that. Several query heads share one K/V head, while retaining their own query projections, attention rows, and outputs.

```text
queries                     shared histories

Q0 ----+                         Q2 ----+
       +──► K0, V0                    +──► K1, V1
Q1 ----+                         Q3 ----+

four query projections
four attention distributions
two key projections and two value projections
two K/V histories stored per token
```

The central claim is deliberately narrow: **grouped computation is exactly equivalent to ordinary attention on repeated K/V copies, and it reduces independent K/V storage.** It does not follow that independently trained heads can be merged for free, that language quality is unchanged, or that every serving workload becomes faster by the same ratio as the cache.

We will follow one query through its group, count projection parameters and cache bytes, then use [Lab 3.8]({{< relref "posts/ml/labs/2026-11-24-lab-3-8-modernizing-attention" >}}) to separate the exact mechanism from the lossy checkpoint conversion.

---

## 1. Count what ordinary multi-head attention stores

Keep the dimensions from the previous notes:

| quantity | symbol | value |
|---|---:|---:|
| residual-stream width | $D$ | 32 |
| query heads | $H_q$ | 4 |
| width per head | $d_h$ | 8 |
| KV heads in ordinary MHA | $H_{kv}$ | 4 |

The dimensions satisfy $D=H_qd_h=4\times8=32$.

For one token, the packed QKV projection returns 96 coordinates:

$$
\underbrace{32}_{Q}+\underbrace{32}_{K}+\underbrace{32}_{V}=96.
$$

Splitting each 32-coordinate result into four heads gives:

```text
Q:  Q0(8)   Q1(8)   Q2(8)   Q3(8)
K:  K0(8)   K1(8)   K2(8)   K3(8)
V:  V0(8)   V1(8)   V2(8)   V3(8)
```

Query head $h$ compares its own query with $K_h$ and mixes $V_h$. This is ordinary multi-head attention (MHA).

During cached decoding, old queries can be discarded because no future token needs them. The four K heads and four V heads must remain available, however. At every layer, each cached token contributes:

$$
4\times8+4\times8=64\text{ K/V coordinates}.
$$

The opportunity is visible here: we want to preserve the four distinct query rows, but we are storing four independent histories for them to read. GQA asks whether fewer histories can be shared.

---

## 2. Map four query heads onto two KV heads

Choose $H_{kv}=2$ while keeping $H_q=4$ and $d_h=8$. The **group size** is:

$$
G=\frac{H_q}{H_{kv}}=\frac42=2.
$$

Each KV head therefore serves two query heads. For query head $h$, its KV group is:

$$
g(h)=\left\lfloor\frac hG\right\rfloor,
$$

when heads are numbered from zero and arranged contiguously. Thus:

$$
g(0)=g(1)=0,\qquad g(2)=g(3)=1.
$$

The projections now produce:

```text
Q0 ───┐
      ├──► shared K0, V0
Q1 ───┘

Q2 ───┐
      ├──► shared K1, V1
Q3 ───┘
```

There are still four query vectors of width eight. But there are only two key vectors and two value vectors per token:

$$
K,V\in\mathbb{R}^{2\times8}
$$

for one token when the batch axis is omitted.

The packed projection width consequently becomes:

$$
\underbrace{4\times8}_{Q=32}
+\underbrace{2\times8}_{K=16}
+\underbrace{2\times8}_{V=16}
=64.
$$

This is why reading GQA code by splitting a packed tensor into three equal chunks fails. The three explicit split sizes are 32, 16, and 16. Equal chunks worked in our older MHA layer only because the Q, K, and V head counts happened to be identical.

Sharing is a statement about K/V **projection and storage**, not about averaging the queries. Q0 and Q1 remain different vectors produced by different rows of the query projection.

---

## 3. Follow one query through six cached positions

Suppose the cache contains six positions, including the current token. Focus on Q0, which belongs to KV group 0.

Its query and the group's compact K/V tensors have shapes:

$$
q_0:(1,8),\qquad K_0:(6,8),\qquad V_0:(6,8).
$$

The unscaled scores are:

$$
q_0K_0^\top:(1,8)(8,6)=(1,6).
$$

Scale by $1/\sqrt8$ and apply softmax to obtain six attention weights. Then mix the values:

$$
a_0V_0:(1,6)(6,8)=(1,8).
$$

Q1 repeats the same operations with **the same** $K_0,V_0$ but its own $q_1$:

$$
a_0=\operatorname{softmax}\!\left(\frac{q_0K_0^\top}{\sqrt8}\right),
\qquad
a_1=\operatorname{softmax}\!\left(\frac{q_1K_0^\top}{\sqrt8}\right).
$$

Nothing forces $a_0$ and $a_1$ to match. Q0 might place most weight on the first token while Q1 places most weight on the last, even though both query heads read the same six keys and values.

Q2 and Q3 perform the analogous calculation with $K_1,V_1$. The four width-eight head outputs are then concatenated:

$$
(4,8)\longrightarrow 32,
$$

and the same $(32,32)$ output projection used by MHA returns the result to residual width 32.

**A shared history does not imply a shared attention distribution.** The queries still determine how that history is read.

---

## 4. Keep the full tensor shapes straight

For input $X$ of shape $(B,T,D)$, the three projections produce:

$$
Q\in\mathbb{R}^{B\times H_q\times T\times d_h},
$$

$$
K,V\in\mathbb{R}^{B\times H_{kv}\times T\times d_h}.
$$

With $B=1$, $T=6$, four query heads, two KV heads, and width eight:

```text
input X                  (1, 6, 32)
queries Q                (1, 4, 6, 8)
compact keys K           (1, 2, 6, 8)
compact values V         (1, 2, 6, 8)
attention scores         (1, 4, 6, 6)
joined head outputs      (1, 6, 32)
```

There are four score matrices because there are four query heads. The K/V head axis has only two entries.

A readable implementation can temporarily expand the compact tensors:

$$
K_{\mathrm{expanded}}[:,h]=K[:,g(h)],
\qquad
V_{\mathrm{expanded}}[:,h]=V[:,g(h)].
$$

For our mapping, the expanded head order is:

```text
compact K heads:    K0       K1
                     │        │
expanded K heads:   K0 K0    K1 K1
query heads:        Q0 Q1    Q2 Q3
```

After expansion, ordinary head-by-head matrix multiplication works without any new attention formula. An optimized grouped kernel need not physically allocate these copies; it can let the appropriate query heads read the same compact K/V storage. The expansion is a reference for reasoning and testing, not a requirement to duplicate memory in production.

RoPE composes with this operation without changing the grouping. Rotate Q and K at their positions, append the compact rotated K and compact unrotated V to the cache, and only then perform the conceptual expansion for attention.

---

## 5. Which projection parameters shrink?

At fixed residual width, GQA does not change the Q projection or output projection. Only K and V become narrower.

A linear projection from width $D$ to $H_{kv}d_h$, without a bias, has:

$$
DH_{kv}d_h\text{ parameters}.
$$

For our dimensions:

| projection | MHA: four KV heads | GQA: two KV heads |
|---|---:|---:|
| Q | $32\times32=1{,}024$ | $32\times32=1{,}024$ |
| K | $32\times32=1{,}024$ | $32\times16=512$ |
| V | $32\times32=1{,}024$ | $32\times16=512$ |
| output | $32\times32=1{,}024$ | $32\times32=1{,}024$ |
| **total** | **4,096** | **3,072** |

GQA removes 1,024 attention parameters here, all from K and V. It does not remove one quarter of the entire model's parameters: feedforward networks, embeddings, normalization parameters, and other components are outside this count.

MHA, GQA, and multi-query attention (MQA) form one family parameterized by $H_{kv}$:

| variant | query heads | KV heads | packed Q/K/V widths here |
|---|---:|---:|---:|
| MHA | 4 | 4 | $32+32+32=96$ |
| GQA | 4 | 2 | $32+16+16=64$ |
| MQA | 4 | 1 | $32+8+8=48$ |

MQA is the endpoint where every query head shares one K/V history. MHA is the other endpoint where each query head has a private history. GQA occupies the space between them.

The architectural trade-off is now concrete: fewer K/V projections and fewer stored histories, but a stronger constraint that groups of queries must read the same keys and values.

---

## 6. Count the cache, not just the projection

Let:

- $L$ be the number of layers;
- $B$ the batch size;
- $T$ the number of cached positions per sequence;
- $H_{kv}$ the number of KV heads;
- $d_h$ the width per head;
- $s$ the bytes per stored scalar.

Keys and values together occupy:

$$
\boxed{2LBT H_{kv}d_hs\ \text{bytes}}.
$$

The leading 2 means K plus V. Queries and old attention matrices are absent.

For one layer, one sequence, six positions, two KV heads, width eight, and float32 storage:

$$
2\times1\times1\times6\times2\times8\times4
=768\text{ bytes}.
$$

Four independent KV heads would require:

$$
2\times1\times1\times6\times4\times8\times4
=1{,}536\text{ bytes}.
$$

These are the actual tensor payloads measured in Lab 3.8. They exclude allocator overhead, Python objects, model weights, temporary scores, and other runtime memory.

At fixed $B,L,T,d_h,s$, the ratio is simply:

$$
\frac{\text{GQA cache}}{\text{MHA cache}}
=\frac{H_{kv}}{H_q}.
$$

Two KV heads instead of four halve the payload. Eight instead of 32 quarter it. MQA with one instead of 32 reduces it by a factor of 32.

For a larger **hypothetical** arithmetic example, take 32 layers, 8,192 cached positions, head width 128, one sequence, and two-byte elements:

| configuration | cache calculation | payload |
|---|---|---:|
| 32 query heads / 32 KV heads | $2\times32\times8192\times32\times128\times2$ | 4 GiB |
| 32 query heads / 8 KV heads | $2\times32\times8192\times8\times128\times2$ | 1 GiB |

These are not measurements from such a model. They are consequences of the same shape formula, with GiB meaning $2^{30}$ bytes.

### What the formula does not say

The cache still grows linearly with context length, batch size, and layer count. GQA changes the coefficient, not that scaling law.

It also does not reduce the number of query score rows. Each new query head still compares itself with all $T$ visible positions, so grouped decoding retains $O(T)$ score work per query head. The immediate computational reductions are narrower K/V projections and fewer distinct K/V values to store and read.

Less memory traffic can improve decode performance, especially when memory bandwidth is limiting. But a byte ratio alone is not a wall-clock speedup measurement. Kernels, batching, hardware, and other model work determine the observed latency.

---

## 7. Which equality should a test enforce?

To test grouped attention, construct a slow reference with four physical KV heads:

```text
reference K heads = [K0, K0, K1, K1]
reference V heads = [V0, V0, V1, V1]
```

Keep all four query projections and the output projection unchanged. Grouped attention over the two compact KV heads must agree with ordinary attention over these four exact copies.

This test checks three things at once:

1. Q0 and Q1 select KV group 0, while Q2 and Q3 select group 1.
2. The compact and expanded paths produce the same scores and attention weights.
3. Joining the four outputs preserves the same final projection input.

Lab 3.8 performs this comparison and observes zero output difference in its float32 reference. That exact agreement is expected: both paths perform the same mathematical operations on identical values.

The lab then prefills positions 0–2 and decodes through position 5 using only the newest input row and the compact cache. Across those steps:

- the largest cached-versus-full-prefix output error is $7.45\times10^{-8}$;
- the largest attention-row error is $5.96\times10^{-8}$;
- old compact K/V rows remain bitwise unchanged when new rows are appended.

These small errors are ordinary floating-point differences between execution paths, not evidence of an approximation introduced by GQA. The final compact K/V tensors each have shape $(1,2,6,8)$, while all four query heads still produce attention rows.

A useful cache test therefore checks both **group routing** and **decode parity**. Checking only the cache shape would not catch Q1 accidentally reading K1. Checking only one attention row would not catch a mapping error in another group.

---

## 8. Distinct queries can still read a shared history differently

The equality test might suggest that sharing K/V collapses head behavior. Inspect the final token's attention rows from the lab:

| query head | KV head read | attention weights over positions 0–5 |
|---|---|---|
| Q0 | KV0 | $[0.2000,0.1329,0.1280,0.1927,0.1344,0.2120]$ |
| Q1 | KV0 | $[0.1972,0.1521,0.1139,0.1255,0.1955,0.2157]$ |

The rows are not identical. They read exactly the same keys and values, but their query projections differ.

As a control, the lab copies Q0's projection into Q1. The two heads now have the same query, position, keys, and values, and their attention rows match exactly. That intervention isolates the source of the earlier difference: distinct queries, not separate physical copies of K/V.

This also clarifies the representational constraint. GQA does not force two query heads to attend identically, but it does force them to explain their behavior using the same key geometry and value basis. Whether that constraint costs language quality is an empirical training question, not something the tensor shapes can answer.

---

## 9. Why converting an MHA checkpoint is not free

Three situations are easy to conflate:

1. **GQA trained from the start.** The model learns its query projections and shared K/V projections together.
2. **MHA with exact repeated K/V copies.** Grouped and expanded computation are equivalent by construction.
3. **An independently trained MHA checkpoint collapsed into fewer KV heads.** Distinct learned K/V projections must somehow be merged. Information can be lost.

Only the second situation has the direct equality we derived.

Lab 3.8 tests the third with a deliberately simple conversion. It starts with four distinct K/V heads, averages heads 0/1 into KV0 and heads 2/3 into KV1, and preserves Q and the output projection. The result is compared with the original MHA output.

The conversion changes activations substantially:

$$
\text{maximum absolute output difference}=0.5002,
$$

$$
\text{relative output RMSE}=0.6872.
$$

As a negative control, expanding the grouped model into exact K/V copies gives zero output error. The contrast separates an indexing identity from a lossy model transformation.

The activation error is not a measured drop in language quality; the lab uses fixed weights and no language-model loss. It does establish that “just average the heads and keep the same function” is false for this probe. The GQA paper studies additional training when converting multi-head checkpoints, precisely because conversion needs adaptation rather than only reshaping.

Even when GQA is trained from scratch, a cache reduction by itself does not prove equal quality to MHA. That comparison requires controlled training and evaluation.

---

## 10. A checklist for reading an attention implementation

When opening another decoder, locate these details before assuming that a tensor named `q`, `k`, or `v` has the usual MHA shape:

1. **Head counts:** identify $H_q$, $H_{kv}$, and $d_h$. Check that $H_q$ is divisible by $H_{kv}$ for the contiguous grouping used here.
2. **Projection widths:** Q has width $H_qd_h$; K and V each have width $H_{kv}d_h$.
3. **Packed splits:** if QKV is fused, use three explicit split sizes rather than three equal chunks.
4. **Group mapping:** establish which query head reads which KV head. `repeat_interleave` and `repeat` can describe different head orders.
5. **Cache layout:** store compact rotated K and compact unrotated V, not expanded copies or old queries.
6. **Position handling:** apply RoPE with the correct absolute positions before caching.
7. **Score shape:** expect $H_q$ score rows per query position, not $H_{kv}$.
8. **Reference equality:** compare against exact repeated K/V copies before attempting any trained-checkpoint conversion.
9. **Memory claim:** state whether a byte count includes only K/V payloads or the full runtime allocation.
10. **Performance and quality claims:** measure them separately. Neither follows from cache arithmetic alone.

Two architectural decisions can now be read directly from the layer: where position enters the score, and how many independent histories each token contributes to the cache.

---

## 11. Summary

- Ordinary MHA gives every query head a private K/V head. GQA keeps all query heads but maps groups of them onto fewer shared K/V heads.
- With four query heads and two KV heads, Q0/Q1 read KV0 and Q2/Q3 read KV1. The group size is two.
- Sharing K/V does not make the queries or attention rows identical. Each query still computes its own scores and weighted value mixture.
- For residual width 32 and head width eight, packed QKV widths fall from $32+32+32=96$ to $32+16+16=64$.
- Q and output projection sizes are unchanged. In this example, attention parameters fall from 4,096 to 3,072 because K and V each shrink from 1,024 to 512 weights.
- The K/V cache occupies $2LBTH_{kv}d_hs$ bytes. Six positions in one float32 layer occupy 768 bytes with two KV heads instead of 1,536 with four.
- GQA reduces independent K/V storage and projection work, but the cache still grows linearly with sequence length and every query still performs $O(T)$ score work at decode.
- Grouped attention equals expanded attention when the expanded K/V heads are exact copies. Lab 3.8 verifies this equality and cached decode parity.
- Collapsing independently trained MHA heads is a different, generally lossy transformation. Cache savings do not establish serving speedup or language quality.

---

## 12. Exercises — reasoning only

1. A layer has residual width 64, eight query heads, and head width eight. What are its Q, K, and V widths under MHA? How many K/V coordinates per token does it cache at one layer?
2. Keep those dimensions but choose two KV heads. What is the group size, which query heads belong to each group, and what are the new Q/K/V widths?
3. Why must a fused QKV implementation use explicit split sizes under GQA? Calculate the three sizes for exercise 2.
4. For $B=2$, $T=10$, $H_q=8$, $H_{kv}=2$, and $d_h=8$, write the Q, compact K, compact V, and full score-tensor shapes.
5. Q0 and Q1 share K0 and V0. Can they assign different attention weights to the same cached token? Which equation supports your answer?
6. What would have to be true for Q0 and Q1 to produce identical complete attention rows? Why is merely sharing K/V insufficient?
7. Using the dimensions in section 5, calculate the attention projection parameter count for MQA with one KV head. Which projections remain unchanged relative to MHA?
8. One float32 layer caches 100 positions with four KV heads of width eight. Calculate its K/V payload. Recalculate it with two KV heads and with one.
9. A model has 24 layers, batch size 4, 2,048 cached tokens per sequence, eight KV heads, head width 128, and two-byte elements. Calculate its K/V payload in GiB.
10. Why does halving the K/V cache not necessarily halve total decode latency? Name at least two costs outside the cache payload.
11. Why is `repeat_interleave(2, dim=head)` different from `repeat(1, 2)` for a compact head axis $[K0,K1]$? Write the expanded head order for each operation.
12. A conversion averages two independently trained value heads. Why can this change the output even if every query still reads the correct group? How is this different from expanding exact copies?
13. A grouped cache passes a shape check but Q3 reads K0 instead of K1. What reference comparison would expose the error?

---

## 13. What comes next

We have changed what happens **inside** attention: RoPE controls how position enters the score, and GQA controls how many K/V histories are stored. The next place to inspect is the input to those projections.

Before attention runs, a pre-norm block normalizes each token's residual vector. Our older GPT uses LayerNorm, which subtracts the mean before scaling. What changes if normalization controls the vector's root-mean-square scale **without subtracting its mean**?

[RMSNorm]({{< relref "posts/ml/2026-11-30-15-rmsnorm.markdown" >}}) picks up that question with a two-feature token and a downstream projection that makes the missing centering step visible.

**Reading:**

- Ainslie et al., [*GQA: Training Generalized Multi-Query Transformer Models from Existing Multi-Head Attention Checkpoints*](https://arxiv.org/abs/2305.13245) (2023) — grouped-query attention and checkpoint uptraining.
- Shazeer, [*Fast Transformer Decoding: One Write-Head is All You Need*](https://arxiv.org/abs/1911.02150) (2019) — multi-query attention, the single-KV-head endpoint of the same family.
