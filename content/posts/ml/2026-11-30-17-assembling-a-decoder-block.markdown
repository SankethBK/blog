---
title: "Assemble a decoder block — Where can a token edit travel?"
date: 2026-11-30T00:07:00+05:30
description: "Trace one causal edit through RMSNorm, rotary grouped-query attention, SwiGLU, two residual writes, and a cached decode."
categories: ["ml"]
tags: ["ml", "transformers", "attention"]
---

# Assemble a Decoder Block: Where Can a Token Edit Travel?

The last four notes built separate pieces: [RoPE]({{< relref "posts/ml/2026-11-30-13-rotary-positions.markdown" >}}) puts relative position into attention scores, [GQA]({{< relref "posts/ml/2026-11-30-14-grouped-query-attention.markdown" >}}) shares K/V histories, [RMSNorm]({{< relref "posts/ml/2026-11-30-15-rmsnorm.markdown" >}}) scales each token without centering it, and [SwiGLU]({{< relref "posts/ml/2026-11-30-16-swiglu.markdown" >}}) multiplies a value by a learned gate.

Now assemble them into one pre-norm decoder block and ask a question no isolated component can answer:

**If we edit one input token, which output rows can change, and which operation carries the change there?**

```text
attention write:
X ----+------------------------------> add ----> Z
      |                                ^
      +--> RMSNorm --> RoPE + GQA -----+

feedforward write:
Z ----+------------------------------> add ----> Y
      |                                ^
      +--> RMSNorm --> SwiGLU MLP -----+
```

Our claim is structural: **RMSNorm and SwiGLU transform positions independently; causal attention is the only branch here that can carry an edit to a later token. The residual additions preserve a bypass around both branches.**

We will establish that claim with a four-position trace from [Lab 3.9]({{< relref "posts/ml/labs/2026-11-24-lab-3-9-modern-decoder-block" >}}). First check prefix invariance, then negate token 2, remove the attention write as a control, and finally compare cached decoding with full-prefix computation. Fixed random weights are sufficient to test dependencies; no training-quality claim is needed or made.

---

## 1. Choose a block small enough to inspect

Use the miniature from Lab 3.9:

| quantity | symbol | value |
|---|---:|---:|
| sequence positions | $T$ | 4 |
| residual-stream width | $D$ | 8 |
| query heads | $H_q$ | 4 |
| KV heads | $H_{kv}$ | 2 |
| width per head | $d_h$ | 2 |
| SwiGLU hidden width | $F$ | 21 |

With batch size 1, the input is:

$$
X\in\mathbb{R}^{1\times4\times8}.
$$

Number the positions $0,1,2,3$. We will eventually replace only row 2 with its negative:

$$
X'_2=-X_2,\qquad X'_m=X_m\quad\text{for }m\ne2.
$$

All weights and positions remain fixed. This is an intervention on one input row, not a new training run.

The block has two normalization layers, one causal rotary grouped-query attention layer, one SwiGLU MLP, and two residual additions. Every operation preserves the residual-stream shape at its write.

---

## 2. Keep a ledger of the two residual writes

Let:

- $N_1,N_2$ be independent RMSNorm layers;
- $A$ be causal attention with RoPE, GQA, and its output projection;
- $M$ be the SwiGLU MLP.

The block computes:

$$
\boxed{Z=X+A(N_1(X))}
$$

followed by:

$$
\boxed{Y=Z+M(N_2(Z))}.
$$

The first addition creates the after-attention residual stream $Z$. The second creates the block output $Y$.

Both branch outputs must have shape $(1,4,8)$ so that the additions are defined. But shape correctness is only a minimal check. The dependency matters just as much:

**The second normalization reads $Z$, not the original $X$.**

Feeding $N_2(X)$ into the MLP would still type-check. It would silently prevent the MLP from transforming the attention update. This is why reading a real block requires a dataflow ledger, not only a list of module names.

The residual bypasses also remain unnormalized. $N_1$ controls the attention branch input, but the first addition still carries the original $X$. $N_2$ controls the MLP branch input, but the second addition carries $Z$ directly.

---

## 3. Follow every tensor shape through the block

For the attention branch, RMSNorm preserves $(1,4,8)$. The projections then produce:

$$
Q\in\mathbb{R}^{1\times4\times4\times2},
$$

$$
K,V\in\mathbb{R}^{1\times2\times4\times2}.
$$

The axes are batch, head, sequence position, and head feature. RoPE rotates the final width-two axis without changing these shapes.

Conceptually expanding the two KV heads for four query heads gives:

```text
Q heads:       Q0 Q1 Q2 Q3
                |  |  |  |
shared K/V:    K0 K0 K1 K1
```

Scaled query–key products produce:

$$
S\in\mathbb{R}^{1\times4\times4\times4},
$$

one $(4,4)$ score matrix per query head. The causal mask hides entries above each diagonal. Softmax produces four attention distributions per token position, and the weighted values restore a width-two output for each head.

Concatenating four heads gives $(1,4,8)$, which the attention output projection preserves. The first residual addition therefore receives two $(1,4,8)$ tensors.

For the MLP branch:

```text
Z                               (1, 4, 8)
RMSNorm                         (1, 4, 8)
value U and gate G              (1, 4, 21) each
H = U ⊙ SiLU(G)                 (1, 4, 21)
down projection                 (1, 4, 8)
second residual addition        (1, 4, 8)
```

The complete parameter count provides another shape check:

| component | calculation | parameters |
|---|---|---:|
| Q projection | $8\times8$ | 64 |
| K and V projections | $2\times(8\times4)$ | 64 |
| attention output | $8\times8$ | 64 |
| SwiGLU | $3\times8\times21$ | 504 |
| two RMSNorm gains | $2\times8$ | 16 |
| **total** | | **712** |

These counts describe only this miniature. The important result is that every branch returns to the residual width and that the MLP receives the stream produced by attention.

---

## 4. What the causal mask permits

For query position $m$ and key position $n$, causal attention applies:

$$
S_{m,n}=-\infty\quad\text{when }n>m.
$$

After softmax, those future weights are zero. Query row $m$ can therefore read K/V positions $0,\ldots,m$, but no later position.

```text
query 0: key 0
query 1: key 0 key 1
query 2: key 0 key 1 key 2
query 3: key 0 key 1 key 2 key 3
```

This gives an immediate prediction for an edit at position 2:

- Rows 0 and 1 cannot see the edited key or value. Their inputs are also unchanged, so their block outputs must remain unchanged.
- Row 2 can change through its own bypass, Q/K/V projections, attention output, and MLP.
- Row 3 has unchanged input and query, but it can see the edited position 2. Its attention output may therefore change.
- No operation can carry the edit backward to rows 0 or 1.

“May change” is important. Causal permission does not guarantee a nonzero numerical effect: a weight could be zero, an attention weight could be tiny, or contributions could cancel. The structural claim concerns available paths, not guaranteed magnitudes.

RMSNorm and SwiGLU do not add new positions to this dependency graph. Each transforms one row at a time. Attention is the only operation in this block that can make row 3 depend on row 2.

---

## 5. Establish prefix invariance before editing anything

Before interpreting the intervention, verify a stronger implementation invariant. Run the block on every prefix:

$$
X_{:1},\quad X_{:2},\quad X_{:3},\quad X_{:4}.
$$

For each prefix ending at position $t$, its final output row must match row $t$ from the full four-position pass:

$$
\operatorname{Block}(X_{:t+1})_t
=
\operatorname{Block}(X)_t.
$$

This equality follows because no future position can influence row $t$. RMSNorm and SwiGLU are local, and attention row $t$ sees only K/V positions through $t$.

Lab 3.9 measures the maximum absolute discrepancy for the four prefix lengths:

$$
[1.1921\times10^{-7},\;0,\;5.9605\times10^{-8},\;0].
$$

These are float32 evaluation differences, not meaningful information leaks. Mathematically the paths are equivalent; floating-point operations can be grouped differently between full and prefix calls.

This check matters because an implementation bug could invalidate the coming edit experiment. If future positions already changed earlier outputs, observing a causal intervention would not isolate the intended path.

---

## 6. Negate token 2 and follow the attention branch

Now compare the original input $X$ with the edited input $X'$, where only row 2 was negated.

### Rows 0 and 1: no available path

Their input rows are identical. Their queries, keys, values, normalized rows, and visible histories are identical. Neither can attend to position 2.

Therefore:

$$
Z'_0=Z_0,\quad Z'_1=Z_1,
$$

and:

$$
Y'_0=Y_0,\quad Y'_1=Y_1.
$$

The lab observes exactly zero change at both residual additions for these rows.

### Row 2: the edit is already local

The edited row has a changed bypass immediately:

$$
X'_2-X_2=-2X_2.
$$

Its normalized representation and Q/K/V projections can also change. Its own attention output and SwiGLU branch receive different local inputs. No cross-token explanation is needed for row 2 to change.

### Row 3: the input and query are unchanged, but the history is not

Because input row 3 is unchanged:

$$
X'_3=X_3,\qquad q'_3=q_3.
$$

Its own key and value are unchanged too. However, position 3 may attend to position 2, and the edited content there produces a different $k'_2$ and $v'_2$.

The score against key 2 can therefore change. Softmax then normalizes over **all four visible scores**, so even weights belonging to unchanged keys can move.

For query head 0 at position 3, the lab measures:

```text
original: [0.414815, 0.163258, 0.250315, 0.171611]
edited:   [0.441160, 0.173627, 0.202704, 0.182510]
            key 0     key 1     key 2     key 3
```

The edited key is at column 2, but every probability changes because the row shares one softmax denominator. The changed value $v'_2$ also enters the weighted sum directly.

This is the precise route from token 2 to token 3:

```text
edit X₂
   │
   ├──► changed K₂ ──► changed scores in row 3 ──► new softmax row ──┐
   │                                                                 ├──► changed attention output 3
   └──► changed V₂ ───────────────────► changed weighted value sum ──┘
```

Row 3's query staying fixed does not prevent its attention distribution from changing.

---

## 7. Record the change at both residual additions

For each position, the lab computes the Euclidean norm of the residual-vector difference between original and edited runs:

$$
\Delta Z_m=\lVert Z'_m-Z_m\rVert_2,
\qquad
\Delta Y_m=\lVert Y'_m-Y_m\rVert_2.
$$

The results are:

| position | after attention $\Delta Z_m$ | final output $\Delta Y_m$ |
|---:|---:|---:|
| 0 | 0 | 0 |
| 1 | 0 | 0 |
| 2 | 5.651478 | 5.703537 |
| 3 | 0.307455 | 0.325409 |

Rows 0 and 1 remain fixed. Row 2 changes strongly through its direct edit and local computation. Row 3 changes by a smaller amount after reading the edited history.

The second residual addition does not create a new cross-position route. The MLP receives row 3 only because attention has already changed $Z_3$. It can amplify or attenuate that difference through its learned weights, normalization, gates, and residual addition.

The numerical magnitudes belong to this fixed random block. They are not universal ratios for attention or SwiGLU. The dependency pattern—which rows can change and why—is the structural result.

---

## 8. Remove the attention write as a control

To test whether attention actually causes the later-row change, construct a no-attention control by setting only the attention output projection to zero. Then:

$$
A(N_1(X))=0,
$$

so the block reduces to:

$$
Z=X,\qquad Y=X+M(N_2(X)).
$$

Queries, keys, and values may still be computed internally, but their result cannot enter the residual stream.

Repeat the same token-2 negation. The measured output-change norms become:

$$
[0,\;0,\;5.707935,\;0].
$$

Row 2 still changes through its residual bypass and local MLP. Row 3 is now exactly unchanged. This is the control predicted by the dataflow argument: without an attention write, token 2 has no path to token 3.

The lab also probes the MLP directly. It negates only row 2 of $Z$ and evaluates $M(N_2(Z))$ before the residual addition. The change norms are:

$$
[0,\;0,\;0.247928,\;0].
$$

This separate local probe confirms that SwiGLU and RMSNorm transform the edited row without consulting row 3.

Together, the controls distinguish two statements:

```text
attention write present:
    edit at 2 can reach 3 through K₂/V₂

attention write removed:
    edit at 2 remains local; row 3 stays fixed

MLP input edited directly:
    only the edited MLP row changes
```

The experiment does not show that attention always uses past information well. It establishes the causal pathway and verifies that the position-wise operations do not secretly provide another one.

---

## 9. Cache the complete block

The [KV-cache note]({{< relref "posts/ml/2026-11-10-4-kv-cache-making-autoregressive-generation-practical.markdown" >}}) established cached decoding for attention, and the GQA note preserved that invariant with compact K/V heads. The assembled block adds RMSNorm and SwiGLU around the cache. What else needs to be stored?

Nothing new.

For a new token at position $t$:

1. RMSNorm processes only its incoming row.
2. Attention computes its new Q/K/V and rotates Q/K using position $t$.
3. The new compact rotated K and unrotated V join this block's cache.
4. Attention reads all visible cached K/V and produces the new row of $Z_t$.
5. RMSNorm and SwiGLU process only $Z_t$.
6. The residual addition produces only $Y_t$.

Old block outputs do not need to be cached for future positions. Future attention needs old K/V from this block, not old final MLP outputs. Normalization and SwiGLU can be recomputed for the new row because they have no sequence history.

Lab 3.9 prefills positions 0 and 1, then appends positions 2 and 3. At each step, it compares the newest cached row with a full-prefix reference:

| quantity compared | maximum absolute error |
|---|---:|
| after-attention residual row | $2.3842\times10^{-7}$ |
| final block output row | $2.3842\times10^{-7}$ |
| complete new attention row | $1.4901\times10^{-8}$ |

The final compact key and value tensors each have shape:

$$
(1,2,4,2),
$$

corresponding to batch 1, two KV heads, four positions, and head width two.

Cached and full-prefix computation therefore agree within floating-point tolerance for the complete block. In a deep decoder, every block has its own K/V cache because each block receives a different representation of the same token. There is still no MLP cache or RMSNorm cache.

---

## 10. What the assembly establishes—and what it does not

The fixed-weight probes support several exact or structural conclusions:

- Pre-norm residual dependencies determine which stream each branch transforms.
- Causal masking prevents an edit from moving to earlier positions.
- Attention can move an edit to later positions through changed keys, values, and softmax normalization.
- RMSNorm and SwiGLU are position-wise and cannot create that cross-position path on their own.
- Only attention requires sequence history for cached decoding.

Several broader conclusions remain unavailable.

### Causality is not usefulness

The mask makes future-to-past flow impossible. It does not ensure that a trained model assigns useful attention to the relevant past tokens.

### A nonzero path is not a guaranteed nonzero effect

Our intervention produced measurable changes with these weights. Other weights could suppress them. The architecture grants possible dependencies, not universal numerical magnitudes.

### One block is not a deep-stack comparison

A deep decoder repeats these writes with different weights. Information can be transformed across many layers, and later blocks receive earlier blocks' outputs. The one-block ledger remains applicable at each layer, but it does not measure emergent deep-network behavior or training quality.

### Cache parity is not a serving benchmark

The cached block reproduces full-prefix outputs within tolerance. That does not measure end-to-end latency, memory bandwidth, batching, or multi-layer serving performance.

These boundaries are why fixed random weights are useful here: they isolate mechanism and implementation without disguising the result as a language-quality evaluation.

---

## 11. A ledger for reading another decoder block

When opening a real implementation, reconstruct this sequence before focusing on framework-specific details:

1. **Input and output shape:** find the residual width and confirm that each branch returns to it.
2. **Normalization placement:** determine pre-norm versus post-norm and identify the exact stream entering each norm.
3. **Attention projections:** record $H_q,H_{kv},d_h$ and the packed or separate Q/K/V shapes.
4. **Position convention:** locate RoPE angles, coordinate pairing, sign, and cache offset.
5. **Causal visibility:** find the mask and determine which cached positions each query may read.
6. **First residual write:** identify the bypass and the attention output projection.
7. **MLP input:** confirm whether it reads the after-attention stream or accidentally reads an earlier stream.
8. **MLP mechanism:** count input projections and locate any multiplicative gate.
9. **Second residual write:** distinguish the MLP branch output from the final block output.
10. **Cache boundary:** verify that every layer stores its own compact K/V and that position-wise branches do not invent unnecessary history.
11. **Information-flow test:** predict which rows may change under a single-position edit before running the model.
12. **Parity test:** compare cached rows and full-prefix rows, not just tensor shapes or final tokens.

This ledger travels even when class names, activation choices, and optimizer details change.

---

## 12. Summary

- The assembled pre-norm block computes $Z=X+A(N_1(X))$ and $Y=Z+M(N_2(Z))$. The MLP reads the after-attention stream $Z$.
- In the miniature, Q has shape $(1,4,4,2)$, compact K/V each have shape $(1,2,4,2)$, and every residual write returns to $(1,4,8)$.
- Causal masking permits query row $m$ to read only positions through $m$. An edit at position 2 therefore cannot affect rows 0 or 1.
- Prefix-invariance checks pass within float32 tolerance before the intervention begins.
- Negating token 2 leaves rows 0 and 1 exactly fixed, changes row 2 locally, and changes row 3 through attention.
- Row 3's query remains unchanged, but key/value 2 changes. Softmax redistributes the entire visible attention row.
- The measured residual-change norms are $[0,0,5.651478,0.307455]$ after attention and $[0,0,5.703537,0.325409]$ after the MLP.
- Zeroing the attention output projection leaves later row 3 exactly unchanged. A direct MLP-only edit also remains local.
- Full-block cached decoding needs only each block's compact K/V history. RMSNorm and SwiGLU process the new row without caches.
- Fixed weights establish dependencies and implementation parity, not trained language quality, useful attention, deep-stack behavior, or serving speed.

---

## 13. Exercises — reasoning only

1. In $Y=Z+M(N_2(Z))$, why would replacing $Z$ inside $N_2$ with $X$ preserve tensor shapes but change the computation? What information would the MLP miss?
2. For $B=2,T=6,D=8,H_q=4,H_{kv}=2,d_h=2$, write the Q, compact K/V, score, joined-head, and final block-output shapes.
3. Verify the miniature's 192 attention parameters and 16 RMSNorm parameters. Add them to the 504 SwiGLU parameters to obtain 712.
4. A four-position block input is edited at position 1. Which output rows are structurally allowed to change? Which must remain fixed?
5. Why can an edit at position 2 change row 3 even when row 3's input and query are unchanged? Trace both the key and value paths.
6. Why can every attention probability in row 3 change when only the score against key 2 changes directly? Use the softmax denominator in your explanation.
7. Why is “causal attention permits row 3 to depend on row 2” weaker than “every edit at row 2 must produce a nonzero change at row 3”?
8. What does the prefix-invariance test establish before the intervention? Why would a failed prefix check complicate interpretation of the edit trace?
9. In the no-attention control, why can row 2 still change while row 3 remains fixed? Include the residual bypass and MLP in your answer.
10. A direct MLP-only probe edits row 2 of $Z$. Why must rows 0, 1, and 3 of the MLP branch output remain fixed?
11. During one-token decode, why do we cache K/V but not RMSNorm outputs, SwiGLU outputs, or old final block outputs?
12. In a decoder with 12 blocks, why does each block need its own K/V cache rather than reading the first block's cache?
13. A cached implementation matches the final output shape but disagrees with full-prefix attention rows. Which previous checks—position offset, group mapping, cache append, or MLP shape—would you inspect, and why is shape agreement insufficient?

---

## 14. What comes next

We can now read a modern decoder block as a dependency graph rather than a pile of modules. The next test is to recognize that graph in a real repository, where the implementation makes different choices.

The [nanochat walkthrough]({{< relref "posts/ml/2026-11-30-18-reading-nanochat.markdown" >}}) keeps two threads moving through pinned source code:

1. Follow a chat prompt through prefill to the first generated reply token and the next cached decode step.
2. Follow training text through shifted targets and accumulated gradients to the optimizer that updates each matrix.

Our block ledger supplies the middle of both paths. The remaining questions are where the first logit row is selected, which cache entry is written next, and which optimizer eventually writes to the weights that produced it.

**Reading:**

- Vaswani et al., [*Attention Is All You Need*](https://arxiv.org/abs/1706.03762) (2017) — the original residual transformer block and causal decoder attention.
- Touvron et al., [*Llama 2: Open Foundation and Fine-Tuned Chat Models*](https://arxiv.org/abs/2307.09288) (2023) — a model family combining several of the modern block choices studied in this series.
