---
title: "Rotary positions — How does a dot product see distance?"
date: 2026-11-30T00:03:00+05:30
description: "Rotate one query and key by hand, derive the relative-position identity, and test which position a cached decode must use."
categories: ["ml"]
tags: ["ml", "attention", "rope", "transformers"]
---

# Rotary Positions: How Does a Dot Product See Distance?

The [GPT training-step note]({{< relref "posts/ml/2026-11-30-12-one-gpt-update.markdown" >}}) ended by following the token embedding forward. Our miniature GPT adds a learned position vector to that embedding before the first block. Now suppose we open another decoder and find no position embedding added anywhere.

The queries and keys still form dot products. Where could those scores obtain information about the distance between two tokens?

**Rotary position embedding (RoPE) supplies the missing position by rotating pairs of query and key coordinates. The angle depends on the token's position, and the query–key dot product depends on their position difference.**

```text
token representation
        │
        ├──► query projection ──► rotate by query position ──┐
        │                                                    ├──► scaled scores
        ├──► key projection ────► rotate by key position ────┘      │
        │                                                           ▼
        └──► value projection ───────────────────────────────► weighted values
```

No position row is added to the residual stream in this diagram. Position enters inside every attention head, after the query and key projections and before their dot product. The value projection is not rotated.

We will first rotate one pair of coordinates by hand, then assemble a full head, and finally connect the operation to cached decoding. The central mathematical claim is exact. Whether it improves a language model, especially beyond its trained context length, is a separate empirical question.

---

## 1. Why an ordinary query–key score has no distance term

Return to one attention head. At positions $m$ and $n$, content projections produce query and key vectors:

$$
q_m=x_mW_Q,\qquad k_n=x_nW_K.
$$

For this derivation, use column vectors with shape $(d,1)$. Their unscaled attention score is:

$$
s_{m,n}=q_m^\top k_n.
$$

This expression sees the two projected vectors, but it contains no explicit $m$, $n$, or $m-n$. If two occurrences of a token produce the same query and key content vectors, their score is the same whether they are adjacent or a thousand positions apart.

A learned additive position embedding can change that situation indirectly. Adding $p_m$ to the input changes $x_m$, which changes the query and key projections. But our question concerns a model with no such addition. We need a different place for position to enter.

RoPE changes the score to:

$$
s_{m,n}=\bigl(R_m q_m\bigr)^\top\bigl(R_n k_n\bigr),
$$

where $R_m$ is a position-dependent rotation. The content projections still decide which vectors we rotate. Position then changes their orientation before comparison.

---

## 2. Rotate one pair of coordinates by hand

Start with the smallest possible head width, $d=2$. Hold the content fixed:

$$
q=k=\begin{bmatrix}1\\0\end{bmatrix}.
$$

Their ordinary dot product is $1$. Let each token position turn its vector counterclockwise by a quarter turn, so the angular frequency is $\omega=\pi/2$ radians per position.

Put the query at position $m=2$ and the key at position $n=1$:

$$
R(2\omega)q=\begin{bmatrix}-1\\0\end{bmatrix},
\qquad
R(\omega)k=\begin{bmatrix}0\\1\end{bmatrix}.
$$

The rotated query points left; the rotated key points up. Their dot product is $0$.

Now move both tokens forward by one position without changing their content. Their separation is still $n-m=-1$:

$$
R(3\omega)q=\begin{bmatrix}0\\-1\end{bmatrix},
\qquad
R(2\omega)k=\begin{bmatrix}-1\\0\end{bmatrix}.
$$

The query now points down and the key points left. The score is still $0$. Both absolute positions changed, but the angle between the two vectors did not.

```text
positions       query             key               score

m = 2, n = 1    (-1, 0)           (0, 1)               0
m = 3, n = 2    (0, -1)           (-1, 0)              0
                         common shift: +1
```

This is the observation we need to explain. It is not merely that each vector moved. It is that moving both positions by the same amount preserved their comparison.

---

## 3. Why only the position difference survives

Write $R(a)$ for the $(2,2)$ matrix that rotates a column vector counterclockwise by $a$ radians:

$$
R(a)=
\begin{bmatrix}
\cos a & -\sin a\\
\sin a & \cos a
\end{bmatrix}.
$$

Two properties do all the work:

$$
R(a)^\top=R(-a),
\qquad
R(a)R(b)=R(a+b).
$$

The first says that the transpose undoes a rotation. The second says that consecutive rotations add their angles. Let $\omega$ be the angle per token position. The rotated score is:

$$
\begin{aligned}
\bigl(R(m\omega)q\bigr)^\top R(n\omega)k
&=q^\top R(m\omega)^\top R(n\omega)k\\
&=q^\top R(-m\omega)R(n\omega)k\\
&=q^\top R\bigl((n-m)\omega\bigr)k.
\end{aligned}
$$

Read the middle expression geometrically. The transpose first rotates the key backward by the query's absolute position; the second rotation carries it forward by the key's absolute position. Only $n-m$ remains.

For our example, $n-m=-1$, so:

$$
q^\top R(-\pi/2)k
=\begin{bmatrix}1&0\end{bmatrix}
\begin{bmatrix}0\\1\end{bmatrix}
=0.
$$

This derivation establishes **relative-position equivariance of the score**: adding the same offset to $m$ and $n$ leaves the score unchanged. It does not say that position has vanished. The offset $n-m$ is still present, and computing the rotations still requires the absolute positions.

It also does not reduce attention to distance. The final expression still contains both $q$ and $k$. Two different key content vectors at the same offset can receive different scores. RoPE makes position and content interact inside the score; it does not replace content similarity with a distance penalty.

### Rotation preserves length

A rotation also satisfies $R(a)^\top R(a)=I$. Therefore:

$$
\lVert R(a)q\rVert^2
=q^\top R(a)^\top R(a)q
=\lVert q\rVert^2.
$$

RoPE changes orientation, not the norm of each rotated query or key. If a score changes after rotation, the reason is the changed angle between the vectors, not an artificial lengthening or shortening of either one.

---

## 4. Give one head several rotation rates

Our quarter-turn example has an obvious limitation: it repeats every four positions. With $q=k=(1,0)^\top$, separations $1$ and $5$ produce the same pair contribution because they differ by a full turn.

One two-dimensional pair therefore cannot provide an unambiguous position code over arbitrary offsets. A real head uses several pairs, each turning at a different rate.

For an even head width $d$, split the vector into $d/2$ independent coordinate pairs. In the standard frequency choice, pair $j$, counted from zero, uses:

$$
\omega_j=10000^{-2j/d}.
$$

For the width-eight heads in our miniature GPT, $d=8$, so there are four pairs:

| pair $j$ | query/key coordinates | frequency $\omega_j$ | angle after 10 positions |
|---:|---|---:|---:|
| 0 | 0 and 1 | $1$ | $10$ radians |
| 1 | 2 and 3 | $0.1$ | $1$ radian |
| 2 | 4 and 5 | $0.01$ | $0.1$ radian |
| 3 | 6 and 7 | $0.001$ | $0.01$ radian |

The first pair changes rapidly between neighboring positions. The last changes slowly and retains a longer-scale phase difference. No single pair has to encode every distance on its own.

For pair $j$, write the two query coordinates as $q^{(j)}\in\mathbb{R}^2$ and the two key coordinates as $k^{(j)}\in\mathbb{R}^2$. The complete head score is the sum of its pair contributions:

$$
s_{m,n}
=\sum_{j=0}^{d/2-1}
q^{(j)\top}
R\bigl((n-m)\omega_j\bigr)
k^{(j)}.
$$

The usual attention scaling by $1/\sqrt d$ happens after this dot product. RoPE changes how the score is formed; it does not change the softmax or introduce a new score tensor.

Multiple frequencies make the position signal richer, but they do not create a mathematical guarantee that every possible offset produces a unique score. Rotations are periodic, scores also depend on content, and all pair contributions are summed. The useful claim is the relative-position identity, not a universal distance-decoding guarantee.

---

## 5. Follow the shapes through a full attention layer

Use the dimensions from the previous note: residual width $D=32$, four heads, and head width $d=8$. For a batch of $B$ sequences of length $T$, one conventional multi-head projection produces:

$$
Q,K,V\in\mathbb{R}^{B\times4\times T\times8}.
$$

RoPE acts on the final width-eight axis of $Q$ and $K$. It does not add a position axis or change any tensor shape. For each batch element, head, and token position, it rotates four two-coordinate pairs independently.

After rotation:

1. The rotated queries and keys form scaled scores of shape $(B,4,T,T)$.
2. The causal mask still hides keys at future positions.
3. Softmax still normalizes each visible score row.
4. The resulting weights still mix the unrotated value vectors.
5. The four head outputs are concatenated back to residual width 32.

The attention formula is therefore:

$$
\operatorname{Attention}(Q,K,V)
=\operatorname{softmax}\!\left(
\frac{\widetilde Q\widetilde K^\top}{\sqrt8}+M
\right)V,
$$

where $\widetilde Q$ and $\widetilde K$ denote the rotated tensors and $M$ is the causal mask. This compact notation hides the batch and head axes, but each head receives its own rotations.

Because every block constructs fresh queries and keys, RoPE is applied in every attention layer. It is not a single position lookup performed only at the input. The residual stream does not need an added position vector for these scores to become position-sensitive.

Values deserve one qualification. The value projection is not directly rotated, but its input representation can already contain contextual information from earlier layers. “Values are unrotated” describes this operation, not a claim that value vectors can never carry position-related information.

---

## 6. What an implementation actually computes

For token position $m$ and pair $j$, define the angle:

$$
\theta_{m,j}=m\omega_j.
$$

If the adjacent coordinates are $(q_{2j},q_{2j+1})$, their rotated values are:

$$
\begin{aligned}
\widetilde q_{2j}
&=q_{2j}\cos\theta_{m,j}-q_{2j+1}\sin\theta_{m,j},\\
\widetilde q_{2j+1}
&=q_{2j}\sin\theta_{m,j}+q_{2j+1}\cos\theta_{m,j}.
\end{aligned}
$$

The key coordinates use the same equations with $n$ and $k$. In an array implementation, the operation is simply:

```python
pairs = q.reshape(*q.shape[:-1], d // 2, 2)
angles = positions[:, None] * frequencies[None, :]
cosine, sine = cos(angles), sin(angles)
even, odd = pairs[..., 0], pairs[..., 1]
rotated = stack((
    even * cosine - odd * sine,
    even * sine + odd * cosine,
), axis=-1).reshape(q.shape)
```

The cosine and sine values depend only on positions and fixed frequencies, so implementations can precompute them. That is a computational convenience, not a change to the mechanism.

There is also a convention to check when reading another codebase. This note pairs **adjacent** coordinates $(0,1),(2,3),\ldots$ and uses positive counterclockwise angles. Some implementations instead pair coordinate $j$ with coordinate $j+d/2$, or use the opposite sign convention. Each convention can implement relative rotation consistently, but their coordinate layouts are not interchangeable when loading trained weights.

---

## 7. Which position edits preserve the scores?

The derivation predicts two different interventions:

- Shift **every query and key position** by the same amount. Every difference $n-m$ is unchanged, so the complete score matrix must be unchanged.
- Shift **only the queries**. Every difference changes, so the scores should generally change too.

[Lab 3.8]({{< relref "posts/ml/labs/2026-11-24-lab-3-8-modernizing-attention" >}}) performs both interventions on a width-eight head with four fixed content pairs. Shifting all positions by 20 changes the score matrix by at most $4.44\times10^{-16}$ in float64 arithmetic. Shifting only the queries changes it by as much as $2.533$ after the usual scaling.

Those are measurements of one fixed probe, not new mathematical assumptions. The common-shift equality follows exactly from the rotation identity; the small displayed discrepancy is floating-point evaluation. The one-sided change demonstrates why rotating only one side is not an equivalent implementation.

The lab also shifts all positions by 10,000 and observes agreement within floating-point tolerance. That confirms that the formula remains evaluable at those coordinates. It does **not** establish that a trained language model would make good predictions there. Generalization to unseen lengths depends on learned attention patterns, frequency choices, and the training distribution.

```text
exact mechanism:
    Q and K shifted together  → same mathematical scores

implementation check:
    floating-point evaluation → agreement within tolerance

empirical language-model question:
    positions beyond training → prediction quality not established
```

---

## 8. A cached token still needs its absolute position

The [KV-cache note]({{< relref "posts/ml/2026-11-10-4-kv-cache-making-autoregressive-generation-practical.markdown" >}}) established that cached decoding must reproduce full-prefix attention without recomputing old tokens. RoPE adds one piece of state to track: the position of the new input row.

Suppose prefill processed positions $0,1,2$. Each cached key was rotated before storage:

```text
cached positions       0          1          2
cached keys          R(0)k₀      R(1)k₁     R(2)k₂
cached values          v₀         v₁         v₂

new input row          token at position 3
new work               compute q₃, k₃, v₃
rotate                 q₃ and k₃ using position 3
append                 R(3)k₃ and unrotated v₃
attend                 rotated q₃ against all four cached keys
```

The new score against cached position $n$ is:

$$
\bigl(R(3\omega)q_3\bigr)^\top R(n\omega)k_n
=q_3^\top R\bigl((n-3)\omega\bigr)k_n.
$$

That is the same entry the full-prefix forward pass would compute. Old rotated keys remain valid because their relative offsets to a new query are handled by the new query's own rotation. We do not rotate the whole cache again at every decode step.

For one new token, the position offset is the number of cached positions. With three cached rows, the one-row input tensor has sequence length 1 but position 3—not position 0. Sequence length within the current call and absolute sequence position are different quantities.

Prefill and decode therefore use the same operation with different position ranges:

```text
prefill: positions 0 … T−1,   T new rows, causal mask required
 decode: position T,           1 new row, all cached keys visible
```

Apply RoPE to the new query and key **before** appending the key and value to the cache. Store the rotated key and the unrotated value.

---

## 9. Why a wrong offset can pass a diagonal-only test

Suppose three positions are cached and a new token arrives at position 3, but a buggy decode call resets its position to 0. Both its query and its own key are then rotated by angle 0.

Surprisingly, their mutual score is still correct:

$$
\bigl(R(0)q_3\bigr)^\top R(0)k_3
=q_3^\top k_3.
$$

The correct self-score would be:

$$
\bigl(R(3\omega)q_3\bigr)^\top R(3\omega)k_3
=q_3^\top R(0)k_3
=q_3^\top k_3.
$$

They are equal because the query and its own key share the same position. Even a wrong common angle cancels in their dot product.

The prefix scores do not enjoy that cancellation. Against cached position $n<3$, the buggy path computes:

$$
q_3^\top R(n\omega)k_n,
$$

whereas the correct path computes:

$$
q_3^\top R\bigl((n-3)\omega\bigr)k_n.
$$

Softmax consequently redistributes the entire attention row. Lab 3.8 observes a maximum raw-score change of $0.4239$ over the cached prefix and a maximum attention-weight change of $0.08894$, while the newest self-score remains unchanged within floating-point tolerance.

**A cache test that checks only the newest token's self-score would pass while cached decoding was wrong.** The useful test compares every cached output and every new attention row against a full-prefix reference at each decode step.

---

## 10. What RoPE changes—and what it does not

It is now possible to separate the mechanism from several claims often attached to it.

| question | answer from the mechanism |
|---|---|
| Where does position enter? | In the query and key rotations inside every attention layer. |
| Does it add a vector to the residual stream? | No. It modifies Q and K after projection. |
| Does the score depend on absolute positions? | Only through their difference once both rotations are combined. |
| Does computing the score need absolute positions? | Yes. Each token's rotation angle uses its own position. |
| Does it rotate values? | No. Values are mixed without this explicit rotation. |
| Does it preserve query and key norms? | Yes, independently within every rotated pair. |
| Does it enforce monotonic distance decay? | No. The score is a content-dependent sum of periodic pair contributions. |
| Does a defined long-context score imply good long-context predictions? | No. That requires a separate evaluation. |

Compared with the learned additive positions in our miniature GPT, RoPE moves the positional mechanism from the input representation to the query–key comparison. An additive position vector can influence Q, K, and V because it changes the representation feeding all three projections. RoPE directly rotates only Q and K.

Nor should “relative position” be read as “content independent.” The exact statement is narrower and more useful: for fixed query and key content vectors, a common shift of both absolute positions leaves their rotated dot product unchanged.

Finally, the rotation identity alone says nothing about training quality. RoPE supplies a geometry on which learning can operate; it does not tell us in advance which frequencies or offsets a trained head will use.

---

## 11. Summary

- Ordinary query–key dot products contain no explicit token distance when position is absent from their input representations.
- RoPE rotates adjacent pairs of query and key coordinates by position-dependent angles after projection.
- The identity $(R(m\omega)q)^\top R(n\omega)k=q^\top R((n-m)\omega)k$ makes the score invariant to a common shift of both positions.
- Content remains in the score. RoPE is not a standalone distance penalty and does not guarantee monotonic decay with separation.
- A width-$d$ head uses $d/2$ pairs. At width eight, the standard frequencies are $1,0.1,0.01,0.001$ radians per position, and the head score sums all four pair contributions.
- Q and K are rotated in every attention layer. V is not directly rotated, and the score shapes, causal mask, softmax, and output projection remain in place.
- Cached decoding stores rotated keys and unrotated values. A new token must use its absolute position, normally supplied as an offset equal to the cache length.
- Resetting a new token's offset can leave its self-score unchanged while corrupting all scores against the prefix. Full-row and full-output parity checks catch this bug.
- The rotation algebra is exact at arbitrary coordinates; language-model quality beyond trained positions remains empirical.

---

## 12. Exercises — reasoning only

1. For $q=k=(1,0)^\top$ and $\omega=\pi/2$, calculate the rotated score for query position $m=4$ and key position $n=2$. Then shift both positions by 7 and predict the result without drawing the vectors again.
2. Why does $R(a)^\top=R(-a)$ hold geometrically? Verify it algebraically from the matrix entries.
3. In the identity $q^\top R((n-m)\omega)k$, which factors encode content and which encode position? Would replacing $k$ with $2k$ change the score?
4. Show that a two-dimensional rotation preserves the squared norm of a vector. Why does this not imply that the rotated dot product preserves the original dot product?
5. A single pair has $\omega=\pi/2$. Give two different positive separations with the same rotation angle modulo $2\pi$. Why does adding slower pairs provide more information?
6. A head has width 64. How many rotary pairs does it have? Write its frequency for $j=0$ and $j=1$, and state which coordinate pairs they rotate under the adjacent-pair convention.
7. For $B=2$, $T=12$, four query heads, and head width eight, what are the Q, K, V, and pre-softmax score shapes before and after RoPE? Which shapes change?
8. Why is applying RoPE only at the first transformer block insufficient for the later blocks' newly projected queries and keys?
9. Prefill cached positions 0 through 9. A decode call now receives one new token. What position offset and position should it use? What would be wrong with deriving the position solely from the new input tensor's length of 1?
10. A buggy decode path gives the new query and new key position 0 instead of position 10. Why does their self-score remain correct? Why can the final attention output still be wrong?
11. Does shifting every token position by 10,000 prove length extrapolation? Separate what the score identity establishes from what a language-model evaluation would need to measure.
12. An implementation pairs coordinates $(0,4),(1,5),(2,6),(3,7)$ in a width-eight head. Can we directly substitute the adjacent-pair cosines and sines without rearranging coordinates? What could go wrong when loading a checkpoint?

---

## 13. What comes next

We now have rotated keys ready to cache, and each query head still has its own key and value projection in our miniature GPT. That means one token contributes one distinct K/V pair per head at every layer.

But queries are not cached. Could several query heads read the same cached keys and values while still asking different questions?

[Grouped-query attention]({{< relref "posts/ml/2026-11-30-14-grouped-query-attention.markdown" >}}) takes that step. It reduces the number of stored K/V heads without reducing the number of query heads, connecting an architectural choice directly to the size of the decode cache.

**Reading:**

- Su et al., [*RoFormer: Enhanced Transformer with Rotary Position Embedding*](https://arxiv.org/abs/2104.09864) (2021) — the rotary-position formulation and its relative-position derivation.
- Vaswani et al., [*Attention Is All You Need*](https://arxiv.org/abs/1706.03762) (2017) — the original scaled dot-product attention and sinusoidal position encoding for comparison.
