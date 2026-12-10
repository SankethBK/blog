---
title: "Entropy to perplexity — what does a language-model loss count?"
date: 2026-12-10
weight: 6
categories: ["math"]
tags: ["information-theory", "entropy", "cross-entropy", "kl-divergence", "perplexity"]
---

The [Jacobian note]({{< relref "posts/math/05-jacobians-and-backpropagation" >}}) showed how to differentiate a scalar loss through a network. We still need to explain the loss itself. For next-token prediction, why do we sum negative logarithms, and what is the resulting perplexity actually counting?

The chain is

$$\text{likelihood}\;\longrightarrow\;\text{negative log-likelihood}\;\longrightarrow\;\text{cross-entropy}\;\longrightarrow\;\text{perplexity}.$$

Entropy and KL divergence explain the reference point and the distance from it.

## 1. Turn a product of probabilities into a sum

A causal language model receives a context $c$ and produces a categorical distribution $q_\theta(\cdot\mid c)$ over vocabulary tokens. For an observed continuation $y$, its probability is $q_\theta(y\mid c)$. Assuming the dataset examples are independent given the parameters, the likelihood over $N$ examples is

$$\mathcal L(\theta)=\prod_{i=1}^N q_\theta(y_i\mid c_i).$$

Multiplying many probabilities is both numerically awkward and additive-gradient unfriendly. Take a logarithm and negate:

$$-\log\mathcal L(\theta)=-\sum_{i=1}^N\log q_\theta(y_i\mid c_i).$$

Maximizing likelihood is therefore equivalent to minimizing **negative log-likelihood**. The logarithm is strictly increasing, so it preserves the maximizer. We divide by $N$ when we want mean loss per token, but that positive scale does not change the unregularized minimizer either.

For one correct token, the contribution is simply

$$\ell_i=-\log q_\theta(y_i\mid c_i).$$

A confident correct prediction incurs little loss. A confident wrong prediction incurs a large loss. Softmax assigns positive probability to every vocabulary entry in exact arithmetic, so the loss remains finite; numerical underflow in a low-precision implementation is a separate issue.

This objective is also called **cross-entropy loss** because its expectation under the data distribution is a cross-entropy, as the next sections make precise.

## 2. Choose nats or bits before calculating

For an event with probability $p$, define its **surprisal** as $-\log p$. The logarithm base determines the unit:

- natural logarithms give **nats**;
- base-two logarithms give **bits**.

To convert nats to bits, divide by $\ln 2$. A probability of $1/2$ has surprisal $\ln 2$ nats or one bit. A probability of $1/8$ has surprisal three bits.

Surprisal is not a literal integer code length for every symbol. It is the idealized length in Shannon's coding theory; practical codes must allocate integer-length codewords or use arithmetic coding to approach these values across a stream.

## 3. Entropy averages surprise under the same distribution

Let $p$ be a discrete distribution. Its entropy is

$$H(p)=-\sum_xp(x)\log_2p(x).$$

This is expected surprisal when both the outcomes and the coding distribution are $p$. By convention, $p\log p=0$ at $p=0$, consistent with its limit.

Use a four-token distribution throughout this note:

$$p=(0.5,0.25,0.125,0.125).$$

Its entropy is

$$
H(p)=\tfrac12(1)+\tfrac14(2)+\tfrac18(3)+\tfrac18(3)
=1.75\text{ bits}.
$$

A uniform distribution over four tokens would have entropy two bits. Our concentrated distribution has less uncertainty, but not zero: we still do not know which outcome will occur.

## 4. Cross-entropy uses one distribution to encode another

Now let a model assign

$$q=(0.4,0.3,0.2,0.1)$$

to the same four outcomes. If outcomes really arrive from $p$ but we evaluate surprise using $q$, the expected surprise is the **cross-entropy**

$$H(p,q)=-\sum_xp(x)\log_2q(x).$$

The individual quantities are:

| outcome | $p$ | $q$ | $-\log_2p$ | $-\log_2q$ |
|---|---:|---:|---:|---:|
| 1 | 0.5 | 0.4 | 1 | 1.321928 |
| 2 | 0.25 | 0.3 | 2 | 1.736966 |
| 3 | 0.125 | 0.2 | 3 | 2.321928 |
| 4 | 0.125 | 0.1 | 3 | 3.321928 |

Weight the last column by $p$:

$$
H(p,q)
=0.5(1.321928)+0.25(1.736966)
+0.125(2.321928)+0.125(3.321928)
\approx1.800687\text{ bits}.
$$

This exceeds $H(p)$ by approximately $0.050687$ bits. The gap is the **Kullback–Leibler divergence**

$$D_{\mathrm{KL}}(p\|q)=H(p,q)-H(p)
=\sum_xp(x)\log_2\frac{p(x)}{q(x)}.$$

Under the ideal coding interpretation, it is the expected overhead from using $q$ rather than the matched distribution $p$.

For the reverse direction,

$$H(q)\approx1.846439,\qquad H(q,p)=1.9,$$

so

$$D_{\mathrm{KL}}(q\|p)\approx0.053561\text{ bits}.$$

Even this small example demonstrates that KL is not symmetric.

## 5. KL is nonnegative, directional, and support-sensitive

Using $\ln z\le z-1$ or Jensen's inequality gives

$$
-D_{\mathrm{KL}}(p\|q)
=\sum_{x:p(x)>0}p(x)\ln\frac{q(x)}{p(x)}
\le \ln\sum_{x:p(x)>0}q(x)\le0.
$$

Therefore $D_{\mathrm{KL}}(p\|q)\ge0$. Equality requires agreement wherever $p$ has mass and no additional $q$ mass outside that support, so $q=p$ on the relevant outcomes.

The order matters for two reasons:

- $D_{\mathrm{KL}}(p\|q)$ averages $\log(p/q)$ using $p$;
- $D_{\mathrm{KL}}(q\|p)$ averages the reciprocal ratio using $q$.

There is also a support boundary. If $p(x)>0$ but $q(x)=0$, then $H(p,q)$ and $D_{\mathrm{KL}}(p\|q)$ are infinite: the model declares an outcome possible under the reference distribution to be impossible. The reverse direction can remain finite when $q$ has support wherever $p$ does.

KL is consequently a divergence, not a distance metric. Besides being asymmetric, it need not satisfy the triangle inequality. It still gives an exact decomposition:

$$\boxed{H(p,q)=H(p)+D_{\mathrm{KL}}(p\|q).}$$

If the model family can represent the true $p$, minimizing population cross-entropy over $q$ is equivalent to minimizing KL and gives $q=p$. A finite training set, restricted architecture, regularizer, or imperfect optimizer prevents this from becoming a guarantee about learned models.

## 6. Perplexity exponentiates mean token loss

For $N$ observed tokens, define mean negative log-likelihood in bits:

$$\overline\ell_2=-\frac1N\sum_{i=1}^N\log_2q_\theta(y_i\mid c_i).$$

Then

$$\operatorname{PPL}=2^{\overline\ell_2}.$$

With natural logs, use $\exp(\overline\ell_e)$ instead. The two forms are identical after unit conversion. Equivalently, perplexity is the geometric mean of the inverse probabilities assigned to the correct tokens:

$$\operatorname{PPL}=\left(\prod_{i=1}^N\frac1{q_\theta(y_i\mid c_i)}\right)^{1/N}.$$

For our cross-entropy example,

$$2^{1.800687}\approx3.483862.$$

This is the equivalent uniform-distribution size that would produce the same mean log loss. It is not a claim that the model has exactly 3.48 meaningful choices, nor is it an accuracy measurement.

Lower perplexity means higher geometric-mean probability on this evaluated token stream. It does not automatically mean better reasoning, factuality, instruction following, or downstream utility. Those require additional evaluations.

Tokenization also matters. Per-token perplexity averages over a tokenizer's chosen units, so two tokenizers can split the same text into different numbers of tokens. **Bits per byte** instead computes

$$\operatorname{BPB}=\frac{\text{total negative log-likelihood in bits}}{\text{number of original text bytes}},$$

which normalizes by the original bytes rather than token count. It still depends on the evaluated data and model, but avoids treating one tokenizer's token as a universal unit. The [evaluation lab]({{< relref "posts/ml/labs/2026-12-09-lab-3-13-evaluation-and-scaling" >}}) measures loss, perplexity, and BPB separately for that reason.

## 7. Compute log probabilities without overflow

A softmax should not be evaluated by exponentiating arbitrary large logits and then normalizing directly. Subtract the maximum logit first:

$$m=\max_jz_j,\qquad
\log\operatorname{softmax}(z)_i=z_i-\left[m+\log\sum_je^{z_j-m}\right].$$

The following NumPy code checks the note's arithmetic. Real training code normally obtains log probabilities and their sum directly from a stable library operation.

```python
import numpy as np

p = np.array([0.5, 0.25, 0.125, 0.125])
q = np.array([0.4, 0.3, 0.2, 0.1])
entropy = -np.sum(p * np.log2(p))
cross_entropy = -np.sum(p * np.log2(q))
kl = np.sum(p * np.log2(p / q))
reverse_kl = np.sum(q * np.log2(q / p))
np.testing.assert_allclose(entropy, 1.75)
np.testing.assert_allclose(cross_entropy, 1.8006874697070732)
np.testing.assert_allclose(cross_entropy - entropy, kl)
np.testing.assert_allclose(reverse_kl, 0.05356065532898454)
np.testing.assert_allclose(2 ** cross_entropy, 3.4838619795685193)
```

## 8. Read the earlier inference experiments through KL

The [speculative-decoding lab]({{< relref "posts/ml/labs/2026-12-10-lab-3-16-speculative-decoding" >}}) uses an acceptance correction that preserves the target distribution. Distribution preservation is stronger than obtaining the same sampled token in one run: every token's probability remains the target probability.

The [KV-cache quantization lab]({{< relref "posts/ml/labs/2026-12-10-lab-3-19-kv-cache-quantization" >}}) provides the contrasting measurement. INT4 K+V preserved the greedy token but had $D_{\mathrm{KL}}(p_{\text{exact}}\|p_{\text{quantized}})\approx0.021282$ nats on that decode. The unchanged argmax hid a changed distribution. KL exposed that difference, but one KL value still does not predict long-generation quality by itself.

## 9. Summary

- Negative log-likelihood turns a product of assigned probabilities into a sum of token surprises.
- Entropy $H(p)$ averages surprise under $p$; cross-entropy $H(p,q)$ uses $q$ to score outcomes drawn from $p$.
- KL is the exact gap $H(p,q)-H(p)$, is nonnegative, and depends on direction and support.
- Perplexity exponentiates mean token NLL. It is a geometric-mean inverse probability, not accuracy or a literal choice count.
- Bits per byte normalizes by original text bytes and avoids direct per-token comparisons across tokenizers.
- Stable log-softmax computation is essential numerically, while additional task evaluations remain essential scientifically.

**Reasoning exercises:**

1. A model assigns probability $0.01$ to the correct token. What is its loss in nats and bits?
2. Show that a uniform distribution over $V$ tokens has entropy $\log_2V$ bits and perplexity $V$ when evaluated against itself.
3. Verify the reverse cross-entropy $H(q,p)=1.9$ from the table.
4. Construct $p$ and $q$ for which $D_{\mathrm{KL}}(p\|q)$ is finite but $D_{\mathrm{KL}}(q\|p)$ is infinite.
5. Why can a sampling run produce the same text under two distributions with nonzero KL?
6. If total sequence loss doubles when the text is tokenized into twice as many tokens, what happens to per-token mean loss, perplexity, and BPB?

**Reading:** David MacKay's [*Information Theory, Inference, and Learning Algorithms*](https://www.inference.org.uk/mackay/itila/) develops coding, entropy, and inference with worked examples. Cover and Thomas's *Elements of Information Theory* provides fuller proofs of entropy and KL identities.
