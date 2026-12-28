---
title: "SVD — how much does a rectangular matrix stretch each direction?"
date: 2026-11-24
weight: 2
categories: ["math"]
tags: ["linear-algebra", "svd", "low-rank"]
---

A neural network weight matrix can map 32 input features to 96 outputs. Asking whether its output points along its input makes little sense when the two live in different spaces. We can still ask a concrete question. Among unit-length inputs, which one produces the longest output?

## Trace one rectangular matrix

Use four observations with two features and temporarily think of their data matrix as a linear map from two numbers to four.

$$
X=\begin{bmatrix}2&1\\1&2\\-2&-1\\-1&-2\end{bmatrix},
\qquad X^\top X=\begin{bmatrix}10&8\\8&10\end{bmatrix}.
$$

For a unit vector $v$, the squared output length is $v^\top X^\top Xv$. From the [eigenvector note]({{< relref "posts/math/01-eigenvectors" >}}), write $v=a q_1+b q_2$ with $a^2+b^2=1$. The squared length becomes $18a^2+2b^2$. Its maximum is 18 along $q_1$. Along the perpendicular direction $q_2$ it is 2. The actual lengths, $\sqrt{18}$ and $\sqrt 2$, are the **singular values**.

Where do these inputs land? $Xq_1=(3,3,-3,-3)^\top/\sqrt2$. Dividing by its length gives the unit output direction $u_1=(1,1,-1,-1)^\top/2$. Similarly, $Xq_2=(1,-1,-1,1)^\top/\sqrt2$, so $u_2=(1,-1,-1,1)^\top/2$. Notice that the output directions are perpendicular too.

## Read the factorization in the order it acts

Call the input directions $v_1=q_1$ and $v_2=q_2$. Stack them as columns of $V$, and stack the output directions as columns of $U$. Now $Xv_i=\sigma_i u_i$. For an arbitrary input $z$ this gives

$$
Xz=\sigma_1 u_1(v_1^\top z)+\sigma_2 u_2(v_2^\top z),
\qquad X=U\Sigma V^\top.
$$

Here the **reduced SVD** has shapes $(4,2)(2,2)(2,2)$. $V^\top$ reads two input coordinates, $\Sigma$ applies the two stretches, and $U$ combines two arrows in four-dimensional output space. NumPy returns the last factor already transposed as `Vt`. A simultaneous sign flip of $u_i$ and $v_i$ changes neither their outer product nor the reconstructed matrix.

> The above equations appear very similar to eigen decomposition, looks like just a differetnway of writing $A = QDQ^{-1}$. But they're not and they're telling a different story.
>
> Let's start with the two equations we saw previously:
>
> $$||Xv||^2 = v^T A v$$
>
> $$||Xv||^2 = \lambda_1\alpha^2 + \lambda_2\beta^2$$
>
> What these two equations are telling is: they're telling about the magnitude of the output vectors after multiplied with $X$. We discovered the output vector after multiplying with $X$ will have the maximum magnitude if the input vector happens to be in the direction of eigen vector with maximum eigen value of $X^TX$. But we enver spoke about the direction of the output vector. 
>
> ### 1. Recall what we discovered about $X^\top X$
>
> Here, $X$ is a rectangular $4\times2$ matrix.
>
> $$\underbrace{X}_{4\times2}
\underbrace{z}_{2\times1}
=\underbrace{Xz}_{4\times1}$$
>
> It takes a vector from two-dimensional space and maps it into four-dimensional space.
>
> We constructed $A=X^\top X$ and found its orthonormal eigenvectors $q_1,q_2$.
>
> From our previous discussion, we know that
>
> $$\|Xq_1\|=\sqrt{\lambda_1}=\sigma_1$$
>
> $$\|Xq_2\|=\sqrt{\lambda_2}=\sigma_2$$
>
> But notice something: so far, we have only been interested in the magnitude of the output vectors, not their directions.
>
> ### 2. Introducing the output directions
>
> The notes rename the input eigenvectors:
>
> $$v_1=q_1,\qquad v_2=q_2$$
>
> We know that applying $X$ to $v_1$ produces a vector of magnitude $\sigma_1$.
>
> Let's normalize that output vector:
>
> $$u_1=\frac{Xv_1}{\sigma_1}$$
>
> Similarly:
>
> $$u_2=\frac{Xv_2}{\sigma_2}$$
>
> Here we are assuming both singular values are nonzero.
>
> Rearranging gives:
>
> $$\boxed{Xv_1=\sigma_1u_1}$$
>
> $$\boxed{Xv_2=\sigma_2u_2}$$
>
> Compare this with our original eigenvector equation:
>
> $$Aq_i=\lambda_iq_i$$
>
> In eigendecomposition, the input and output directions are the same.
>
> In SVD: $$Xv_i=\sigma_i u_i$$
>
> The input and output directions can be entirely different. In fact, they can belong to spaces of different dimensions.
>
> ### 3. What happens to an arbitrary input vector?
>
> So far we have made assumption input $v$ is one of the eigen vectors of the matix $X^TX$. But we need.a generalized equation for all inputs. 
>
> Since $v_1,v_2$ form an orthonormal basis of the input space, any input vector $z$ can be written as:
>
> $$z=\alpha v_1+\beta v_2$$
>
> Apply \(X\):
> $$
\begin{aligned}
Xz&=X(\alpha v_1+\beta v_2)\\
&=\alpha Xv_1+\beta Xv_2\\
&=\alpha\sigma_1u_1+\beta\sigma_2u_2
\end{aligned}
>
>
> $$\boxed{Xz=\alpha\sigma_1u_1+\beta\sigma_2u_2}$$
>
> This is almost identical to the equation we derived during eigendecomposition:
>
> $$Az=\alpha\lambda_1q_1+\beta\lambda_2q_2$$
>
> The first difference we should observe is second equation $q1$ and $q2$ are the eigen vectors of $A$ itself, while in first equation $v1$ and $v2$ are eigen vectors of $X^TX$.
>
> #### 4. Where did $v_1^\top z$ come from?
>
> Remember how we extracted coordinates in an orthonormal eigenbasis using dot products?
>
> $$\alpha=v_1^\top z$$
> $$\beta=v_2^\top z$$
>
>
> Substitute these into our previous equation:
> $$
Xz=\sigma_1u_1(v_1^\top z)
+\sigma_2u_2(v_2^\top z)
$$
>
> ### 5. Packaging everything into matrices
>
> Now we do the same thing we did when we introduced $Q$ and $D$ during eigendecomposition.
>
> Define:
>
> $$V=\begin{bmatrix}|&|\\v_1&v_2\\|&|\end{bmatrix}$$
>
> $$\Sigma=\begin{bmatrix}\sigma_1&0\\0&\sigma_2\end{bmatrix}$$
>
> $$U=\begin{bmatrix}|&|\\u_1&u_2\\|&|\end{bmatrix}$$
>
> Read the multiplication from right to left. Start with an input vector in standard coordinates,
>
> $$z=\begin{bmatrix}z_1\\z_2\end{bmatrix}.$$
>
> **Step 1 — Multiply by $V^\top$.** Extract its coordinates along the input directions:
>
> $$V^\top z=
\begin{bmatrix}v_1^\top\\v_2^\top\end{bmatrix}z
=\begin{bmatrix}\alpha\\\beta\end{bmatrix}.$$
>
> **Step 2 — Multiply by $\Sigma$.** Scale each component independently:
>
> $$\Sigma\begin{bmatrix}\alpha\\\beta\end{bmatrix}
=\begin{bmatrix}\sigma_1\alpha\\\sigma_2\beta\end{bmatrix}.$$
>
> **Step 3 — Multiply by $U$.** Reconstruct the vector in four-dimensional output space:
>
> $$U\begin{bmatrix}\sigma_1\alpha\\\sigma_2\beta\end{bmatrix}
=\sigma_1\alpha u_1+\sigma_2\beta u_2.$$
>
> Therefore,
>
> $$\boxed{Xz=U\Sigma V^\top z}$$
>
> Since this works for every input $z$, we can write
>
> $$\boxed{X=U\Sigma V^\top}.$$
>
> ### 6. What is the use of the equation?
>
> We have seen the equation
>
> $$Xz=\sigma_1u_1(v_1^\top z)+\sigma_2u_2(v_2^\top z)$$
>
> or the matrix form
>
> $$Xz=U\Sigma V^\top z$$
>
> Let's think about it for a moment:
>
> - $v_1$, $v_2$ are unit eigen vectors of $X^TX$
> - $\sigma_1$, $\sigma_2$ are square root of eigen values of $X^TX$
> - We can calculate $u1$ by $Xv_1/\sigma_1$
> - $z$ is something we know because its an arbitrary input vector.
>
> If we notice: all variables of equation except $z$ are properties of $X$. 
>
> ## Why factor $X$ if multiplying by it is already easy?
>
> The SVD is not a faster way to calculate one output $Xz$. A direct matrix multiplication does that. The factorization is useful because it reveals how the same transformation acts on every input:
>
> $$Xz=\sigma_1u_1(v_1^\top z)+\sigma_2u_2(v_2^\top z).$$
>
> First, $v_1^\top z$ and $v_2^\top z$ measure how much of the input points in each special direction. Then the singular values scale those amounts, and the output directions $u_1,u_2$ place the scaled pieces in the output space.
>
> ### A small singular value makes one direction nearly disposable
>
> Suppose, for illustration, that $\sigma_1=100$ and $\sigma_2=0.01$. For an input $z=\alpha v_1+\beta v_2$,
>
> $$Xz=100\alpha u_1+0.01\beta u_2.$$
>
> If $\|z\|=1$, then $|\beta|\leq1$, so the second term has length at most $0.01$. Dropping it gives the rank-one approximation
>
> $$Xz\approx100\alpha u_1.$$
>
> This is a small absolute error for unit-length inputs. Its relative error can still be large when $\alpha$ is near zero, so a tiny singular value does not mean every individual input is approximated equally well. It tells us that the transformation's overall contribution in that direction is small.
>
> With many singular values, the same idea lets us keep the strongest directions and discard weaker ones. The next section measures the error for our concrete matrix when we keep only its first direction.
>
> ### How this differs from eigendecomposition
>
> Eigendecomposition explains how repeated applications of a square matrix scale its own eigenvector directions:
>
> $$A^k=QD^kQ^{-1}.$$
>
> The SVD instead describes how a possibly rectangular matrix maps input directions to output directions and scales each one. It also gives a principled way to approximate the matrix by retaining only its largest singular values.
>
> **The point of the factorization is not to avoid computing $Xz$. It is to expose the transformation as a sum of independent, weighted directional maps.**

## What do you lose by keeping one direction?

Each term $\sigma_i u_i v_i^\top$ is a rank-one matrix. **Rank** counts independent output directions. Keeping only the strongest term gives the first reconstructed row $(1.5,1.5)$ in place of $(2,1)$. Its squared error is $0.5$. The other three rows each lose the same amount, giving a total squared error of 2.

This is the best rank-one approximation under summed squared entrywise error (squared Frobenius norm). The truncated SVD gives the general result: after keeping $k$ terms the squared error is $\sum_{i>k}\sigma_i^2$. Here the full matrix has squared norm $18+2=20$. Retaining the first direction preserves $18/20=90\%$ of its squared norm.

```python
import numpy as np

X = np.array([[2, 1], [1, 2], [-2, -1], [-1, -2]], dtype=float)
U, s, Vt = np.linalg.svd(X, full_matrices=False)
rank_one = (U[:, :1] * s[:1]) @ Vt[:1]
np.testing.assert_allclose((U * s) @ Vt, X)
np.testing.assert_allclose(np.sum((X - rank_one) ** 2), 2)
```

**Connect it to LoRA.** In your full-tuning lab the matrix was $\Delta W=W_{\text{after}}-W_{\text{before}}$. Four singular directions captured about 49.58% of the squared change in one QKV projection. That answers how closely a rank-four matrix can reconstruct *those parameter changes*. Predicting the effect on a particular activation also requires knowing where the activation points relative to the right singular vectors. What happens to an input perpendicular to every discarded direction? [Full fine-tuning and LoRA lab]({{< relref "posts/ml/labs/2026-11-24-lab-3-6-full-finetuning-vs-lora" >}}) · [Continue to PCA]({{< relref "posts/math/03-principal-component-analysis" >}})
