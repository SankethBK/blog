---
title: "Eigenvectors — which directions does a matrix preserve?"
date: 2026-11-24
weight: 1
categories: ["math"]
tags: ["linear-algebra", "eigenvectors"]
---

A two-neuron linear layer takes a vector $x$ and returns $Ax$. Computing one output is easy. Understanding the transformation is harder: does it stretch some directions more than others, rotate every direction, collapse part of its input space, or do several of these at once?

A useful place to begin is with the special inputs whose **direction** survives the transformation. The matrix may stretch, shrink, or reverse them, but it does not turn them onto a different line. Those directions will give us coordinates in which the matrix becomes simple.

## 1. Try the axes, then try different directions

Use column vectors and the symmetric matrix

$$
A=\begin{bmatrix}10&8\\8&10\end{bmatrix}.
$$

The horizontal axis does not survive:

$$
A\begin{bmatrix}1\\0\end{bmatrix}
=\begin{bmatrix}10\\8\end{bmatrix}.
$$

The output tilts upward, so $(1,0)^\top$ is not one of the special directions. Try the two diagonals instead:

$$
A\begin{bmatrix}1\\1\end{bmatrix}
=\begin{bmatrix}18\\18\end{bmatrix}
=18\begin{bmatrix}1\\1\end{bmatrix},
$$

and

$$
A\begin{bmatrix}1\\-1\end{bmatrix}
=\begin{bmatrix}2\\-2\end{bmatrix}
=2\begin{bmatrix}1\\-1\end{bmatrix}.
$$

The first diagonal is stretched by 18. The second is stretched by 2. Neither is rotated away from its original line.

An **eigenvector** of $A$ is a nonzero vector $v$ satisfying

$$Av=\lambda v.$$

The scalar $\lambda$ is its **eigenvalue**. The sign and magnitude matter:

- $\lambda>1$ stretches the vector;
- $0<\lambda<1$ shrinks it;
- $\lambda<0$ reverses its direction and scales its length;
- $\lambda=0$ sends the vector to the origin, so the vector belongs to the matrix's null space.

The zero vector is excluded from the definition because $A0=\lambda0$ holds for every $\lambda$ and identifies no direction. By contrast, if $v$ is an eigenvector, any nonzero scalar multiple $cv$ is also an eigenvector with the same eigenvalue:

$$A(cv)=cAv=c\lambda v=\lambda(cv).$$

We can therefore choose a unit-length representative without changing the direction or eigenvalue. Multiplying a chosen eigenvector by $-1$ is equally valid; eigenvector signs returned by software are conventions, not new mathematical answers.

## 2. Find the eigenpairs without guessing

Rewrite the defining equation as

$$(A-\lambda I)v=0.$$

We need a nonzero solution. If $A-\lambda I$ were invertible, multiplying by its inverse would force $v=0$. Thus $\lambda$ can be an eigenvalue only when $A-\lambda I$ is **singular**, which for a square matrix is equivalent to

$$\det(A-\lambda I)=0.$$

For our matrix,

$$
\det\begin{bmatrix}10-\lambda&8\\8&10-\lambda\end{bmatrix}
=(10-\lambda)^2-64
=\lambda^2-20\lambda+36
=(\lambda-18)(\lambda-2).
$$

The eigenvalues are 18 and 2. To find the direction for $\lambda=18$, solve

$$
(A-18I)v
=\begin{bmatrix}-8&8\\8&-8\end{bmatrix}
\begin{bmatrix}v_1\\v_2\end{bmatrix}=0.
$$

The first row gives $-8v_1+8v_2=0$, so $v_1=v_2$. For $\lambda=2$, the corresponding equation gives $v_1=-v_2$. Choose unit vectors:

$$
q_1=\frac1{\sqrt2}\begin{bmatrix}1\\1\end{bmatrix},
\qquad
q_2=\frac1{\sqrt2}\begin{bmatrix}1\\-1\end{bmatrix}.
$$

They satisfy

$$q_1^\top q_1=q_2^\top q_2=1,\qquad q_1^\top q_2=0,$$

so they form an **orthonormal basis**. The determinant equation is called the **characteristic polynomial**. It is an excellent way to understand a two-by-two example; numerical eigensolvers for large matrices use more stable iterative and factorization-based methods rather than expanding a giant polynomial by hand.

## 3. Rebuild an ordinary input in eigenvector coordinates

Take an input that is not an eigenvector:

$$x=\begin{bmatrix}2\\0\end{bmatrix}.$$

Because $Q=[q_1\;q_2]$ has orthonormal columns, $Q^\top Q=I$ and $Q^{-1}=Q^\top$. The eigenvector coordinates of $x$ are therefore

$$
Q^\top x
=\begin{bmatrix}q_1^\top x\\q_2^\top x\end{bmatrix}
=\begin{bmatrix}\sqrt2\\\sqrt2\end{bmatrix}.
$$

Each coordinate is a dot product: it measures the signed amount of $x$ along that eigenvector. Applying $A$ scales the two coordinates differently:

$$
\Lambda Q^\top x
=\begin{bmatrix}18&0\\0&2\end{bmatrix}
\begin{bmatrix}\sqrt2\\\sqrt2\end{bmatrix}
=\begin{bmatrix}18\sqrt2\\2\sqrt2\end{bmatrix}.
$$

Convert back to the standard basis:

$$
Q\Lambda Q^\top x
=18\sqrt2\,q_1+2\sqrt2\,q_2
=18\begin{bmatrix}1\\1\end{bmatrix}
+2\begin{bmatrix}1\\-1\end{bmatrix}
=\begin{bmatrix}20\\16\end{bmatrix}.
$$

Direct multiplication gives the same result. The calculation is captured by the **eigendecomposition**

$$A=Q\Lambda Q^\top.$$

```text
standard coordinates                         eigenvector coordinates

x ───── Qᵀ ────→ [amount along q₁, amount along q₂]
                      │
                      Λ: multiply by 18 and 2
                      ▼
                scaled coordinates
                      │
Ax ←──── Q ───────────┘
```

Read the factorization from right to left when applying it to a vector: $Q^\top$ measures coordinates, $\Lambda$ scales them, and $Q$ reconstructs the output. This is why diagonalization is useful. The coupled two-by-two multiplication becomes two independent scalar multiplications.

## 4. Why repeated multiplication becomes simple

The same factorization explains matrix powers. Since $Q^\top Q=I$,

$$A^2=(Q\Lambda Q^\top)(Q\Lambda Q^\top)=Q\Lambda^2Q^\top,$$

and more generally

$$A^k=Q\Lambda^kQ^\top=Q
\begin{bmatrix}18^k&0\\0&2^k\end{bmatrix}Q^\top.$$

No new directions appear as the power increases. Only the two multipliers change.

Write an arbitrary input as $x=aq_1+bq_2$. Then

$$A^kx=18^k a\,q_1+2^k b\,q_2.$$

If $a\ne0$, the $q_1$ component eventually dominates because $18^k$ grows faster than $2^k$. If $a=0$, the input lies entirely along $q_2$ and there is no $q_1$ component to take over. That qualification matters: an eigenvalue ratio describes the components, not a promise that every single input behaves identically.

This pattern appears when a linear map is applied repeatedly in a dynamical system, an unrolled linear recurrence, or an iterative algorithm. Eigenvalues greater than one in magnitude grow under repetition, eigenvalues smaller than one decay, and negative values introduce sign alternation. Nonlinear networks are not summarized this way globally, but linearizations and particular linear subproblems still use the same mathematics.

## 5. What is special about symmetric matrices?

Our clean orthonormal basis is not guaranteed for every square matrix.

A real 90-degree rotation,

$$R=\begin{bmatrix}0&-1\\1&0\end{bmatrix},$$

moves every nonzero real vector off its original line. It has no real eigenvector; its eigenvalues are the complex numbers $i$ and $-i$.

A shear can fail differently:

$$S=\begin{bmatrix}1&1\\0&1\end{bmatrix}.$$

Its only eigenvalue is $\lambda=1$, but solving $(S-I)v=0$ forces $v_2=0$. Every eigenvector lies on the line spanned by $(1,0)^\top$. There are not two independent eigenvectors to form a basis for the plane, so this matrix is **not diagonalizable**, even over the real numbers.

Real **symmetric** matrices are the important well-behaved case used here. The spectral theorem says that every real symmetric $n\times n$ matrix has real eigenvalues and an orthonormal basis of $n$ real eigenvectors. Thus

$$A=Q\Lambda Q^\top$$

is available for the whole matrix, not merely for our example.

Repeated eigenvalues still deserve care. If an eigenvalue has a two-dimensional eigenspace, any orthonormal basis of that eigenspace works. The eigenbasis need not be unique. What remains fixed is the eigenspace and the multiplier, not a preferred pair of arrows chosen by software.

## 6. From eigenvalues to variance and singular values

Suppose $X$ is a rectangular data or weight matrix. The Gram matrix $A=X^\top X$ is square and symmetric. It also satisfies

$$v^\top Av=v^\top X^\top Xv=(Xv)^\top(Xv)=\|Xv\|^2\ge0.$$

If $v=q_i$ is a unit eigenvector, the same quantity is

$$q_i^\top Aq_i=q_i^\top(\lambda_iq_i)=\lambda_i.$$

Thus every eigenvalue of $X^\top X$ is nonnegative. Its value is the squared output length along that unit input direction. Such a matrix is called **positive semidefinite**; if zero is an eigenvalue, some nonzero input direction is mapped to zero.

For any unit vector $v=\sum_i a_iq_i$, orthonormality gives $\sum_i a_i^2=1$ and

$$v^\top Av=\sum_i\lambda_i a_i^2.$$

This **Rayleigh quotient** is a weighted average of the eigenvalues. It is maximized by putting all the weight on a largest-eigenvalue direction and minimized by putting it on a smallest-eigenvalue direction.

That observation is the bridge to the next two notes. For a general rectangular $X$, the largest direction of $X^\top X$ gives the first right singular vector, and $\sqrt{\lambda_i}$ gives a singular value. If the rows of $X$ are centered observations, then $X^\top X/(n-1)$ is the sample covariance matrix, and the same largest direction becomes the first principal component.

## 7. Summary and boundary conditions

- An eigenvector keeps its line under a square linear map; its eigenvalue is the signed scale factor.
- Eigenvalues make $A-\lambda I$ singular. The corresponding nonzero solutions of $(A-\lambda I)v=0$ form eigenspaces.
- For a real symmetric matrix, an orthonormal eigenbasis turns $A$ into $Q\Lambda Q^\top$: measure, scale, reconstruct.
- Matrix powers scale eigenvector coordinates by $\lambda_i^k$, which explains growth, decay, and eventual directional dominance.
- General matrices can have complex eigenvalues or too few independent eigenvectors. The orthonormal eigendecomposition used here is guaranteed for real symmetric matrices, not for every matrix.
- For $X^\top X$, eigenvalues are nonnegative squared output lengths. Centering and dividing by $n-1$ turn this Gram matrix into the covariance matrix used by PCA.

**Reasoning exercises:**

1. For $B=\operatorname{diag}(3,-2)$, describe what happens to the two coordinate axes and to $(1,1)^\top$ after one and after five applications of $B$.
2. Why does a zero eigenvalue imply that a square matrix is not invertible? Which nonzero vector witnesses the failure?
3. If a real symmetric two-by-two matrix has eigenvalue 2 in every direction, what must its eigendecomposition and the matrix itself be?
4. Let $v=(q_1+q_2)/\sqrt2$ for our matrix $A$. Compute $v^\top Av$ without multiplying $Av$ directly.
5. Why can a rectangular matrix $X$ have singular vectors but not eigenvectors in the usual $Xv=\lambda v$ sense?

**Reading:** Gilbert Strang's [linear-algebra resources](https://math.mit.edu/~gs/linearalgebra/) cover eigenvalues, diagonalization, symmetric matrices, and positive-definite matrices with proofs and further examples.

[Continue to SVD: how much does a rectangular matrix stretch each direction?]({{< relref "posts/math/02-singular-value-decomposition" >}})
