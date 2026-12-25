---
title: "Eigenvectors — which directions does a matrix preserve?"
date: 2026-11-24
weight: 1
categories: ["math"]
tags: ["linear-algebra", "eigenvectors"]
---

A two-neuron linear layer takes a vector $x$ and returns $Ax$. Computing one output is easy. Understanding the transformation is harder: does it stretch some directions more than others, rotate every direction, collapse part of its input space, or do several of these at once?

A useful place to begin is with the special inputs whose **direction** survives the transformation. The matrix may stretch, shrink, or reverse them, but it does not turn them onto a different line. Those directions will give us coordinates in which the matrix becomes simple.

> The transformation layer in @D can be thought as a 2 neuron layer as the operation is same (without the activation function).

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

> What its saying is eigen value is property of the transformation. The eigenvalue $\lambda$ does not change with the length of the eigenvector.
>
> **Eigenvalue is a relative scaling factor, not an absolute length**
>
> Consider our familiar transformation:
>
> $$ A=\begin{bmatrix}2&1\\1&2\end{bmatrix}$$
>
> We know that:
> $$
A\begin{bmatrix}1\\1\end{bmatrix}
=\begin{bmatrix}3\\3\end{bmatrix}
=3\begin{bmatrix}1\\1\end{bmatrix}
$$
>
> So $\lambda=3$.
>
> | Original vector | Transformed vector | Eigenvalue |
> |:---:|:---:|:---:|
> | $(1, 1)$ | $(3, 3)$ | $3$ |
> | $(2, 2)$ | $(6, 6)$ | $3$ |
> | $(10, 10)$ | $(30, 30)$ | $3$ |
> | $(100, 100)$ | $(300, 300)$ | $3$ |
> | $(−1, −1)$ | $(−3, −3)$ | $3$ |
>
> Now choose progressively longer vectors along the same line.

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

> Treating $(A - \lambda I)$ as non-invertible is another nice intuitive way at attriving its determinant has to be 0. 
> 
> Start with:
> 
> $(A-\lambda I)\mathbf v=0$
>
> Suppose $A-\lambda I$ is invertible. Then we can multiply both sides by its inverse:
>
> $$ (A-\lambda I)^{-1}(A-\lambda I)\mathbf v=(A-\lambda I)^{-1}0$$
>
> Since multiplying a matrix by its inverse gives the identity matrix:
>
> $$I\mathbf v=0$$
>
> $$\mathbf v=0$$
>
> But by definition, an eigenvector must be nonzero.
>
> We have reached a contradiction.
>
> Therefore, $A-\lambda I$ must not be invertible for an eigenvector to exist.
>
> And since a square matrix is non-invertible if and only if its determinant is zero:
>
> $$\boxed{\det(A-\lambda I)=0}$$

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

> There is lot happening here, let's unpack it one by one.
>
> ### Do the bases have to be Orthogonal to cover all the pints of a 2D space? 
>
> We learnt that eigen vectors which are orthogonal can be used as basis, this raises a question in general if 2 vectors have to be orthogonal to be used as basis?
>
> As a matter of fact, only symmetric matrices have orthogonal eigen vectors (something to thing about later). 
>
> #### Consider a non-symmetric matrix
>
> Let’s choose:
>
> $$ A=\begin{bmatrix}3&-1\\0&2\end{bmatrix}$$
>
> Its eigenvalues and corresponding eigenvectors are:
>
> $$ \lambda_1=3,\qquad q_1=\begin{bmatrix}1\\0\end{bmatrix}$$
>
> $$ \lambda_2=2,\qquad q_2=\begin{bmatrix}1\\1\end{bmatrix}$$
>
> Notice that these eigenvectors are separated by 45°, not 90°.
>
> Their dot product is:
>
> $$ q_1^\top q_2=1\neq0$$
>
> So they are definitely not orthogonal.
>
> Nevertheless, they are linearly independent and can therefore serve as our new coordinate axes.
>
> (linearly independent means they're not on same line).
>
>
> ### Describing a vector using two different coordinate systems
>
> Forget the transformation A for a moment.
> 
> Our standard basis vectors are:
> $$
\mathbf i=\begin{bmatrix}1\\0\end{bmatrix},
\qquad
\mathbf j=\begin{bmatrix}0\\1\end{bmatrix}
$$
> 
> Suppose we have a vector:
> $$
\mathbf v=\begin{bmatrix}3\\1\end{bmatrix}
$$
> In the standard coordinate system, this means:
>
> $$ \mathbf v=3\mathbf i+1\mathbf j$$
>
> **Remember our earlier intuition: coordinates are simply instructions telling us how far to walk along each basis vector.**
>
> The above sentence is important to remember and will avoid lot of confusion later.
>
> Now, let’s choose our eigenvectors as the new basis. To keep the arithmetic simple, I’ll use the unnormalized versions:
> $$
q_1=\begin{bmatrix}1\\1\end{bmatrix},
\qquad
q_2=\begin{bmatrix}1\\-1\end{bmatrix}
$$
> Can we reach the same vector (3,1) by walking along these new basis vectors?
>
> Yes!
> $$
2\begin{bmatrix}1\\1\end{bmatrix}
+1\begin{bmatrix}1\\-1\end{bmatrix}
=
\begin{bmatrix}3\\1\end{bmatrix}
$$
> Therefore:
>
> $$ \boxed{\mathbf v=3\mathbf i+1\mathbf j=2q_1+1q_2}$$
>
> The vector hasn’t moved at all. We have simply changed the instructions for reaching it.
>
> | Component | Standard basis | Eigenvector basis |
> |:---|:---:|:---:|
> | First coordinate | $3$ | $2$ |
> | Second coordinate | $1$ | $1$ |
> | Actual vector | $(3, 1)$ | $(3, 1)$ |
>
> This is what we mean when we write:
>
> $$ \mathbf v=\alpha q_1+\beta q_2$$
>
> In our example, $\alpha=2$ and $\beta=1$.
>
> The main takeaway from this should be we can reach a point in space we need a direction and distance, and a same point can be reached with different combinations of directitions and distances. In standard basis, unit vectors (1,0) and (0,1) served only as direction as they had unit length, but its not necessarily a constraint. 
>
> ### Now apply the transformation using the standard basis
>
> Our transformation is:
>
> $$
A=\begin{bmatrix}10&8\\8&10\end{bmatrix}
$$
>
> Applying it directly:
>
> $$
A\mathbf v=
\begin{bmatrix}10&8\\8&10\end{bmatrix}
\begin{bmatrix}3\\1\end{bmatrix}
$$
>
> $$
=\begin{bmatrix}
30+8\\
24+10
\end{bmatrix}
=\begin{bmatrix}38\\34\end{bmatrix}
$$
>
> As expected, both coordinates contribute to both output coordinates.
>
> Keep this result in mind. We should get exactly the same vector when we work with the eigenvector basis.
>
> ### Apply the transformation using the eigenvector basis
>
> We know that our original vector can also be written as:
>
> $$
\mathbf v=2q_1+1q_2
$$
>
> Therefore:
>
> $$
A\mathbf v=A(2q_1+1q_2)
$$
>
> Because matrix transformations are linear, we can distribute \(A\):
> $$ A\mathbf v=2Aq_1+1Aq_2$$
>
> This is where the eigenvalues enter the picture.
>
> We already discovered that $q_1$ is an eigenvector with eigenvalue 18. That means:
>
> $$
Aq_1=18q_1
$$
>
> Similarly, $q_2$ is an eigenvector with eigenvalue 2:
>
> $$
Aq_2=2q_2
$$
>
> We are not introducing any new multiplication rule. We are simply substituting these two known facts into our equation:
>
> $$
A\mathbf v=
2\underbrace{(18q_1)}_{Aq_1}
+1\underbrace{(2q_2)}_{Aq_2}
$$
>
> Simplifying:
>
> $$
\boxed{A\mathbf v=36q_1+2q_2}
$$
>
> Look at the coordinates in our eigenvector basis:
>
> | Coordinate | Before transformation | After transformation |
> |:---|---:|---:|
> | Along $q_1$ | 2 | 36 |
> | Along $q_2$ | 1 | 2 |
>
> The first coordinate was multiplied by 18. The second coordinate was multiplied by 2.
>
> Note that $v$ is an arbitrary vector $[3, 1]$ we were trying to repreent with a different basis (eigen basis). The final representation here is the transformation of $v$ i.e., multiplying by $A$, we measured the final point lands on $[38, 34]$ on standard basis after transformation, now we're doing same but the point was initially represented in eigen basis. 
>
> Did we actually get the same vector?
>
> Let's convert our result back into standard coordinates:
>
> $$
A\mathbf v=36q_1+2q_2
$$
>
> $$
=36\begin{bmatrix}1\\1\end{bmatrix}
+2\begin{bmatrix}1\\-1\end{bmatrix}
$$
>
> $$
=\begin{bmatrix}36\\36\end{bmatrix}
+\begin{bmatrix}2\\-2\end{bmatrix}
$$
>
> $$
=\boxed{\begin{bmatrix}38\\34\end{bmatrix}}
$$
>
> Exactly the same result as before!
>
> The transformation is identical. Only our way of describing it has changed.
>
> So the point $[3,1]$ lands at $[28, 24]$ in standard basis and the point $[2,1]$ lands at $[36, 2]$ in eigen basis, but they're really just same physical points. 
>
> But why do we go through the trouble of expressing a point in completely different basis? We wouldn't have done it unless there is some real advantage, we will come to it. 
>
> We just said it doesn't matter if eigen vectors are not orthogonal, as long as they are linearly independent we can successfully use them as basis (and whatever real advantage we are going to look into next must hold on for non orthogonal as well). Then why did we speak highly of orthonormal basis as if it had some extra benefit? 
>$$
> 
> #### Then why do we prefer orthonormal bases?
>
> Because they make extracting coordinates remarkably easy.
>
> In an arbitrary basis, finding the coordinates of a vector generally requires solving simultaneous equations.
>
> But in an orthonormal basis:
>
> $$
\mathbf v=\alpha q_1+\beta q_2
$$
>
> Take the dot product with $q_1$:
>
> $$
q_1^\top\mathbf v
=\alpha q_1^\top q_1+\beta q_1^\top q_2
$$
>
> Since the basis vectors are orthonormal:
>
> $$
=\alpha(1)+\beta(0)
$$
>
> Therefore:
>
> $$
\boxed{\alpha=q_1^\top\mathbf v}
$$
>
> Similarly:
>
> $$
\boxed{\beta=q_2^\top\mathbf v}
$$
>
> We can extract each coordinate independently using a simple dot product!
>
> This is something we cannot generally do with a non-orthogonal basis.
>
> $$
>
> ### What do the matrices $Q$ and $D$ mean?
>
> #### Recall how we construct a transformation matrix
>
> Our original matrix was:
>
> $$ A=\begin{bmatrix}10&8\\8&10\end{bmatrix}$$
>
> Let's derive something from first principles:
>
> Let;s take our previous example
>
>
> $$
q_1=\begin{bmatrix}1\\1\end{bmatrix},
\qquad
q_2=\begin{bmatrix}1\\-1\end{bmatrix}
$$
>
> Now:
> $$ \mathbf v=2q_1+1q_2=\begin{bmatrix}3\\1\end{bmatrix}$$
>
> Nothing new so far. What we did is we represented a point $(3,1)$ in eigen basis which ended up becoming $(2,1)$. Now there is nothing wrong with this: but why? eigen is property of transformation, and we are representing something in eigen basis without even applying transformation? 
>
> Let's continue anyways
>
> Now we know what happens when we apply transformation to $(3,1)$, it becomes $(38, 34)$, we are not bothering about that now. 
>
> But let's see what happens when we want to apply transformation to the point which is already in eigen basis. 
>
> In general formula
>
> $$ \mathbf v=\alpha q_1+\beta q_2$$
>
> Applying transformation\(A\):
> $$
\begin{aligned}
A\mathbf v
&=\alpha Aq_1+\beta Aq_2\\
&=\alpha18q_1+\beta2q_2
\end{aligned}
$$
>
> Now apply \(A\) again:
> $$
\begin{aligned}
A^2\mathbf v
&=A(\alpha18q_1+\beta2q_2)\\
&=\alpha18(Aq_1)+\beta2(Aq_2)\\
&=\alpha18^2q_1+\beta2^2q_2
\end{aligned}
$$
> Notice what happened? Everything in the equation is a constant: we make one time investment to calculate eigen values and eigen vectors, calculating $\alpha$ and $\beta$ is also a one time thing which is dependent on initial position of the point. As we keep multiplying $A's$, it keeps producing $\lambda's$ and preserves $q's$. This operation is lot simpler than matrix multiplication. 
>
> Using the standard basis, we need to calculate:
> $$
A^{100}=
\begin{bmatrix}10&8\\8&10\end{bmatrix}^{100}
$$
>
> This involves repeated matrix multiplication, although efficient exponentiation algorithms can reduce the number of multiplications.
>
> $$
A=\begin{bmatrix}10&8\\8&10\end{bmatrix}
$$
>
> $$
A^2=
\begin{bmatrix}10&8\\8&10\end{bmatrix}
\begin{bmatrix}10&8\\8&10\end{bmatrix}
=
\boxed{\begin{bmatrix}164&160\\160&164\end{bmatrix}}
$$
>
> We can already see how messy it is, this is one of the real advantage i mentioned earlier. This is a real operation at some places we'll see later. 
>
> #### Introducing the matrices $Q$ and $D$
>
> What we derived above can be expressed more elegantly using two matrices, $Q$ and $D$.
>
> **The matrix $Q$ — Change of basis**
>
> Recall that the columns of a matrix represent where the standard basis vectors land. We construct $Q$ by placing our eigenvectors as its columns:
>
> $$Q=\begin{bmatrix}1&1\\1&-1\end{bmatrix}$$
>
> Multiplying $Q$ by a vector expressed in the eigenbasis gives us its representation in the standard basis:
>
> $$Q\begin{bmatrix}\alpha\\\beta\end{bmatrix}=\alpha q_1+\beta q_2$$
>
> Naturally, the inverse operation, $Q^{-1}$, takes a vector expressed in the standard basis and represents it in the eigenbasis.
>
> Neither of these operations changes the underlying geometric vector; they only change how we describe it.
>
> **The matrix $D$ — Transformation in the eigenbasis**
>
> From our previous derivation, we know that applying $A$ to a vector expressed in the eigenbasis simply scales its coefficients independently:
>
> $$(\alpha,\beta)\longrightarrow(18\alpha,2\beta)$$
>
> What transformation matrix would perform exactly this operation?
>
> $$D=\begin{bmatrix}18&0\\0&2\end{bmatrix}$$
>
> This is where $D$ comes from. Its diagonal entries are the eigenvalues, and its off-diagonal entries are zero because there is no coordinate mixing.
>
> $D$ represents the same transformation as $A$, but in the eigenbasis instead of the standard basis.
>
> **Putting them together**
>
> We can now express the original transformation as three independent operations:
>
> 1. $Q^{-1}$ — Convert the vector from the standard basis to the eigenbasis.
> 2. $D$ — Apply the transformation in the eigenbasis.
> 3. $Q$ — Convert the transformed vector back to the standard basis.
>
> $$\boxed{A=QDQ^{-1}}$$
>
> For repeated transformations, we only need to perform the basis conversions once:
>
> $$\boxed{A^n=QD^nQ^{-1}}$$
>
> And since $D$ is diagonal:
>
> $$D^n=\begin{bmatrix}18^n&0\\0&2^n\end{bmatrix}$$
>
> This is simply a compact mathematical representation of the idea we derived from first principles earlier.
>
> **What does the equation means?**
>
> The equation $A=QDQ^{-1}$ means that applying $A$ in the standard basis produces the same result as translating to the eigenbasis with $Q^{-1}$, stretching along the eigenvectors with $D$, and translating back with $Q$.
>
> **Visualizing the detour**
>
> Think of $A=QDQ^{-1}$ as taking a detour through a simpler coordinate system.
>
> **Direct route: $Av$**
>
> You stay on the standard grid. $A$ mixes the $x$ and $y$ coordinates together:
>
> $$10x+8y,\qquad 8x+10y$$
>
> This is the messy route.
>
> **Detour route: $QDQ^{-1}v$**
>
> - $Q^{-1}v$: Tilt your head to align with the eigenvectors $q_1$ and $q_2$. The vector has not moved; you have only rewritten its coordinates as
>
>   $$\begin{bmatrix}\alpha\\\beta\end{bmatrix}$$
>
> - $D(Q^{-1}v)$: From this tilted perspective, $A$ does not rotate or mix anything. It stretches the first coordinate by $18$ and the second coordinate by $2$.
>
> - $Q(DQ^{-1}v)$: Tilt your head back to the standard grid, translating the stretched vector back into $(x,y)$ coordinates.
>
> Both routes start with the same vector $v$ and land on the exact same transformed vector. Therefore, $A$ and $QDQ^{-1}$ are mathematically identical.
>
> The way I would remember it is:
>
> - $Q^\top$ decomposes the vector into eigenvector coefficients.
> - $\Lambda$ scales those coefficients.
> - $Q$ reconstructs the vector using the scaled coefficients.
>
> ![How Q transpose and Q decompose and reconstruct a vector](eigenvector-coordinate-decomposition.png)

> ### Eigendecomposition in this example
>
> When a square matrix has enough linearly independent eigenvectors, we can place them as the columns of a matrix $Q$ and their eigenvalues on the diagonal of a matrix $D$. The equation $AQ=QD$ says that applying $A$ to each column of $Q$ scales it by the matching diagonal entry. If $Q$ is invertible, rearranging gives $A=QDQ^{-1}$. For an orthonormal eigenvector basis, $Q^{-1}=Q^\top$, so this simplifies to $A=QDQ^\top$.
>
> For a symmetric matrix, collect its orthonormal eigenvectors as the columns of $Q$, and put their eigenvalues on the diagonal of $D$. Then
>
> $$A=QDQ^\top.$$
>
> Here the normalized eigenvectors and eigenvalues give
>
> $$Q=\frac1{\sqrt2}\begin{bmatrix}1&1\\1&-1\end{bmatrix},\qquad
D=\begin{bmatrix}18&0\\0&2\end{bmatrix},\qquad Q^\top=Q.$$
>
> Multiplying the diagonal entries into the rows of $Q^\top$ and then multiplying by $Q$,
>
> $$QDQ^\top=\frac12\begin{bmatrix}1&1\\1&-1\end{bmatrix}
\begin{bmatrix}18&18\\2&-2\end{bmatrix}
=\frac12\begin{bmatrix}20&16\\16&20\end{bmatrix}
=\begin{bmatrix}10&8\\8&10\end{bmatrix}=A.$$
>
> We have rebuilt the original transformation from its eigenvector directions and their scaling factors. That factorization is called the eigendecomposition.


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

> The spectral theorem (real version) says that A is symmetric if and only if A = QΛQᵀ, with Q orthogonal and Λ real diagonal.
>
> **What it guarantees**
>
> For any real symmetric matrix:
>
> 1. All eigenvalues are real.
> 2. Eigenvectors for different eigenvalues are orthogonal.
> 3. There are always enough eigenvectors, even when eigenvalues repeat, so it is never "defective" like a shear.
>
> Suppose A has an orthonormal basis of eigenvectors, with real eigenvalues. Put them in the columns of Q. Orthonormal columns mean Q⁻¹ = Qᵀ, so
> 
> $$A = QDQ^T$$
>
> Now transpose it:
>
> $$A^T = (QDQ^T)^T = QD^TQ^T = QDQ^T = A$$
>
> A diagonal matrix is its own transpose, so A must be symmetric.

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

> This section went too fast, let's slow it down. 
>
> First of all, we know real world matrices are rarely square let alone be symmetric - so all the stuff we learnt about eigen basis is rarely applicable as it is. 
>
> ### The Big Picture Goal: Finding the "Sweet Spot"
>
> Imagine \(X\) is a machine (a neural network layer, a lens, or a data projection). You feed an input arrow \(v\) of length 1 into this machine, and it spits out a new arrow, \(Xv\).
> 
> Depending on which direction you point your input arrow \(v\), the machine \(X\) might:
> - Stretch it into a huge arrow.
> - Shrink it into a tiny arrow.
> - Crush it completely to zero.
>
> **Our goal is simple:** Out of all possible input arrows of length 1, **which direction \(v\) gets stretched the most by \(X\)?**
>
> Take this for granted now: In machine learning, the direction that gets stretched the most is the direction where the matrix carries the strongest signal (or highest variance).
>
> ### How We Measure "Stretch" Anyway
>
> Even if a 2D arrow turns into a 3D arrow, you can still measure its length with a ruler!
> 
> To find the direction $v$ that gets stretched the most, we want to maximize the length of the output arrow: $||Xv||$.
>
> **Wait what even is the doubke vertical line operation?**
>
> We know that one vertical line modulus. Ut’s the vector version of modulus (absolute value), called the **Euclidean norm**.
>
> Just like $|-5| = 5$ measures how far a number is from 0, $||v||$ measures how long a vector arrow is from the origin $(0,0)$.
>
> ### How the Euclidean norm works: the Pythagorean theorem
>
> For a two-dimensional vector $v=\begin{bmatrix}x\\y\end{bmatrix}$, the Pythagorean theorem gives
>
> $$\|v\|=\sqrt{x^2+y^2}.$$
>
> For an $n$-dimensional vector $v=\begin{bmatrix}v_1&v_2&\cdots&v_n\end{bmatrix}^\top$, we add the square of every component:
>
> $$\|v\|=\sqrt{v_1^2+v_2^2+\cdots+v_n^2}.$$
>
> ### Why the squared norm is a dot product
>
> Squaring the norm removes the square root. In two dimensions,
>
> $$\|v\|^2=x^2+y^2=v^\top v
=\begin{bmatrix}x&y\end{bmatrix}\begin{bmatrix}x\\y\end{bmatrix}.$$
>
> So when we see $\|Xv\|^2$, we can read it as the dot product of the output vector with itself:
>
> $$\|Xv\|^2=(Xv)^\top(Xv).$$
>
> In other words, square each component of $Xv$ and add the results.
>
> ### Rewriting the Equation for $||Xv||^2$
>
> $$\|Xv\|^2=(Xv)^\top(Xv).$$
>
> $$=v^T (X^T X) v$$
>
> $$=v^T A v$$
>
> **What did we just do?**
>
> We didn't nothing yet that solved the maximization problem, but look at RHS, there is no $X$, we only have $A$ which is a guaranteed symmetric square matrix (that's what happens when we multiply a matrix with its transpose). Now suddenly all the knowledge of eigen basis is valid again. 
>
> **Didn't we destroy the input by writing $X$ as $X^TX$?**
>
> Answer is no, because nowhere we changed $X$ as $X^TX$. It showed up naturally in the equation which we only noticed!
>
> We notice RHS has a term $Av$, this is literally a transformation being applied to vector $v$. So let's rewrite the equation in eigen basis. 
>
> We know 
> 
> $$v=\alpha q_1+\beta q_2$$
>
> will simply become
>
> $$v_{\text{eigen}}=\begin{bmatrix}\alpha\\\beta\end{bmatrix}$$
>
> when written in eigen basis. 
>
> Transformed vector:
>
> $$(Av)_{\text{eigen}}=
\begin{bmatrix}\lambda_1\alpha\\\lambda_2\beta\end{bmatrix}$$
>
> Their dot product:
>
> $$v^\top Av=
\begin{bmatrix}\alpha&\beta\end{bmatrix}
\begin{bmatrix}
\lambda_1\alpha\\
\lambda_2\beta
\end{bmatrix}$$
>
> Which immediately gives:
>
> $$\boxed{\lambda_1\alpha^2+\lambda_2\beta^2}$$
>
> We have rewritten the equation in the eigen basis, but the maximization problem is still not solved. 
>
> One constraint we picked earlier will help us to proceed. We decided that $v$ is a unit vector which means  $||v||$ is 1. It also means $\alpha^2 + \beta^2=1$. Because its still $v$ which is not transformed yet, we just wrote it in eigen basis which won't change its length.
>
> Now this will be a new lead to solve the maximization problem.
>
> Let's use our familiar eigenvalues: $$18\alpha^2+2\beta^2$$
>
> The equation can be rewritten as either 
>
> $$16\alpha^2+2$$
>
> or
>
> $$18-16\beta^2$$
>
> substituting their maximum value of 1 in both, 1st gives us 18, while 2nd gives us 2. 
>
> We can already feel intuitively that a maxima has to occur when either $\alpha$ or $\beta$ is $1$ not when they have divided values because it will bring down both eigen values. 
>
> Let's see it visually:
>
> - $\alpha^2+\beta^2=1$ is indeed a unit circle on the XY plane.
> - $z=18\alpha^2+2\beta^2$ is a 3D surface called an elliptic paraboloid.
> - We are interested only in the points on that surface directly above the unit circle.
>
> ![The objective surface above the unit circle, showing feasible solutions and maxima and minima](objective-surface-unit-circle.png)
>
> By saying either $\alpha$ or $\beta$ has to be 1 and other 0, we are also implying that the vector $v$ has to be along the eigen vector $q1$ or $q2$. This equation tells why $v=\alpha q_1+\beta q_2$. Because if only one of the coordinates is used, then it means the vector is lying completely on one of the basis vectors. 
>
> But which one? let's look the equation again $$18\alpha^2+2\beta^2$$
>
> If $\alpha$ or $\beta$ has to be 0, then we pick the one which is associated with larger value of $\lambda$. 
>
> So $$max(||Xv||^2) = max(\lambda_i)$$. 
>
>
> Every eigenvalue $\lambda_i$ of $A=X^\top X$ is forced to be nonnegative because $\lambda_i$ literally equals a squared length ($\|Xq_i\|^2$), and the square of real numbers can never be negative.
>
> The answer lies in the equation 
> $$\|Xv\|^2=v^\top Av$$
>
> Here $v$ can be anything, for instance let's start plugging eigen vectors $q_i$
>
> $$\|Xq_i\|^2=q_i^\top A q_i$$
>
> We know to get max value, we have to plug eigen vector with max eigen value, but the equation is valid for any eigen vector. 
>
> This is what we call as **Rayleigh's Qootient equation**.
>
> ### What does Strong Signal means? 
> 
> Now one last thing: let's address the thing we took for granted 
>
> **Finding the input vector which X stretches maximum gives maximum signal so its important - i don't know what signal and how exactly its important**
>
> #### 1. When $X$ is Data: "Signal" = Information That Tells Things Apart
>
> Imagine you have a dataset $X$ of 100 students (rows) and 2 features (columns):
> - Column 1: Height (in cm)
> - Column 2: Weight (in kg)
>
> Now consider a unit vector: $$v=\begin{bmatrix}\alpha\\\beta\end{bmatrix}$$
>
> Multiplying $Xv$ gives us a $100\times1$ vector.
>
> Each element is: $$y_i=\alpha h_i+\beta w_i$$
>
> We have effectively combined two features into a single feature.
>
> But which combination of height and weight should we choose?
>
> Note: Before doing this step, we normalize the data such that their mean is 0, similar to batchNorm but we don't divide by standard deviation. This means the center of mass is at origin (0,0) and any projection axis passing through origin will have mean 0.
>
> A good projection axis means we managed to capture information of two fields in a single field while retaining most of the details (high variance). A bad projection axis means all important details are lost (low variance).
>
> ![Projection along a high-variance direction, spreading the data across the one-dimensional axis](projection-high-variance.png)
>
> ![Projection along a low-variance direction, clustering the projected data near the center](projection-low-variance.png)
>
> #### How does this relate to maximum stretching?
>
> Remember that our projected data is $y=Xv$.
>
> Since the data is centered, the mean of these projections is zero. Therefore, the sample variance of the projected data is
>
> $$\begin{aligned}
\operatorname{Var}(y)
&=\frac{y_1^2+y_2^2+\cdots+y_n^2}{n-1}\\
&=\frac{\|Xv\|^2}{n-1}.
\end{aligned}$$
>
> Wait — that's exactly the quantity we spent so much time trying to maximize!
>
> Since $n-1$ is a constant,
>
> $$\boxed{
\max_{\|v\|=1}\operatorname{Var}(Xv)
\iff
\max_{\|v\|=1}\|Xv\|^2
}$$
>
> What previously looked like an arbitrary mathematical problem now has a practical meaning.
>
> Finding the input direction that produces the longest output vector is equivalent to finding the projection direction that captures the maximum variance in the dataset.
>
> #### What does "signal" actually mean?
>
> Suppose we have a dataset with 100 features, but many of those features are correlated.
>
> Perhaps we can represent most of the variation in that dataset using just 10 carefully chosen directions instead of the original 100 features.
>
> That can help with dimensionality reduction, compression, visualization and sometimes noise reduction.
>
> However, maximum variance does not necessarily mean maximum useful information. A high-variance direction could contain noise, while a low-variance direction could contain information critical for predicting a particular outcome.
>
> PCA doesn't know what information is useful for your specific task. It simply tries to preserve as much variance as possible.
>
> **Note: an important point: We saw two different interpretations of $Xv$ till now, first is a tranformation $X$ applied to vector $v$ which may end up stretching or rotating the vector. Second one is $v$ is a projection line on which points of $X$ are projected. Both are valid interpretations in their context.**
>
> ### When $X$ is a Neural Network Layer: “Signal” = What the Network Actually Cares About
>
> Imagine $X$ is a weight matrix inside a Transformer or neural network layer, and $v$ is an incoming token embedding (representing a word or image patch).
>
> A weight matrix is a filter. Thousands of different patterns enter that layer, and the matrix $X$ decides what passes through to the next layer and what gets muted:
>
> - **High-stretch directions** (large $\sigma_i=\sqrt{\lambda_i}$): When an input points along $q_1$, the layer amplifies it massively ($\|Xq_1\|$ is huge). This loud output dominates the dot products and activations in the next layer. These are the core features the neural network learned to detect (like edges in vision, or grammar/sentiment in language).
> - **Zero/tiny-stretch directions** ($\lambda_i\approx0$): When an input points along a tiny-eigenvalue direction, $Xq_i\approx0$. The matrix literally erases it. That direction is dead weight / noise that the network learned to ignore.
>
> **Why it matters:**
>
> - **Model Compression (LoRA / Pruning):** Because $90\%$ of a giant LLM weight matrix's “loudness” (energy) often lives in just a handful of top singular directions, you can delete the tiny directions and shrink a massive model with almost zero loss in intelligence.
> - **Training Stability (Exploding/Vanishing Gradients):** If the largest singular value $\sqrt{\lambda_1}$ is way bigger than $1$, passing a signal through 50 layers multiplies it by $\lambda_1^{50}$ and explodes your training. Keeping $\sqrt{\lambda_1}\approx1$ (spectral normalization) keeps deep networks stable.
> 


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
