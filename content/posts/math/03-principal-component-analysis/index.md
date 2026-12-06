---
title: "PCA — which line best represents a cloud of points?"
date: 2026-11-24
weight: 3
categories: ["math"]
tags: ["linear-algebra", "pca", "representations"]
---

Suppose each observation has two features, but you may store only one number per observation. You may choose a common reference point and a line through it. For each observation, store its signed coordinate along that line. When the number is read back, the reconstructed observation must lie on the line.

Which line loses the least information?

Principal component analysis answers this question with orthogonal projection. The same answer can be described as **minimum squared reconstruction error** or **maximum retained variance**. Those are not two different learning objectives that happen to share a name. For centered data and unit-length axes, they are algebraically equivalent.

We will use the same four centered observations as the [eigenvector]({{< relref "posts/math/01-eigenvectors" >}}) and [SVD]({{< relref "posts/math/02-singular-value-decomposition" >}}) notes, so every matrix already has a concrete interpretation.

## 1. Start with the cloud, then choose its origin

Our four observations are

$$
P=\begin{bmatrix}
7&4\\
6&5\\
3&2\\
4&1
\end{bmatrix}.
$$

Their feature-wise mean is

$$\mu=\frac14(7+6+3+4,\;4+5+2+1)=(5,3).$$

Subtract the mean from every row:

$$
X=P-\mathbf{1}\mu^\top
=\begin{bmatrix}
2&1\\
1&2\\
-2&-1\\
-1&-2
\end{bmatrix}.
$$

This **centering** step makes the problem about variation around the cloud's reference point. Translate every observation ten units to the right and the mean moves with the cloud; $X$ remains unchanged. Without centering, distance from the coordinate origin would influence the selected direction even though that origin has no necessary relationship to the data.

Each row of $X$ is now one centered observation $x$. We want a unit vector $v$ and one score $z$ per observation. The reconstructed centered observation is $zv$, and the full reconstruction is $\mu+zv$.

![Four observations and their perpendicular projections onto the first principal axis, with one reconstruction labeled.](projection.png)

The dotted segments in the figure are reconstruction errors. PCA's first axis minimizes the sum of their squared lengths; it does not minimize vertical distance from the line. That distinction comes from orthogonal projection.

## 2. Derive the best score for a fixed line

First hold the unit direction $v$ fixed and optimize one observation's score $z$. Its squared reconstruction error is

$$
\begin{aligned}
\lVert x-zv\rVert^2
&=(x-zv)^\top(x-zv)\\
&=\lVert x\rVert^2-2z\,v^\top x+z^2v^\top v\\
&=\lVert x\rVert^2-2z\,v^\top x+z^2,
\end{aligned}
$$

where the last step uses $\lVert v\rVert=1$. Differentiate with respect to $z$ and set the derivative to zero:

$$-2v^\top x+2z=0
\quad\Longrightarrow\quad
z=v^\top x.$$

Thus the best score is the dot product with the axis. The reconstruction is

$$\widehat x=(v^\top x)v=vv^\top x,$$

and the residual is

$$r=x-\widehat x=x-vv^\top x.$$

The residual is perpendicular to the axis:

$$v^\top r=v^\top x-v^\top vv^\top x=0.$$

This gives a Pythagorean decomposition:

$$\lVert x\rVert^2=\lVert v^\top x\rVert^2+\lVert x-vv^\top x\rVert^2.$$

The original squared length splits into a part retained by the score and a part lost by reconstruction. There is no remaining choice of line that can make both terms large for a fixed observation: increasing one decreases the other.

## 3. Why maximum variance minimizes total error

Apply the identity to every row of $X$. The score vector for all observations is $Xv$, and the matrix of reconstructed centered rows is $Xvv^\top$. Summing the per-observation identity gives

$$\underbrace{\lVert X\rVert_F^2}_{\text{total centered variation}} = \underbrace{\lVert Xv\rVert_F^2=\lVert Xv\rVert^2}_{\text{retained squared scores}} + \underbrace{\lVert X-Xvv^\top\rVert_F^2}_{\text{squared reconstruction error}}.$$

Here $\lVert\cdot\rVert_F$ is the Frobenius norm: the square root of the sum of squared matrix entries. The total centered variation is fixed by the data. Therefore, among all unit vectors,

$$\arg\min_{\lVert v\rVert=1}\lVert X-Xvv^\top\rVert_F^2 = \arg\max_{\lVert v\rVert=1}\lVert Xv\rVert^2.$$

Because the rows of $X$ are centered, the scores have mean zero:

$$\sum_{i=1}^n x_i=0
\quad\Longrightarrow\quad
\sum_{i=1}^n v^\top x_i=0.$$

Consequently, $\lVert Xv\rVert^2/(n-1)$ is the **sample variance** of the scores. Minimizing discarded squared length and maximizing retained variance are exactly the same line-fitting problem.

## 4. Solve it with the covariance eigenvectors

The sample covariance matrix is

$$C=\frac1{n-1}X^\top X.$$

For a unit direction $v$, the score variance is

$$
\frac1{n-1}\lVert Xv\rVert^2
=\frac1{n-1}v^\top X^\top Xv
=v^\top Cv.
$$

This is the Rayleigh quotient from the eigenvector note. A symmetric covariance matrix is maximized by a unit eigenvector with the largest eigenvalue. Subsequent principal axes maximize the remaining variance subject to being orthogonal to all earlier axes.

For our four observations, $n-1=3$ and

$$
C=\frac13\begin{bmatrix}10&8\\8&10\end{bmatrix}.
$$

We already found the eigenvectors of $\begin{bmatrix}10&8\\8&10\end{bmatrix}$:

$$
v_1=\frac1{\sqrt2}\begin{bmatrix}1\\1\end{bmatrix},
\qquad
v_2=\frac1{\sqrt2}\begin{bmatrix}1\\-1\end{bmatrix}.
$$

Its eigenvalues were 18 and 2, so the covariance eigenvalues are

$$\lambda_1=\frac{18}{3}=6,
\qquad
\lambda_2=\frac{2}{3}.$$

The **principal axes** are $v_1$ and $v_2$. The first score variance is 6, the second is $2/3$, and the total sample variance is their sum. The fraction explained by the first component is

$$
\frac{\lambda_1}{\lambda_1+\lambda_2}
=\frac{6}{6+2/3}
=0.9.
$$

So the first axis retains 90% of the sample variance and, equivalently, 90% of the centered squared norm. The remaining 10% is reconstruction error.

The covariance entries also have a direct reading. Each diagonal entry is one centered feature's sample variance. An off-diagonal entry is the average product of the two centered features, using denominator $n-1$. Its positive sign here says the features tend to rise together, which is why the strongest direction runs along the positive diagonal.

## 5. Get the same axes from SVD

Covariance is conceptually useful, but computing PCA directly from the centered data's SVD avoids explicitly forming $X^\top X$. Write the reduced SVD as

$$X=U\Sigma V^\top.$$

Then

$$
C=\frac1{n-1}V\Sigma U^\top U\Sigma V^\top
=V\left(\frac{\Sigma^2}{n-1}\right)V^\top.
$$

This is an eigendecomposition of $C$. The columns of $V$ are the principal axes, and

$$\lambda_i=\frac{\sigma_i^2}{n-1}.$$

The observation scores are equally direct:

$$XV=U\Sigma.$$

For our matrix, the SVD note found $\sigma_1^2=18$ and $\sigma_2^2=2$, which again gives variances 6 and $2/3$. The first column of $V$ is the same positive diagonal used in the figure.

```text
Centered observations X
        │
        ├─ covariance route: C = XᵀX/(n−1) → eigenvectors V, eigenvalues Λ
        │
        └─ SVD route:        X = UΣVᵀ     → axes V, variances Σ²/(n−1)
                                      │
Scores Z = XV = UΣ  ←─────────────────┘
```

Both routes produce the same subspaces. A numerical routine may flip the sign of an axis; then every score on that axis changes sign too. The reconstruction $zv$ is unchanged. A reflected PCA plot is not a different compression.

## 6. Follow one observation through compression and back

Take $(7,4)$, whose centered version is $x=(2,1)^\top$. Its first principal score is

$$
z_1=v_1^\top x
=\frac{2+1}{\sqrt2}
=\frac3{\sqrt2}.
$$

Store only this one number. The centered reconstruction is

$$
z_1v_1
=\frac3{\sqrt2}\frac1{\sqrt2}
\begin{bmatrix}1\\1\end{bmatrix}
=\begin{bmatrix}1.5\\1.5\end{bmatrix}.
$$

Add the mean:

$$
\widehat p=\mu+z_1v_1
=\begin{bmatrix}5\\3\end{bmatrix}
+\begin{bmatrix}1.5\\1.5\end{bmatrix}
=\begin{bmatrix}6.5\\4.5\end{bmatrix}.
$$

The lost residual is $(0.5,-0.5)^\top$, with squared length $0.5$. Across all four observations, the total centered squared norm is 20, the first component retains 18, and the residuals contribute 2. This is the same 90% accounting as before, now visible as actual approximation error.

What exactly was erased? The second score:

$$
z_2=v_2^\top x=\frac{2-1}{\sqrt2}=\frac1{\sqrt2}.
$$

Adding the second reconstruction term restores the observation exactly:

$$
\mu+z_1v_1+z_2v_2
=\begin{bmatrix}6.5\\4.5\end{bmatrix}
+\begin{bmatrix}0.5\\-0.5\end{bmatrix}
=\begin{bmatrix}7\\4\end{bmatrix}.
$$

With two components, this two-dimensional example is lossless. With one component, the discarded second coordinate is precisely the information that distinguishes observations lying on opposite sides of the first axis.

## 7. Fit once, transform with the same coordinates

For observations in $d$ features, a principal basis is written as $V=[v_1\;\cdots\;v_d]$. Keeping $k$ components uses $V_k=[v_1\;\cdots\;v_k]$. The complete procedure is:

1. Compute the training mean $\mu$ and center the training rows: $X=P-\mathbf{1}\mu^\top$.
2. Compute principal axes from either the covariance eigendecomposition or the SVD of $X$.
3. Choose $k$, using reconstruction error, explained variance, or a downstream validation objective.
4. Compute scores $Z=XV_k$.
5. If needed, reconstruct with $\widehat P=\mathbf{1}\mu^\top+ZV_k^\top$.

For held-out observations $P_{\text{new}}$, use the **training** reference point and axes:

$$Z_{\text{new}}=(P_{\text{new}}-\mathbf{1}\mu^\top)V_k.$$

Do not recompute a separate mean or rotate to a new basis for each test batch. That would move the coordinate system and make scores incomparable. Fitting preprocessing only on training data also avoids leaking held-out distributional information into the representation.

Feature units require a separate decision. Converting a measurement from meters to centimeters multiplies its numerical values by 100 and its variance by 10,000. Covariance PCA will respond to that change. Standardizing each feature by its training standard deviation gives each feature unit variance and leads to PCA on the correlation matrix. That can be appropriate when units are incomparable, but it is not an automatic improvement: sometimes a feature's larger measured variance is exactly the signal you want to preserve.

## 8. What a PCA plot can and cannot tell you

With word embeddings as rows, a two-dimensional PCA plot stores the coordinates

$$(v_1^\top x,\;v_2^\top x)$$

for each centered embedding $x$. Distances in the plot are distances between **projected** embeddings. Two distant dots differ along retained directions. Two neighboring dots may still be far apart along discarded directions.

Explained variance is therefore part of interpreting the plot, but even 90% does not certify that a visible cluster has semantic meaning. It says how much squared variation the axes retain, not whether the remaining variation contains the distinction you care about. The [word-vector lab]({{< relref "posts/ml/labs/2026-10-27-lab-2-1-how-word-vectors-learn-to-mean" >}}) provides the representation-learning context for that distinction.

A few other boundaries prevent common overreadings:

- **PCA is linear.** A curved manifold may need more components or a nonlinear method; rotating coordinates cannot straighten every geometry.
- **High variance need not mean high predictive value.** A low-variance direction can be decisive for a supervised target, while a dominant direction can encode an irrelevant nuisance factor.
- **Components are not selected features.** Each principal axis is generally a combination of many original features.
- **Uncorrelated is not independent.** Principal scores have diagonal sample covariance, but nonlinear dependence can remain. Whitening additionally rescales each retained score to unit variance; it still does not prove statistical independence.
- **Squared error is sensitive to outliers.** A few large residuals can influence the selected axes. That is a property of the objective, not an implementation defect.

## 9. Summary

- Centering chooses the cloud's mean as the reference point. Translation then leaves the PCA problem unchanged.
- For a fixed unit axis $v$, the optimal score is $v^\top x$ and the residual is orthogonal to $v$.
- Pythagoras splits total squared length into retained scores and reconstruction error. Maximizing score variance minimizes that error.
- Covariance eigenvectors and SVD right singular vectors give the same principal axes. Eigenvalues equal $\sigma_i^2/(n-1)$.
- A rank-$k$ representation stores $Z=XV_k$ and reconstructs with $ZV_k^\top+\mu$.
- Apply training means, scaling choices, and axes unchanged to new data. Units and standardization define the geometry in which “largest variance” is measured.
- PCA plots show projected geometry, not complete distances, semantic proof, statistical independence, or guaranteed downstream usefulness.

**Reasoning exercises:**

1. For the observation $(6,5)$, compute its centered vector and both principal scores. Verify that its first-component reconstruction is also $(6.5,4.5)$.
2. Why does translating every observation by the same vector leave the principal axes and scores unchanged?
3. One feature is multiplied by 10 while the other is unchanged. By what factor does its variance change, and why can the first principal axis rotate?
4. Using the four-point example, verify that the two-component reconstruction is exact for every observation. What are the two singular values of the one-component approximation's residual matrix?
5. Two observations have identical first principal scores but different second scores. Where do they appear in a one-component plot, and what differs in their original centered vectors?
6. Why can a direction with high classification performance have little effect on PCA's explained-variance ranking?

**Reading:** The [SVD note]({{< relref "posts/math/02-singular-value-decomposition" >}}) develops the matrix factorization and rank-$k$ error identity used here. For a comprehensive reference, see I. T. Jolliffe, *Principal Component Analysis*. The [scikit-learn PCA documentation](https://scikit-learn.org/stable/modules/decomposition.html#pca) covers practical solvers and whitening options.
