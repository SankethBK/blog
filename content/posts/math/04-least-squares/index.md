---
title: "Least squares — what if no line passes through every point?"
date: 2026-12-10
weight: 4
categories: ["math"]
tags: ["linear-algebra", "least-squares", "regression", "svd"]
---

The [PCA note]({{< relref "posts/math/03-principal-component-analysis" >}}) projected points onto a line to compress their features. A different problem appears when each point also has a target: which line should we use to predict that target? Unless the observations are perfectly collinear, no candidate line passes through all of them.

Least squares chooses the coefficients whose predictions have the smallest sum of squared errors. Its central mechanism is another orthogonal projection: project the target vector onto the space of predictions the model can represent.

## 1. Fit three observations

Suppose we observe feature $x$ and target $y$ at three points:

$$(0,1),\qquad(1,2),\qquad(2,2).$$

For the affine prediction $\widehat y=b+mx$, stack the observations as

$$
X=\begin{bmatrix}1&0\\1&1\\1&2\end{bmatrix},
\qquad
\beta=\begin{bmatrix}b\\m\end{bmatrix},
\qquad
y=\begin{bmatrix}1\\2\\2\end{bmatrix}.
$$

The first column of $X$ multiplies the intercept and the second multiplies the slope. The model can produce only vectors in the **column space** of $X$:

$$
X\beta=b\begin{bmatrix}1\\1\\1\end{bmatrix}
+m\begin{bmatrix}0\\1\\2\end{bmatrix}.
$$

This is a plane through the origin in three-dimensional target space. Our observed $y$ does not lie in that plane. We therefore seek the plane point $p=X\beta$ nearest to $y$ under squared Euclidean distance:

$$\min_\beta\lVert y-X\beta\rVert^2.$$

The residual $r=y-X\beta$ measures what the model cannot represent with these coefficients.

## 2. Make the residual perpendicular to every prediction direction

At the closest point on a plane, the residual is perpendicular to the plane. Moving the coefficients along either column of $X$ must not reduce the distance any further. Thus

$$X^\top r=0,$$

or

$$X^\top(y-X\beta)=0.$$

This gives the **normal equations**

$$X^\top X\beta=X^\top y.$$

They do not say that $X\beta=y$; that exact equation has no solution here. They say that the residual has zero dot product with every column and therefore with every linear combination of the columns.

For our observations,

$$
X^\top X=\begin{bmatrix}3&3\\3&5\end{bmatrix},
\qquad
X^\top y=\begin{bmatrix}5\\6\end{bmatrix}.
$$

The two columns are independent, so $X^\top X$ is invertible and

$$
\beta=(X^\top X)^{-1}X^\top y
=\frac16\begin{bmatrix}5&-3\\-3&3\end{bmatrix}
\begin{bmatrix}5\\6\end{bmatrix}
=\begin{bmatrix}7/6\\1/2\end{bmatrix}.
$$

The fitted rule is consequently

$$\widehat y=\frac76+\frac12x.$$

Its predictions and residuals are

$$
X\beta=\begin{bmatrix}7/6\\5/3\\13/6\end{bmatrix},
\qquad
r=\begin{bmatrix}-1/6\\1/3\\-1/6\end{bmatrix}.
$$

Check the geometry rather than only the algebra:

$$r_1+r_2+r_3=0,\qquad 0r_1+1r_2+2r_3=0.$$

The residual is perpendicular to both prediction directions. Its squared length is

$$\lVert r\rVert^2=\frac1{36}+\frac19+\frac1{36}=\frac16.$$

This is the irreducible squared error for this model class, not a promise that a different feature or model could not do better.

```text
target space

y  observed targets
|\
| \
|  \ r = y − Xβ, perpendicular to the prediction plane
|   \
|    p = Xβ, closest representable prediction
|
+---- column space of X: every possible (b + mx₀, b + mx₁, b + mx₂)
```

## 3. Derive the same answer with calculus

Expand the objective:

$$
\begin{aligned}
L(\beta)
&=(y-X\beta)^\top(y-X\beta)\\
&=y^\top y-2\beta^\top X^\top y+\beta^\top X^\top X\beta.
\end{aligned}
$$

Its gradient with respect to $\beta$ is

$$\nabla_\beta L=-2X^\top y+2X^\top X\beta.$$

Setting the gradient to zero gives the same normal equations. When $X^\top X$ is positive definite, $L$ is strictly convex, so this stationary point is the unique global minimum. Positive definiteness here is equivalent to $X$ having independent columns: if $Xv\ne0$ for every nonzero $v$, then

$$v^\top X^\top Xv=\lVert Xv\rVert^2>0.$$

If the columns are dependent, infinitely many coefficient vectors can produce the same predictions. The projection $X\beta$ is still unique, but the coefficients are not. This distinction matters when features are duplicated or perfectly collinear.

## 4. Read the solution through SVD

The expression $(X^\top X)^{-1}X^\top$ is a **pseudoinverse** of $X$ in the independent-column case. SVD defines the pseudoinverse more generally. If the reduced SVD is

$$X=U\Sigma V^\top,$$

then

$$X^+=V\Sigma^+U^\top,\qquad \beta=X^+y.$$

Here $\Sigma^+$ reciprocates each nonzero singular value and transposes the shape; zero singular values remain zero. In the full-rank case this gives the ordinary least-squares solution. In the rank-deficient case it selects the minimum-norm coefficient vector among all minimizers.

This also exposes the numerical issue. The singular values of $X^\top X$ are the squares of the singular values of $X$. Forming the normal equations therefore squares the condition number and can amplify sensitivity to rounding and measurement error. For a small exact calculation, solving the two-by-two system is transparent. For a large numerical problem, QR factorization or SVD is generally preferable to explicitly forming $(X^\top X)^{-1}$.

```python
import numpy as np

X = np.array([[1., 0.], [1., 1.], [1., 2.]])
y = np.array([1., 2., 2.])
beta, residuals, rank, singular_values = np.linalg.lstsq(X, y, rcond=None)
r = y - X @ beta
np.testing.assert_allclose(beta, [7 / 6, 1 / 2])
np.testing.assert_allclose(X.T @ r, 0, atol=1e-12)
np.testing.assert_allclose(r @ r, 1 / 6)
```

The library uses a numerically suitable factorization rather than evaluating our explicit inverse. The assertion about $X^\top r$ tests the defining geometric property.

## 5. Add a penalty without confusing objectives

An ill-conditioned or overparameterized problem may benefit from a preference for smaller coefficients. **Ridge regression** changes the objective to

$$L_\lambda(\beta)=\lVert y-X\beta\rVert^2+\lambda\lVert\beta\rVert^2,$$

with $\lambda\ge0$. Its stationary equation is

$$(X^\top X+\lambda I)\beta=X^\top y.$$

The penalty changes both the solution and its geometry: the residual need no longer be perpendicular to the column space because we are no longer minimizing residual length alone. It can also make the coefficient system invertible when the original columns are dependent.

In practice, intercepts are often left unpenalized by centering the features and targets first. That convention should be stated rather than hidden in the formula.

Ridge also helps clarify a later optimizer distinction. Its gradient adds $2\lambda\beta$ to the gradient of the fitting loss. **Decoupled weight decay**, as used by AdamW, applies a separate shrinkage update rather than adding ordinary L2 gradient terms. These can differ when the optimizer rescales coordinates or matrices. They are related regularization mechanisms, not universally identical updates. The [AdamW note]({{< relref "posts/ml/2026-11-24-9-adamw" >}}) examines that distinction directly.

## 6. What least squares does not establish

- **A small training residual is not causal evidence.** The projection describes association under the chosen features and data.
- **Squared error is a modeling choice.** It weights large residuals heavily and can be sensitive to outliers.
- **More features need not improve held-out predictions.** They enlarge the representable prediction space and can increase variance.
- **The linear model need not be linear in the original feature.** A column containing $x^2$ still gives a linear problem in its coefficients.
- **Independent columns identify coefficients, not correctness.** They guarantee a unique minimizer for this dataset, not an accurate model of new data.

The next mathematical question is how derivatives move through compositions of transformations. That leads from one least-squares gradient to Jacobians, chain rules, and the vector–Jacobian products used in backpropagation.

## 7. Summary

- Least squares chooses predictions in $X$'s column space that minimize $\lVert y-X\beta\rVert^2$.
- The optimal residual is orthogonal to every column, giving $X^\top X\beta=X^\top y$.
- Independent columns make the coefficient solution unique; dependent columns make coefficients non-identifiable even though the best projection remains defined.
- SVD supplies a general pseudoinverse and reveals why forming normal equations can worsen conditioning.
- Ridge changes the objective and stabilizes the solution; it is not identical to decoupled weight decay in every optimizer.
- Projection and stationarity solve this optimization problem, but neither establishes causality or generalization.

**Reasoning exercises:**

1. Compute the prediction at $x=1.5$ for our fitted line. Why is it not obtained by interpolating the residual?
2. If every target is multiplied by three, what happens to $\beta$ and the residual?
3. Add a second feature column equal to $2x$. Why can no unique pair of slope coefficients be recovered?
4. Show that any other coefficient vector $\beta+d$ has squared error $\lVert r\rVert^2+\lVert Xd\rVert^2$ when $r$ satisfies the normal equations.
5. Why does ridge generally destroy the exact identity $X^\top r=0$ for its fitted residual?

**Reading:** Gilbert Strang's [linear-algebra resources](https://math.mit.edu/~gs/linearalgebra/) develop projections, least squares, and pseudoinverses. The [`numpy.linalg.lstsq` documentation](https://numpy.org/doc/stable/reference/generated/numpy.linalg.lstsq.html) describes the numerical driver and its rank and singular-value outputs.
