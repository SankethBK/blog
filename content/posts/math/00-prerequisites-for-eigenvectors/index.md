---
title: "Prerequisites for Eigen Vectors"
date: 2026-12-17
weight: 1
categories: ["math"]
tags: ["linear-algebra", "eigenvectors", "transformations"]
---

# Prerequisites for Eigen Vectors

## Matrices as Transformations

The most important mental shift here is to stop thinking of a matrix as a table of numbers and start thinking of it as a function that transforms space. This geometric intuition is also the foundation for understanding eigenvectors and eigenvalues.

### 1. A matrix is a transformation

Consider a vector in 2D space:

$$ \mathbf v=\begin{bmatrix}x\\y\end{bmatrix}$$

And a matrix:

$$ A=\begin{bmatrix}a&b\\c&d\end{bmatrix}$$

When you multiply them:

$$
A\mathbf v=
\begin{bmatrix}
ax+by\\
cx+dy
\end{bmatrix}
$$

You are essentially taking a point (x,y) and moving it to a new location (x',y'). 

But the interesting part is that the matrix defines where every possible point in the entire plane moves.

### 2. The four numbers define what happens to space

Recall the two standard basis vectors:

$$
\mathbf e_1=\begin{bmatrix}1\\0\end{bmatrix}
\qquad
\mathbf e_2=\begin{bmatrix}0\\1\end{bmatrix}
$$

These are the fundamental building blocks of 2D space.

Any vector can be expressed using them:

$$
\begin{bmatrix}3\\2\end{bmatrix}
=3\mathbf e_1+2\mathbf e_2
$$

Now apply a matrix:

$$ A=\begin{bmatrix}2&1\\0&3\end{bmatrix}$$

What happens to our basis vectors?

$$ A\mathbf e_1=\begin{bmatrix}2\\0\end{bmatrix}$$

$$ A\mathbf e_2=\begin{bmatrix}1\\3\end{bmatrix}$$

Notice something beautiful:

* The first column tells you where the x-axis unit vector lands.
* The second column tells you where the y-axis unit vector lands.

Once you know where these two basis vectors land, the transformation of every other vector is automatically determined.

$$
A\begin{bmatrix}3\\2\end{bmatrix}
=3\begin{bmatrix}2\\0\end{bmatrix}
+2\begin{bmatrix}1\\3\end{bmatrix}
=\begin{bmatrix}8\\6\end{bmatrix}
$$

This is why just four numbers are sufficient to describe the transformation of an infinite 2D plane.

### 3. Different matrices produce different geometric effects

#### Stretching

$$ A=\begin{bmatrix}2&0\\0&1\end{bmatrix}$$

Every x-coordinate doubles, while y remains unchanged.

$$ (x,y)\rightarrow(2x,y)$$

Imagine grabbing a sheet of graph paper and stretching it horizontally.

#### Rotation

$$ A=\begin{bmatrix}0&-1\\1&0\end{bmatrix}$$

$$ (x,y)\rightarrow(-y,x)$$

The entire plane rotates anticlockwise by 90°.

**Where does the `0.70` come from in a 45° rotation?**

On the unit circle, a point at angle $\theta$ has coordinates $(\cos\theta,\sin\theta)$. After a 45° anticlockwise turn, $\mathbf e_1$ moves from 0° to 45° and $\mathbf e_2$ moves from 90° to 135°. At both angles the coordinates have magnitude $1/\sqrt{2}\approx0.7071$, but the second vector points left, so its x-coordinate is negative. Put those two destinations in the columns:

$$
R=\frac{1}{\sqrt{2}}\begin{bmatrix}1&-1\\1&1\end{bmatrix}.
$$

Every vector is a linear combination of the two basis vectors. Keeping the same coefficients on the rotated basis turns the whole vector by 45°.

Try $M=\begin{bmatrix}0.70&-0.70\\0.70&0.70\end{bmatrix}$ in the [matrix visualizer](https://www.mysimulator.uk/math/matrix-transforms/). Both columns still point at the same angles as in $R$, but their lengths are $0.70\sqrt{2}\approx0.99$. So $M$ turns the plane by exactly 45° and also shrinks lengths by about 1%. The determinant is $0.98$, meaning areas shrink by 2%.

#### Shearing

$$ A=\begin{bmatrix}1&1\\0&1\end{bmatrix}$$

$$ (x,y)\rightarrow(x+y,y)$$

Imagine pushing the top of a rectangular deck of cards sideways while holding the bottom stationary.

#### Projection

$$ A=\begin{bmatrix}1&0\\0&0\end{bmatrix}$$

$$ (x,y)\rightarrow(x,0)$$

The entire 2D plane collapses onto a one-dimensional line.

## Coordinates as Instructions, Matrices as Transformations.

### Why does matrix multiplication mix coordinates?

Given a linear transformation,

$$
\begin{bmatrix}a&b\\c&d\end{bmatrix}
\begin{bmatrix}x\\y\end{bmatrix}
= \begin{bmatrix}ax+by\\cx+dy\end{bmatrix}
$$

I understand algebraically how the original point $(x,y)$ is transformed into $(ax+by,cx+dy)$.

However, in the standard basis, horizontal and vertical movements are independent. Why, then, does the transformed x-coordinate depend on the original y-coordinate, and vice versa?

It is saying the first value of transformed vector is ax + by, with our standard basis it was just ax because b was 0 (and a was 1), but as soon as its non 0, both x and y of vector are contributing to its first value i.e..,  ax + by. This is making me bit uncomfortable, because what does it mean both x and y are involved in both values? 

like i see the formula, i know its moving the points (x,y) to (ax + by, cx + dy) but how to understand it untuitively

**What is the geometric intuition behind both input coordinates contributing to each output coordinate? How can we understand this through the transformation of basis vectors rather than merely accepting the algebraic formula?**

The source of your discomfort, I think, is that you’re still viewing x and y as two independent properties of a point. Why should changing its vertical position affect its horizontal position?

The key is to think of coordinates as instructions for constructing a vector, rather than just properties of a point.

### 1. Coordinates are instructions

Consider:

$$ \mathbf v=\begin{bmatrix}3\\2\end{bmatrix}$$

Instead of thinking of this as a point at (3,2), think of it as two instructions:

- Walk 3 units along $\mathbf i$.
- Walk 2 units along $\mathbf j$.

```
 y
 ↑
 │              ● (3,2)
 │              ↑
 │              │ 2j
 │              │
 O──────────────●────→ x
        3i
```

Mathematically:

$$
\mathbf v=
3\begin{bmatrix}1\\0\end{bmatrix}
+2\begin{bmatrix}0\\1\end{bmatrix}
$$

In our standard basis, walking along \mathbf j does not affect your horizontal position at all.

But that is merely a property of our chosen basis. It is not a fundamental restriction of vectors.

### 2. What if walking along j also moves you horizontally?

Imagine a transformation that leaves \mathbf i unchanged but tilts \mathbf j diagonally.

$$ A=\begin{bmatrix}1&1\\0&1\end{bmatrix}$$

Our transformed basis vectors are:

$$
\mathbf i'=\begin{bmatrix}1\\0\end{bmatrix}
\qquad
\mathbf j'=\begin{bmatrix}1\\1\end{bmatrix}
$$

```
Original basis:       Transformed basis:

     j                       j'
     ↑                      ↗
     │                     /
     │                    /
     O────→ i             O────→ i'
```

Now follow exactly the same instructions as before:

- Walk 3 units of $\mathbf i'$.
- Walk 2 units of $\mathbf j'$.

```
 y
 ↑
 │                       ● (5,2)
 │                     ↗
 │                   /  2j'
 │                 /
 O───────────────●──────────→ x
        3i'
```

Notice what happened.

When you walked along $\mathbf j'$, you moved both horizontally and vertically.

Your final horizontal position consists of:

$$
\underbrace{3}_{\text{from walking along }i'}
+
\underbrace{2}_{\text{from walking along }j'}
=5
$$

Your final vertical position is:

0+2=2

Therefore:

$$
A\begin{bmatrix}3\\2\end{bmatrix}
=\begin{bmatrix}5\\2\end{bmatrix}
$$

The original y-coordinate contributes to the new x-coordinate because the transformed y-basis vector itself has a horizontal component.

There is nothing more mysterious happening than that.

### 3. Now look at the general formula again

$$ A=\begin{bmatrix}a&b\\c&d\end{bmatrix}$$

The transformed basis vectors are:

$$
\mathbf i'=\begin{bmatrix}a\\c\end{bmatrix}
\qquad
\mathbf j'=\begin{bmatrix}b\\d\end{bmatrix}
$$

| Entry | Geometric meaning |
| --- | --- |
| $a$ | Horizontal movement per unit of $\mathbf i'$ |
| $c$ | Vertical movement per unit of $\mathbf i'$ |
| $b$ | Horizontal movement per unit of $\mathbf j'$ |
| $d$ | Vertical movement per unit of $\mathbf j'$ |

Now construct any transformed vector:

$$
\begin{aligned}
A\mathbf v
&=x\mathbf i'+y\mathbf j' \\
&=x\begin{bmatrix}a\\c\end{bmatrix}
  +y\begin{bmatrix}b\\d\end{bmatrix} \\
&=\begin{bmatrix}ax\\cx\end{bmatrix}
  +\begin{bmatrix}by\\dy\end{bmatrix} \\
&=\begin{bmatrix}
ax+by\\
cx+dy
\end{bmatrix}
\end{aligned}
$$

Read the first row as:

$$
\underbrace{ax}_{\text{horizontal contribution from }i'}
+
\underbrace{by}_{\text{horizontal contribution from }j'}
$$

And the second row as:

$$
\underbrace{cx}_{\text{vertical contribution from }i'}
+
\underbrace{dy}_{\text{vertical contribution from }j'}
$$

We are simply adding up the horizontal and vertical components of two arrows.

### 4. Connecting this back to neural networks

You have actually encountered this mathematical operation many times while studying neural networks.

Consider a linear layer without bias:

$$ \mathbf z=W\mathbf x$$

Each output coordinate is a weighted combination of the input coordinates.

$$ z_1=w_{11}x_1+w_{12}x_2$$

$$ z_2=w_{21}x_1+w_{22}x_2$$


Algebraically, we call this feature mixing.

Geometrically, it is precisely the transformation of space we have been discussing. Each input coordinate contributes to the output along the direction specified by its corresponding column in W.

These aren’t two different mathematical operations. They are two perspectives on the same operation.

## The determinant — how a matrix transformation scales area.

### 1. What does a determinant actually measure?

You already understand that the columns of a matrix describe where the basis vectors land.

Consider:

$$ A=\begin{bmatrix}3&0\\0&2\end{bmatrix}$$

This transformation stretches the x-axis by 3 and the y-axis by 2.

Before transformation:

```
    (0,1)────(1,1)
      │        │
      │ Area=1 │
      │        │
    (0,0)────(1,0)
```

After transformation:

```
    (0,2)──────────────(3,2)
      │                  │
      │     Area = 6     │
      │                  │
    (0,0)──────────────(3,0)
```

The area of the unit square has increased from 1 to 6.

And the determinant is:

$$ \det(A)=3\times2-0\times0=6$$

**The absolute value of the determinant is the factor by which a transformation scales area.**

This applies to any shape in 2D space, not just the unit square. In 3D, it represents volume scaling instead.

The sign of the determinant tells us whether the orientation of space has been reversed.

This is also why, in your previous rotation simulation, we expected the determinant to be 1. Rotating space shouldn’t change its area.

### 2. What does a determinant of zero mean?

This is the most important part for understanding eigenvalues.

Consider:

$$ B=\begin{bmatrix}2&4\\1&2\end{bmatrix}$$

Its determinant is:

$$ \det(B)=2\times2-4\times1=0$$

**But what does that mean geometrically?**

Look at where the basis vectors land:

$$ B\mathbf i=\begin{bmatrix}2\\1\end{bmatrix}$$

$$ B\mathbf j=\begin{bmatrix}4\\2\end{bmatrix}$$

Notice that the second transformed basis vector is simply twice the first.

Both now lie on the same line!

```
Before:                  After:

    j                    y
    ↑                    ↑
    │                    │       ↗ j'
    │                    │    ↗
    O────→ i             │ ↗ i'
                         O──────────→ x
```

Previously, the two basis vectors could span an entire plane. Now they can only span a line.

**The entire 2D space has collapsed into one dimension.**

A square becomes a line segment. Its area becomes zero. That’s the geometric meaning of a zero determinant.

### 3. The surprising consequence of collapsing space

If a transformation collapses 2D space into a line, there must be some nonzero vectors that get transformed into the origin.

Take our previous matrix:

$$ B=\begin{bmatrix}2&4\\1&2\end{bmatrix}$$

Apply it to the vector:

$$ \mathbf v=\begin{bmatrix}2\\-1\end{bmatrix}$$

We get:

$$ B\mathbf v=
\begin{bmatrix}
2(2)+4(-1)\\
1(2)+2(-1)
\end{bmatrix}$$

$$ =\begin{bmatrix}0\\0\end{bmatrix}$$

Think about what happened in terms of basis vectors:

$$ 2\begin{bmatrix}2\\1\end{bmatrix}
-\begin{bmatrix}4\\2\end{bmatrix}
=\begin{bmatrix}0\\0\end{bmatrix}$$

The transformed vectors perfectly cancel each other out.

The collection of all vectors that get mapped to zero is called the **null space** of the matrix.

For a square matrix, we have this incredibly useful relationship:

$$ \boxed{
\det(B)=0
\iff
B\mathbf v=0
\text{ for some }\mathbf v\neq0
}$$

In plain English:

> A square matrix has a zero determinant if and only if there is at least one nonzero vector that it transforms into the origin.

Remember this relationship. It’s the missing piece in the eigenvalue puzzle.

The conclusion so far here is two statements

- A matrix has determinant 0 means, its collapsing the 2D space into 1D line, it means there has to exist a non-zero vector which collpase into a point on origin.
- The inverse holds as well: if a transformation collapses any vector in its space to origin, then it has to have det = 0. 

Suppose we don’t know anything about the determinant of a matrix, but we discover a nonzero vector:

$$ \mathbf v=\begin{bmatrix}x\\y\end{bmatrix}$$

such that:

$$ A\mathbf v=0$$

Using our basis vector intuition:

$$ x\mathbf i'+y\mathbf j'=0$$

Rearranging:

$$ x\mathbf i'=-y\mathbf j'$$

Assuming x\neq0:

$$ \mathbf i'=-\frac{y}{x}\mathbf j'$$

Look at what we have just discovered!

One transformed basis vector is a scalar multiple of the other.

They must lie along the same line.

If x=0, then $y\neq0$, which means $\mathbf j'$ itself must be zero. Either way, the transformed basis vectors cannot span a 2D plane.

Consequently, the transformed unit square has zero area.

Therefore:

$$ \boxed{\det(A)=0}$$

### 4. Now return to the eigenvector equation

We already know:

$$ A\mathbf v=\lambda\mathbf v$$

This means that transforming a particular vector using matrix A has the same effect as simply scaling that vector by $\lambda$.

But we don’t know either $\lambda$ or $\mathbf v$.

How do we find them?

First, rearrange the equation:

$$ A\mathbf v-\lambda\mathbf v=0$$

We can introduce the identity matrix because:

$$ I\mathbf v=\mathbf v$$

Therefore:

$$ A\mathbf v-\lambda I\mathbf v=0$$

Factor out the vector:

$$ \boxed{(A-\lambda I)\mathbf v=0}$$

Look carefully at what we have done.

We have constructed an entirely new transformation:

$$ B=A-\lambda I$$

And we are asking whether this transformation sends some nonzero vector to the origin.

That’s exactly the determinant-zero condition we just learned!

Therefore:

$$ \boxed{\det(A-\lambda I)=0}$$

That’s where the eigenvalue formula comes from.

### 5. What are we actually doing geometrically?

Consider the matrix from our earlier discussion:

$$ A=\begin{bmatrix}2&1\\1&2\end{bmatrix}$$

We know that:

$$ A\begin{bmatrix}1\\1\end{bmatrix}
=3\begin{bmatrix}1\\1\end{bmatrix}$$

But imagine we didn’t know that eigenvalue was 3.

We construct a new matrix by subtracting an unknown scaling transformation:

$$
A-\lambda I=
\begin{bmatrix}
2-\lambda&1\\
1&2-\lambda
\end{bmatrix}
$$

Think of $\lambda$ as a slider, just like the sliders in your matrix simulator.

As we move the slider, we continuously change this new transformation.

| $\lambda$ | $\det(A-\lambda I)$ | Space collapses? |
| --- | ---: | --- |
| $0$ | $3$ | No |
| $0.5$ | $1.25$ | No |
| $1$ | $0$ | Yes |
| $2$ | $-1$ | No |
| $3$ | $0$ | Yes |
| $4$ | $3$ | No |

(We can notice there are 2 values of $\lambda$ for which $\det(A)$ is 0. This is certainly possible as its a quadratic equation. But there can be other cases where roots may be equal or complex, we'll explore them later).

Whenever the determinant becomes zero, we have discovered an eigenvalue.

Let’s examine what happens when \lambda=3:

$$
A-3I=
\begin{bmatrix}-1&1\\1&-1\end{bmatrix}
$$

Apply this new matrix to (1,1):

$$
\begin{bmatrix}-1&1\\1&-1\end{bmatrix}
\begin{bmatrix}1\\1\end{bmatrix}
=\begin{bmatrix}0\\0\end{bmatrix}
$$

Why does it collapse this vector?

Because the original transformation stretches it by exactly 3, and we are subtracting exactly that amount.

$$
\underbrace{A\mathbf v}_{\text{original transformation}}-\underbrace{3I\mathbf v}_{\text{uniform scaling}}=0
$$

The two transformations perfectly cancel each other along the eigenvector.

## Different Cases of Eigen Values

A 2×2 matrix can have two distinct real eigenvalues, one repeated real eigenvalue, or two complex eigenvalues. Each possibility tells us something about the geometry of the transformation.

### 1. Two distinct real eigenvalues

Consider our familiar matrix:

$$ A=\begin{bmatrix}2&1\\1&2\end{bmatrix}$$

Its eigenvalues and corresponding eigenvectors are:

$$ \lambda_1=3,\qquad
\mathbf v_1=\begin{bmatrix}1\\1\end{bmatrix}$$

$$ \lambda_2=1,\qquad
\mathbf v_2=\begin{bmatrix}1\\-1\end{bmatrix}$$

Geometrically, this means the transformation has two independent directions along which it performs pure scaling.

```
               y
               ↑
     v₂        │        v₁
        ↖      │      ↗
          \    │    /
            \  │  /
 ──────────────O──────────────→ x
            /  │  \
          /    │    \
```

Every other vector generally changes its direction, but vectors along these two special lines remain on their respective lines.

Now comes the interesting part.

Since these two eigenvectors are linearly independent, they can themselves form a basis for the entire 2D space.

Any arbitrary vector can be written as:

$$ \mathbf v=\alpha\mathbf v_1+\beta\mathbf v_2$$

Applying the transformation:

$$ 
A\mathbf v
=\alpha A\mathbf v_1+\beta A\mathbf v_2
=\alpha\lambda_1\mathbf v_1+
\beta\lambda_2\mathbf v_2
$$

In our example:

$$ A\mathbf v=3\alpha\mathbf v_1+\beta\mathbf v_2$$

Remember your earlier question about why matrix multiplication mixes coordinates?

If we choose the eigenvectors as our basis, that coordinate mixing disappears entirely.

The seemingly complicated transformation:

$$ A=\begin{bmatrix}2&1\\1&2\end{bmatrix}$$

can be represented in the eigenvector basis as:

$$ D=\begin{bmatrix}3&0\\0&1\end{bmatrix}$$

Having two distinct real eigenvalues guarantees that we can find such a basis in 2D.

This is the geometric significance of diagonalization (this is the next topic).

### 2. One repeated real eigenvalue

There are two geometrically very different possibilities here.

#### Case A: Every direction is an eigenvector direction

Consider:

$$ A=\begin{bmatrix}2&0\\0&2\end{bmatrix}$$

The characteristic equation is:

$(2-\lambda)^2=0$

Both roots are 2.

But geometrically, the entire space is uniformly stretched by a factor of 2.

$A\mathbf v=2\mathbf v$

This holds for every vector.

There are infinitely many eigenvector directions, even though there is only one distinct eigenvalue.

#### Case B: Only one eigenvector direction exists

Consider a shear transformation:

$$ A=\begin{bmatrix}1&1\\0&1\end{bmatrix}$$

$$ (x,y)\rightarrow(x+y,y)$$

```
Before:                 After:

    ┌──────┐                 ╱──────╱
    │      │                ╱      ╱
    │      │               ╱      ╱
    └──────┘              ╱──────╱
```
Its characteristic equation is:

$$ (1-\lambda)^2=0$$

Both roots are 1.

However, only vectors along the horizontal axis retain their direction.

$$ A\begin{bmatrix}x\\0\end{bmatrix}
=\begin{bmatrix}x\\0\end{bmatrix}$$

Every other vector changes direction.

Here, we cannot construct an entire 2D basis using eigenvectors because we have only one independent eigenvector direction.

Consequently, this matrix cannot be diagonalized.

A repeated eigenvalue does not necessarily mean we have multiple independent eigenvectors.

### 3. No real eigenvalues

Remember the 90° rotation matrix we studied?

$$ A=\begin{bmatrix}0&-1\\1&0\end{bmatrix}$$

Its characteristic equation is:

$$ \det\begin{bmatrix}-\lambda&-1\\1&-\lambda\end{bmatrix}=0$$

$$ \lambda^2+1=0$$

$$ \lambda=\pm i$$

There are no real eigenvalues.

But even without doing any algebra, you could have predicted this geometrically.

Every nonzero vector gets rotated by 90°. There is no direction in the real 2D plane that remains on its original line.

Therefore, no real eigenvectors exist.

The complex eigenvalues have their own mathematical significance, but we don’t need to explore that yet.

The two important things so far are
> Eigen values means 2 things
> 1. For a transformation and vector given (vector already has to be eigenvector) then we can find eigen value which is the scaling factor
> 2. The scaling factor is not a random number, it also means it we subtract it from upper diagonal of transformation - that transformation becomes a collapsing into 1D kind of transformation and eigen vector collapses to origin

## Finding Eigen Vectors

Till now we had both transofrmation and both eigen vector handed to us, but is it possible eigen vector/s given only transformation?

Yes! In fact, this is the usual problem we solve in linear algebra. We are given only a transformation matrix A, and we need to discover both its eigenvalues and eigenvectors.

### 1. Start with just a transformation

Suppose we are given:

$$ A=\begin{bmatrix}3&1\\2&2\end{bmatrix}$$

We know nothing about its eigenvectors or eigenvalues.

However, from our earlier discussion, we know that:

$$ (A-\lambda I)\mathbf v=0$$

For a nonzero vector \mathbf v to collapse to the origin, we require:

$$ \det(A-\lambda I)=0$$

Notice something important: this equation doesn’t contain the eigenvector anymore!

We can discover the eigenvalues without knowing the eigenvectors.

### 2. Find the eigenvalues

Subtract an unknown scaling factor from the main diagonal:

$$
A-\lambda I=
\begin{bmatrix}
3-\lambda&1\\
2&2-\lambda
\end{bmatrix}
$$

Set the determinant to zero:

$$ (3-\lambda)(2-\lambda)-2=0$$

Expanding:

$$\lambda^2-5\lambda+4=0$$

$$ (\lambda-4)(\lambda-1)=0$$

Therefore:

$$ \boxed{\lambda_1=4,\qquad\lambda_2=1}$$

We have discovered two scaling factors that cause dimensional collapse when subtracted from the original transformation.

But we still don’t know which directions collapse.

### 3. Find the first eigenvector

Take our first eigenvalue:

$$ \lambda_1=4$$

Construct the collapsing transformation:

$$
A-4I=
\begin{bmatrix}
-1&1\\
2&-2
\end{bmatrix}
$$

We know its determinant is zero.

Now we simply ask:

Which nonzero vectors does this transformation send to the origin?

Let our unknown vector be:

$$ \mathbf v=\begin{bmatrix}x\\y\end{bmatrix}$$

Then:

$$
\begin{bmatrix}
-1&1\\
2&-2
\end{bmatrix}
\begin{bmatrix}x\\y\end{bmatrix}=
\begin{bmatrix}0\\0\end{bmatrix}
$$

This gives us two equations:

$$ -x+y=0$$

$$ 2x-2y=0$$

Interestingly, both equations say exactly the same thing:

$$ x=y$$

So we can choose:

$$ \boxed{\mathbf v_1=\begin{bmatrix}1\\1\end{bmatrix}}$$

We have discovered our first eigenvector!

Notice that we didn’t discover a unique vector. We discovered an entire direction:

$$
\mathbf v_1=
t\begin{bmatrix}1\\1\end{bmatrix},
\qquad t\neq0
$$

Every nonzero vector along this line is an eigenvector with eigenvalue 4.

### 4. Find the second eigenvector

Now repeat the process with $\lambda_2=1$:

$$
A-I=
\begin{bmatrix}
2&1\\
2&1
\end{bmatrix}
$$

Find which vectors collapse to the origin:

$$
\begin{bmatrix}
2&1\\
2&1
\end{bmatrix}
\begin{bmatrix}x\\y\end{bmatrix}=
\begin{bmatrix}0\\0\end{bmatrix}
$$

Both rows give us:

$2x+y=0$

Therefore:

$y=-2x$

Choosing $x=1$:

$$ \boxed{\mathbf v_2=\begin{bmatrix}1\\-2\end{bmatrix}}$$

We have discovered our second eigenvector direction.

These are the two directions we discovered purely from the transformation matrix: