---
title: "Jacobians — how does a derivative travel through a network?"
date: 2026-12-10
weight: 5
categories: ["math"]
tags: ["calculus", "jacobians", "backpropagation", "automatic-differentiation"]
---

The [least-squares note]({{< relref "posts/math/04-least-squares" >}}) differentiated one scalar loss with respect to one coefficient vector. A neural network composes many transformations, often with millions of inputs and internal activations. Writing every derivative as one enormous matrix would be accurate in principle and unnecessarily expensive in practice.

The Jacobian organizes local derivatives. Backpropagation then avoids storing the whole Jacobian by multiplying with it in a particular direction.

## 1. Describe a small composite transformation

Use one input $x\in\mathbb R^2$ and the fixed matrix

$$W=\begin{bmatrix}1&1\\0&2\end{bmatrix}.$$

Define

$$h=Wx,\qquad f(x)=h\odot h,$$

where $\odot$ squares each coordinate independently. The map has two inputs and two outputs:

$$f(x)=\begin{bmatrix}(x_1+x_2)^2\\4x_2^2\end{bmatrix}.$$

At $x=(2,1)^\top$,

$$h=\begin{bmatrix}3\\2\end{bmatrix},
\qquad
f(x)=\begin{bmatrix}9\\4\end{bmatrix}.$$

If either input moves slightly, both the direction and size of the output change can matter. A scalar derivative is no longer enough.

## 2. Arrange every local derivative in a Jacobian

For a differentiable map $f:\mathbb R^n\to\mathbb R^m$, its **Jacobian** is the $m\times n$ matrix

$$
J_f(x)=
\begin{bmatrix}
\frac{\partial f_1}{\partial x_1}&\cdots&\frac{\partial f_1}{\partial x_n}\\
\vdots&\ddots&\vdots\\
\frac{\partial f_m}{\partial x_1}&\cdots&\frac{\partial f_m}{\partial x_n}
\end{bmatrix}.
$$

Rows correspond to outputs and columns to inputs. The first-order approximation is

$$f(x+\delta)\approx f(x)+J_f(x)\delta.$$

Thus $J_f(x)\delta$ predicts the output movement for a small input displacement $\delta$. This is a local linear approximation, not an exact formula for an arbitrarily large step.

For our map, direct differentiation gives

$$
J_f(x)=
\begin{bmatrix}
2(x_1+x_2)&2(x_1+x_2)\\
0&8x_2
\end{bmatrix},
$$

so at $(2,1)^\top$,

$$J_f=\begin{bmatrix}6&6\\0&8\end{bmatrix}.$$

A small displacement $(\delta_1,0)^\top$ changes the first output by approximately $6\delta_1$ and leaves the second unchanged to first order. A displacement $(0,\delta_2)^\top$ changes the outputs by approximately $(6\delta_2,8\delta_2)^\top$.

## 3. Multiply local Jacobians in forward order

Our transformation is $f=g\circ h$, where $h(x)=Wx$ and $g(h)=h\odot h$. Their local Jacobians are

$$J_h(x)=W,\qquad J_g(h)=\operatorname{diag}(2h).$$

The multivariable **chain rule** says

$$J_f(x)=J_g(h)J_h(x).$$

The shapes compose correctly: $(2\times2)(2\times2)$. In general, if $x$ feeds $h$ and $h$ feeds $y$, then output-input derivatives are obtained by multiplying the local Jacobian of the later operation on the left.

For our numbers,

$$
J_f(x)=
\begin{bmatrix}6&0\\0&4\end{bmatrix}
\begin{bmatrix}1&1\\0&2\end{bmatrix}
=\begin{bmatrix}6&6\\0&8\end{bmatrix},
$$

matching direct differentiation. The mechanism is no more mysterious than composing linear approximations: first approximate the input-to-hidden movement, then approximate how that hidden movement changes the output.

```text
forward values             x ──────→ h = Wx ──────→ f = h ⊙ h

local linear maps          δx ──W──→ δh ──diag(2h)──→ δf

combined Jacobian                    Jf = diag(2h) W
```

## 4. Reverse the multiplication for a scalar loss

Suppose the final loss sums the two outputs:

$$L=f_1+f_2=\mathbf 1^\top f.$$

Its gradient with respect to the outputs is $\nabla_fL=\mathbf 1$. The input gradient is

$$\nabla_xL=J_f(x)^\top\mathbf 1.$$

Substituting the chain rule,

$$\nabla_xL=J_h(x)^\top J_g(h)^\top\mathbf 1.$$

Although forward Jacobians multiply from left to right, reverse-mode automatic differentiation starts with the loss's upstream derivative and applies transposed local Jacobians from right to left:

$$
\mathbf 1
\xrightarrow{J_g^\top}
\begin{bmatrix}6\\4\end{bmatrix}
\xrightarrow{J_h^\top}
\begin{bmatrix}6\\14\end{bmatrix}.
$$

The result agrees with differentiating $L=(x_1+x_2)^2+4x_2^2$ directly.

More generally, for an upstream vector $v$, the product

$$J_f(x)^\top v$$

is a **vector–Jacobian product**, or VJP. It pulls an output-space derivative back to the inputs. If $v=(1,-2)^\top$, our VJP is

$$
\begin{bmatrix}6&0\\6&8\end{bmatrix}
\begin{bmatrix}1\\-2\end{bmatrix}
=\begin{bmatrix}6\\-10\end{bmatrix}.
$$

We did not need to form the combined Jacobian to compute it. We could apply $J_g^\top v$ and then $W^\top$ to the resulting vector. Backpropagation is the systematic application of these local VJPs through a computational graph.

## 5. Differentiate with respect to the weight matrix

The same scalar loss also depends on $W$. Since $L=h^\top h$ and $h=Wx$,

$$dL=2h^\top dh=2h^\top(dW)x.$$

Reading off the coefficient of $dW$ gives the outer-product gradient

$$\nabla_WL=2hx^\top.$$

At our point,

$$
\nabla_WL=2
\begin{bmatrix}3\\2\end{bmatrix}
\begin{bmatrix}2&1\end{bmatrix}
=\begin{bmatrix}12&6\\8&4\end{bmatrix}.
$$

Each entry says how the loss responds to one weight. Notice that a full derivative of a vector output with respect to a matrix would require additional axes. The VJP avoids turning that shape bookkeeping into a giant flattened Jacobian: it combines the upstream hidden derivative $2h$ directly with the saved input $x$.

This is why backpropagation implementations save selected forward intermediates. They are needed for local reverse rules such as $W^\top v$ and $vx^\top$. Recomputation or **activation checkpointing** trades additional forward work for less saved memory.

## 6. Check a directional derivative numerically

A useful implementation check compares a Jacobian-vector product with a centered finite difference:

$$J_f(x)d\approx\frac{f(x+\varepsilon d)-f(x-\varepsilon d)}{2\varepsilon}.$$

Here we deliberately ask for a forward directional derivative rather than a reverse VJP. Both use the same Jacobian, but they multiply from opposite sides.

```python
import numpy as np

W = np.array([[1., 1.], [0., 2.]])
x = np.array([2., 1.])
d = np.array([0.3, -0.7])

def f(value):
    return (W @ value) ** 2

h = W @ x
J = np.diag(2 * h) @ W
np.testing.assert_allclose(J, [[6., 6.], [0., 8.]])
np.testing.assert_allclose(J.T @ np.ones(2), [6., 14.])

epsilon = 1e-5
finite_difference = (f(x + epsilon * d) - f(x - epsilon * d)) / (2 * epsilon)
np.testing.assert_allclose(finite_difference, J @ d, rtol=1e-7, atol=1e-7)
```

Centered differences cancel the leading odd-order error terms, but very small $\varepsilon$ can amplify floating-point rounding. Agreement within a sensible tolerance is evidence for the checked point and direction, not a proof for every input.

## 7. Why reverse mode fits a scalar training loss

For $f:\mathbb R^n\to\mathbb R^m$, storing the full Jacobian takes $mn$ entries. A square map with 2,048 inputs and outputs already has 4,194,304 entries, about 16 MiB in float32 for just one local Jacobian. Weight matrices introduce still larger derivative objects.

Two directional procedures avoid storing that whole matrix:

- A **Jacobian-vector product** $Jv$ propagates a tangent forward. It is especially useful when there are few input directions and many outputs.
- A **vector–Jacobian product** $J^\top v$ propagates a cotangent backward. It is especially useful when one scalar loss depends on many parameters.

Reverse mode is not automatically cheaper for every graph, shape, or derivative request. Its advantage for ordinary training comes from the many-parameters-to-one-loss shape and from reusing intermediate reverse derivatives across shared subgraphs.

## 8. Boundaries and summary

A Jacobian describes a differentiable local approximation. At a ReLU's kink, the ordinary derivative does not exist; software uses a defined one-sided convention away from or at the kink, but that convention does not create classical differentiability. Nonsmooth losses, discrete sampling, in-place operations, and custom automatic-differentiation rules each require their own care.

The main ideas are:

- The Jacobian has one row per output and one column per input.
- The chain rule multiplies local Jacobians so that intermediate dimensions cancel.
- A VJP applies transposed local Jacobians in reverse order; backpropagation computes these products without assembling the full network Jacobian.
- Gradients with respect to weights can be outer products of upstream derivatives and saved inputs.
- Finite differences provide a local numerical check, with truncation and rounding errors to control.
- Reverse mode fits scalar-loss training because of the graph's shape, not because reversing arrows is inherently magical.

The next question is which scalar loss we are differentiating. Entropy, cross-entropy, and KL divergence explain the probabilistic objective behind next-token prediction.

**Reasoning exercises:**

1. For our map, compute $J_f(1,0)$ directly and through the chain rule.
2. Why is $J_g(h)J_h(x)$ defined while $J_h(x)J_g(h)$ need not have compatible shapes in general?
3. Using $L=f_1+f_2$, compute $\nabla_xL$ and $\nabla_WL$ at $x=(1,0)^\top$.
4. If $f:\mathbb R^{100}\to\mathbb R^{10}$, what are the shapes of $J$, a forward tangent $v$, and the reverse cotangent $u$ in $Jv$ and $J^\top u$?
5. Why does a finite-difference gradient check not establish that a training implementation has the correct data ordering or loss mask?

**Reading:** The [matrix-calculus notes](https://www.math.uwaterloo.ca/~hwolkowi/matrixcookbook.pdf) collected in *The Matrix Cookbook* provide identities for scalar, vector, and matrix derivatives. For the programming model, the [PyTorch automatic-differentiation tutorial](https://docs.pytorch.org/tutorials/beginner/blitz/autograd_tutorial.html) connects computational graphs and vector–Jacobian products to executable code.
