---
title: "From SGD to Adam: How Does an Optimizer Turn Gradients into Steps?"
date: 2026-11-24T00:01:30+05:30
description: "Start with one SGD update, then build momentum, Nesterov, RMSprop, AdaGrad, and Adam from the information each rule uses."
categories: ["ml"]
tags: ["ml", "training", "optimization", "gradients", "sgd", "adam"]
---

# From SGD to Adam: How Does an Optimizer Turn Gradients into Steps?

In the [language-model training note]({{< relref "posts/ml/2026-09-20-3-training-a-language-model-end-to-end.markdown" >}}), we computed a loss and backpropagated a gradient to every parameter. The [PagedAttention note]({{< relref "posts/ml/2026-11-24-8-paged-attention.markdown" >}}) ended the inference detour by asking what happens when we start changing those parameters again.

Say backpropagation returns $+4$ for one weight. Should we subtract $4$ from it? What if the next batch returns $-1$? The gradient tells us the local slope. The **optimizer** is the rule that turns that slope, and any history it has saved, into a change to the weight.

~~~text
current weights + batch
         ↓
  forward pass → loss → backpropagation → gradient
                                              ↓
                       learning rate → optimizer ← saved history, if any
                                              ↓
                                         next weights
~~~

## 1. Why SGD counts as an optimizer

Take one weight $w$ and a toy loss $L(w)=\tfrac12 w^2$. At $w_0=4$, the loss is $8$ and the gradient is $g_1=L'(4)=4$. Gradient descent uses a learning rate $\eta>0$ to decide how far to move against the gradient.

$$w_t=w_{t-1}-\eta g_t$$

With $\eta=0.1$, the new weight is $4-0.1(4)=3.6$ and the new loss is $6.48$. **That update rule is already a gradient-based optimizer.** Backpropagation supplies $4$. The optimizer uses it to choose the actual change, $-0.4$. A large enough step can increase the loss even when its initial direction points downhill. With $\eta=3$, the same rule jumps to $-8$, where the loss is $32$.

In training, we usually have many examples. At step $t$, let $g_t$ be the derivative of the mean loss on the examples selected for that step, evaluated at $w_{t-1}$. The formula for updating the weight stays the same. What changes is where $g_t$ comes from.

| Examples used to compute one gradient | Name |
|---|---|
| The entire training set | Full-batch gradient descent |
| One randomly sampled example | Stochastic gradient descent in the original sense |
| A randomly sampled minibatch | Minibatch SGD, usually shortened to SGD in deep learning |

The word *stochastic* refers to sampling the data. At the same weight, two batches can give different slopes. If their gradients are $+4$ and $-1$, the full gradient for the union of those two equally sized batches would be $+1.5$ **at that same weight**. During a real SGD run the weight changes between batches, so consecutive gradients are evaluated at different points. Plain SGD uses only the current gradient for each update and keeps no gradient history.

## 2. Momentum remembers which way the gradients were pointing

Suppose two consecutive optimizer calls receive $g_1=+4$ and $g_2=-1$. We will feed this same hypothetical pair to several rules to isolate what each one does. It is an input to the calculation, independent of any training trajectory.

Give the optimizer one saved number, $u_t$, the exponentially weighted average of signed gradients. Start with $u_0=0$ and let $\beta\in[0,1)$ control how much of the previous average to retain.

$$u_t=\beta u_{t-1}+(1-\beta)g_t,\qquad w_t=w_{t-1}-\eta u_t$$

With $\beta=0.5$ and $\eta=0.1$:

| Step | Incoming gradient | Stored $u_t$ | Plain SGD change | Momentum change |
|---:|---:|---:|---:|---:|
| 1 | $+4$ | $0.5(0)+0.5(4)=2$ | $-0.4$ | $-0.2$ |
| 2 | $-1$ | $0.5(2)+0.5(-1)=0.5$ | $+0.1$ | $-0.05$ |

The second gradient pushes back, but the retained $+1$ in $u_2$ outweighs its contribution of $-0.5$. The weight still decreases. When gradients alternate, their signed contributions can cancel. When they keep the same sign, they reinforce each other in the buffer. A larger $\beta$ gives earlier gradients more influence. With $\beta=0$, the buffer is just $g_t$ and we recover plain SGD.

This is the moving-average convention for momentum. You may also see a buffer $b_t=\beta b_{t-1}+g_t$. Starting both at zero gives $u_t=(1-\beta)b_t$. Their step sizes match if the learning rate on $b_t$ is scaled by $1-\beta$.

Even a zero gradient can leave a nonzero step if the buffer still has history. That inertia can carry the weight past a minimum. Could we check the slope where the stored momentum is about to take us?

## 3. Nesterov checks the slope at the look-ahead point

For constant $\eta$, write the previous weight displacement as $d_{t-1}=w_{t-1}-w_{t-2}$. In the convention above, $d_{t-1}=-\eta u_{t-1}$. Both momentum rules carry forward the displacement $\beta d_{t-1}$. Ordinary momentum evaluates the gradient at the current weight. **Nesterov momentum** evaluates it after projecting the weight by that retained displacement.

~~~text
Ordinary momentum          Nesterov momentum
slope here                 slope here
    ↓                               ↓
current weight ───────→ look-ahead weight
                retained displacement
~~~

Let $L_t$ be the mean batch loss at step $t$. In this look-ahead form, compute

$$w_{\mathrm{look}}=w_{t-1}+\beta d_{t-1},\qquad
w_t=w_{\mathrm{look}}-\eta(1-\beta)L_t'(w_{\mathrm{look}}).$$

Return to $L(w)=\tfrac12w^2$. Suppose the current weight is $1$, the previous displacement was $-2$, and $\beta=0.75$, $\eta=1$. The retained displacement alone lands at $-0.5$. Ordinary momentum sees slope $+1$ at the current point and adds $-0.25$, ending at $-0.75$. Nesterov sees slope $-0.5$ at the look-ahead point and adds $+0.125$, ending at $-0.375$. It still crosses zero in this example, but the correction pulls back once the look-ahead point crosses the minimum.

## 4. RMSprop remembers the size of recent gradients

Momentum changes how we use gradient **signs** across time. A separate problem appears when different weights live on very different scales. Take $L(x,y)=\tfrac12(x^2+100y^2)$. At $(1,1)$ the gradient is $(1,100)$. Plain gradient descent with $\eta=0.015$ moves to $(0.985,-0.5)$ and then to $(0.970225,0.25)$. The $y$ coordinate keeps crossing zero while $x$ makes small progress.

**RMSprop** gives each coordinate its own scale estimate. For one coordinate, keep a running average $s_t$ of squared gradients, starting at $s_0=0$. Let $\rho\in[0,1)$ be its retention factor and $\epsilon>0$ a small constant to keep the denominator nonzero.

$$s_t=\rho s_{t-1}+(1-\rho)g_t^2,\qquad
w_t=w_{t-1}-\eta\frac{g_t}{\sqrt{s_t}+\epsilon}.$$

The square keeps large positive and negative gradients from canceling in the scale estimate. The square root brings that estimate back to gradient units. A coordinate with a large recent gradient scale gets a smaller multiplier $\eta/(\sqrt{s_t}+\epsilon)$. On the first step of the two-coordinate example, with $\rho=0.5$, the denominators differ by a factor of $100$ if we ignore $\epsilon$. Both coordinates then move by about $0.0212$ with the same $\eta=0.015$.

For our $+4,-1$ pair, $\rho=0.5$ gives $s_1=8$ and $s_2=4.5$. The second step uses $-1/\sqrt{4.5}$ as its scaled gradient when $\epsilon$ is negligible. The weight increases, as in plain SGD, because the numerator is still the current gradient. RMSprop without momentum remembers magnitude and takes direction from the current batch.

## 5. AdaGrad accumulates the squared gradients

Keep the same basic update, but replace the decaying average in the denominator with a cumulative sum $a_t$ starting at $a_0=0$.

$$a_t=a_{t-1}+g_t^2,\qquad
w_t=w_{t-1}-\eta\frac{g_t}{\sqrt{a_t}+\epsilon}.$$

With $+4,-1$, the totals are $16$ and $17$. The initial large gradient remains in the denominator with its full contribution. If the next few gradients are zero, the AdaGrad total stays at $17$, while the RMSprop estimate halves each step when $\rho=0.5$. AdaGrad's effective multiplier can only stay constant or decrease for a fixed $\eta$. That can leave comparatively larger multipliers for coordinates that have received few nonzero gradients. It can also leave a frequently updated coordinate with a very small multiplier late in training.

## 6. Adam combines signed history and scale history

Could we use the signed history to decide which way to move and the squared history to decide how strongly to move? Adam keeps both, with separate retention factors $\beta_1,\beta_2\in[0,1)$ and zero initialization $m_0=v_0=0$.

$$m_t=\beta_1m_{t-1}+(1-\beta_1)g_t,\qquad
v_t=\beta_2v_{t-1}+(1-\beta_2)g_t^2.$$

$m_t$ tracks the first moment, an average of signed gradients. $v_t$ tracks the second raw moment, an average of squared gradients. Adam corrects each average for its initial zero before using it.

~~~text
                   signed gradient → average → correct → numerator
                 ↗                                             │
batch gradient                                                 ÷ → scale by −η → weight change
                 ↘                                             │
                  squared gradient → average → correct → √ then + ε
~~~

Take the same $+4,-1$ pair and set both retention factors to $0.5$. After two steps, the signed average expands to

$$m_2=0.25m_0+0.25g_1+0.50g_2.$$

The two gradients we actually saw have weights $0.25$ and $0.50$. Those weights add up to $0.75$ because the remaining $0.25$ still belongs to the initial $m_0$. Dividing the whole sum by $0.75$ divides **each coefficient** by $0.75$. Each coefficient still multiplies its own gradient.

$$\frac{0.25(4)+0.50(-1)}{0.75}
=\frac13(4)+\frac23(-1)=\frac23.$$

The latest gradient still gets twice the weight of the earlier one. Their shares now add up to one. The squared average is $v_2=0.25(16)+0.50(1)=4.5$, so its corrected value is $4.5/0.75=6$.

After $t$ steps, the weight still on each initial zero is its retention factor raised to $t$. That leaves $1-\beta_1^t$ and $1-\beta_2^t$ for the observed gradients and squares, respectively. Adam's complete step is

$$\hat m_t=\frac{m_t}{1-\beta_1^t},\qquad
\hat v_t=\frac{v_t}{1-\beta_2^t},\qquad
w_t=w_{t-1}-\eta\frac{\hat m_t}{\sqrt{\hat v_t}+\epsilon}.$$

At step two, $\hat m_2=2/3$ and $\hat v_2=6$. With $\eta=0.1$ and negligible $\epsilon$, the change is about $-0.0272$. The latest gradient is negative and the weight still decreases. The signed history determines the direction, and the squared history scales the step. For a whole weight matrix, these histories have the same shape as the matrix and the arithmetic works entry by entry.

## 7. What a benchmark can tell us

The video ends by comparing optimizers on training tasks. The calculations here expose individual steps. They cannot rank optimizers across models or datasets. Even for one task, decide what a comparison is measuring. Steps to a target training loss, wall-clock time to that target, and final validation loss answer different questions.

We can now ask what happens if we also want to shrink weights during training. Adding a penalty to the loss sends its gradient through Adam's two histories. Applying decay directly to the weight gives it a separate step. The next note follows two complete updates to see how those choices differ. [AdamW: What Happens to One Weight After Backprop?]({{< relref "posts/ml/2026-11-24-9-adamw.markdown" >}})

### Try it on paper

1. In the $+4,-1$ example with $\beta=0.5$, how negative would $g_2$ have to be for momentum to increase the weight on step two?
2. If both observed gradients were $+4$, what would the corrected $\hat m_2$ be? What would the raw $m_2$ be?
3. After a sudden large gradient followed by small gradients, which scale estimate recovers, RMSprop's or AdaGrad's? Use their recurrences to explain why.

### Reading

- The video that sets the order for this note. The linked timestamp lands in the Adam section. [Sourish Kundu, *Who's Adam and What's He Optimizing?*](https://www.youtube.com/watch?v=MD2fYip6QsQ&t=1057s)
- A reference for gradient descent variants, momentum, and adaptive methods. [Sebastian Ruder, *An Overview of Gradient Descent Optimization Algorithms*](https://arxiv.org/abs/1609.04747)
- The original Adam algorithm and its initialization correction. [Kingma and Ba, *Adam: A Method for Stochastic Optimization*](https://arxiv.org/abs/1412.6980)
