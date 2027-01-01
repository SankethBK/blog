---
title: "Gradient Optimizers"
date: 2026-11-24T00:01:30+05:30
description: "Start with one SGD update, then build momentum, Nesterov, RMSprop, AdaGrad, and Adam from the information each rule uses."
categories: ["ml"]
tags: ["ml", "training", "optimization", "gradients", "sgd", "adam"]
---

# Gradient Optimizers

Optimizers are the algorithms that determine how the weights of the model are tuned during backpropagation. It doesn't matter whether we're talking about neural network or a much simpler linear regression model. We've already been using optimizers - **Stochastic Gradient Descent**. But the one which revolutioned ML is **Adam** (Adaptive Moment Estimation) in 2015. The original paper has been cited 176k times. Also in 2018, a new paper was published that corrected a small issue with the proof from the original paper called **AMS Grad.** Needless to say the Adam optimizer is incredibly powerful and it or some variation of it is the optimzier choice when training modern LLM's.

## The Loss Function

A quick refresher on loss function. Loss function is a function indicating the difference in predicted out and labelled output generally of the form $L = \hat{y} - y$. The predicted output $y$ will be dependent on some tunable parameters called weights: say $w_1$, $w_2$. Loss function is the graph of how loss varies across different values of these parameters and our goal is to find a point (values of weights) such that the value of $L$ is minimized. 

![Loss surface with its minimum marked](/blog/images/gradient-loss-surface.png)

Neural networks have billions of parameters and visualizing loss function in such high dimensions is simply impossible - but same logic holds. We calculate the gradient of loss function w.r.t to each of parameters. Each parameter is own dimesion and gradient w.r.t that parameter gives the direction of ascent in that dimenion, we get a full vector by combining gradients from all dimentions. The gradient at any point is the vector which points to the direction of steepest ascent, to go downhill we multiply this vector by $-1$. 

## Stochastic Gradient Descent

There are different flavours of gradient descent, the difference lies entirely in how much data is used to compute one gradient step:

We can distinguish three update rules by how many examples contribute to each gradient:

| Algorithm | Data used per step | Behavior and trade-offs |
| --- | --- | --- |
| Batch gradient descent (GD) | Every example in the dataset | Computes the exact gradient of the full dataset loss. The direction is stable, but each update can be slow and memory-intensive. |
| Stochastic gradient descent (pure SGD) | One randomly selected example | Updates are cheap and frequent, but each example gives a noisy estimate of the full gradient. |
| Mini-batch SGD (what people usually mean by “SGD”) | A small batch of examples | Averages several example gradients, reducing noise while keeping updates cheaper than full-batch GD. |

These terms are used interchagebly sometimes: mini batch is most practical. 

Look at the below image and guess which of the above GD is this

![Full-batch gradient descent path toward the minimum](/blog/images/full-batch-gradient-descent.png)

We can see it is headed straight to minima and there is no hovering which is storng evidence that its full GD, if it was mini batch we expect it to hover around minima at least a little, because what's best for a batch may not be best for whole dataset. 


**1. Why the image matches Full-Batch GD**

In full-batch GD, the step size is proportional to the slope (the gradient) multiplied by your learning rate (η ∇ L):
- **High up on the walls:** The slope is steep, so the gradient is large and the dots are spaced far apart.
- **Near the bottom:** The bowl flattens out, so the gradient approaches zero. Even with a constant learning rate, the steps naturally shrink and slow to a crawl right at the minimum without bouncing around.


**2. Why slowing down is both a Pro and a Con**

- **The Pro (Stability & Convergence):** Because the gradient vanishes at the true minimum, full-batch GD settles cleanly onto the exact bottom without oscillating around it (assuming the learning rate isn't so huge that it overshoots the valley).
- **The Con (Getting Stuck & Slow Crawl):** On real, non-convex neural network loss surfaces, flattening out doesn't just happen at the global minimum—it also happens at saddle points (flat regions that drop off in other directions) and sharp local minima. Full-batch GD slows down and gets trapped there because it has zero noise to kick it out.


**3. How SGD and Mini-Batch behave differently**

You are completely right that pure SGD and mini-batch SGD hover around the minimum rather than stopping dead on the blue star:
- Each individual datapoint or mini-batch has its own slightly different "mini loss surface" with a slightly shifted minimum.
- Even when the model reaches the true overall minimum (where the average gradient across all data is zero), the gradient for any single batch is usually non-zero.
- As a result, mini-batch SGD dances or orbits in a small cloud around the minimum unless you manually decay the learning rate over time.

The main limitation we want to solve next is to avoid taking so many steps to reach the minima, as each step has to do an expensive round of computation - with so many small steps as we near to minima, it becomes very slow. 

## SGD with Momentum

Momentum addresses the problem of slowing down near flat surfaces. Think of it as momentum from physics, a ball rolling down a steep surface doesn't slow down immediately when the surface flattens, instead it keeps up the speed and uses up all the momentum first and then gradually slows down.

The main intuition is if we are taking multiple steps in same direction, we should be confident about takign larger steps hoping it leads us to the minima faster. It actives this by comapring the direction of current gradient with the ones in the past to determine the shape of the path GD is taking, the straighter the path is, the larger steps we should take. 

![Gradient descent path with momentum](/blog/images/sgd-momentum-path.png)

We can see momentum takes lesser number of steps and the step size doesn't abruptly decrease on flatter surface. We can also see it spiralled towards minima slightly, just like how a ball would reach the bottom. 

For vanilla GD

$$
W_{t+1} = W_t - \alpha \nabla W_t
$$

SGD With Momentum

$$
\begin{aligned}
V_{t+1} &= \beta V_t + (1 - \beta)\nabla W_t \\
W_{t+1} &= W_t - \alpha V_{t+1}
\end{aligned}
$$

Momentum is implemented by adding a portion of previous gradients to the current one before updating the parameters. We introduce a new term $V$ which can be thought as velocity and a $\beta$ hyperparameter which controls how influential past velocities will be in the current update, its common for $\beta$ to be $0.9$. A $\beta$ of 0 would result in vanilla SGD. We can see new delta has only contribution of 10% and older trend contributes 90% to the total value. $\beta$ can also be thought of as friction which eventually slows down the ball (assuming no new contribution from delta). It also means that it will take time to ramp up to full speed as current delta contributes only 10%. 

**Cancelling out zig-zag noise**

Beyond flat surfaces, Momentum also solves the noisy SGD problem. If a ball rolls down a narrow canyon while bouncing side-to-side (noisy batch gradients), the left and right bounces cancel each other out, while the consistent downhill push compounds into faster forward speed.

![Momentum smoothing a zig-zag gradient path](/blog/images/momentum-zigzag-smoothing.png)

The main idea here is the previous direction of velocity is remembered and current direction change contributes only a small amount, which eventually ends up cancelling the zig zag motion altogether. 

**Exponential Weighted Average**

The equation for SGD is basically an exponentially weighted average of the gradients with more recent ones given a larger weight, as they are multiplied by $\beta$ less times. 

> But looking at the formula, we only give 10% weight to current delta right? It seems so, but let's take a careful look:


### Step-by-step expansion

Start with the momentum equation, with $V_0 = 0$, $\beta = 0.9$, and $1 - \beta = 0.1$. The recurrence is applied pointwise to every parameter:

$$
V_t = \beta V_{t-1} + (1-\beta)g_t
$$

where $g_t = \nabla W_t$ is the gradient at step $t$. Unrolling the first few steps gives:

**Step 1**

$$
V_1 = (1-\beta)g_1 = \mathbf{0.10}\,g_1
$$

**Step 2**

Substitute $V_1$ into $V_2$:

$$
\begin{aligned}
V_2
&= \beta V_1 + (1-\beta)g_2 \\
&= \beta(1-\beta)g_1 + (1-\beta)g_2 \\
&= \mathbf{0.09}\,g_1 + \mathbf{0.10}\,g_2
\end{aligned}
$$

**Step 3**

Substitute $V_2$ into $V_3$:

$$
\begin{aligned}
V_3 &= \beta V_2 + (1-\beta)g_3 \\
&= \beta^2(1-\beta)g_1 + \beta(1-\beta)g_2 + (1-\beta)g_3 \\
&= \left(\mathbf{0.081}\right)g_1 + \left(\mathbf{0.09}\right)g_2 + \left(\mathbf{0.10}\right)g_3
\end{aligned}
$$

#### Why the intuition is slightly misleading

The single update

$$
V_t = 0.9V_{t-1} + 0.1g_t
$$

looks as though 90% of the update comes from the previous value and only 10% comes from the current gradient. However, 90% is applied to the entire accumulated history, not to one individual past gradient.

- Once the velocity is expanded, the newest gradient $g_t$ has weight $0.10$.
- The previous gradient $g_{t-1}$ has weight $0.09$.
- The gradient two steps earlier, $g_{t-2}$, has weight $0.081$.
- A gradient $k$ steps earlier has weight $0.1(0.9)^k$. Thus, a gradient ten steps ago has weight

$$
0.1(0.9^{10}) \approx 0.035.
$$

### Recursive Form

The recurrence also has a closed-form expansion. Assuming $V_0 = 0$, and applying the operations pointwise to each parameter:

$$
V_t = (1-\beta)\sum_{i=1}^{t}\beta^{t-i}g_i
$$

**Breaking down each piece**

- **Gradient age, $t-i$:** This counts how many steps have passed since gradient $g_i$ was computed. For the current gradient, $i=t$, so $\beta^{t-i}=\beta^0=1$. For the previous gradient, $i=t-1$, so its factor is $\beta^1$.
- **Exponential decay, $\beta^{t-i}$:** Each step adds another factor of $\beta$ to an older gradient, shrinking its weight exponentially.
- **Scale, $1-\beta$:** The weights sum to $1-\beta^t$ after $t$ steps. As $t$ grows, this approaches $1$ for $0 \leq \beta < 1$, since $\sum_{k=0}^{\infty}\beta^k = \frac{1}{1-\beta}$. So the weighted sum approaches a normalized average.

> The formula is easy to reason, look at the one above it, every term has a $(1 - \beta)$, rest is just seeing that power of $\beta$ and $g$ are always add to same. 

### Effect of learning rate on Momentum

For momentum since both hyperparameter $\beta$ and learning rate $\alpha$ affect the likelihood of convergence, its more typical to jsut tune the learning rate and keep $\beta$ constant 0.9. 

SGD with optimal learning rate will always outperform SGD with momentum with a learning rate that is magnitude smaller. But that is not a fair comparision. 

However, since momentum introduced a higher possibility of overshooting a minima which might slow down convergence or possibly even prevent it, we want a way to rein it.

(rein means steer: like steering horse)

If the learning rate is little but too high, the loss has to circle back wasting extra steps.

![Momentum update circling back near a minimum](/blog/images/momentum-overshoot.png)

If the learning rate is way too high, then the loss will just explode and never converge.

![A high learning rate sends momentum away from the minimum](/blog/images/momentum-divergence.png)

## Nesterov Accelerated Gradient (NAG)

Standard momentum looks at the slope **where it is standing right now**, adds its big accumulated velocity, and jumps blindly. By the time it realizes the ground is sloping upward on the other side of the valley, it has already overshot.

**NAG's fix ("Look before you leap"):** Since we already know where our current velocity $V_{t}$ is about to carry us, why measure the gradient at our current spot? NAG first takes a "peek" forward along its velocity vector, measures the gradient **at that future spot**, and uses that future slope to hit the brakes before flying past the minimum.

Picture a skateboarder rolling down into a smooth U-shaped bowl (like a skatepark half-pipe).


**1. Why the Skateboarder Overshoots**

Imagine the bottom of the bowl is our **minimum** (where we want to stop).
- As you roll down the left side, you build up a lot of speed **(momentum)**.
- When you hit the flat bottom of the bowl, the slope is zero—there's nothing pushing you anymore.
- **Do you stop at the bottom?** No! Your speed carries you right past the bottom and partway up the right wall.
- Once you go up the right wall, gravity pulls you backward, so you roll back down, overshoot to the left, and keep **swinging back and forth** (spiraling) until friction slowly brings you to rest.

If you pushed off way too hard at the start (a l**earning rate $\alpha $ that's too big**), you fly right over the top edge of the bowl and never come back.

**2. How Nesterov (NAG) Fixes This**

In **regular Momentum**, you make decisions like this:
1. Look straight down at the ground **under your feet right now**.
2. Add your current rolling speed and jump forward blindly.
Because you only looked under your feet before jumping, you didn't notice you were about to slam into the upward wall on the other side!

In **Nesterov (NAG)**, you do one tiny, smart thing differently:

1. **Peek ahead** to the spot where your current speed is about to take you.
2. Check the slope **at that future spot** first.
3. If that future spot is already sloping uphill, you see it coming and **tap the brakes before you overshoot**.

That's literally all NAG is: **"look where you're going to land before you jump."**

### How the Formula Changes

#### 1. Regular Momentum (Measures Where You Are)

$$
\begin{aligned}V_{t+1}&=\beta V_{t}+(1-\beta )\,\nabla L(\mathbf{W}_{\mathbf{t}})\\ W_{t+1}&=W_{t}-\alpha V_{t+1}\end{aligned}
$$

- You check the slope right at your current spot: $W_{t}$.


2. Nesterov Momentum / NAG (Measures Where You're About to Land)

$$
\begin{aligned}
V_{t+1} &= \beta V_t + (1-\beta)\nabla L\left(W_t - \alpha\beta V_t\right) \\
W_{t+1} &= W_t - \alpha V_{t+1}
\end{aligned}
$$

- The look-ahead changes the point where we evaluate the gradient: it is inside $\nabla L(\cdot)$.
- Instead of evaluating the gradient at $W_t$, we evaluate it at $W_t - \alpha\beta V_t$, a look-ahead point in the direction of the current momentum.


How to Read That One Change Slowly

1. **Current position:** $W_t$ is where you are standing right now.
2. **Coasting step:** $-\alpha\beta V_t$ is the step your existing velocity would carry you.
3. **Look-ahead point:** $W_t - \alpha\beta V_t$ is where you would land if you coasted.
4. **Gradient at the look-ahead point:** $\nabla L(W_t - \alpha\beta V_t)$ checks the slope there, so the update can account for where the momentum is taking you.

![Nesterov accelerated gradient compared with standard momentum](/blog/images/nesterov-momentum-trajectory.png)

> so the intuition is correction starts earlier, een though overshooting is still possible because its not abrupt crrection

- **Earlier correction:** By looking at $W_t - \alpha\beta V_t$, NAG evaluates the slope ahead of the current position. If that slope points uphill, the update can begin correcting before the parameters reach the bottom of the valley.
- **Correction remains gradual:** The look-ahead gradient enters $V_{t+1}$ with coefficient $1-\beta$ (for example, $0.1$ when $\beta=0.9$). It changes the velocity incrementally, so overshooting can still happen when the existing velocity is large.

Here is why results vary depending on the problem domain 
• Where NAG shines: On smooth, predictable curves (like convex problems or well-behaved neural nets), peeking ahead gives cleaner, faster convergence with less spiraling.
• Where NAG can struggle: On very noisy mini-batches or jagged loss landscapes, peeking one step ahead can land on a misleading, noisy bump—causing NAG to "brake" based on a false alarm.
• Shared blind spot: Both Momentum and NAG still use one single learning rate (α) for every single weight in the network. Neither can slow down for steep, sensitive parameters while speeding up for flat, rare ones—which is the exact limitation that leads straight into AdaGrad and RMSprop next.

Momentum can be a game changer but there are additional characteristics of loss function that might work against us. 

Look at this flat, parabolic surface. It is steep across one direction and nearly flat along the valley toward the center.

![A flat parabolic loss surface with a long, shallow valley](/blog/images/flat-parabolic-surface.png)

Here, full-batch GD makes slow progress along the shallow direction, while momentum can oscillate across the steep direction.

![Full-batch gradient descent and momentum paths on a narrow valley](/blog/images/gd-vs-momentum-on-valley.png)

Both optimizers take a long path toward the minimum. At the starting point, the gradient component along $W_1$ is much larger than the component along $W_2$, so updates first move mostly along $W_1$. Near the valley floor, progress toward the center depends on the much smaller $W_2$ component, making gradient steps slow.

![Gradient components along the steep and shallow valley directions](/blog/images/gradient-components-w1-w2.png)

Valleys like this can arise when features have very different scales or frequencies. For example, a feature may be zero for most examples but carry a strong signal when it is nonzero. A single shared learning rate can make progress on one direction too slow while updates in another direction remain large.

It would be nice if we could take slightly larger steps in $W_2$ direction and smaller steps in $W_1$ direction to avoid getting stuck in that flat region. 

![SGD and momentum trajectories in the gradient field along $W_1$ and $W_2$](/blog/images/momentum-gradient-field-w1-w2.png)

## AdaGrad

To solve the narrow-valley problem, AdaGrad introduces a simple but powerful shift: instead of using one global learning rate $\alpha$ for the entire model, **every parameter gets its own adaptive learning rate** based on its gradient history.

- **The intuition:** If a parameter consistently receives large gradients, it is likely sitting on a steep slope and needs smaller, more cautious steps to avoid bouncing. If a parameter rarely updates or sits in a flat region with tiny gradients, it needs larger steps to make meaningful progress.
- **How it tracks history:** AdaGrad keeps a running sum of all past squared gradients for each weight individually, then scales down that weight's learning rate by the square root of its accumulated history.
- **Where it shines:** It works especially well on **sparse data** (like text or recommendation systems), where rare features get large, decisive updates whenever they appear while common features get gently damped.

### Formula for AdaGrad

To give each parameter its own custom learning rate, AdaGrad keeps a running tally $S_t$ of all past squared gradients for each weight individually. The operations below apply elementwise to each parameter:

$$
\begin{aligned}
S_t &= S_{t-1} + \left(\nabla L(W_t)\right)^2 \\
W_{t+1} &= W_t - \frac{\alpha}{\sqrt{S_t + \epsilon}}\nabla L(W_t)
\end{aligned}
$$

- **Why square the gradient?** Because slopes can be positive or negative, and we only care about how steep the parameter has been, not which direction it pointed.
- **How it fulfills your $W_1$ vs. $W_2$ wish:**
  - Along steep $W_1$, gradients are huge, so $S_t$ grows massive. Dividing $\alpha$ by $\sqrt{S_t}$ shrinks the step size (no more bouncing!).
  - Along flat $W_2$, gradients are tiny, so $S_t$ stays tiny. Dividing $\alpha$ by $\sqrt{S_t}$ keeps the step size larger (faster progress!).
- **Why $\epsilon$ (epsilon, like $10^{-8}$)?** Just a tiny safety cushion so you never divide by zero on step 1.
- **The fatal flaw:** Because $\left(\nabla L(W_t)\right)^2$ is always positive, $S_t$ only ever grows bigger. Eventually $\sqrt{S_t}$ gets so huge that the effective learning rate $\frac{\alpha}{\sqrt{S_t}}$ shrinks to zero, freezing training early.

![AdaGrad and SGD taking different paths toward a minimum](/blog/images/adagrad-vs-sgd.png)

### The Catch: Why AdaGrad Runs Out of Steam

Because squared gradients are always positive, the running sum $S_t$ only ever grows larger with every training step. Over long training runs—especially in deep neural networks—that denominator becomes so huge that the effective learning rate shrinks to nearly zero, causing the model to stop learning altogether before reaching the minimum.


## RMSprop (Root Mean Square Propagation)

To stop AdaGrad from choking off its own learning rate, Geoffrey Hinton introduced RMSprop (famously in an unpublished Coursera lecture) with a remarkably simple fix: give the optimizer a short-term memory instead of an infinite one.
- **The intuition:** A parameter that encountered steep cliffs early in training shouldn't be permanently punished with a microscopic learning rate later on when it reaches a flatter region. Instead of remembering every squared gradient since step 1, the optimizer should only care about recent slope steepness.
- **How it works:** RMSprop replaces AdaGrad's ever-growing cumulative sum with the exact same Exponentially Weighted Moving Average (EWMA) we used in Momentum—applied to squared gradients instead of raw gradients.
- **Why it solves the valley problem:** Steep directions ($W_1$) still get damped quickly so they stop bouncing, while flat directions ($W_2$) maintain healthy step sizes—except now, once the optimizer exits a steep region, the denominator smoothly decays and lets learning continue at full speed.

For gradient $g_t=\nabla L(W_t)$, RMSprop updates the running average of squared gradients, then uses it to scale the parameter update:

$$
\begin{aligned}
v_t &= \rho v_{t-1} + (1-\rho)g_t^2 \\
W_{t+1} &= W_t - \frac{\alpha}{\sqrt{v_t+\epsilon}}g_t
\end{aligned}
$$

Here, $0\leq\rho<1$ controls how quickly older squared gradients are forgotten. The operations on $v_t$ and $g_t$ are elementwise, so each parameter gets its own recent-gradient scale.

## Adam (Adaptive Moment Estimation)

By now, we have two powerful ideas that solve completely different problems:
- **Momentum** tracks the moving average of gradients (the first moment) to smooth out noisy updates and build speed along consistent downhill directions.
- **RMSprop** tracks the moving average of squared gradients (the second moment) to give every parameter its own adaptive step size—shrinking updates in steep directions and boosting them in flat ones.

Adam (introduced by Kingma & Ba in 2015) simply combines both mechanisms into a single optimizer, keeping two separate running averages for every weight in the network.



### Step 1: Track Both Moments

At each training step $t$, we compute the current gradient $g_t = \nabla L(W_t)$ and update two exponentially weighted moving averages (both initialized to 0):

$$
\begin{aligned}
m_t &= \beta_1m_{t-1}+(1-\beta_1)g_t && \text{(Momentum: mean of gradients)} \\
v_t &= \beta_2v_{t-1}+(1-\beta_2)g_t^2 && \text{(RMSprop: uncentered variance of gradients)}
\end{aligned}
$$

- **$m_t$ (First Moment):** Acts like velocity—telling us which direction we should consistently move. Typically $\beta_1=0.9$.
- **$v_t$ (Second Moment):** Acts like RMSprop's terrain tracker—telling us how steep or noisy that parameter has been recently. Typically $\beta_2=0.999$.

### Step 2: Bias Correction (Fixing the Cold Start)

Because both $m_0$ and $v_0$ start at 0, they are heavily biased toward zero during the first few training steps—especially $v_t$, where $\beta_2=0.999$ gives the first gradient a weight of only $0.001$ ($1-\beta_2$). Without a fix, the early steps would be artificially tiny.
Adam corrects this "cold start" bias by scaling both estimates up during early iterations:

$$
\begin{aligned}
\hat{m}_t &= \frac{m_t}{1-\beta_1^t} \\
\hat{v}_t &= \frac{v_t}{1-\beta_2^t}
\end{aligned}
$$

- **When $t$ is small (e.g., $t=1$):** Dividing by $1-0.9^1=0.1$ boosts $\hat{m}_1$ by $10\times$, undoing the pull toward zero.
- **When $t$ grows large:** Since $\beta_1<1$ and $\beta_2<1$, both $\beta_1^t$ and $\beta_2^t$ shrink to 0, so the denominator becomes $1-0=1$ and bias correction smoothly turns itself off.

### Step 3: The Final Adam Update Rule

Finally, Adam combines the bias-corrected direction ($\hat{m}_t$) with the bias-corrected adaptive scaling ($\hat{v}_t$) to update the weights:

$$
W_{t+1}=W_t-\frac{\alpha}{\sqrt{\hat{v}_t}+\epsilon}\hat{m}_t
$$

- **Numerator ($\hat{m}_t$):** Moves smoothly along the momentum-averaged direction instead of reacting blindly to a single noisy batch.
- **Denominator ($\sqrt{\hat{v}_t}+\epsilon$):** Automatically shrinks steps for steep, volatile weights and preserves larger steps for flat, sparse weights (with $\epsilon=10^{-8}$ preventing division by zero).
- **Typical defaults:** $\alpha=0.001$, $\beta_1=0.9$, $\beta_2=0.999$, $\epsilon=10^{-8}$.

## Regularization

Let's go back to a simple linear regression problem.

Suppose we have a model:

$$
\hat{y}=w_1x_1+w_2x_2+b
$$

And we train it using mean squared error:

$$
L(W)=\frac{1}{N}\sum_{i=1}^{N}(\hat{y}_i-y_i)^2
$$

Everything we've studied about optimizers so far has been concerned with finding:

$$
W^*=\operatorname*{arg\,min}_{W}L(W)
$$

Read it as: “W star is the value of W that minimizes L of W.”
- $\min$ returns the minimum value of the loss.
- $\arg\min$ returns the argument (weights $W$) at which that minimum occurs.

We have implicitly assumed that the smaller the loss, the better the model.

But there is a subtle problem: **we are minimizing the loss on the training dataset, not on the entire population of data that the model will encounter.**

Consider two models that achieve approximately the same training loss.

| Parameter | Model A | Model B |
| --- | ---: | ---: |
| $w_1$ | 2 | 200 |
| $w_2$ | 1 | −197 |
| Training loss | 0.01 | 0.01 |
Suppose $x_1$ and $x_2$ are highly correlated in our training dataset, and both happen to equal 1 for a particular example.

Both models predict:

$$
\begin{aligned}
\hat{y}_A &= 2(1)+1(1)=3 \\
\hat{y}_B &= 200(1)-197(1)=3
\end{aligned}
$$

Both are equally correct.

Now suppose we encounter an unseen example where $x_1=1.01$ and $x_2=1$.

Model A:

$$
\hat{y}_A=2(1.01)+1(1)=3.02
$$

Model B:

$$
\hat{y}_B=200(1.01)-197(1)=5
$$

A tiny change in the input caused a massive change in Model B's prediction.

This is because:

$$
\frac{\partial \hat{y}}{\partial x_1}=w_1
$$

In this linear model, the magnitude of the weight directly determines how sensitive the output is to changes in the corresponding input.

Model B has learned a fragile relationship that happens to work on the training data.

This is one mechanism through which overfitting can occur.

Large weights are not inherently bad, and small weights do not guarantee generalization, particularly in deep neural networks. But discouraging unnecessarily large weights is often a useful inductive bias.

What if, instead of telling the optimizer:
> Find the weights that minimize prediction error.

We told it:
> Find the weights that minimize prediction error, but also prefer smaller weights whenever possible.

We don't need to change the optimizer at all to accomplish this.

We can simply change the loss function.

Our original loss was $L_{\text{data}}(W)$.

We introduce a second term:

$$
L_{\text{total}}(W)=L_{\text{data}}(W)+\lambda R(W)
$$

- $L_{\text{data}}(W)$ measures prediction error.
- $R(W)$ measures some undesirable property of the model, such as large weights.
- $\lambda$ is a hyperparameter controlling how much we care about that property.

This is called regularization.

Notice that we haven't changed SGD, Momentum, RMSprop or Adam. They don't even need to know why the loss function changed. They simply receive gradients and try to minimize the new objective.

> Main idea here is since another term of weight is added directly to total loss, lower values of weights producing smaller losses will take precendence over larger weights doing same. 

## L2 Regularization

You have actually encountered the mathematical foundation of L2 regularization already while studying linear algebra: the Euclidean norm of a vector.

Given a weight vector:

$$
W=\begin{bmatrix}w_1\\w_2\\w_3\end{bmatrix}
$$

Its L2 norm is:

$$
\|W\|_2=\sqrt{w_1^2+w_2^2+w_3^2}
$$

Its squared L2 norm is:

$$
\|W\|_2^2=w_1^2+w_2^2+w_3^2
$$

L2 regularization adds a penalty proportional to the squared L2 norm of the weights to the loss function.

$$
\boxed{L_{\text{total}}(W)=L_{\text{data}}(W)+\frac{\lambda}{2}\|W\|_2^2}
$$

Or, expanded:

$$
L_{\text{total}}(W)=L_{\text{data}}(W)+\frac{\lambda}{2}\sum_{j=1}^{d}w_j^2
$$

The factor $\frac12$ is merely a mathematical convenience that will become apparent when we differentiate.

### Why square the weights?

Let's revisit our two models.

| Quantity | Model A | Model B |
| --- | ---: | ---: |
| $w_1$ | 2 | 200 |
| $w_2$ | 1 | −197 |
| Training loss | 0.01 | 0.01 |
| Squared L2 norm | 5 | 78,809 |

Without regularization, the optimizer has no preference between these two solutions based on their training loss.

With L2 regularization, Model B becomes considerably more expensive.

Suppose $\lambda=0.001$.

$$
L_A=0.01+\frac{0.001}{2}(5)=0.0125
$$

$$
L_B=0.01+\frac{0.001}{2}(78{,}809)=39.4145
$$

Even though both models have identical prediction errors, the optimizer now has a strong preference for Model A.

### What happens to the loss surface?

Think back to the loss surfaces in your optimizer notes.

Suppose the original loss function has a long, shallow valley containing many approximately equally good solutions.

Adding L2 regularization introduces an additional bowl-shaped surface:

$$
R(w_1,w_2)=\frac{\lambda}{2}(w_1^2+w_2^2)
$$

This bowl is centered at the origin.

Adding these two surfaces together changes the landscape that the optimizer sees. Points farther away from the origin become more expensive.


**We are not changing how the optimizer navigates the landscape. We are changing the landscape itself.**

The minimum of the regularized loss function may therefore be different from the minimum of the original loss function.

### What if $\lambda$ is too large?

| Value of $\lambda$ | Effect |
| --- | --- |
| $\lambda=0$ | No regularization |
| Small $\lambda$ | Mild preference for smaller weights |
| Moderate $\lambda$ | Stronger penalty against large weights |
| Extremely large $\lambda$ | Weights approach zero, potentially causing underfitting |

We are deliberately willing to sacrifice some training accuracy in the hope of achieving better accuracy on unseen data.


### What is weight decay?

Weight decay means shrinking a weight toward zero a little on each optimizer step. For one weight, the decay contribution is proportional to the weight's current value:

$$
\Delta w_{\text{decay}}=-\eta_t\lambda w_{t-1}
$$

The larger the weight, the larger the shrinkage. The learning rate $\eta_t$ and decay coefficient $\lambda$ set how much it shrinks on that step.

### How L2 regularization becomes weight decay

Consider a single weight $w$.

Our new loss function is:

$$
L_{\text{total}}(w)=L_{\text{data}}(w)+\frac{\lambda}{2}w^2
$$

Differentiate with respect to $w$:

$$
\frac{\partial L_{\text{total}}}{\partial w}=\frac{\partial L_{\text{data}}}{\partial w}+\lambda w
$$

The factor of 2 from differentiating $w^2$ cancels the $\frac12$.

Let:

$$
g_t=\frac{\partial L_{\text{data}}}{\partial w_t}
$$

Therefore, the gradient received by our optimizer is:

$$
g_t^{\text{total}}=g_t+\lambda w_t
$$

Now substitute this into the vanilla SGD update rule that you already know:

$$
w_{t+1}=w_t-\alpha g_t^{\text{total}}
$$

$$
w_{t+1}=w_t-\alpha(g_t+\lambda w_t)
$$

Expand:

$$
w_{t+1}=w_t-\alpha g_t-\alpha\lambda w_t
$$

Rearrange:

$$
\boxed{w_{t+1}=(1-\alpha\lambda)w_t-\alpha g_t}
$$

Look carefully at what happened.

Our update now consists of two independent operations:

$$
w_{t+1}=\underbrace{(1-\alpha\lambda)w_t}_{\text{Shrink existing weight}}-\underbrace{\alpha g_t}_{\text{Learn from data}}
$$

The first term shrinks the weight by a small percentage on every training step.

The second term is our normal gradient descent update.

**This shrinking operation is called weight decay.**

> The above equation is the key takeaway from regularization, even though the term $\lambda$ came from equation of $g$, it factored out neatly that it looks like weight shrinks independently of loss from data.

**What if there is no gradient from the data? Suppose:**

$$
g_t=0
$$

Then:

$$
w_{t+1}=(1-\alpha\lambda)w_t
$$

Repeated application gives:

$$
w_t=(1-\alpha\lambda)^tw_0
$$

Assuming a constant learning rate and a suitably small positive $\alpha\lambda$, the weight exponentially decays toward zero.

This is similar to the exponential decay you studied in momentum, except that here we are decaying the weight itself rather than the influence of historical gradients.
### An important distinction

L2 regularization and weight decay are conceptually different operations.

| L2 regularization | Weight decay |
| --- | --- |
| Modifies the loss function | Modifies the parameter update |
| Adds $\frac{\lambda}{2}\lVert W\rVert_2^2$ to the loss | Directly shrinks weights |
| Produces an additional gradient $\lambda W$ | Multiplies weights by $(1-\alpha\lambda)$ |
| Operates at the objective level | Operates at the optimizer level |

For vanilla SGD without momentum, these two operations happen to be mathematically equivalent.

This equivalence is precisely what breaks when we introduce adaptive optimizers.

### Why L2 regularization behaves differently in Adam

Recall Adam's update rule:

$$
w_{t+1}=w_t-\alpha\frac{\hat{m}_t}{\sqrt{\hat{v}_t}+\epsilon}
$$

Suppose we introduce L2 regularization exactly as we did with SGD.

The gradient becomes:

$$
g_t^{\text{total}}=g_t+\lambda w_t
$$

But Adam doesn't directly multiply this gradient by the learning rate.

Instead, it feeds it into both moving averages:

$$
m_t=\beta_1m_{t-1}+(1-\beta_1)(g_t+\lambda w_t)
$$

$$
v_t=\beta_2v_{t-1}+(1-\beta_2)(g_t+\lambda w_t)^2
$$

There are two problems if our intention is to achieve ordinary weight decay.

The regularization gradient is now part of the momentum history. It is also part of the squared gradient history used to determine the adaptive learning rate.

In vanilla SGD, we could easily separate the regularization term from the learning term. In Adam, they have become entangled.


## AdamW

AdamW fixes a subtle bug in how standard Adam handles weight decay (regularization), where large, noisy weights end up getting shrunk less than they should.

### The Problem with Weight Decay in Standard Adam

To keep neural networks from overfitting, we usually want large weights to shrink slightly toward zero on every step—a technique called weight decay (or L2 regularization).

- **How it works in plain SGD:** Adding an L2 penalty to the loss function simply adds $\lambda w$ to the gradient. When SGD multiplies that by the learning rate $\eta$, every weight gets shrunk proportionally by $-\eta\lambda w$. Simple and clean.
- **What goes wrong in standard Adam:** If you add $\lambda w$ into the gradient before Adam computes its moving averages ($m_t$ and $v_t$), that weight-decay penalty gets divided by $\sqrt{\hat{v}_t}$ (the history of large gradients):
  - Weights with huge, volatile gradients have a massive $\sqrt{\hat{v}_t}$ denominator—which accidentally shrinks their weight decay too, meaning the biggest, most unstable weights barely get regularized at all.
  - Weights with tiny gradients have a tiny denominator—so they get aggressively shrunk toward zero even when they shouldn't.

### AdamW's Simple Fix ("Decoupled" Weight Decay)

AdamW (introduced by Loshchilov & Hutter in 2019) simply takes weight decay out of the gradient and applies it directly to the weight after the adaptive Adam step:

$$
\begin{aligned}
w_t &= \underbrace{(1-\eta_t\lambda)w_{t-1}}_{\text{clean, uniform weight decay}} \\
&\quad-\underbrace{\eta_t\frac{\hat{m}_t}{\sqrt{\hat{v}_t}+\epsilon}}_{\text{pure Adam gradient step}}
\end{aligned}
$$

By decoupling the two, every weight gets shrunk at a consistent, predictable rate regardless of how big or noisy its past gradients were—which is why AdamW became the universal standard for training Transformers and modern LLMs.

> So what adamw did is instead og adding lambda w to the equation of g and hoping its derivative ends up in right place in weight update equation - which it did in other cases, it directly modifies weight modificiation equation directly
