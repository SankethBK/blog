---
title: "Reading a GPT training step — From five text windows to one changed weight"
date: 2026-11-30T00:02:00+05:30
description: "Trace the local GPT forward pass, token-weighted backward passes and one AdamW update against executable code."
categories: ["ml"]
tags: ["ml", "gpt", "training", "transformers"]
---

# Reading a GPT Training Step: From Five Text Windows to One Changed Weight

The [gradient-clipping note]({{< relref "posts/ml/2026-11-30-11-gradient-clipping.markdown" >}}) ended with one number to account for: in [Lab 3.5]({{< relref "posts/ml/labs/2026-11-24-lab-3-5-one-gpt-training-update" >}}), the adaptive contribution to one attention weight is $0.0002499998$. That number is nearly the learning rate itself. But it is only the end of a much longer path.

Five slices of training text went through a GPT. Their losses were split across two unequal microbatches, their accumulated gradients were clipped, and AdamW changed one selected query-key-value weight from $0.1379450709$ to $0.1381947249$.

Could we predict that new value before calling `optimizer.step()`?

```text
five text windows
       │
       ▼
shifted input and target IDs
       │
       ▼
logits and 160 token losses
       │
       ▼
two weighted backward passes
       │
       ▼
one accumulated gradient per parameter
       │
       ▼
global clipping
       │
       ▼
AdamW moments + weight decay
       │
       ▼
one changed weight
```

Our claim is deliberately local: **one optimizer update is an event we can account for almost exactly, up to floating-point reduction order.** That does not make an entire training trajectory predictable. We will first reconstruct the forward and backward paths, then do the final weight calculation with pencil arithmetic.

The executable companion is `labs/ml/llm-internals/05_one_gpt_training_update.ipynb`. The two implementation files to read alongside it are `llm_lab/experiments.py` and `llm_lab/gpt.py`.

---

## 1. Choose a model small enough to inspect

The lab uses the miniature GPT from Lab 3.4 with:

| quantity | symbol | value |
|---|---:|---:|
| windows in the batch | $B$ | 5 |
| input positions per window | $T$ | 32 |
| residual-stream width | $D$ | 32 |
| attention heads | $H$ | 4 |
| transformer blocks | — | 2 |
| vocabulary size | $V$ | 65 |
| trainable parameters | — | 28,576 |

Everything runs in float32 on CPU with one PyTorch thread. The model is small enough that we can compare every gradient tensor, make an independent full-batch copy, and inspect any individual weight without a distributed-training system obscuring the arithmetic.

The model starts from its seeded random initialization. The optimizer is fresh: no previous gradients, moments, or step count are restored. Those choices will matter when the first-step AdamW equations simplify later.

---

## 2. Find where the prediction target is chosen

Before opening the model, open `windows` in `experiments.py`:

```python
rows = ids[starts[:, None] + torch.arange(length + 1)]
return rows[:, :-1], rows[:, 1:]
```

Each row contains 33 consecutive character IDs. The first 32 become the input; the last 32 become the targets.

For the tiny string `KING`, a three-position example would be:

```text
input   K   I   N
target  I   N   G
```

At the middle position, the model sees the prefix `KI` and is asked to predict `N`. Every position supplies a next-character prediction problem, not just the final position.

The first row in the actual five-window batch is:

```text
input  'First Citizen:\nBefore we proceed'
target 'irst Citizen:\nBefore we proceed '
```

Both tensors have shape $(B,T)=(5,32)$. The overlapping identities are visible in the implementation: `x[:, 1:]` equals `y[:, :-1]`.

This shift defines the supervised task. When reading another language-model trainer, locate it before reasoning about the loss. If a data pipeline already returns shifted targets and the training loop shifts them again, the model will quietly optimize a different prediction problem.

Five windows with 32 targets each give:

$$BT=5\times32=160\text{ target positions}.$$

That number will become the denominator for both microbatch backward passes.

---

## 3. Follow the tensors through the forward pass

The miniature has the same main path as a GPT-2-shaped decoder:

```text
token IDs (5, 32)
       │
       ├──► token embedding ───────┐
       │                           ├──► residual stream (5, 32, 32)
       └──► position embedding ────┘
                                       │
                              transformer block 1
                                       │
                              transformer block 2
                                       │
                                 final layer norm
                                       │
                         tied token-embedding matrix
                                       │
                                       ▼
                              logits (5, 32, 65)
```

The token lookup produces $(B,T,D)$. The position lookup produces $(T,D)$ and broadcasts across the five windows when the two are added. Each block preserves the residual-stream shape, so we can follow one $(5,32,32)$ tensor through both blocks without losing track of the axes.

### Choose one QKV entry as the witness

Inside the first block, `h[0].attn.c_attn` is a linear layer from width $D$ to width $3D$. Its weight matrix has shape:

$$W_{\mathrm{QKV}}\in\mathbb{R}^{3D\times D}
=\mathbb{R}^{96\times32}.$$

PyTorch stores one output coordinate per row. Ignoring the bias for a moment, the projection is $XW_{\mathrm{QKV}}^\top$, so a $(5,32,32)$ input produces a $(5,32,96)$ result.

That result splits into queries, keys, and values, each of shape $(5,32,32)$. The attention code rearranges each into $(B,H,T,d)$, where the head width is:

$$d=\frac DH=\frac{32}{4}=8.$$

One head's scaled query-key dot products produce a $(T,T)$ score matrix. Across the batch and four heads, the score tensor has shape $(5,4,32,32)$. The causal mask prevents a position from attending to the future, and the value projection eventually returns the block's attention output to width 32.

We will select the entry of $W_{\mathrm{QKV}}$ with the largest absolute accumulated gradient. Calling it a **witness** gives us one scalar whose entire update we can reconstruct, while the full-model comparisons will ensure that the rest of the model follows the same rules.

### The output projection reuses the token embedding

After the final layer norm, `GPT.forward` computes:

```python
nn.functional.linear(self.ln_f(x), self.wte.weight)
```

This is **weight tying**. The token embedding table has shape $(V,D)=(65,32)$. At the input, indexing it selects a width-32 vector for each character. At the output, its 65 rows score each final hidden vector against every possible next character.

The resulting logits therefore have shape:

$$(B,T,V)=(5,32,65).$$

One parameter table participates in both operations. During backward, its gradient contributions through the input lookup and output scoring add. Weight tying is not a second embedding table with synchronized values; it is the same parameter used on two paths.

The [attention note]({{< relref "posts/ml/2026-09-20-1-attention-turning-token-vectors-into-context.markdown" >}}) explains how our selected QKV entry can influence those logits through earlier context. Here the important point is that every logit is differentiable with respect to the model's parameters, including that one entry.

---

## 4. Turn 160 token losses into one objective

For one target row $r$, let $z_r\in\mathbb{R}^{65}$ be its logits and $y_r$ the integer ID of the observed next character. The predicted probability of that character is:

$$p_{r,y_r}=\frac{e^{z_{r,y_r}}}{\sum_{c=1}^{65}e^{z_{r,c}}}.$$

The mean cross-entropy over all 160 rows is:

$$L=-\frac1{160}\sum_{r=1}^{160}\log p_{r,y_r}.$$

In code, the logits' first two axes are flattened to $(160,65)$ and the targets to $(160,)$. Each logits row is then aligned with exactly one target ID. On the initial model and this batch, the measured mean loss is $19.532392501831055$.

The forward value alone does not update anything. Backward differentiates this scalar objective with respect to every parameter on its computation path.

---

## 5. Accumulate unequal microbatches without changing the objective

Suppose memory allows us to evaluate only two windows and then three windows at a time. The first microbatch has 64 targets and the second has 96. We still want the mean over all 160, not the average of two microbatch means.

Let $S_1$ and $S_2$ be the sums of token losses in the two microbatches. Then:

$$L=\frac{S_1+S_2}{160}
=\frac{S_1}{160}+\frac{S_2}{160}.$$

The lab measures the two weighted scalar contributions as:

| microbatch | targets | weighted loss contribution |
|---|---:|---:|
| windows 0 and 1 | 64 | 7.92805767 |
| windows 2, 3, and 4 | 96 | 11.60433388 |

Their sum is approximately $19.532392$, matching the full-batch loss once display rounding is allowed for.

Backward is linear, so:

$$\nabla L
=\nabla\left(\frac{S_1}{160}\right)
+\nabla\left(\frac{S_2}{160}\right).$$

The implementation backpropagates $S_1/160$, releases that microbatch's computation graph, and then backpropagates $S_2/160$ at the **same weights**. No optimizer step occurs between them. PyTorch adds both contributions into the same `.grad` buffers.

```text
64 targets: S₁ / 160 ──backward──┐
                                 ├──► accumulated .grad tensors
96 targets: S₂ / 160 ──backward──┘              │
                                                ▼
                                         one global clip
                                                │
                                                ▼
                                         one AdamW update
```

If we instead computed each microbatch's own mean and averaged the two means equally, the first 64 targets would supply half the total weight despite representing only 40 percent of the target positions.

The lab checks the mechanism against a twin that receives one ordinary full-batch backward pass. Across all 28 gradient tensors, the largest absolute discrepancy is:

$$2.384185791015625\times10^{-7}.$$

This is numerical agreement within the lab's tolerances, not bitwise identity. Floating-point additions grouped by different microbatch shapes can occur in different orders. The mathematical objective is the same; the reduction order is not.

That full-gradient comparison matters. An optimizer can faithfully apply a wrongly accumulated gradient, so checking only the final AdamW formula would not validate the path that produced its input.

---

## 6. Clip the complete gradient once

The [clipping note]({{< relref "posts/ml/2026-11-30-11-gradient-clipping.markdown" >}}) derived the global rule. Here the threshold is $C=1$, and the accumulated gradient has pre-clip norm:

$$N=5.63160229.$$

Every gradient tensor therefore receives the common scale:

$$s=\min\left(1,\frac1N\right)=0.17756936.$$

For our selected QKV coordinate, the gradient changes from:

$$-0.08903134\quad\longrightarrow\quad-0.01580923.$$

Multiplying the first value by $s$ gives the second up to displayed rounding. The sign and the relative direction of the complete gradient survive; its global norm becomes 1.

Every other trainable gradient entry receives that same scale. Our witness is not specially clipped because it has the largest absolute QKV gradient. Selecting it only gives us a convenient scalar to follow.

After this operation, the `.grad` buffer contains $g=-0.01580923$ for the witness. That applied value—not the earlier $-0.08903134$—is what the optimizer will read.

---

## 7. Separate model state, gradient state, and optimizer state

Before calculating the write, identify what information already exists:

| state | contents here | lifetime |
|---|---|---|
| model weights | the current 28,576 parameters | persist across forward passes and updates |
| gradient buffers | this batch's accumulated, now clipped derivatives | cleared before another accumulation |
| AdamW moments | one first and second moment per coordinate | persist across optimizer updates |
| optimizer and schedule counters | step position and current learning rate | determine bias correction and later rates |

The selected weight's old value is:

$$w_0=0.1379450709.$$

The optimizer settings are:

$$\eta=0.00025,\qquad
\lambda=0.01,\qquad
\epsilon=10^{-8}.$$

Because this is a fresh optimizer, $m_0=v_0=0$ and its step count is zero. That is different from resuming an interrupted run. Restoring trained weights while creating a fresh AdamW optimizer may define a useful new experiment, but it does not reproduce the interrupted run's state.

For this first update, we need no earlier batch history. The current weight, clipped gradient, optimizer hyperparameters, and zero-initialized moments are sufficient.

---

## 8. Predict the AdamW write with pencil arithmetic

For one coordinate, Adam's raw moment updates are:

$$m_1=(1-\beta_1)g$$

$$v_1=(1-\beta_2)g^2.$$

Bias correction divides by $1-\beta_1$ and $1-\beta_2$ respectively. On this first step, the corrected moments therefore simplify to:

$$\hat m_1=g,\qquad \hat v_1=g^2.$$

The adaptive direction is:

$$a_1=\frac{\hat m_1}{\sqrt{\hat v_1}+\epsilon}
=\frac{g}{\lvert g\rvert+\epsilon}.$$

Our gradient is negative, so this direction is almost $-1$. Subtracting $\eta a_1$ will consequently **increase** the weight.

The complete AdamW update also includes decoupled weight decay:

$$w_1=(1-\eta\lambda)w_0-\eta a_1.$$

The decay factor is:

$$1-\eta\lambda
=1-(0.00025)(0.01)=0.9999975.$$

Now calculate the two signed contributions separately:

| contribution | arithmetic | signed value |
|---|---|---:|
| decay | $-\eta\lambda w_0$ | $-0.0000003449$ |
| adaptive | $-\eta g/(\lvert g\rvert+\epsilon)$ | $+0.0002499998$ |

The decay contribution is tiny because both $\eta$ and $\lambda$ are small. The adaptive contribution is almost $\eta$ itself because the first-step corrected direction has magnitude almost 1. It is not proportional to the raw gradient magnitude $0.01580923$.

Putting both contributions together:

$$w_{\mathrm{predicted}}
=0.1379450709-0.0000003449+0.0002499998
=0.1381947258.$$

The observed value after `optimizer.step()` is:

$$w_{\mathrm{observed}}=0.1381947249.$$

They agree within the lab's absolute tolerance of $10^{-7}$; the displayed values differ by approximately $9\times10^{-10}$. The pencil expression therefore accounts for the actual write, not merely its direction.

This also reinforces the previous note's warning about clipping. The global gradient was multiplied by approximately $0.1776$, but on a fresh AdamW optimizer the adaptive direction is still nearly $\operatorname{sign}(g)$. The first-step weight movement is not multiplied by $0.1776$ just because the gradient was.

---

## 9. Verify more than the witness

A single scalar prediction could conceal a problem elsewhere. The lab therefore performs three distinct checks:

1. **Accumulation check:** every microbatch-accumulated gradient tensor agrees with the full-batch twin within floating-point tolerance.
2. **Optimizer check:** the selected coordinate's predicted new weight agrees with AdamW's observed write.
3. **Whole-model check:** after clipping and stepping both twins, every updated parameter agrees within tolerance.

The third check matters because the microbatch and full-batch paths must produce the same model, not just the same witness. After the update, their largest absolute logit difference on the batch is:

$$5.7220458984375\times10^{-6}.$$

Again, this is numerical closeness rather than an exact mathematical identity between floating-point execution orders. Each check isolates a different possible mistake: target weighting, optimizer arithmetic, or a discrepancy elsewhere in the updated model.

---

## 10. What one exact update does not predict

The calculation worked because we froze everything relevant to one update:

- the old weights;
- the exact batch and target shift;
- the loss reduction and microbatch weights;
- the clipping threshold;
- the optimizer's moments, hyperparameters, and step count;
- the current learning rate.

After the write, that simplicity disappears. The next forward pass evaluates different weights. The next gradient can differ even on the same text. AdamW now has populated moments, so $g/(\lvert g\rvert+\epsilon)$ no longer describes its adaptive direction. A schedule may also assign a new rate.

We can still calculate the next update exactly once all of those inputs are known. What we cannot do is infer a long training trajectory from the first-step formula alone.

Nor does a faithful update tell us whether the update was useful. In a separate Lab 3.5 experiment, repeatedly optimizing one batch reduces its loss from $19.064627$ to $0.012848$. That establishes memorization of the repeated batch, not generalization to unseen text. Held-out loss is a different measurement requiring its own experiment.

The distinction is worth keeping:

```text
exact local mechanics:
    did the implementation perform the update we intended?

empirical training question:
    did a sequence of those updates improve the model we care about?
```

---

## 11. A checklist for reading another training loop

When you open a larger GPT implementation, try to locate the same boundaries before reading optimization tricks or distributed-training details:

1. **Target construction:** where does the next-token shift happen, and are targets aligned with logits?
2. **Loss reduction:** is the objective a sum or mean, and which positions are masked or counted?
3. **Accumulation:** what denominator does each microbatch backward use, and when are gradients cleared?
4. **Clipping:** is the norm global, per parameter, or something else? Is the logged value measured before or after rescaling?
5. **Parameter sharing:** is the output projection tied to the token embedding or independent?
6. **Optimizer groups:** which parameters share rates and decay settings, and which are excluded from decay?
7. **Persistent state:** do checkpoints restore moments, step counts, schedules, data order, and other state needed for the intended resume behavior?
8. **Evaluation:** which measurements concern training mechanics, and which concern held-out performance?

Our witness was in the first QKV projection. As another reading exercise, choose the output projection and trace it backward. In this model, that path leads directly to the token embedding table it reuses.

---

## 12. Summary

- Five windows of 32 positions create 160 next-character targets. The data pipeline's shift defines their alignment with the logits.
- The miniature GPT preserves a $(5,32,32)$ residual stream through two blocks and produces $(5,32,65)$ logits. Its packed QKV weight has shape $(96,32)$.
- Weight tying uses the same $(65,32)$ table for input embeddings and output scores; gradients from both uses add.
- Unequal microbatches reproduce the full-batch mean when each loss sum is divided by the total target count before backward.
- Lab 3.5 verifies all 28 accumulated gradient tensors against a full-batch twin, with a largest absolute discrepancy of approximately $2.384\times10^{-7}$.
- Global clipping scales the full gradient by $0.17756936$. The selected coordinate's gradient becomes $-0.01580923$.
- With fresh AdamW moments, bias correction gives $\hat m_1=g$ and $\hat v_1=g^2$. The adaptive direction is therefore $g/(\lvert g\rvert+\epsilon)$.
- Decay and adaptive contributions predict $0.1381947258$; the observed weight is $0.1381947249$.
- Exact local accounting does not predict a training trajectory or establish generalization. Later gradients, optimizer moments, and validation performance require their own measurements.

---

## 13. Exercises — reasoning only

1. A batch has eight windows of 64 input positions. What are the input, target, and logits shapes if the vocabulary has 128 tokens? How many target positions contribute to the mean loss?
2. Why do `x[:, 1:]` and `y[:, :-1]` overlap in this data pipeline? What would a second accidental shift change?
3. For $D=64$ and $H=8$, what are the packed QKV weight shape, each head's width, and the attention-score shape for a batch with $B=3$ and $T=16$?
4. Why does the tied token embedding receive gradient contributions through two different paths?
5. Two microbatches have 40 and 120 targets with loss sums 100 and 420. Write the two scalar losses that should be passed to backward to reproduce the full-batch mean.
6. Why is averaging those two microbatch means equally not equivalent? Which microbatch would receive too much influence per target?
7. A selected coordinate has accumulated gradient $-0.2$, and global clipping applies scale $0.25$. What gradient does AdamW receive?
8. On the first AdamW step, why do $\hat m_1$ and $\hat v_1$ simplify to $g$ and $g^2$ even though the raw moments contain $\beta_1$ and $\beta_2$?
9. A fresh AdamW optimizer receives $g=-0.03$ for weight $w_0=0.5$. With $\eta=0.001$, $\lambda=0.1$, and negligible $\epsilon$, estimate the decay contribution, adaptive contribution, and new weight.
10. Why would the same calculation be insufficient on the second optimizer update, even if the new gradient were known?
11. Why can two mathematically equivalent accumulation paths produce tiny floating-point differences? Why is that different from using the wrong target denominator?
12. In the spike experiment from the previous note, the raw and clipped runs diverge on later batches. Which pieces of state from this note explain why restoring weights alone would not restore their shared trajectory?
13. Why does a very low loss after repeatedly training on one batch not establish that the model will predict unseen text well?

---

## 14. What comes next

We traced the output projection back to the token embedding it shares. Follow that embedding forward once more. Before the first block, this miniature adds a learned position vector to every token vector, allowing attention to operate on position-aware representations.

Now imagine opening another decoder and finding no position embedding added at all. The queries and keys still form dot products. Where could those scores obtain information about the distance between two tokens?

That question leads to [rotary positions]({{< relref "posts/ml/2026-11-30-13-rotary-positions.markdown" >}}), where rotating pairs of query and key coordinates makes relative position appear inside the attention score itself.

**Reading:**

- Radford et al., [*Language Models are Unsupervised Multitask Learners*](https://cdn.openai.com/better-language-models/language_models_are_unsupervised_multitask_learners.pdf) (2019) — the GPT-2 model report.
- PyTorch documentation, [*Automatic Differentiation with `torch.autograd`*](https://pytorch.org/docs/stable/autograd.html) — computation graphs, backward, and gradient accumulation.
