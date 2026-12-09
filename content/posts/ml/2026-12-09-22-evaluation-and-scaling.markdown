---
title: "Evaluation and Scaling: What Does a Lower Loss Actually Establish?"
date: 2026-12-09T00:06:00+05:30
description: "Select a tiny GPT checkpoint on validation, evaluate test loss and bits per byte, preserve a negative result, and derive parameter, token and FLOP budgets."
categories: ["ml"]
tags: ["ml", "evaluation", "perplexity", "bits-per-byte", "scaling", "chinchilla"]
---

# Evaluation and Scaling: What Does a Lower Loss Actually Establish?

The [resumable-training note]({{< relref "posts/ml/2026-12-09-21-resumable-training.markdown" >}}) verified a complete optimization trajectory. Its validation loss fell from 21.29 to 11.97. The checkpoint mechanics worked. But those numbers are much larger than the uniform-character loss

$$\log 65=4.1744.$$

So we cannot call the run a useful language model merely because its curve points down.

[Lab 3.13]({{< relref "posts/ml/labs/2026-12-09-lab-3-13-evaluation-and-scaling" >}}) evaluates the snapshots and keeps the negative result. The central discipline is:

```text
training measurements
       │ optimize and diagnose
       ▼
validation measurements
       │ select one checkpoint
       ▼
test measurement
       │ report generalization once
       ▼
task-specific evaluation
       │ only if a real task and scoring rule exist
       ▼
claims proportional to the evidence
```

This note distinguishes exact formulas, local observations, and scaling arithmetic. None of them alone supplies a universal law.

---

## 1. Select on validation, not test

The lab saved model weights at updates 0, 40, 80, and 120. It evaluates 256 fixed validation windows at each snapshot:

| checkpoint | validation loss, nats/token |
|---:|---:|
| 0 | 21.394489 |
| 40 | 17.474911 |
| 80 | 13.437039 |
| 120 | **12.053419** |

The rule was fixed before reading test results: select the checkpoint with minimum validation loss. Update 120 wins. Its final-position learning rate did not guarantee that outcome; an overfit later checkpoint could have scored worse.

Only then does the lab evaluate update 120 on 256 fixed test windows. No exact 33-character test evaluation row occurs verbatim in the training text. That is a useful exact-overlap check, not proof against paraphrases, near-duplicates, or contamination elsewhere in the data supply chain.

The selected test loss is

$$\mathcal L_{\mathrm{test}}=12.23086166\ \text{nats/token}.$$

Test is slightly worse than validation, but the more important observation is that both remain far above the uniform-character reference.

---

## 2. Cross-entropy, perplexity, and bits per byte answer different unit questions

For target token $y_t$ with predicted probability $p_{t,y_t}$, mean natural-log cross-entropy is

$$\mathcal L=-\frac1N\sum_{t=1}^N\log p_{t,y_t}.$$

### Token perplexity

Token perplexity is

$$\operatorname{PPL}=e^{\mathcal L}.$$

For the selected checkpoint:

$$\operatorname{PPL}=e^{12.23086166}\approx205,020.$$

This is the exponential of mean negative log probability. It is not a literal count of characters the model considers at every position, and it is only directly comparable under compatible tokenization and target distributions.

### Bits per byte

Suppose the same targets contain $B$ UTF-8 bytes and total negative log likelihood $S=N\mathcal L$ nats. Bits per byte is

$$\operatorname{BPB}=\frac{S}{B\ln2}
=\frac{\mathcal L}{\bar b\ln2},$$

where $\bar b=B/N$ is mean target bytes per token.

The lab computes $B$ from its target IDs rather than assuming it. Every character in this alphabet occupies one UTF-8 byte, and the batch has 8,192 targets and 8,192 target bytes. Therefore

$$\operatorname{BPB}=\frac{12.23086166}{\ln2}
=17.64540347.$$

The uniform-character reference is

$$\frac{\log65}{\ln2}=6.022368\ \text{bits/byte}.$$

The trained checkpoint is worse than that reference. BPB makes the poor compression result explicit in source-text units. It still does not make different datasets interchangeable: Shakespeare and source code have different intrinsic predictability.

---

## 3. Keep the negative result

It would be easy to tune the run until the curve crossed a convenient baseline and report only that version. That would hide the boundary exposed by the controlled experiment.

The selected checkpoint has:

| evaluation set | initial loss | selected loss |
|---|---:|---:|
| exact update-0 training batch | 22.014818 | 12.482651 |
| fixed training-region windows | 21.429518 | 12.115606 |
| validation windows | 21.394489 | 12.053419 |
| test windows | 21.295219 | 12.230862 |

Every set improves relative to initialization, yet the model remains weak in absolute terms. Also, test minus the exact seen-batch loss is **negative** here:

$$12.230862-12.482651=-0.251789.$$

So this run does not exhibit the simple “seen loss must be lowest” story. The update-0 batch was only one of many sampled batches, the model is undertrained, and different windows have different difficulty. A single gap does not diagnose memorization or overfitting.

The honest conclusion is narrow: the pipeline optimizes and resumes correctly, but 30,720 tokens with this schedule did not produce a useful character predictor. This is a verified training implementation with an unsuccessful model, not a hidden success and not evidence that the architecture cannot learn with a better budget.

---

## 4. Use controls to check evaluation sensitivity

Preserve the test inputs and logits but randomly permute all target IDs. This breaks next-token alignment without changing the target marginal multiset.

| evaluation | loss |
|---|---:|
| aligned test targets | 12.230862 |
| shuffled targets | 12.454757 |
| uniform-token reference | 4.174387 |

Aligned targets score better than shuffled targets, so the evaluation is sensitive to alignment. But both are much worse than uniform. The control does not rescue the model; it clarifies what the measurement detects.

A stronger next baseline would be a count bigram, as used in [Lab 3.2]({{< relref "posts/ml/labs/2026-11-24-lab-3-2-tiny-decoder" >}}). A weak uniform reference is a floor for interpretation, not a meaningful state-of-the-art comparator.

### Generated text is another kind of evidence

Both greedy and temperature-0.8 generation from `First Citizen:\n` produce a run of periods. This is compatible with a model that has moved probability mass toward a limited output pattern without learning Shakespeare's structure.

Generation is qualitative evidence. It can expose collapse or formatting behavior, but it does not replace held-out likelihood or a task benchmark. Likewise, a fluent sample would not prove semantic competence.

---

## 5. Derive the parameter budget before invoking scaling laws

For the lab's GPT-2-shaped miniature, let:

- $V$ be vocabulary size;
- $T$ be context length;
- $D$ be residual width;
- $L$ be block count.

Token and position embeddings contribute $VD+TD$ parameters. Each block contains $12D^2$ matrix weights and $13D$ bias/normalization parameters. Final LayerNorm contributes $2D$. With tied input/output embeddings:

$$P=VD+TD+L(12D^2+13D)+2D.$$

At $V=65,T=32,D=32,L=2$:

$$P=28,576.$$

Non-embedding parameters are

$$N=P-VD-TD=25,472.$$

The run used 30,720 tokens, so:

$$\frac{D_{\mathrm{tokens}}}{N}
=\frac{30,720}{25,472}\approx1.206.$$

The often-quoted Chinchilla compute-optimal reference is around 20 tokens per parameter for the regimes studied. Using non-embedding $N$ for this local comparison gives

$$20N=509,440\text{ tokens},$$

far above the lab's budget. This explains why the run is far from that scaling regime; it does **not** predict what loss 509,440 tokens would achieve. One trajectory cannot fit a scaling law.

“20:1” is not a universal law either. Data quality, repeated data, architecture, training recipe, and inference-cost objectives can change the preferred allocation.

---

## 6. Derive approximate compute, not an exact kernel count

A common dense-model training approximation is

$$C\approx6ND_{\mathrm{tokens}},$$

where $N$ counts non-embedding parameters. The factor 6 roughly accounts for forward and backward matrix-multiplication work.

For this run:

$$C\approx6(25,472)(30,720)
=4.69499904\times10^9\ \text{FLOP}.$$

This is an estimate, not a measured hardware instruction count. Attention-score operations, embeddings, normalization, activation functions, recomputation, and implementation details complicate it. Lab 3.12 separately uses all $P$ for a rough local throughput calculation; the parameter convention must be stated whenever numbers are compared.

At the hypothetical 20-token reference:

$$D_{\mathrm{tokens}}=20N
\quad\Longrightarrow\quad
C\approx120N^2.$$

| non-embedding $N$ | tokens at $20N$ | approximate $6ND$ |
|---:|---:|---:|
| $10^6$ | $2\times10^7$ | $1.2\times10^{14}$ FLOP |
| $10^7$ | $2\times10^8$ | $1.2\times10^{16}$ FLOP |
| $10^8$ | $2\times10^9$ | $1.2\times10^{18}$ FLOP |

Doubling both parameters and tokens multiplies approximate compute by four. This is arithmetic about a budget allocation, not an empirical prediction of model quality.

MFU would require measured achieved FLOP/s and a defensible device peak under comparable conditions. The lab does not report it.

---

## 7. Where GPT-3 and downstream evaluation fit

Next-token test loss asks how well a model predicts held-out text from its training distribution. GPT-3's few-shot evaluation asks a different question: can a large pretrained model perform a task from instructions and examples placed in its context?

A real downstream evaluation needs:

1. a defined task and dataset split;
2. an exact prompt or chat template;
3. answer generation or scoring rules;
4. answer extraction and a metric;
5. comparison baselines;
6. contamination and near-duplicate analysis;
7. variability across prompts or runs where relevant.

None was run in this milestone. We therefore make no claim about assistant capability, reasoning, instruction following, or few-shot learning.

Lower pretraining loss can correlate with downstream ability, but the relationship is task- and scale-dependent. It is not a substitute for measuring the task.

---

## 8. Summary

- Checkpoint selection used validation loss; update 120 was selected before test evaluation.
- The selected test loss is 12.230862 nats/token, with token perplexity about 205,020 and BPB 17.645403.
- These scores remain worse than a uniform-character reference. The negative result is preserved.
- Improvement relative to initialization does not establish a useful model, and one seen/held-out gap does not diagnose memorization.
- Shuffled targets provide an alignment control; generated periods expose weak qualitative behavior.
- The model has 28,576 total and 25,472 non-embedding parameters, trained for only 1.206 tokens per non-embedding parameter.
- Scaling arithmetic locates the run far below a 20:1 reference but cannot predict its loss at a larger budget.
- Downstream and assistant evaluation require tasks and controls that this milestone did not run.

### Exercises

1. Why should checkpoint selection finish before looking at test loss?
2. A model has mean loss 2 nats/token and targets average 3 bytes/token. Calculate token perplexity and BPB.
3. Why can two tokenizers make token-level perplexity difficult to compare while BPB addresses part of the unit mismatch?
4. A checkpoint improves from 20 to 12 nats/token but uniform loss is 4. What can and cannot be concluded?
5. Why does exact test-row non-overlap fail to rule out near-duplicate contamination?
6. Derive the miniature parameter formula's $12D^2$ contribution from QKV, attention output, and the two MLP matrices.
7. For $N=2\times10^6$ at 20 tokens per parameter, calculate tokens and approximate $6ND$ compute.
8. Why does doubling both $N$ and tokens multiply approximate compute by four?
9. What additional evidence would distinguish memorization from ordinary window-difficulty variation?
10. Design one downstream evaluation without using held-out test text to choose prompts or checkpoints.

### Where Milestone 2 leaves us

We now have a continuous path from matrix update to data objective, persistent training state, and held-out evaluation. The model itself is weak, but every major training decision is inspectable and reproducible.

The next systems arc can freeze model weights and change the question: how should many inference requests share computation and KV-cache memory? The existing [continuous-batching note]({{< relref "posts/ml/2026-11-24-7-continuous-batching.markdown" >}}) is the natural entry point, followed by serving measurements rather than more training claims.

**Reading:**

- Hoffmann et al., [*Training Compute-Optimal Large Language Models*](https://arxiv.org/abs/2203.15556).
- Brown et al., [*Language Models are Few-Shot Learners*](https://arxiv.org/abs/2005.14165).
- Radford et al., [*Language Models are Unsupervised Multitask Learners*](https://cdn.openai.com/better-language-models/language_models_are_unsupervised_multitask_learners.pdf).
