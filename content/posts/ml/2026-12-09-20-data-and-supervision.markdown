---
title: "From Documents to Targets: Tokenization, Packing, and Chat Masks"
date: 2026-12-09T00:02:00+05:30
description: "Train a tiny byte-level BPE tokenizer, pack documents into next-token rows, and align assistant and tool-output masks with shifted labels."
categories: ["ml"]
tags: ["ml", "training", "tokenization", "bpe", "sft", "data"]
---

# From Documents to Targets: Tokenization, Packing, and Chat Masks

The [Muon note]({{< relref "posts/ml/2026-12-09-19-muon.markdown" >}}) derived what an optimizer does with a gradient. It left an upstream question unresolved: which objective produced that gradient?

A language-model training loop does not receive “text” in an abstract sense. It receives integer rows, aligned targets, and a decision about which target positions count.

```text
documents
   │
   ├── train/validation split
   ▼
tokenizer fitting and ordered merges
   ▼
document IDs + boundary markers
   ▼
packed rows of T + 1 IDs
   ▼
inputs row[:-1] and targets row[1:]
   ▼
optional chat mask applied to shifted targets
   ▼
mean loss over supervised positions
```

Each arrow can silently change the learning problem. We will build a tiny example in which every transformation can be inspected and inverted. The executable companion is [Lab 3.11]({{< relref "posts/ml/labs/2026-12-09-lab-3-11-data-and-supervision" >}}).

---

## 1. Split before learning tokenizer statistics

Use eight training documents and two validation documents from a small animal corpus. The first training document is:

```text
the cat sat on the mat.
```

One validation document is:

```text
the dog ate the fish in the garden.
```

The exact strings are disjoint. More importantly, the tokenizer is fit on training documents only.

A tokenizer does not contain model weights, but it still learns from data: its vocabulary and merges summarize training text. Fitting it on validation text would let validation statistics influence the representation being evaluated. That may be less obvious than training on validation labels, but it violates the same separation.

For a real corpus, provenance and near-duplicate analysis must go further than checking exact strings. This tiny lab establishes the ordering, not a complete decontamination procedure.

---

## 2. Train byte-level BPE from adjacent pairs

Start with IDs 0–255 for individual bytes. This guarantees an initial representation for every UTF-8 string. Reserve ID 256 for `BOS`, a document-start marker added later by the loader.

At each merge iteration:

1. Count adjacent ID pairs across the training documents.
2. Choose the most frequent pair, breaking ties by numeric pair order.
3. Assign it the next vocabulary ID.
4. Replace non-overlapping occurrences from left to right.
5. Record the merge and repeat.

The first learned pair in the lab is `(101, 32)`, representing `e` followed by a space. It becomes ID 257:

```text
merge 1: (e, space) -> ID 257, bytes "e "
merge 2: (h, ID 257) -> ID 258, bytes "he "
merge 3: (t, ID 258) -> ID 259, bytes "the "
```

Later merges can therefore contain earlier tokens. The merge list is **ordered**: replaying later rules before their prerequisites would produce a different encoding.

Non-overlap also matters. In `(a,a,a)`, merging `(a,a)` left to right produces `(aa,a)`. It does not recursively collapse all three bytes in one rule.

After 24 merges, the vocabulary has 281 IDs including BOS. That is deliberately tiny; the purpose is to expose the complete merge table, not train a practical tokenizer.

### Verify text, not just shorter IDs

Define decoding by concatenating each token's learned byte string. Every training and validation document round-trips exactly:

$$\operatorname{decode}(\operatorname{encode}(s))=s.$$

This identity catches dropped or altered text. Compression alone would not.

The first training document shrinks from 23 UTF-8 bytes to 7 BPE tokens. Across all eight training documents, 227 bytes become 93 tokens, approximately 2.44 bytes per token. The two validation documents shrink from 68 bytes to 30 tokens, approximately 2.27 bytes per token, using only merges learned on training text.

This is a representation measurement, not a language-model score. A shorter token sequence does not guarantee easier prediction or better generalization.

---

## 3. Pack $T+1$ IDs for a $T$-position context

After encoding, prefix each document with BOS and concatenate the IDs. For context length $T$, take rows of $T+1$ consecutive IDs:

```text
row:    [z₀, z₁, z₂, ..., z_T]
input:  [z₀, z₁, ..., z_(T−1)]   = row[:-1]
target: [z₁, z₂, ..., z_T]       = row[1:]
```

At input position $t$, the model sees the prefix through $z_t$ and predicts $z_{t+1}$. Both tensors have length $T$. The overlap identity is

$$x_{t+1}=y_t,\qquad 0\le t<T-1.$$

The lab uses $T=12$ and non-overlapping complete rows. Its training stream contains 101 IDs, producing seven rows of 13 IDs and discarding the final incomplete chunk. Each row supplies 12 targets, for $7\times12=84$ targets.

A document boundary is represented by BOS, not by resetting the row. The model can predict the first text token after BOS and can predict a new document's BOS after previous content. Attention history is not automatically cleared between documents.

The simple stream packer allows a document to continue across rows. Nanochat's BOS-aligned best-fit loader makes a different packing choice: it attempts to keep rows aligned to document starts and crops documents to fill capacity. Do not treat one packer's occupancy or boundary guarantees as the other's.

### Packing versus padding

If each document occupied its own row padded to the longest length, the lab would need an $8\times17$ tensor. Its real-token occupancy would be

$$\frac{101}{8\times17}=0.742647.$$

The complete packed rows retain $91/101=0.900990$ of the source stream. These percentages have different denominators: one measures real tokens inside a padded tensor; the other measures source tokens retained after complete-row cropping.

A common comparison is tensor cells per target:

| representation | cells | targets | cells per target |
|---|---:|---:|---:|
| per-document padding | 136 | 93 | 1.462 |
| complete packed rows | 91 | 84 | 1.083 |

Packing discards a partial row here, so it has fewer total targets despite better occupancy. Neither calculation measures accelerator throughput. Kernel behavior, masking, and hardware remain separate questions.

---

## 4. Base pretraining and chat SFT supervise different behavior

For ordinary base rows, every shifted target contributes to next-token loss. A chat renderer needs another mask because not every token is behavior the assistant should imitate.

Consider this symbolic conversation:

```text
[BOS, <user>, Hi, <end>,
 <assistant>, Hello, <end>,
 <user>, Add, 2+2, <end>,
 <assistant>, <python>, 2+2, <python_end>,
 <output>, 4, <output_end>, and, done, <assistant_end>]
```

The mask stored beside each token answers:

**When this token appears as a target, should it contribute to loss?**

- User text and context-only markers: mask 0.
- Assistant-written text and assistant-authored Python call: mask 1.
- Tool output and its markers: mask 0.
- The final assistant-end marker: mask 1.

Supervising the Python call teaches the model to request a calculation. Masking the tool's output avoids treating environment-produced text as assistant-authored behavior. That output still enters later context.

This is an SFT objective. It is separate from base pretraining and from preference optimization or RL.

---

## 5. Apply the mask after the target shift

Let $m_t$ be the supervision mask attached to token $z_t$. At input position $t$:

```text
input:   z_t
target:  z_(t+1)
label:   z_(t+1) if m_(t+1) = 1, otherwise -1
```

The shift applies to both target IDs and mask entries.

The assistant's first text token `Hello` has token mask 1. When `<assistant>` is the input, `Hello` is the next-token target, so that input position receives a supervised label. By contrast, the `<assistant>` marker itself has mask 0 when it appears as the target after the user's `<end>`.

Those are different positions. “Mask assistant markers” is an imprecise instruction unless we say whether the marker is currently an input or a target.

The resulting symbolic label row is:

```text
[-1, -1, -1, -1, 5, 6, -1, -1, -1, -1,
 -1, 12, 13, 14, -1, -1, -1, 18, 19, 20]
```

Here integers are token positions for easy inspection; a real renderer uses vocabulary IDs. `-1` is the ignored label.

---

## 6. Check the loss and a negative control

For supervised set $S$, masked mean cross-entropy is

$$\mathcal L=-\frac1{|S|}\sum_{t\in S}\log p_{t,y_t}.$$

The denominator is the number of supervised targets, not all input positions. PyTorch's `ignore_index=-1` implements that selection.

The lab compares library cross-entropy with explicit log-softmax selection over mask-1 positions:

| objective | loss |
|---|---:|
| correctly masked | 3.173188285 |
| all positions unmasked | 3.612473999 |
| mask shifted one position | 3.248188285 |

The manual and library masked calculations agree. The shifted mask gives a different result, which is the desired negative control. If our deterministic losses could not distinguish the masks, the test would not expose an alignment bug.

This verifies objective arithmetic. It does not establish that one mask produces a better assistant; that requires training and evaluation.

---

## 7. A checklist for another data pipeline

When reading a trainer, locate these boundaries before studying optimizer details:

1. **Partition:** when were train, validation, and test separated?
2. **Tokenizer fitting:** which documents supplied vocabulary and merge statistics?
3. **Round trip:** can arbitrary held-out text be decoded exactly?
4. **Boundaries:** are BOS/EOS IDs inserted before or after ordinary tokenization?
5. **Packing:** can documents cross rows, and does each row have a start marker?
6. **Shift:** which row slices become inputs and targets?
7. **Mask:** does the mask describe input positions or target tokens, and is it shifted accordingly?
8. **Reduction:** is the denominator all positions or only supervised positions?
9. **Evaluation units:** does a loss per token cover the same amount of source text across tokenizers?

The final question leads directly to bits per byte in [Lab 3.13]({{< relref "posts/ml/labs/2026-12-09-lab-3-13-evaluation-and-scaling" >}}).

---

## 8. Summary

- Tokenizer fitting belongs after the data split and uses training documents only.
- Byte-level BPE starts with a complete byte representation and learns ordered adjacent-pair merges.
- Exact decoding and sequence length are separate checks; compression is not model quality.
- Rows of $T+1$ IDs create aligned input and target tensors of length $T$.
- Packing reduces empty tensor cells but makes its own boundary and cropping tradeoffs.
- Base pretraining and chat SFT use different supervision rules.
- Chat masks move with shifted targets. Tool calls can be supervised while tool output remains unsupervised context.
- Masked loss divides by supervised target count, and a deliberately shifted mask should produce a detectable objective change.

### Exercises

1. Why can fitting a tokenizer on validation text violate evaluation separation even though no model weights are updated?
2. A merge represents `he `. What earlier merges must exist before `the ` can be formed by merging `t` with it?
3. Why does BPE encoding need to preserve merge order?
4. A stream has 100 IDs and rows have capacity 17. How many complete rows and targets result at $T=16$?
5. Write input and target rows for `[BOS, A, B, C, D]` with $T=4$.
6. Why does BOS not reset causal attention between packed documents?
7. If 20 targets have mask 1 out of 80 positions, what denominator should masked mean loss use?
8. Token $z_{t+1}$ has mask 1 but $z_t$ has mask 0. Can input position $t$ still have a supervised label? Explain.
9. Why supervise an assistant-authored Python call but not the returned Python output?
10. Why is token perplexity difficult to compare across two tokenizers on the same corpus?

### Where this leads

We now have a defined objective and an exact data order. The next question concerns persistence: after 40 updates, what state distinguishes loading a useful set of weights from continuing the same training trajectory?

[Continue to resumable training]({{< relref "posts/ml/2026-12-09-21-resumable-training.markdown" >}}), or run [Lab 3.12]({{< relref "posts/ml/labs/2026-12-09-lab-3-12-resumable-training" >}}).

**Reading:**

- Sennrich, Haddow, and Birch, [*Neural Machine Translation of Rare Words with Subword Units*](https://arxiv.org/abs/1508.07909).
- Karpathy, [*nanochat* tokenizer](https://github.com/karpathy/nanochat/blob/92d63d4e8bb4df75c3b71618f31ddde2378b2bcd/nanochat/tokenizer.py) and [dataloader](https://github.com/karpathy/nanochat/blob/92d63d4e8bb4df75c3b71618f31ddde2378b2bcd/nanochat/dataloader.py) at revision `92d63d4`.
