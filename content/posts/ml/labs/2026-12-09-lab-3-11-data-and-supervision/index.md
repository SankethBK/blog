---
title:  "Lab 3.11: Which Text Becomes a Training Target?"
date:   2026-12-09T00:00:00+05:30
categories: ["ml"]
tags: ["ml","lab","training","tokenization","bpe","sft","llm"]
---

# Lab 3.11: Which Text Becomes a Training Target?

**LLM internals series.** [Lab 3.10](/posts/ml/labs/2026-12-09-lab-3-10-muon/) accounted for a matrix update. But an optimizer can faithfully update the wrong objective. Before training and resuming a language model, we need to specify the examples, targets, and supervision boundaries.

We will build that path from a small document set:

1. Split documents into train and validation partitions **before** tokenizer fitting.
2. Train a byte-level BPE tokenizer from pair counts and verify exact decoding.
3. Pack tokenized documents into fixed rows and check the next-token shift.
4. Compare packing with per-document padding.
5. Render a chat with assistant and tool-output masks, then align that mask with shifted labels.
6. Verify masked cross-entropy and show how a one-position mask error changes the objective.

The claim is not that this toy tokenizer produces a good language model. It is narrower: **tokenization, packing, and masking are deterministic transformations we can invert or account for position by position.** Generalization claims must wait for a trained model and held-out evaluation.

## 0. Setup and data partition

Use eight short training documents and two validation documents. The validation text shares vocabulary and style with training, which makes it useful for testing tokenization—not for estimating performance on arbitrary English. No tokenizer statistics will be collected from validation.

```python
from collections import Counter
from pathlib import Path
import json
import math

import matplotlib.pyplot as plt
import numpy as np
import torch
from torch.nn import functional as F

from llm_lab.experiments import record, show

SEED = 311
np.random.seed(SEED)
torch.manual_seed(SEED)
torch.set_num_threads(1)

train_documents = [
    "the cat sat on the mat.",
    "the cat ate the fish.",
    "the dog sat on the rug.",
    "a cat and a dog played in the garden.",
    "the fish swam in the pond.",
    "a dog chased the cat in the garden.",
    "the cat and the dog slept on the mat.",
    "the bird sat in the tree.",
]
validation_documents = [
    "the dog ate the fish in the garden.",
    "a bird and a cat sat in the tree.",
]
assert not set(train_documents) & set(validation_documents)
print(f"documents: {len(train_documents)} train, {len(validation_documents)} validation")
print("device=cpu | tokenizer fitting uses train documents only")
```

    documents: 8 train, 2 validation
    device=cpu | tokenizer fitting uses train documents only


## 1. Train byte-level BPE from pair counts

Start with one ID for each possible byte, so every UTF-8 string has a known initial representation. Reserve ID 256 for a document-start marker, `BOS`. At each training iteration:

1. Count every adjacent pair inside each training document.
2. Select the most frequent pair, breaking ties by the pair's numeric IDs.
3. Allocate the next vocabulary ID.
4. Replace each non-overlapping occurrence of that pair with the new ID.

For a pair $(a,b)$, non-overlap matters. In the sequence $(a,a,a)$, the left-to-right merge produces $(ab,a)$, not one recursive token. New merges can combine earlier tokens, producing successively longer byte strings.

We will use 24 merges, far below a practical vocabulary size, so the complete learned merge table remains inspectable.

```python
BOS = 256
BASE_VOCAB = 257

def initial_ids(text):
    return list(text.encode("utf-8"))

def pair_counts(sequences):
    counts = Counter()
    for sequence in sequences:
        counts.update(zip(sequence, sequence[1:]))
    return counts

def merge_pair(sequence, pair, new_id):
    merged = []
    index = 0
    while index < len(sequence):
        if index + 1 < len(sequence) and (sequence[index], sequence[index + 1]) == pair:
            merged.append(new_id)
            index += 2
        else:
            merged.append(sequence[index])
            index += 1
    return merged

def train_bpe(documents, merge_count):
    sequences = [initial_ids(document) for document in documents]
    merges = []
    vocabulary = {index: bytes([index]) for index in range(256)}
    vocabulary[BOS] = b"<bos>"
    for new_id in range(BASE_VOCAB, BASE_VOCAB + merge_count):
        counts = pair_counts(sequences)
        assert counts, "no adjacent pairs remain"
        best_count = max(counts.values())
        pair = min(pair for pair, count in counts.items() if count == best_count)
        sequences = [merge_pair(sequence, pair, new_id) for sequence in sequences]
        merges.append((pair, new_id))
        vocabulary[new_id] = vocabulary[pair[0]] + vocabulary[pair[1]]
    return merges, vocabulary

def encode(text, merges):
    sequence = initial_ids(text)
    for pair, new_id in merges:
        sequence = merge_pair(sequence, pair, new_id)
    return sequence

def decode(ids, vocabulary):
    pieces = []
    for token_id in ids:
        assert token_id != BOS, "BOS is a boundary marker, not text"
        pieces.append(vocabulary[token_id])
    return b"".join(pieces).decode("utf-8")

merges, vocabulary = train_bpe(train_documents, merge_count=24)
print("rank | pair -> new ID | learned byte string | training pair count before merge")
training_sequences = [initial_ids(document) for document in train_documents]
for rank, (pair, new_id) in enumerate(merges, start=1):
    count = pair_counts(training_sequences)[pair]
    print(f"{rank:4d} | {pair} -> {new_id} | {vocabulary[new_id]!r} | {count}")
    training_sequences = [merge_pair(sequence, pair, new_id) for sequence in training_sequences]

for document in train_documents + validation_documents:
    encoded = encode(document, merges)
    assert decode(encoded, vocabulary) == document
print("round trips passed for every train and validation document")
print("vocabulary size including BOS:", BASE_VOCAB + len(merges))
```

    rank | pair -> new ID | learned byte string | training pair count before merge
       1 | (101, 32) -> 257 | b'e ' | 17
       2 | (104, 257) -> 258 | b'he ' | 16
       3 | (116, 258) -> 259 | b'the ' | 16
       4 | (97, 116) -> 260 | b'at' | 11
       5 | (32, 259) -> 261 | b' the ' | 9
       6 | (260, 32) -> 262 | b'at ' | 8
       7 | (110, 261) -> 263 | b'n the ' | 7
       8 | (99, 262) -> 264 | b'cat ' | 5
       9 | (32, 115) -> 265 | b' s' | 4
      10 | (100, 111) -> 266 | b'do' | 4
      11 | (105, 263) -> 267 | b'in the ' | 4
      12 | (266, 103) -> 268 | b'dog' | 4
      13 | (97, 32) -> 269 | b'a ' | 3
      14 | (110, 100) -> 270 | b'nd' | 3
      15 | (111, 263) -> 271 | b'on the ' | 3
      16 | (114, 100) -> 272 | b'rd' | 3
      17 | (259, 264) -> 273 | b'the cat ' | 3
      18 | (32, 267) -> 274 | b' in the ' | 2
      19 | (97, 270) -> 275 | b'and' | 2
      20 | (97, 272) -> 276 | b'ard' | 2
      21 | (101, 100) -> 277 | b'ed' | 2
      22 | (101, 110) -> 278 | b'en' | 2
      23 | (102, 105) -> 279 | b'fi' | 2
      24 | (103, 276) -> 280 | b'gard' | 2
    round trips passed for every train and validation document
    vocabulary size including BOS: 281


The merge list is ordered. Encoding a new document must replay merges in that same order: applying a later merge before an earlier one can make its input pair unavailable. The vocabulary's byte strings let us verify decoding exactly; compression alone would not catch a tokenizer that silently drops or changes text.

BOS is added by the data pipeline after BPE encoding. It never participates in pair learning and cannot decode to user text.

## 2. Measure compression without confusing it with model quality

A longer learned token can represent several bytes. Compare raw byte count with BPE token count for each document. Validation documents can benefit from merges learned on training text, but unseen byte sequences still fall back to their byte tokens.

```python
all_documents = train_documents + validation_documents
byte_lengths = np.array([len(document.encode("utf-8")) for document in all_documents])
bpe_lengths = np.array([len(encode(document, merges)) for document in all_documents])
split_labels = ["train"] * len(train_documents) + ["validation"] * len(validation_documents)

for document, split, raw, encoded in zip(all_documents, split_labels, byte_lengths, bpe_lengths):
    print(f"{split:10s} bytes={raw:2d} BPE={encoded:2d} ratio={raw / encoded:.3f} | {document}")
print("mean bytes per BPE token, train:", byte_lengths[:8].sum() / bpe_lengths[:8].sum())
print("mean bytes per BPE token, validation:", byte_lengths[8:].sum() / bpe_lengths[8:].sum())
assert np.all(bpe_lengths <= byte_lengths)
```

    train      bytes=23 BPE= 7 ratio=3.286 | the cat sat on the mat.
    train      bytes=21 BPE= 8 ratio=2.625 | the cat ate the fish.
    train      bytes=23 BPE= 9 ratio=2.556 | the dog sat on the rug.
    train      bytes=37 BPE=16 ratio=2.312 | a cat and a dog played in the garden.
    train      bytes=26 BPE=13 ratio=2.000 | the fish swam in the pond.
    train      bytes=35 BPE=14 ratio=2.500 | a dog chased the cat in the garden.
    train      bytes=37 BPE=14 ratio=2.643 | the cat and the dog slept on the mat.
    train      bytes=25 BPE=12 ratio=2.083 | the bird sat in the tree.
    validation bytes=35 BPE=13 ratio=2.692 | the dog ate the fish in the garden.
    validation bytes=33 BPE=17 ratio=1.941 | a bird and a cat sat in the tree.
    mean bytes per BPE token, train: 2.4408602150537635
    mean bytes per BPE token, validation: 2.2666666666666666


```python
fig, ax = plt.subplots(figsize=(10, 3.8))
positions = np.arange(len(all_documents))
ax.bar(positions - 0.18, byte_lengths, width=0.36, color="#999999", label="UTF-8 bytes")
ax.bar(positions + 0.18, bpe_lengths, width=0.36, color="#3568a9", label="BPE tokens")
ax.axvline(7.5, color="black", linestyle="--", linewidth=0.8)
ax.text(3.5, max(byte_lengths) + 1, "train", ha="center")
ax.text(8.5, max(byte_lengths) + 1, "validation", ha="center")
ax.set(xlabel="document index", ylabel="sequence length", title="The same learned merges apply to unseen documents")
ax.set_xticks(positions)
ax.legend(frameon=False)
show(311, "tokenization_lengths")
```


    
![png](11_data_and_supervision_8_0.png)
    


This is a tokenizer measurement, not perplexity. A model's loss per token cannot be compared fairly across tokenizers without accounting for how much text each token represents. Lab 3.13 will therefore report bits per byte in addition to token-level cross-entropy.

## 3. Pack documents and align inputs with targets

Prefix every document with BOS and concatenate its encoded tokens into a stream. For a context length $T$, each training row needs $T+1$ IDs. We take consecutive, non-overlapping chunks of capacity $T+1$; the final incomplete chunk is discarded in this minimal loader.

```text
stream: [BOS, document 0 tokens..., BOS, document 1 tokens..., ...]
row:    T + 1 consecutive IDs
input:  row[:-1]   (T IDs)
target: row[1:]    (T IDs)
```

This simple stream packer allows a row to continue a document from the previous row. Nanochat's BOS-aligned best-fit loader makes a different packing choice. The essential invariant here is the shift, not a claim to reproduce that loader.

```python
def document_stream(documents, merges):
    stream = []
    document_ids = []
    for document in documents:
        ids = [BOS] + encode(document, merges)
        document_ids.append(ids)
        stream.extend(ids)
    return stream, document_ids

def pack_stream(stream, capacity):
    complete = len(stream) // capacity
    return np.array(stream[:complete * capacity], dtype=np.int64).reshape(complete, capacity)

CONTEXT = 12
train_stream, train_document_ids = document_stream(train_documents, merges)
validation_stream, validation_document_ids = document_stream(validation_documents, merges)
train_rows = pack_stream(train_stream, CONTEXT + 1)
validation_rows = pack_stream(validation_stream, CONTEXT + 1)

example = train_rows[0]
x, y = example[:-1], example[1:]
assert np.array_equal(x[1:], y[:-1])
assert len(example) == CONTEXT + 1 and len(x) == len(y) == CONTEXT
print("stream tokens:", len(train_stream), "| complete rows:", train_rows.shape)
print("validation rows:", validation_rows.shape)
print("row IDs:   ", example.tolist())
print("input IDs: ", x.tolist())
print("target IDs:", y.tolist())
print("row text fragments:")
for position, token_id in enumerate(example):
    label = "<bos>" if token_id == BOS else vocabulary[token_id].decode("utf-8")
    print(f"packed position {position:2d}: ID {token_id:3d} -> {label!r}")
```

    stream tokens: 101 | complete rows: (7, 13)
    validation rows: (2, 13)
    row IDs:    [256, 273, 115, 262, 271, 109, 260, 46, 256, 273, 260, 257, 259]
    input IDs:  [256, 273, 115, 262, 271, 109, 260, 46, 256, 273, 260, 257]
    target IDs: [273, 115, 262, 271, 109, 260, 46, 256, 273, 260, 257, 259]
    row text fragments:
    packed position  0: ID 256 -> '<bos>'
    packed position  1: ID 273 -> 'the cat '
    packed position  2: ID 115 -> 's'
    packed position  3: ID 262 -> 'at '
    packed position  4: ID 271 -> 'on the '
    packed position  5: ID 109 -> 'm'
    packed position  6: ID 260 -> 'at'
    packed position  7: ID  46 -> '.'
    packed position  8: ID 256 -> '<bos>'
    packed position  9: ID 273 -> 'the cat '
    packed position 10: ID 260 -> 'at'
    packed position 11: ID 257 -> 'e '
    packed position 12: ID 259 -> 'the '


At input position $t$, the target is the token at packed position $t+1$. The model may therefore predict a document's first text token from BOS. Near a boundary, it may predict the next document's BOS from the preceding document. Packing does not reset attention between documents; it only inserts a learnable boundary marker.

The overlap assertion `x[1:] == y[:-1]` is necessary but not sufficient: an accidental second shift elsewhere could still destroy alignment. The explicit row printout makes the positions visible.

## 4. What does padding waste?

With per-document batches, short documents need padding up to the batch's maximum length. Padding positions can be masked, but they still occupy tensor shapes and often computation. Packing instead places real tokens into those positions.

For a controlled comparison, pad every training document to the longest document's tokenized length including BOS. Count only non-padding target positions in the padded representation. Compare that count with the complete packed rows over the same stream. The packed approach here discards a final partial row, so its target count can be slightly lower even while its occupancy is higher.

```python
longest = max(map(len, train_document_ids))
padded_occupancy = sum(map(len, train_document_ids)) / (len(train_document_ids) * longest)
packed_occupancy = train_rows.size / len(train_stream)
padded_targets = sum(length - 1 for length in map(len, train_document_ids))
packed_targets = train_rows.shape[0] * CONTEXT

print("document lengths including BOS:", list(map(len, train_document_ids)))
print(f"padded tensor shape would be ({len(train_document_ids)}, {longest})")
print(f"non-padding fraction with per-document padding: {padded_occupancy:.6f}")
print(f"fraction of stream retained by complete packed rows: {packed_occupancy:.6f}")
print(f"real next-token targets: padded={padded_targets}, packed={packed_targets}")
print(f"tensor cells per stored target: padded={len(train_document_ids) * longest / padded_targets:.3f}, "
      f"packed={train_rows.size / packed_targets:.3f}")
assert packed_occupancy > padded_occupancy
```

    document lengths including BOS: [8, 9, 10, 17, 14, 15, 15, 13]
    padded tensor shape would be (8, 17)
    non-padding fraction with per-document padding: 0.742647
    fraction of stream retained by complete packed rows: 0.900990
    real next-token targets: padded=93, packed=84
    tensor cells per stored target: padded=1.462, packed=1.083


```python
fig, axes = plt.subplots(1, 2, figsize=(10, 3.6))
axes[0].bar(["per-document\npadding", "complete\npacked rows"],
            [padded_occupancy, packed_occupancy], color=["#b35c44", "#3568a9"])
axes[0].set(ylim=(0, 1.05), ylabel="fraction of source/tensor positions retained", title="Occupancy under two batching choices")
axes[1].bar(["per-document\npadding", "complete\npacked rows"],
            [len(train_document_ids) * longest / padded_targets, train_rows.size / packed_targets],
            color=["#b35c44", "#3568a9"])
axes[1].set(ylabel="stored tensor cells per target", title="Packing reduces empty tensor cells")
show(311, "packing_occupancy")
```


    
![png](11_data_and_supervision_15_0.png)
    


The occupancy definitions are intentionally different denominators: padded occupancy measures real tokens inside a rectangular tensor; packed occupancy measures how much of the source stream survives complete-row cropping. The tensor-cells-per-target ratio supplies the common comparison.

Neither number measures accelerator utilization. Real throughput depends on kernels, masking, memory, and hardware.

## 5. Render chat supervision at the target boundary

Base pretraining normally assigns a target to every packed position. Chat SFT changes the objective: user text supplies context, while assistant behavior is supervised. Tool calls written by the assistant can be supervised; tool output is supplied by the environment and is not assistant-written behavior.

Use a symbolic token sequence so the mask boundary is easy to inspect:

```text
[BOS, <user>, Hi, <end>,
 <assistant>, Hello, <end>,
 <user>, Add 2+2, <end>,
 <assistant>, <python>, 2+2, <python_end>, <output>, 4, <output_end>, <assistant_end>]
```

The mask stored beside each ID answers: **when this ID appears as a target, should it contribute to loss?** User content, markers that only establish context, and tool output receive 0. Assistant text, the assistant-authored Python call, and the final assistant-end marker receive 1.

```python
chat_tokens = [
    "<bos>", "<user>", "Hi", "<end>",
    "<assistant>", "Hello", "<end>",
    "<user>", "Add", "2+2", "<end>",
    "<assistant>", "<python>", "2+2", "<python_end>",
    "<output>", "4", "<output_end>", "and", "done", "<assistant_end>",
]
chat_mask = np.array([
    0, 0, 0, 0,
    0, 1, 1,
    0, 0, 0, 0,
    0, 1, 1, 1,
    0, 0, 0, 1, 1, 1,
], dtype=np.int64)
assert len(chat_tokens) == len(chat_mask)

chat_inputs = chat_tokens[:-1]
chat_targets = np.array(chat_tokens[1:])
target_mask = chat_mask[1:].copy()
chat_labels = np.where(target_mask == 1, np.arange(1, len(chat_tokens)), -1)

print("input position | input token -> target token | target supervised | label")
for position, (source, target, supervised, label) in enumerate(zip(chat_inputs, chat_targets, target_mask, chat_labels)):
    print(f"{position:14d} | {source:12s} -> {target:13s} | {supervised:17d} | {label}")
print("supervised target count:", int(target_mask.sum()))
assert target_mask[1] == 0
assert chat_labels[3] == -1
assert chat_labels[4] == 5
assert target_mask[4] == 1
```

    input position | input token -> target token | target supervised | label
                 0 | <bos>        -> <user>        |                 0 | -1
                 1 | <user>       -> Hi            |                 0 | -1
                 2 | Hi           -> <end>         |                 0 | -1
                 3 | <end>        -> <assistant>   |                 0 | -1
                 4 | <assistant>  -> Hello         |                 1 | 5
                 5 | Hello        -> <end>         |                 1 | 6
                 6 | <end>        -> <user>        |                 0 | -1
                 7 | <user>       -> Add           |                 0 | -1
                 8 | Add          -> 2+2           |                 0 | -1
                 9 | 2+2          -> <end>         |                 0 | -1
                10 | <end>        -> <assistant>   |                 0 | -1
                11 | <assistant>  -> <python>      |                 1 | 12
                12 | <python>     -> 2+2           |                 1 | 13
                13 | 2+2          -> <python_end>  |                 1 | 14
                14 | <python_end> -> <output>      |                 0 | -1
                15 | <output>     -> 4             |                 0 | -1
                16 | 4            -> <output_end>  |                 0 | -1
                17 | <output_end> -> and           |                 1 | 18
                18 | and          -> done          |                 1 | 19
                19 | done         -> <assistant_end> |                 1 | 20
    supervised target count: 8


The alignment is the key operation. If token ID $z_t$ has supervision mask $m_t$, then

```text
input position t:   z_t
next-token target:  z_(t+1)
label:              z_(t+1) if m_(t+1) = 1, otherwise -1
```

Here `Hello` is produced as a target after the `<assistant>` input marker, so that input position receives a supervised label. The `<assistant>` marker itself is not a supervised target after `<end>` from the user turn. These are different positions and must not be conflated.

For this symbolic example, label numbers are simply token positions; a real renderer would use vocabulary IDs. The cross-entropy check below cares about labels and masks, not the numeric ID convention.

## 6. Verify masked loss and break the mask deliberately

Construct deterministic logits for each input position and a vocabulary large enough for the position-based labels. Compare three computations:

1. PyTorch cross-entropy with `ignore_index=-1`.
2. Explicit log-softmax selection over supervised positions only.
3. An incorrect mask shifted one position earlier.

The first two must agree. The third is a negative control: if it also agreed, our toy losses would not be sensitive enough to detect the alignment error.

```python
label_tensor = torch.from_numpy(chat_labels)
position_count = len(chat_labels)
vocab_size = position_count + 2
base_logits = torch.arange(position_count * vocab_size, dtype=torch.float64).reshape(position_count, vocab_size)
logits = (base_logits % 11) / 7

library_loss = F.cross_entropy(logits, label_tensor, ignore_index=-1)
supervised = torch.from_numpy(target_mask == 1)
selected = -F.log_softmax(logits, dim=-1).gather(1, label_tensor.clamp_min(0)[:, None]).squeeze(1)
manual_loss = selected[supervised].mean()
unmasked_loss = selected.mean()

shifted_mask = np.roll(target_mask, -1)
shifted_labels = np.where(shifted_mask == 1, chat_labels, -1)
shifted_loss = F.cross_entropy(logits, torch.from_numpy(shifted_labels), ignore_index=-1)

torch.testing.assert_close(library_loss, manual_loss)
assert not torch.isclose(library_loss, shifted_loss)
print(f"masked loss, library: {library_loss.item():.9f}")
print(f"masked loss, manual:  {manual_loss.item():.9f}")
print(f"unmasked mean over all positions: {unmasked_loss.item():.9f}")
print(f"one-position shifted-mask loss:   {shifted_loss.item():.9f}")
print("supervised positions:", supervised.sum().item(), "of", position_count)
print("labels changed by shifted mask:", int(np.sum(shifted_labels != chat_labels)))
```

    masked loss, library: 3.173188285
    masked loss, manual:  3.173188285
    unmasked mean over all positions: 3.612473999
    one-position shifted-mask loss:   3.248188285
    supervised positions: 8 of 20
    labels changed by shifted mask: 3


```python
fig, ax = plt.subplots(figsize=(12, 2.8))
colors = np.where(target_mask == 1, "#3568a9", "#dddddd")
ax.bar(np.arange(position_count), np.ones(position_count), color=colors)
ax.set_xticks(np.arange(position_count), chat_targets, rotation=60, ha="right", fontsize=8)
ax.set_yticks([])
ax.set(xlabel="target token at each input position", title="Blue targets contribute to chat SFT loss")
for position, supervised_value in enumerate(target_mask):
    ax.text(position, 0.45, str(supervised_value), ha="center", color="white" if supervised_value else "black")
show(311, "chat_supervision")
```


    
![png](11_data_and_supervision_22_0.png)
    


The shifted-mask loss is different, as intended. This does not tell us which mask produces a better assistant; it verifies that the implementation can distinguish the two objectives. A robust pipeline needs assertions at the renderer, target-shift, and loss-reduction boundaries.

## 7. Save tokenizer, rows, masks, and measurements

```python
record(
    311, "toy_bpe",
    merge_left=np.array([pair[0] for pair, _ in merges]),
    merge_right=np.array([pair[1] for pair, _ in merges]),
    merge_new_id=np.array([new_id for _, new_id in merges]),
    train_documents=np.array(train_documents), validation_documents=np.array(validation_documents),
    byte_lengths=byte_lengths, bpe_lengths=bpe_lengths,
)
record(
    311, "packed_rows",
    context=np.array(CONTEXT), bos=np.array(BOS),
    train_stream=np.array(train_stream), validation_stream=np.array(validation_stream),
    train_rows=train_rows, validation_rows=validation_rows,
    padded_occupancy=np.array(padded_occupancy), packed_occupancy=np.array(packed_occupancy),
    padded_targets=np.array(padded_targets), packed_targets=np.array(packed_targets),
)
record(
    311, "chat_supervision",
    chat_tokens=np.array(chat_tokens), token_mask=chat_mask,
    target_mask=target_mask, labels=chat_labels, shifted_labels=shifted_labels,
    masked_loss=np.array(library_loss.item()), unmasked_loss=np.array(unmasked_loss.item()),
    shifted_mask_loss=np.array(shifted_loss.item()),
)
print(json.dumps(json.loads(Path("checkpoints/lab311/manifest.json").read_text()), indent=2))
```

    [
      {
        "name": "toy_bpe",
        "step": null,
        "time": "2026-12-09 12:25:50",
        "metrics": {},
        "arrays": {
          "merge_left": [
            24
          ],
          "merge_right": [
            24
          ],
          "merge_new_id": [
            24
          ],
          "train_documents": [
            8
          ],
          "validation_documents": [
            2
          ],
          "byte_lengths": [
            10
          ],
          "bpe_lengths": [
            10
          ]
        }
      },
      {
        "name": "packed_rows",
        "step": null,
        "time": "2026-12-09 12:25:50",
        "metrics": {},
        "arrays": {
          "context": [],
          "bos": [],
          "train_stream": [
            101
          ],
          "validation_stream": [
            32
          ],
          "train_rows": [
            7,
            13
          ],
          "validation_rows": [
            2,
            13
          ],
          "padded_occupancy": [],
          "packed_occupancy": [],
          "padded_targets": [],
          "packed_targets": []
        }
      },
      {
        "name": "chat_supervision",
        "step": null,
        "time": "2026-12-09 12:25:50",
        "metrics": {},
        "arrays": {
          "chat_tokens": [
            21
          ],
          "token_mask": [
            21
          ],
          "target_mask": [
            20
          ],
          "labels": [
            20
          ],
          "shifted_labels": [
            20
          ],
          "masked_loss": [],
          "unmasked_loss": [],
          "shifted_mask_loss": []
        }
      }
    ]


## Conclusion

We established the data invariants needed before training:

- The tokenizer was fit on training documents only, and every train and validation document round-tripped exactly.
- Ordered byte-pair merges shorten sequences without defining a language-model quality metric.
- Packed rows of $T+1$ IDs produce aligned input and target rows of length $T$.
- Packing and padding make different use of tensor cells; neither occupancy calculation is a throughput benchmark.
- Chat masks move with the shifted target. Assistant-authored calls and final markers can be supervised while tool output remains context.
- Masked PyTorch loss agrees with explicit supervised-position averaging, and a one-position mask shift produces a detectably different objective.

The next loose thread is state. Once these examples pass through a model and optimizer, which exact state must be saved so an interrupted run continues the same trajectory? [Lab 3.12](/posts/ml/labs/2026-12-09-lab-3-12-resumable-training/) will train a small base model and test that question directly.

**Reproduce:** run `11_data_and_supervision.ipynb` from `labs/ml/llm-internals/`. Figures are in `figures/lab311/`; merge tables, packed rows, masks, and losses are in `checkpoints/lab311/`.

**Reading:** Sennrich et al., [Neural Machine Translation of Rare Words with Subword Units](https://arxiv.org/abs/1508.07909); the [pinned nanochat tokenizer](https://github.com/karpathy/nanochat/blob/92d63d4e8bb4df75c3b71618f31ddde2378b2bcd/nanochat/tokenizer.py) and [dataloader](https://github.com/karpathy/nanochat/blob/92d63d4e8bb4df75c3b71618f31ddde2378b2bcd/nanochat/dataloader.py).
