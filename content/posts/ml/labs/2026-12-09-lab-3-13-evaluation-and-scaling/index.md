---
title:  "Lab 3.13: What Does the Trained Model Actually Predict?"
date:   2026-12-09T00:00:00+05:30
categories: ["ml"]
tags: ["ml","lab","evaluation","perplexity","bits-per-byte","scaling","llm"]
---

# Lab 3.13: What Does the Trained Model Actually Predict?

**LLM internals series.** [Lab 3.12](/posts/ml/labs/2026-12-09-lab-3-12-resumable-training/) produced four model snapshots and proved that its restored run reproduced the uninterrupted trajectory. A decreasing training loss and a correct checkpoint are still not an evaluation.

We will now ask:

1. Which checkpoint has the lowest **validation** loss?
2. What does that checkpoint score on the untouched test split?
3. How do token cross-entropy, perplexity, and bits per byte relate?
4. How large is the gap between seen training windows and held-out text?
5. What text does the selected model generate, and what does a shuffled-target control score?
6. How do parameter, token, and FLOP budgets scale beyond this tiny run?

The evaluation rule is fixed before reading test results: **select one checkpoint by validation loss, then report its test loss.** We will not choose the checkpoint with the best test score. The broader claim is bounded: this is a character model trained for 30,720 tokens on Tiny Shakespeare, not an assistant benchmark or a fitted scaling law.

## 0. Load artifacts without retraining

Load the four NPZ snapshots from Lab 3.12 and reconstruct the same character splits. The test IDs are converted now, in this evaluation notebook. No optimizer state is needed for evaluation.

```python
from pathlib import Path
import json
import math

import matplotlib.pyplot as plt
import numpy as np
import torch
from torch.nn import functional as F

from llm_lab.experiments import corpus, loss, record, show, windows
from llm_lab.gpt import GPT

SEED = 313
CONTEXT = 32
np.random.seed(SEED)
torch.manual_seed(SEED)
torch.set_num_threads(1)

text = corpus()
train_end = 8 * len(text) // 10
validation_end = 9 * len(text) // 10
train_text = text[:train_end]
validation_text = text[train_end:validation_end]
test_text = text[validation_end:]

def load_snapshot(step):
    with np.load(f"checkpoints/lab312/model_step{step}.npz") as saved:
        alphabet = saved["alphabet"].tolist()
        model = GPT(len(alphabet), CONTEXT, 32, 4, 2)
        model.load_state_dict({name: torch.from_numpy(saved[name]) for name in model.state_dict()})
        model.eval()
    return model, alphabet

initial_model, alphabet = load_snapshot(0)
index = {character: position for position, character in enumerate(alphabet)}
assert set(validation_text + test_text) <= set(alphabet)
encode = lambda part: torch.tensor([index[character] for character in part], dtype=torch.long)
train_ids = encode(train_text)
validation_ids = encode(validation_text)
test_ids = encode(test_text)
character_bytes = np.array([len(character.encode("utf-8")) for character in alphabet], dtype=np.int64)

models = {}
for step in (0, 40, 80, 120):
    models[step], snapshot_alphabet = load_snapshot(step)
    assert snapshot_alphabet == alphabet

print("loaded checkpoints:", list(models))
print("alphabet size:", len(alphabet))
print("validation/test characters:", len(validation_ids), len(test_ids))
print("all characters use one UTF-8 byte:", bool(np.all(character_bytes == 1)))
```

    loaded checkpoints: [0, 40, 80, 120]
    alphabet size: 65
    validation/test characters: 111539 111540
    all characters use one UTF-8 byte: True


## 1. Build disjoint evaluation windows and check exact-row overlap

Use 256 evenly spaced windows from each split. A training window is not automatically a seen example: our fixed training-distribution evaluation windows need not coincide with the random training schedule. We therefore keep Lab 3.12's first actual training batch separately as a definitely seen set.

Check whether any 33-character test evaluation row occurs verbatim anywhere in the training text. This checks exact substring overlap only. It cannot detect paraphrases, near-duplicates, or contamination earlier in a larger data-supply chain.

```python
def evaluation_windows(ids, count=256):
    starts = torch.linspace(0, len(ids) - CONTEXT - 1, count).long()
    return windows(ids, starts, length=CONTEXT), starts

train_batch, train_eval_starts = evaluation_windows(train_ids)
validation_batch, validation_eval_starts = evaluation_windows(validation_ids)
test_batch, test_eval_starts = evaluation_windows(test_ids)

training_schedule = np.load("checkpoints/lab312/training_trace.npz")["training_starts"]
seen_starts = torch.from_numpy(training_schedule[0].reshape(-1))
seen_batch = windows(train_ids, seen_starts, length=CONTEXT)

exact_test_rows_in_train = []
for start in test_eval_starts.tolist():
    row = test_text[start:start + CONTEXT + 1]
    if row in train_text:
        exact_test_rows_in_train.append(start)

print("evaluation batch shapes:", tuple(test_batch[0].shape), tuple(test_batch[1].shape))
print("definitely seen batch shapes:", tuple(seen_batch[0].shape), tuple(seen_batch[1].shape))
print("exact test evaluation rows found in training text:", exact_test_rows_in_train)
print("first seen training window:\n", train_text[seen_starts[0]:seen_starts[0] + CONTEXT + 1])
```

    evaluation batch shapes: (256, 32) (256, 32)
    definitely seen batch shapes: (8, 32) (8, 32)
    exact test evaluation rows found in training text: []
    first seen training window:
      prevented, if to be;
    If not, how


## 2. Select on validation, then evaluate once on test

For mean next-token cross-entropy $\mathcal L$ in natural-log units, token perplexity is

$$\operatorname{PPL}=e^{\mathcal L}.$$

It is the exponential of mean negative log probability, not the number of equally likely characters the model literally considers at every position. Lower is better; comparisons are meaningful under the same tokenization and target distribution.

We first compute validation loss for every checkpoint and select the minimum. Only then do we evaluate that checkpoint on test.

```python
validation_scores = {}
for step, model in models.items():
    with torch.no_grad():
        validation_scores[step] = loss(model, validation_batch).item()

selected_step = min(validation_scores, key=validation_scores.get)
selected_model = models[selected_step]
with torch.no_grad():
    test_loss = loss(selected_model, test_batch).item()
    test_logits = selected_model(test_batch[0])

print("validation loss by checkpoint:", validation_scores)
print("selected checkpoint:", selected_step)
print(f"selected checkpoint test loss: {test_loss:.9f}")
print(f"selected checkpoint test perplexity: {math.exp(test_loss):.6f}")
```

    validation loss by checkpoint: {0: 21.394489288330078, 40: 17.474910736083984, 80: 13.437039375305176, 120: 12.05341911315918}
    selected checkpoint: 120
    selected checkpoint test loss: 12.230861664
    selected checkpoint test perplexity: 205019.764121


The selected step is an empirical result of this run. It should not be assumed to be the final checkpoint merely because cosine decay ended there. Validation selection exists to answer that question without consulting test performance.

## 3. Convert token nats to bits per byte

Perplexity and token loss depend on tokenization. If one tokenizer emits half as many tokens for the same text, a per-token score covers a different amount of source text.

For a batch with total negative log likelihood $S$ in nats and $B$ UTF-8 bytes in the target text,

$$\operatorname{BPB}=\frac{S}{B\ln 2}.$$

When mean token loss is $\mathcal L$, there are $N$ targets, and mean target bytes per token is $\bar b$,

$$\operatorname{BPB}=\frac{\mathcal L}{\bar b\ln 2}.$$

Our alphabet is entirely one-byte UTF-8, so $\bar b=1$ and conversion is just division by $\ln2$. We nevertheless compute the denominator from target IDs rather than assuming it. This metric does not make different datasets comparable; it removes a tokenization unit from this text-compression measurement.

```python
test_targets = test_batch[1]
target_byte_count = int(character_bytes[test_targets.numpy()].sum())
target_count = test_targets.numel()
total_nats = test_loss * target_count
bits_per_byte = total_nats / (target_byte_count * math.log(2))
direct_bpb = test_loss / math.log(2)
uniform_loss = math.log(len(alphabet))
uniform_bpb = uniform_loss / math.log(2)

np.testing.assert_allclose(bits_per_byte, direct_bpb)
print("test targets:", target_count, "| target UTF-8 bytes:", target_byte_count)
print(f"total test negative log likelihood: {total_nats:.6f} nats")
print(f"test bits per byte: {bits_per_byte:.9f}")
print(f"uniform-token reference: loss={uniform_loss:.6f}, perplexity={len(alphabet)}, bpb={uniform_bpb:.6f}")
print("selected checkpoint beats uniform-token reference:", test_loss < uniform_loss)
```

    test targets: 8192 | target UTF-8 bytes: 8192
    total test negative log likelihood: 100195.218750 nats
    test bits per byte: 17.645403468
    uniform-token reference: loss=4.174387, perplexity=65, bpb=6.022368
    selected checkpoint beats uniform-token reference: False


The uniform-token reference is $\log V$ nats per token. **This selected checkpoint remains worse than that reference.** Its validation improvement relative to initialization is real, but it has not yet become a useful text compressor. We keep this negative result rather than tuning until the story looks better: 30,720 training tokens at this schedule were insufficient even to cross a weak baseline.

A count-based baseline would be a stronger comparator; Lab 3.2 already used one for a tiny decoder. The immediate conclusion is about inadequate training, not a proven ceiling for this architecture.

## 4. Separate seen windows, training distribution, and held-out text

Evaluate the selected checkpoint on:

- the exact eight training windows from update zero;
- 256 fixed windows from the training region;
- the validation windows used for selection;
- the test windows.

Also evaluate the initial model on those same sets. The comparison distinguishes optimization on seen text from performance on unseen text, but it does not by itself prove memorization of every training example.

```python
batches = {
    "seen update-0 batch": seen_batch,
    "train-region windows": train_batch,
    "validation windows": validation_batch,
    "test windows": test_batch,
}
initial_scores = {}
selected_scores = {}
for name, batch in batches.items():
    with torch.no_grad():
        initial_scores[name] = loss(initial_model, batch).item()
        selected_scores[name] = loss(selected_model, batch).item()

for name in batches:
    print(f"{name:24s} initial={initial_scores[name]:.6f} selected={selected_scores[name]:.6f}")
seen_generalization_gap = selected_scores["test windows"] - selected_scores["seen update-0 batch"]
print(f"test minus seen-batch loss: {seen_generalization_gap:.6f}")
assert selected_scores["seen update-0 batch"] < initial_scores["seen update-0 batch"]
assert selected_scores["test windows"] < initial_scores["test windows"]
```

    seen update-0 batch      initial=22.014818 selected=12.482651
    train-region windows     initial=21.429518 selected=12.115606
    validation windows       initial=21.394489 selected=12.053419
    test windows             initial=21.295219 selected=12.230862
    test minus seen-batch loss: -0.251789


```python
fig, axes = plt.subplots(1, 2, figsize=(11, 3.8))
steps = np.array(list(validation_scores))
values = np.array(list(validation_scores.values()))
axes[0].plot(steps, values, "o-", color="#3568a9", label="validation")
axes[0].axhline(test_loss, color="#b35c44", linestyle="--", label=f"test, selected step {selected_step}")
axes[0].set(xlabel="checkpoint update", ylabel="cross-entropy (nats/token)", title="Checkpoint selection uses validation")
axes[0].legend(frameon=False, fontsize=8)
positions = np.arange(len(batches))
axes[1].bar(positions - 0.18, list(initial_scores.values()), width=0.36, color="#999999", label="initial")
axes[1].bar(positions + 0.18, list(selected_scores.values()), width=0.36, color="#3568a9", label=f"step {selected_step}")
axes[1].set_xticks(positions, ["seen\nbatch", "train\nregion", "validation", "test"])
axes[1].set(ylabel="cross-entropy (nats/token)", title="Seen and held-out windows are different measurements")
axes[1].legend(frameon=False)
show(313, "checkpoint_evaluation")
```


    
![png](13_evaluation_and_scaling_13_0.png)
    


## 5. Use a shuffled-target negative control

A low test loss should depend on alignment between context and the actual next token. Preserve the test inputs and logits but randomly permute all target positions. Also compute the uniform-reference loss.

The shuffled score should become much worse. This control checks evaluation sensitivity; it is not another model or an estimate of all possible chance baselines.

```python
target_generator = torch.Generator().manual_seed(SEED + 1)
flat_targets = test_batch[1].flatten()
permutation = torch.randperm(flat_targets.numel(), generator=target_generator)
shuffled_targets = flat_targets[permutation]
with torch.no_grad():
    shuffled_loss = F.cross_entropy(test_logits.flatten(0, 1), shuffled_targets).item()

print(f"aligned test loss: {test_loss:.6f}")
print(f"shuffled-target loss: {shuffled_loss:.6f}")
print(f"uniform-token loss: {uniform_loss:.6f}")
assert shuffled_loss > test_loss
```

    aligned test loss: 12.230862
    shuffled-target loss: 12.454757
    uniform-token loss: 4.174387


## 6. Generate from the selected checkpoint

Use the same 32-position context as training. At each step, keep only the latest 32 characters, obtain the final position's logits, and append one character. This is sliding-context generation, not the KV-cached loop from Lab 3.3.

Generate one greedy continuation and one temperature-0.8 sample from `First Citizen:\n`. Sampling uses a fresh seeded generator. Generated text is qualitative evidence about this checkpoint, not a task-accuracy metric.

```python
@torch.no_grad()
def generate(model, prompt, length=160, temperature=0.0, seed=313):
    ids = encode(prompt)
    generator = torch.Generator().manual_seed(seed)
    for _ in range(length):
        context = ids[-CONTEXT:].unsqueeze(0)
        logits = model(context)[0, -1]
        if temperature == 0:
            next_id = torch.argmax(logits, keepdim=True)
        else:
            probabilities = F.softmax(logits / temperature, dim=-1)
            next_id = torch.multinomial(probabilities, 1, generator=generator)
        ids = torch.cat([ids, next_id])
    return "".join(alphabet[token] for token in ids.tolist())

prompt = "First Citizen:\n"
greedy_text = generate(selected_model, prompt, temperature=0.0)
sampled_text = generate(selected_model, prompt, temperature=0.8, seed=314)
print("GREEDY\n------")
print(greedy_text)
print("\nTEMPERATURE 0.8\n---------------")
print(sampled_text)
assert len(greedy_text) == len(prompt) + 160
assert len(sampled_text) == len(prompt) + 160
```

    GREEDY
    ------
    First Citizen:
    ................................................................................................................................................................
    
    TEMPERATURE 0.8
    ---------------
    First Citizen:
    ................................................................................................................................................................


The outputs show what a very short character-level run learns and what it does not. Formatting, names, or local character patterns do not establish semantic understanding. Conversely, awkward text does not invalidate the measured improvement in next-token prediction. These are different evaluation questions.

## 7. Count parameters, tokens, and approximate FLOPs

For our GPT-2-shaped miniature with context $T$, width $D$, layers $L$, and vocabulary $V$:

$$P=VD+TD+L(12D^2+13D)+2D.$$

The terms are token and position embeddings, each block's twelve square-matrix and bias/normalization terms, and final LayerNorm. The output projection is tied to `wte`, so it adds no second $VD$ table.

The usual dense training approximation is

$$C\approx6NT,$$

where $N$ is non-embedding parameters and $T$ here means training tokens, not context length. To avoid reusing $T$ for two quantities, call the token budget $D_{\text{tokens}}$. The rule estimates forward and backward matrix-multiplication work. It is not an exact kernel FLOP count.

Chinchilla's often-quoted compute-optimal region is approximately 20 training tokens per model parameter for the models and setup studied. It is a scaling reference, not a universal law or a promise that every 20:1 run is optimal.

```python
def miniature_parameter_count(vocab, context, width, layers):
    return vocab * width + context * width + layers * (12 * width**2 + 13 * width) + 2 * width

parameter_count = miniature_parameter_count(len(alphabet), CONTEXT, 32, 2)
embedding_parameters = len(alphabet) * 32 + CONTEXT * 32
non_embedding_parameters = parameter_count - embedding_parameters
training_tokens = 120 * 8 * 32
approximate_flops = 6 * non_embedding_parameters * training_tokens

assert parameter_count == sum(parameter.numel() for parameter in selected_model.parameters())
print(f"total parameters P: {parameter_count:,}")
print(f"non-embedding parameters N: {non_embedding_parameters:,}")
print(f"training tokens: {training_tokens:,}")
print(f"tokens per total parameter: {training_tokens / parameter_count:.3f}")
print(f"tokens per non-embedding parameter: {training_tokens / non_embedding_parameters:.3f}")
print(f"6ND training approximation: {approximate_flops / 1e9:.3f} GFLOP")
print(f"tokens at a 20:1 reference using N: {20 * non_embedding_parameters:,}")
```

    total parameters P: 28,576
    non-embedding parameters N: 25,472
    training tokens: 30,720
    tokens per total parameter: 1.075
    tokens per non-embedding parameter: 1.206
    6ND training approximation: 4.695 GFLOP
    tokens at a 20:1 reference using N: 509,440


This run is far below the 20:1 reference when measured against non-embedding parameters. That ratio describes the budget; it does not tell us how much more validation loss would improve with more tokens. One model and one trajectory cannot fit a scaling law.

To see the arithmetic, calculate hypothetical budgets for $N=10^6,10^7,10^8$ non-embedding parameters at 20 tokens per parameter. These are not trained models, promised configurations, or predictions of loss.

```python
hypothetical_parameters = np.array([1e6, 1e7, 1e8])
hypothetical_tokens = 20 * hypothetical_parameters
hypothetical_flops = 6 * hypothetical_parameters * hypothetical_tokens
for parameters, tokens, flops in zip(hypothetical_parameters, hypothetical_tokens, hypothetical_flops):
    print(f"N={parameters:,.0f} | tokens={tokens:,.0f} | 6ND={flops:.3e} FLOP")
```

    N=1,000,000 | tokens=20,000,000 | 6ND=1.200e+14 FLOP
    N=10,000,000 | tokens=200,000,000 | 6ND=1.200e+16 FLOP
    N=100,000,000 | tokens=2,000,000,000 | 6ND=1.200e+18 FLOP


```python
fig, ax = plt.subplots(figsize=(6.5, 3.8))
ax.loglog(hypothetical_parameters, hypothetical_flops, "o-", color="#3568a9", label="6ND at 20 tokens/parameter")
ax.scatter([non_embedding_parameters], [approximate_flops], color="#b35c44", s=55, label="this run (actual token budget)")
ax.set(xlabel="non-embedding parameters", ylabel="approximate training FLOPs", title="Compute grows quadratically when tokens scale with parameters")
ax.legend(frameon=False, fontsize=8)
show(313, "scaling_budget")
```


    
![png](13_evaluation_and_scaling_23_0.png)
    


Because $D_{\text{tokens}}=20N$ in this hypothetical table, $6ND_{\text{tokens}}=120N^2$. Doubling both parameters and tokens multiplies approximate training compute by four. This arithmetic motivates scaling studies; it does not supply their empirical loss curves.

GPT-3's few-shot results belong to a different evaluation setting from this character-level next-token test. A downstream benchmark would need a defined task, prompt, answer extraction, score, and contamination analysis. We have not run one and make no assistant-quality claim.

## 8. Save evaluation metrics, generations, and budget calculations

```python
record(
    313, "checkpoint_evaluation",
    checkpoint_steps=steps, validation_losses=values,
    selected_step=np.array(selected_step), test_loss=np.array(test_loss),
    test_perplexity=np.array(math.exp(test_loss)), test_bpb=np.array(bits_per_byte),
    target_count=np.array(target_count), target_byte_count=np.array(target_byte_count),
    shuffled_target_loss=np.array(shuffled_loss), uniform_loss=np.array(uniform_loss),
    exact_test_rows_in_train=np.array(exact_test_rows_in_train, dtype=np.int64),
    batch_names=np.array(list(batches)), initial_scores=np.array(list(initial_scores.values())),
    selected_scores=np.array(list(selected_scores.values())),
)
record(
    313, "generated_text",
    prompt=np.array(prompt), greedy=np.array(greedy_text), temperature_0_8=np.array(sampled_text),
)
record(
    313, "scaling_budget",
    total_parameters=np.array(parameter_count), non_embedding_parameters=np.array(non_embedding_parameters),
    training_tokens=np.array(training_tokens), approximate_flops=np.array(approximate_flops),
    hypothetical_parameters=hypothetical_parameters, hypothetical_tokens=hypothetical_tokens,
    hypothetical_flops=hypothetical_flops,
)
print(json.dumps(json.loads(Path("checkpoints/lab313/manifest.json").read_text()), indent=2))
```

    [
      {
        "name": "checkpoint_evaluation",
        "step": null,
        "time": "2026-12-09 12:34:40",
        "metrics": {},
        "arrays": {
          "checkpoint_steps": [
            4
          ],
          "validation_losses": [
            4
          ],
          "selected_step": [],
          "test_loss": [],
          "test_perplexity": [],
          "test_bpb": [],
          "target_count": [],
          "target_byte_count": [],
          "shuffled_target_loss": [],
          "uniform_loss": [],
          "exact_test_rows_in_train": [
            0
          ],
          "batch_names": [
            4
          ],
          "initial_scores": [
            4
          ],
          "selected_scores": [
            4
          ]
        }
      },
      {
        "name": "generated_text",
        "step": null,
        "time": "2026-12-09 12:34:40",
        "metrics": {},
        "arrays": {
          "prompt": [],
          "greedy": [],
          "temperature_0_8": []
        }
      },
      {
        "name": "scaling_budget",
        "step": null,
        "time": "2026-12-09 12:34:40",
        "metrics": {},
        "arrays": {
          "total_parameters": [],
          "non_embedding_parameters": [],
          "training_tokens": [],
          "approximate_flops": [],
          "hypothetical_parameters": [
            3
          ],
          "hypothetical_tokens": [
            3
          ],
          "hypothetical_flops": [
            3
          ]
        }
      }
    ]


## Conclusion: what Milestone 2 established

Across Labs 3.10–3.13, we moved from one matrix update to a complete small training and evaluation path:

- Muon's matrix transformation, nanochat's additional update stages, and optimizer routing were checked directly.
- Tokenizer fitting, packing, and chat target masks were made explicit and tested for alignment.
- A small GPT trained with accumulation, clipping, AdamW, and a schedule; restoring complete state reproduced its trajectory exactly on this CPU.
- Validation loss selected one checkpoint before test evaluation. Test cross-entropy, perplexity, bits per byte, seen/held-out gaps, shuffled targets, and generated text answered different questions.
- Parameter/token/FLOP arithmetic located this run far below common scaling regimes without inventing a scaling-law prediction.

The model is tiny and the evidence is local. The selected checkpoint still loses to a uniform-character reference on test, so the capstone is a verified training pipeline rather than a useful learned model. We have not established assistant capability, distributed throughput, mixed-precision speedups, or optimizer superiority. Those boundaries are part of the result.

The next systems arc can hold the trained weights fixed and ask a different question: how should a serving system schedule many requests and allocate their KV caches? The existing [continuous-batching note](/posts/ml/2026-11-24-7-continuous-batching/) is the natural entry point, now with a clearer distinction between training state and inference state.

**Reproduce:** run `12_resumable_training.ipynb` and then `13_evaluation_and_scaling.ipynb` from `labs/ml/llm-internals/`. Evaluation metrics, generated text, and scaling calculations are in `checkpoints/lab313/`; figures are in `figures/lab313/`.

**Reading:** Hoffmann et al., [Training Compute-Optimal Large Language Models](https://arxiv.org/abs/2203.15556); Brown et al., [Language Models are Few-Shot Learners](https://arxiv.org/abs/2005.14165); the [MLCommons Croissant metadata format](https://github.com/mlcommons/croissant) as one starting point for documenting dataset provenance.
