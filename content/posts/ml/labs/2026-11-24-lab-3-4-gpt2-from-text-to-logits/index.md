---
title:  "Lab 3.4: Can We Reproduce GPT-2 from Text to Logits?"
date:   2026-11-24T00:00:00+05:30
categories: ["ml"]
tags: ["ml","lab","bpe","transformer","gpt2","llm"]
aliases: ["/posts/ml/labs/2026-11-24-lab-3-5-byte-pair-encoding/", "/posts/ml/labs/2026-11-24-lab-3-7-miniature-gpt/", "/posts/ml/labs/2026-11-24-lab-3-8-gpt2-checkpoint/"]
---

# Lab 3.4: Can We Reproduce GPT-2 from Text to Logits?

**LLM internals series.** [Lab 3.3](/posts/ml/labs/2026-11-24-lab-3-3-decoding/) closed the generation loop for our character-level decoder. Temperature and top-p changed the sampling distribution; a KV cache changed the amount of computation without changing that distribution. But every character still occupied one embedding row. GPT-2 receives a different input representation, has 12 blocks instead of one, and stores its projections in a layout different from PyTorch's `nn.Linear`.

We will now connect those missing pieces into one end-to-end claim:

```text
text
  │  byte-level BPE
  ▼
token IDs
  │  token + position embeddings
  ▼
residual stream ── 12 × [ attention update → MLP update ] ──▶ final LayerNorm
                                                              │
token embedding table, reused as output projection            ▼
                                                        next-token logits
```

**The claim under test is narrow and falsifiable:** given the same text and published GPT-2 small checkpoint, the pinned tokenizer should preserve the text exactly and supply the same IDs to both models, and our decoder should reproduce the reference implementation's hidden states and logits within floating-point tolerance. A plausible continuation is not enough. A tokenizer discrepancy, transposed weight, wrong residual ordering, or mismatched activation should expose a disagreeing tensor.

We will build up to that test in four steps:

1. Learn three byte-pair merges on `banana`, then inspect GPT-2's real tokenization of spaces, newlines, accents, and an emoji.
2. Trace a two-block miniature and derive its parameter count before asking PyTorch.
3. Map the published checkpoint into that same architecture, including every required transpose.
4. Compare embeddings, all 12 block outputs, the final normalization, and every vocabulary logit against Hugging Face on CPU in float32.

## 0. Setup: the same architecture at two scales

We will reuse `llm_lab.gpt.GPT`, whose forward pass is intentionally small enough to read alongside this notebook. The miniature and GPT-2 small differ only in vocabulary size, context length, width, head count, and block count. The computation graph stays the same.

Everything runs locally on CPU with one PyTorch thread. The tokenizer and checkpoint helpers pin the public GPT-2 revision; the 523 MiB checkpoint is downloaded into ignored `data/gpt2/` only if it is absent.

```python
from collections import Counter
from pathlib import Path
import warnings

warnings.filterwarnings("ignore", message="IProgress not found.*")
warnings.filterwarnings("ignore", message="The figure layout has changed to tight")

import matplotlib.pyplot as plt
import numpy as np
import torch
from safetensors.torch import load_file
from tokenizers import Tokenizer
from torch.nn import functional as F
from transformers import GPT2Config, GPT2LMHeadModel

from llm_lab.assets import asset
from llm_lab.experiments import record, show
from llm_lab.gpt import GPT

torch.manual_seed(34)
torch.set_num_threads(1)
DEVICE = torch.device("cpu")

print(f"PyTorch {torch.__version__} | device={DEVICE}")
print("Tokenizer:", asset("tokenizer.json"))
```

    PyTorch 2.9.1 | device=cpu
    Tokenizer: data/gpt2/tokenizer.json


## 1. Learn three merges on `banana`

Byte-pair encoding starts with a complete alphabet of 256 byte values. Any UTF-8 string can therefore be represented before we learn anything. Training then repeatedly chooses an adjacent pair and replaces its occurrences with one new symbol.

Our tiny training corpus is just `banana`. At each step we choose the most frequent adjacent pair, resolve ties by first occurrence, and merge occurrences from left to right without overlap. Before running the cell, notice that `an` and `na` each occur twice. Which one appears first?

```python
pieces = {i: bytes([i]) for i in range(256)}


def merge(sequence, pair, new_token):
    result = []
    i = 0
    while i < len(sequence):
        if tuple(sequence[i:i + 2]) == pair:
            result.append(new_token)
            i += 2
        else:
            result.append(sequence[i])
            i += 1
    return result


sequence = list(b"banana")
rules = []
for token in range(256, 259):
    pair = Counter(zip(sequence, sequence[1:])).most_common(1)[0][0]
    pieces[token] = pieces[pair[0]] + pieces[pair[1]]
    rules.append(pair)
    sequence = merge(sequence, pair, token)
    assert b"".join(pieces[i] for i in sequence) == b"banana"
    print(f"new {token}: {pair} → {pieces[token]!r:10s} | {[pieces[i] for i in sequence]}")
```

    new 256: (97, 110) → b'an'      | [b'b', b'an', b'an', b'a']
    new 257: (98, 256) → b'ban'     | [b'ban', b'an', b'a']
    new 258: (257, 256) → b'banan'   | [b'banan', b'a']


The first tie goes to `an`, leaving `[b, an, an, a]`. The next most frequent pair is `(b, an)`, then `(ban, an)`. Three merges reduce six byte symbols to two: `[banan, a]`.

Two details matter more than the particular word:

- A merge is a **ranked rewrite rule**, not a discovery that `banan` is a meaningful linguistic unit.
- The byte alphabet makes the representation lossless. Merging changes the sequence length, never the underlying bytes.

GPT-2 uses the same basic pair-merging idea with 50,257 tokens and learned merge ranks. It also applies a pre-tokenization pattern before merging, so spaces and line boundaries affect the chunks presented to BPE. Our six-letter corpus cannot teach that part; we will inspect it in the real tokenizer.

## 2. Spaces and UTF-8 bytes change the token sequence

Compare `banana` with the same word preceded by a space or followed by a newline. Also include `café 🍌`: both non-ASCII characters become several UTF-8 bytes before byte-level BPE starts.

We will apply our three toy rules in their learned order and independently call GPT-2's tokenizer. Every sequence must decode back to the exact original string.

```python
real = Tokenizer.from_file(str(asset("tokenizer.json")))
strings = ["banana", " banana", "banana\n", "café 🍌"]
toy_ids = []
real_ids = []

for text in strings:
    encoded = list(text.encode("utf-8"))
    for token, pair in enumerate(rules, 256):
        encoded = merge(encoded, pair, token)
    ids = real.encode(text).ids
    assert b"".join(pieces[i] for i in encoded).decode("utf-8") == text
    assert real.decode(ids) == text
    toy_ids.append(encoded)
    real_ids.append(ids)
    print(f"{text!r:12s} toy={encoded}")
    print(f"{'':12s} GPT-2={ids} pieces={[real.decode([i]) for i in ids]}")

lengths = np.array([[len(toy), len(ids)] for toy, ids in zip(toy_ids, real_ids)])
x = np.arange(len(strings))
fig, ax = plt.subplots(figsize=(8, 3.5))
ax.bar(x - 0.18, lengths[:, 0], width=0.36, color="#999999", label="Three-merge toy BPE")
ax.bar(x + 0.18, lengths[:, 1], width=0.36, color="#3568a9", label="GPT-2 BPE")
ax.set_xticks(x, ["banana", "space + banana", "banana + newline", "café + emoji"])
ax.set(ylabel="Tokens", title="The same text, two learned vocabularies")
for xpos, values in ((x - 0.18, lengths[:, 0]), (x + 0.18, lengths[:, 1])):
    for xi, value in zip(xpos, values):
        ax.text(xi, value + 0.15, str(value), ha="center", fontsize=9)
ax.legend(frameon=False)
show(34, "tokenization")

prompt = "The meaning of life is"
prompt_ids = real.encode(prompt).ids
assert real.decode(prompt_ids) == prompt
print("Parity prompt:", repr(prompt))
print("Prompt IDs:", prompt_ids, "→", [real.decode([i]) for i in prompt_ids])

bpe_path = record(
    34, "bpe_trace", rules=np.array(rules), strings=np.array(strings),
    lengths=lengths, toy_offsets=np.cumsum([0] + [len(row) for row in toy_ids]),
    toy_ids=np.array([token for row in toy_ids for token in row]),
    real_offsets=np.cumsum([0] + [len(row) for row in real_ids]),
    real_ids=np.array([token for row in real_ids for token in row]),
    prompt=np.array(prompt), prompt_ids=np.array(prompt_ids))
```

    'banana'     toy=[258, 97]
                 GPT-2=[3820, 2271] pieces=['ban', 'ana']
    ' banana'    toy=[32, 258, 97]
                 GPT-2=[25996] pieces=[' banana']
    'banana\n'   toy=[258, 97, 10]
                 GPT-2=[3820, 2271, 198] pieces=['ban', 'ana', '\n']
    'café 🍌'     toy=[99, 97, 102, 195, 169, 32, 240, 159, 141, 140]
                 GPT-2=[66, 1878, 2634, 12520, 235, 234] pieces=['c', 'af', 'é', ' �', '�', '�']



    
![png](04_gpt2_from_text_to_logits_7_1.png)
    


    Parity prompt: 'The meaning of life is'
    Prompt IDs: [464, 3616, 286, 1204, 318] → ['The', ' meaning', ' of', ' life', ' is']


A leading space is not an extra independent token here: GPT-2 encodes ` banana` as one token, while `banana` takes two. The newline also has its own token. This is why token boundaries cannot be inferred from visible word boundaries.

The toy tokenizer needs ten byte tokens for `café 🍌`; GPT-2 needs six. Both round-trip exactly, but their token counts are not directly comparable units of text. This matters when comparing language-model losses: a loss per token depends on the tokenization, whereas a normalized quantity such as bits per UTF-8 byte refers to the same underlying text.

We now have the five input IDs for `The meaning of life is`. The remaining question is what the network does with them.

## 3. Follow one residual stream through a miniature

Set the vocabulary to our old 65-character alphabet, context to 32, width to 32, and use four heads and two blocks. A head therefore has width $32/4=8$.

Each block performs two additions to the same residual stream $x$:

$$x\leftarrow x+\operatorname{Attention}(\operatorname{LN}_1(x)),\qquad x\leftarrow x+\operatorname{MLP}(\operatorname{LN}_2(x)).$$

The attention output projection mixes the four heads. The MLP expands each position from 32 to 128 channels, applies GPT-2's tanh-approximated GELU, and projects back to 32. After the last block, a final LayerNorm and the transpose of the **same token embedding table** produce vocabulary logits.

We will manually perform that sequence and require the resulting logits to equal `model(ids)` exactly. We will also record the final token's residual norm after each update. These norms describe this random initialization and input; they are not a general statement that attention or MLP updates always increase magnitude.

```python
V, T, D, H, L = 65, 32, 32, 4, 2
miniature = GPT(V, T, D, H, L).eval()
ids = torch.tensor([[1, 2, 3, 4]])


@torch.inference_mode()
def trace_miniature(model, token_ids):
    x = model.wte(token_ids) + model.wpe(torch.arange(token_ids.size(1)))
    norms = [x[0, -1].norm().item()]
    for block in model.h:
        x = x + block.attn(block.ln_1(x))
        norms.append(x[0, -1].norm().item())
        x = x + block.mlp(block.ln_2(x))
        norms.append(x[0, -1].norm().item())
    logits = F.linear(model.ln_f(x), model.wte.weight)
    return x, norms, logits


stream, residual_norms, manual_logits = trace_miniature(miniature, ids)
torch.testing.assert_close(manual_logits, miniature(ids), rtol=0, atol=0)
print("Residual stream:", tuple(stream.shape))
print("All-position logits:", tuple(manual_logits.shape))
print("Residual stages:", dict(zip(["input", "attn 1", "mlp 1", "attn 2", "mlp 2"], residual_norms)))
print("Manual and module logits agree exactly: True")
```

    Residual stream: (1, 4, 32)
    All-position logits: (1, 4, 65)
    Residual stages: {'input': 9.174055099487305, 'attn 1': 9.259613990783691, 'mlp 1': 9.381340980529785, 'attn 2': 9.846756935119629, 'mlp 2': 9.80033016204834}
    Manual and module logits agree exactly: True


## 4. Count the parameters before PyTorch reports them

For width $D$, one block contains:

- QKV projection: $3D^2$ weights and $3D$ biases;
- attention output projection: $D^2$ weights and $D$ biases;
- MLP expansion and return: $4D^2+4D^2=8D^2$ weights and $4D+D=5D$ biases;
- two LayerNorms: $4D$ scale and bias parameters.

That is $12D^2+13D$ per block. Token and position tables contribute $(V+T)D$, the final LayerNorm contributes $2D$, and weight tying means there is no separate output table. Hence

$$N=(V+T)D+L(12D^2+13D)+2D.$$

Head count does not occur in this formula: changing $H$ partitions the same QKV and output weights differently. Untying the readout would add another $V\times D$ table.

```python
parameter_groups = {
    "Token + position embeddings": (V + T) * D,
    "Two blocks": L * (12 * D**2 + 13 * D),
    "Final LayerNorm": 2 * D,
}
expected = sum(parameter_groups.values())
actual = sum(p.numel() for p in miniature.parameters())
assert expected == actual == 28576
print("Parameter groups:", parameter_groups)
print("Hand count and PyTorch count:", expected, actual)
print("If the output table were untied:", actual + V * D)

fig, axes = plt.subplots(1, 2, figsize=(11, 3.6), layout="constrained")
axes[0].plot(["Input", "Attn 1", "MLP 1", "Attn 2", "MLP 2"], residual_norms,
             marker="o", color="#3568a9")
axes[0].set(ylabel="Final-token residual norm", title="One random miniature trace")
axes[0].tick_params(axis="x", rotation=25)
axes[1].bar(parameter_groups.keys(), parameter_groups.values(),
            color=["#719ac7", "#b35c44", "#999999"])
axes[1].set(ylabel="Parameters", title="Where the 28,576 parameters live")
axes[1].tick_params(axis="x", rotation=20)
show(34, "miniature_trace")

miniature_path = record(
    34, "miniature_trace", ids=ids.numpy(), residual_norms=np.array(residual_norms),
    group_names=np.array(list(parameter_groups)),
    group_counts=np.array(list(parameter_groups.values())),
    expected_parameters=np.array(expected), actual_parameters=np.array(actual),
    untied_parameters=np.array(actual + V * D))
```

    Parameter groups: {'Token + position embeddings': 3104, 'Two blocks': 25408, 'Final LayerNorm': 64}
    Hand count and PyTorch count: 28576 28576
    If the output table were untied: 30656



    
![png](04_gpt2_from_text_to_logits_12_1.png)
    


Both independent counts give 28,576. The miniature is useful because every stage is visible, but the architecture is not validated merely by producing the right tensor shape. A square projection can be transposed without changing its shape; two residual additions can be swapped while preserving the stream width. The real checkpoint will make those mistakes observable.

## 5. Load GPT-2 small into the same computation graph

GPT-2 small uses $V=50{,}257$, $T=1{,}024$, $D=768$, $H=12$, and $L=12$. Our parameter formula therefore predicts 124,439,808 unique parameters.

The checkpoint uses the original GPT-2 `Conv1D` convention for QKV, attention output, and MLP projections: matrices are stored as `(input, output)`. PyTorch `nn.Linear` stores `(output, input)`, so those matrices must be transposed. This includes square matrices. Embedding tables and LayerNorm parameters already have the expected layout.

The reference model receives the same checkpoint tensors. We are comparing two implementations, not two independently trained models.

```python
weights = load_file(str(asset("model.safetensors")))
reference = GPT2LMHeadModel(GPT2Config(attn_implementation="eager")).eval()
reference_parameters = {name: weights[name] for name in reference.transformer.state_dict()}
reference.transformer.load_state_dict(reference_parameters)

V_FULL, T_FULL, D_FULL, H_FULL, L_FULL = 50257, 1024, 768, 12, 12
ours = GPT(V_FULL, T_FULL, D_FULL, H_FULL, L_FULL).eval()
mapped = {}
for name in ours.state_dict():
    tensor = weights[name]
    if name.endswith(("c_attn.weight", "c_proj.weight", "c_fc.weight")):
        tensor = tensor.T
    mapped[name] = tensor
load_result = ours.load_state_dict(mapped)
assert not load_result.missing_keys and not load_result.unexpected_keys

full_expected = (V_FULL + T_FULL) * D_FULL + L_FULL * (12 * D_FULL**2 + 13 * D_FULL) + 2 * D_FULL
full_actual = sum(p.numel() for p in ours.parameters())
assert full_expected == full_actual == 124439808
print("Checkpoint mapping complete; no missing or unexpected keys.")
print("Unique model parameters:", full_actual)
print("Weight tying keeps lm_head and wte shared:", reference.lm_head.weight is reference.transformer.wte.weight)

del weights, reference_parameters, mapped
```

    Checkpoint mapping complete; no missing or unexpected keys.
    Unique model parameters: 124439808
    Weight tying keeps lm_head and wte shared: True


## 6. Find the first disagreeing tensor, if there is one

Now run the five prompt IDs through both models. Forward hooks record the embedding output, every block output, and the final LayerNorm output. The final entry contains all five positions by all 50,257 vocabulary logits.

This gives us a diagnostic ordering. If embeddings differ, inspect token IDs or table loading. If embeddings agree but block 1 differs, inspect the operations inside that block. If every block agrees but logits differ, inspect the final normalization or tied readout.

We compare raw tensors before softmax or sampling. The assertion allows small floating-point differences because the two implementations can perform equivalent matrix operations in different orders.

```python
ids = torch.tensor([prompt_ids])


def trace(model, blocks, final_norm, output):
    stages = []
    handles = [blocks[0].register_forward_pre_hook(lambda module, args: stages.append(args[0].detach()))]

    def capture(module, args, result):
        stages.append((result[0] if isinstance(result, tuple) else result).detach())

    handles += [layer.register_forward_hook(capture) for layer in [*blocks, final_norm]]
    try:
        with torch.inference_mode():
            stages.append(output(model(ids)).detach())
    finally:
        for handle in handles:
            handle.remove()
    return stages


ours_stages = trace(ours, ours.h, ours.ln_f, lambda result: result)
reference_stages = trace(reference, reference.transformer.h, reference.transformer.ln_f,
                         lambda result: result.logits)
assert len(ours_stages) == len(reference_stages) == 15

stage_names = ["embedding", *[f"block {i}" for i in range(1, 13)], "final LN", "logits"]
errors = []
for name, our_tensor, reference_tensor in zip(stage_names, ours_stages, reference_stages):
    assert our_tensor.shape == reference_tensor.shape
    error = (our_tensor - reference_tensor).abs().max().item()
    errors.append(error)
    torch.testing.assert_close(our_tensor, reference_tensor, atol=0.002, rtol=1e-4,
                               msg=lambda text, name=name: f"{name}: {text}")
    print(f"{name:10s} shape={str(tuple(our_tensor.shape)):18s} max|difference|={error:.9g}")

ours_logits = ours_stages[-1][0, -1]
reference_logits = reference_stages[-1][0, -1]
top = ours_logits.topk(5).indices
print("Top next pieces:", [real.decode([i]) for i in top.tolist()])
print("Greedy next token agrees:", ours_logits.argmax().item() == reference_logits.argmax().item())
```

    embedding  shape=(1, 5, 768)        max|difference|=0
    block 1    shape=(1, 5, 768)        max|difference|=1.90734863e-06
    block 2    shape=(1, 5, 768)        max|difference|=1.52587891e-05
    block 3    shape=(1, 5, 768)        max|difference|=9.53674316e-06
    block 4    shape=(1, 5, 768)        max|difference|=1.52587891e-05
    block 5    shape=(1, 5, 768)        max|difference|=1.90734863e-05
    block 6    shape=(1, 5, 768)        max|difference|=1.90734863e-05
    block 7    shape=(1, 5, 768)        max|difference|=2.67028809e-05
    block 8    shape=(1, 5, 768)        max|difference|=3.05175781e-05
    block 9    shape=(1, 5, 768)        max|difference|=2.67028809e-05
    block 10   shape=(1, 5, 768)        max|difference|=3.05175781e-05
    block 11   shape=(1, 5, 768)        max|difference|=6.10351562e-05
    block 12   shape=(1, 5, 768)        max|difference|=0.000244140625
    final LN   shape=(1, 5, 768)        max|difference|=4.57763672e-05
    logits     shape=(1, 5, 50257)      max|difference|=8.39233398e-05
    Top next pieces: [' not', ' to', ' the', ' that', ' a']
    Greedy next token agrees: True


The comparison covers every prompt position and every vocabulary score, not just the five displayed leaders. The largest final-logit difference was $8.39\times10^{-5}$; the largest earlier boundary difference was $2.44\times10^{-4}$. Both are within the assertion tolerance, and the block boundaries provide no earlier hidden mismatch.

At the final position, both models rank ` not`, ` to`, ` the`, ` that`, and ` a` first. That agrees with the raw-tensor result, but the ordering alone would have been much weaker evidence. Many logit perturbations leave an argmax unchanged.

## 7. Save the end-to-end evidence

The left panel below locates parity errors by stage. A small numerical floor is used only for the logarithmic display, not for the saved errors or assertions. The right panel shows the final position's five leading logits from both implementations.

```python
errors = np.array(errors)
top_ours = ours_logits[top].numpy()
top_reference = reference_logits[top].numpy()
top_labels = [real.decode([i]) for i in top.tolist()]
ours_probabilities = ours_logits.softmax(-1)[top].numpy()
reference_probabilities = reference_logits.softmax(-1)[top].numpy()

fig, axes = plt.subplots(1, 2, figsize=(12, 4), layout="constrained")
axes[0].semilogy(np.arange(len(errors)), np.maximum(errors, 1e-8), marker="o", color="#3568a9")
axes[0].set_xticks(np.arange(len(errors)), stage_names, rotation=55, ha="right")
axes[0].set(ylabel="Maximum absolute difference", title="Parity at every model boundary")
axes[0].axhline(0.002, color="#b35c44", linestyle="--", linewidth=1, label="Absolute assertion tolerance")
axes[0].legend(frameon=False, fontsize=8)

x = np.arange(len(top))
axes[1].bar(x - 0.18, top_ours, width=0.36, color="#3568a9", label="Our GPT")
axes[1].bar(x + 0.18, top_reference, width=0.36, color="#b35c44", alpha=0.75, label="Hugging Face")
axes[1].set_xticks(x, [repr(label) for label in top_labels])
axes[1].set(ylabel="Logit at final prompt position", title="The same five next-token leaders")
axes[1].legend(frameon=False)
show(34, "gpt2_parity")

record(
    34, "gpt2_parity", ids=ids.numpy(), stage_names=np.array(stage_names),
    max_errors=errors, top=top.numpy(), top_labels=np.array(top_labels),
    top_ours_logits=top_ours, top_reference_logits=top_reference,
    top_ours_probabilities=ours_probabilities,
    top_reference_probabilities=reference_probabilities,
    ours_final_logits=ours_logits.numpy(), reference_final_logits=reference_logits.numpy(),
    max_logit_error=np.array(errors[-1]), max_prelogit_error=np.array(errors[:-1].max()),
    unique_parameters=np.array(full_actual))

for path in sorted(Path("checkpoints/lab34").glob("*.npz")):
    print(path, f"({path.stat().st_size:,} bytes)")
```


    
![png](04_gpt2_from_text_to_logits_18_0.png)
    


    checkpoints/lab34/bpe_trace.npz (2,928 bytes)
    checkpoints/lab34/gpt2_parity.npz (406,690 bytes)
    checkpoints/lab34/miniature_trace.npz (2,276 bytes)


## 8. What the end-to-end test established

**Tokenization is part of the model's input definition.** Our toy merges exposed ranked pair rewriting and lossless byte coverage. The real tokenizer showed why a leading space, a newline, and UTF-8 bytes change the IDs before any neural computation begins.

**The architecture is a sequence of residual updates, not a stack of unrelated feature shapes.** The miniature trace reproduced the module exactly, and the parameter formula predicted both 28,576 miniature parameters and 124,439,808 GPT-2 small parameters. Weight tying explains why no separate output embedding table appears.

**Checkpoint parity is stronger than a plausible sample.** With the same five token IDs and checkpoint, our implementation and Hugging Face agreed at the embeddings, all 12 block outputs, final normalization, and complete logits within floating-point tolerance. The staged comparison also gives a practical place to start when a future implementation fails.

The honest ceiling matters:

- We implemented a three-merge teaching example, not GPT-2's complete pre-tokenization and 50,000-merge trainer. The production tokenizer itself is the pinned reference library.
- This is one prompt, one checkpoint, and one CPU float32 execution path. It validates the shared GPT-2 computation graph for that case, not every model variant or numerical backend.
- Parity does not measure language quality or training. Both models receive the same learned weights; neither experiment explains how those weights were obtained.
- The reference is an independent implementation, not an independent source of weights. A mistake in our shared assumptions about the checkpoint could still require another external test.

The natural next question is therefore about change rather than reuse: given a training batch and loss, what happens to these weights in one actual update? [Lab 3.5](/posts/ml/labs/2026-11-24-lab-3-5-one-gpt-training-update/) follows that update from text windows through accumulated gradients, clipping, AdamW, and learning-rate schedules.

**Reading:**
1. [Original GPT-2 tokenizer implementation](https://github.com/openai/gpt-2/blob/master/src/encoder.py) — byte mapping, pre-tokenization, and ranked merges.
2. [Original GPT-2 model](https://github.com/openai/gpt-2/blob/master/src/model.py) — the residual block and `Conv1D` parameter convention.
3. [Pinned GPT-2 small checkpoint](https://huggingface.co/openai-community/gpt2/tree/607a30d783dfa663caf39e06633721c8d4cfcd7e) — the exact public assets used here.

---

### Reproduce

```bash
cd labs/ml/llm-internals
../mnist-internals/.venv/bin/python -m nbconvert --to notebook --execute --inplace     --ExecutePreprocessor.kernel_name=python3     --ExecutePreprocessor.timeout=300 04_gpt2_from_text_to_logits.ipynb
```

Artifacts: `figures/lab34/` contains the tokenization comparison, miniature trace and parameter allocation, and staged GPT-2 parity plot. `checkpoints/lab34/` contains `bpe_trace.npz`, `miniature_trace.npz`, `gpt2_parity.npz`, and `manifest.json`. The public GPT-2 assets are cached in ignored `data/gpt2/`.
