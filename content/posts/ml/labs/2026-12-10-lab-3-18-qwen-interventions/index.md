---
title:  "Lab 3.18: What Changes When We Intervene Inside Qwen?"
date:   2026-12-10T00:00:00+05:30
categories: ["ml"]
tags: ["ml","lab","qwen","attention","intervention","interpretability","llm"]
---

# Lab 3.18: What Changes When We Intervene Inside Qwen?

**LLM internals series.** [Lab 3.17](/posts/ml/labs/2026-12-10-lab-3-17-qwen-parity/) reproduced the pinned Qwen checkpoint's block boundaries and cached logits. That parity gives us a trusted baseline for inspection. It does not tell us which internal branches influence a prediction, and attention weights alone cannot answer that question.

We will use one fixed raw prompt and ask:

1. How large are the residual, attention-branch, and MLP-branch vectors across layers?
2. What do last-token attention rows look like, without treating them as explanations?
3. How do individual attention-head ablations in one layer change the next-token distribution?
4. What changes when we remove one shared V head or an entire MLP branch?
5. How does the same checkpoint behave when we use its instruct chat template?

Every causal claim is an **intervention result for this checkpoint, prompt, layer, and decoding rule**. We preserve top-token mismatches and distribution changes even when the greedy answer survives. One prompt cannot establish a general circuit, concept, or capability.

## 0. Reload the pinned model and capture branch outputs

Use the same local revision, BF16 dtype, eager attention, and raw prompt as Lab 3.17. Forward hooks observe projected attention and MLP branch outputs before their residual additions. Hidden-state outputs provide every block boundary. Hooks are removed immediately after the baseline pass so they cannot contaminate interventions.

```python
from pathlib import Path
import math
import time

import matplotlib.pyplot as plt
import numpy as np
import torch
from torch.nn import functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer, GenerationConfig

from llm_lab.experiments import record, show

SEED = 318
np.random.seed(SEED)
torch.manual_seed(SEED)
torch.set_num_threads(4)
ROOT = Path("data/qwen2.5-3b-instruct")
REPO = "Qwen/Qwen2.5-3B-Instruct"
REVISION = "aa8e72537993ba99e69dfaafa59ed015b17504d1"
tokenizer = AutoTokenizer.from_pretrained(ROOT, local_files_only=True)
model = AutoModelForCausalLM.from_pretrained(
    ROOT, local_files_only=True, dtype=torch.bfloat16, attn_implementation="eager"
)
model.eval()
for parameter in model.parameters():
    parameter.requires_grad_(False)
prompt_text = "The capital of France is"
ids = tokenizer(prompt_text, return_tensors="pt", add_special_tokens=False).input_ids
head_width = model.config.hidden_size // model.config.num_attention_heads
print("prompt IDs:", ids.tolist(), "pieces:", tokenizer.convert_ids_to_tokens(ids[0]))
print("layers/query heads/KV heads/head width:", model.config.num_hidden_layers,
      model.config.num_attention_heads, model.config.num_key_value_heads, head_width)
```

    /Users/sanketh.bk/sanketh/blog/labs/ml/mnist-internals/.venv/lib/python3.14/site-packages/tqdm/auto.py:21: TqdmWarning: IProgress not found. Please update jupyter and ipywidgets. See https://ipywidgets.readthedocs.io/en/stable/user_install.html
      from .autonotebook import tqdm as notebook_tqdm


    
Loading checkpoint shards:   0%|          | 0/2 [00:00<?, ?it/s]

    
Loading checkpoint shards: 100%|██████████| 2/2 [00:00<00:00, 27.87it/s]

    prompt IDs: [[785, 6722, 315, 9625, 374]] pieces: ['The', 'Ġcapital', 'Ġof', 'ĠFrance', 'Ġis']
    layers/query heads/KV heads/head width: 36 16 2 128


    


```python
captured = {"attention": {}, "mlp": {}, "block": {}}
handles = []
for layer_index, layer in enumerate(model.model.layers):
    handles.append(layer.self_attn.register_forward_hook(
        lambda module, inputs, output, index=layer_index: captured["attention"].__setitem__(index, output[0].detach())
    ))
    handles.append(layer.mlp.register_forward_hook(
        lambda module, inputs, output, index=layer_index: captured["mlp"].__setitem__(index, output.detach())
    ))
    handles.append(layer.register_forward_hook(
        lambda module, inputs, output, index=layer_index: captured["block"].__setitem__(index, output.detach())
    ))
with torch.no_grad():
    baseline = model(ids, output_hidden_states=True, output_attentions=True, use_cache=False)
for handle in handles:
    handle.remove()
assert set(captured["attention"]) == set(captured["mlp"]) == set(captured["block"]) == set(range(36))
assert len(baseline.hidden_states) == 37
assert len(baseline.attentions) == 36
baseline_log_probs = baseline.logits[0, -1].float().log_softmax(dim=-1)
baseline_top = int(baseline_log_probs.argmax())
print("baseline next token:", baseline_top, repr(tokenizer.decode([baseline_top])),
      "probability:", float(baseline_log_probs.exp().max()))
print("captured attention branches:", len(captured["attention"]),
      "MLP branches:", len(captured["mlp"]),
      "attention tensors:", len(baseline.attentions))
```

    baseline next token: 12095 ' Paris' probability: 0.48535463213920593
    captured attention branches: 36 MLP branches: 36 attention tensors: 36


## 1. Measure branch RMS at the last position

For a vector $x$, report

$$\operatorname{RMS}(x)=\sqrt{\frac1D\sum_jx_j^2}$$

at the final prompt position. This is a scale diagnostic, not an importance score. A large branch can have little effect on a particular logit, while a small branch can change a close decision.

```python
def rms(tensor):
    return float(tensor.float().pow(2).mean().sqrt())

residual_rms = np.array([rms(captured["block"][layer][0, -1]) for layer in range(36)])
attention_rms = np.array([rms(captured["attention"][layer][0, -1]) for layer in range(36)])
mlp_rms = np.array([rms(captured["mlp"][layer][0, -1]) for layer in range(36)])
print("layer   residual   attention branch   MLP branch")
for layer in (0, 1, 11, 22, 35):
    print(layer, residual_rms[layer], attention_rms[layer], mlp_rms[layer])
print("median attention/MLP branch RMS ratio:", np.median(attention_rms / mlp_rms))
fig, ax = plt.subplots(figsize=(9, 4))
ax.plot(range(36), residual_rms, label="block-output residual")
ax.plot(range(36), attention_rms, label="projected attention branch")
ax.plot(range(36), mlp_rms, label="MLP branch")
ax.set_yscale("log")
ax.set_xlabel("decoder layer")
ax.set_ylabel("last-position RMS (log scale)")
ax.legend()
ax.grid(alpha=0.25)
show(318, "branch_rms_by_layer")
```

    layer   residual   attention branch   MLP branch
    0 0.4217872619628906 0.2579560875892639 0.25922536849975586
    1 0.510569155216217 0.22646521031856537 0.05089712142944336
    11 1.4518787860870361 0.31134891510009766 0.7092975378036499
    22 1.6779189109802246 0.3371594250202179 0.42947301268577576
    35 9.587912559509277 0.4720781147480011 4.755795955657959
    median attention/MLP branch RMS ratio: 0.5112773508640118



    
![png](18_qwen_interventions_5_1.png)
    


## 2. Inspect attention rows, then stop short of explanation

For each layer and head, compute normalized entropy of the final query's attention row:

$$-\sum_jp_j\log p_j/\log T.$$

Zero denotes a fully concentrated row and one a uniform row over the five prompt positions. We also display layer zero's actual destination masses. These figures describe where attention weight goes; they do not show how each value vector changes the residual stream.

```python
entropy = np.empty((36, model.config.num_attention_heads))
for layer, attention in enumerate(baseline.attentions):
    probabilities = attention[0, :, -1, :ids.size(1)].float()
    entropy[layer] = (-(probabilities * probabilities.clamp_min(1e-30).log()).sum(dim=-1) / math.log(ids.size(1))).numpy()
layer_zero_attention = baseline.attentions[0][0, :, -1, :ids.size(1)].float().numpy()
print("minimum/median/maximum normalized entropy:", entropy.min(), np.median(entropy), entropy.max())
print("layer-zero heads most focused on position zero:",
      np.argsort(layer_zero_attention[:, 0])[-4:][::-1].tolist())
fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
image = axes[0].imshow(entropy, aspect="auto", vmin=0, vmax=1, cmap="viridis")
axes[0].set_title("last-query normalized attention entropy")
axes[0].set_xlabel("query head")
axes[0].set_ylabel("decoder layer")
fig.colorbar(image, ax=axes[0])
image = axes[1].imshow(layer_zero_attention, aspect="auto", vmin=0, vmax=1, cmap="magma")
axes[1].set_title("layer-zero last-query attention mass")
axes[1].set_xlabel("prompt position")
axes[1].set_ylabel("query head")
axes[1].set_xticks(range(ids.size(1)), tokenizer.convert_ids_to_tokens(ids[0]), rotation=45, ha="right")
fig.colorbar(image, ax=axes[1])
show(318, "attention_rows")
```

    minimum/median/maximum normalized entropy: 1.1201960887774476e-06 0.5264518558979034 0.983686625957489
    layer-zero heads most focused on position zero: [7, 6, 8, 11]



    
![png](18_qwen_interventions_7_1.png)
    


## 3. Ablate every query head in layer zero

A head's mixed output occupies one contiguous width-128 segment of the attention output projection's input. A pre-hook on `o_proj` zeros exactly that segment before projection. All weights, other heads, prompt IDs, and layers remain unchanged.

For each ablation, record maximum logit change, KL divergence from the baseline distribution, and whether the greedy next token survives. KL is measured as $\mathrm{KL}(p_{baseline}\|p_{ablated})$.

```python
ABLATE_LAYER = 0

def distribution_metrics(logits):
    log_probs = logits[0, -1].float().log_softmax(dim=-1)
    top = int(log_probs.argmax())
    probabilities = log_probs.exp()
    kl = float((baseline_log_probs.exp() * (baseline_log_probs - log_probs)).sum())
    return {"top": top, "top_matches": top == baseline_top,
            "max_logit_change": float((logits[0, -1].float() - baseline.logits[0, -1].float()).abs().max()),
            "kl_from_baseline": kl,
            "probability_of_baseline_top": float(probabilities[baseline_top])}

@torch.no_grad()
def run_with_hook(module, hook):
    handle = module.register_forward_pre_hook(hook) if hook.__name__.startswith("pre_") else module.register_forward_hook(hook)
    try:
        return model(ids, logits_to_keep=1, use_cache=False)
    finally:
        handle.remove()

head_rows = []
head_sweep_start = time.perf_counter()
for head in range(model.config.num_attention_heads):
    def pre_zero_head(module, inputs, head=head):
        modified = inputs[0].clone()
        modified[..., head * head_width:(head + 1) * head_width] = 0
        return (modified,)
    result = run_with_hook(model.model.layers[ABLATE_LAYER].self_attn.o_proj, pre_zero_head)
    row = {"head": head, **distribution_metrics(result.logits)}
    head_rows.append(row)
    print(row)
head_sweep_seconds = time.perf_counter() - head_sweep_start
print("head sweep seconds on this CPU:", head_sweep_seconds)
print("heads changing greedy token:", [row["head"] for row in head_rows if not row["top_matches"]])
print("largest-KL head:", max(head_rows, key=lambda row: row["kl_from_baseline"]))
```

    {'head': 0, 'top': 12095, 'top_matches': True, 'max_logit_change': 0.65625, 'kl_from_baseline': 0.012509484775364399, 'probability_of_baseline_top': 0.5435640811920166}


    {'head': 1, 'top': 12095, 'top_matches': True, 'max_logit_change': 0.40625, 'kl_from_baseline': 0.0014798113843426108, 'probability_of_baseline_top': 0.4887031018733978}


    {'head': 2, 'top': 12095, 'top_matches': True, 'max_logit_change': 1.53125, 'kl_from_baseline': 0.046680692583322525, 'probability_of_baseline_top': 0.5629695653915405}


    {'head': 3, 'top': 12095, 'top_matches': True, 'max_logit_change': 0.3125, 'kl_from_baseline': 0.0021789907477796078, 'probability_of_baseline_top': 0.5102511644363403}


    {'head': 4, 'top': 12095, 'top_matches': True, 'max_logit_change': 0.40625, 'kl_from_baseline': 0.0054749962873756886, 'probability_of_baseline_top': 0.5109710693359375}


    {'head': 5, 'top': 12095, 'top_matches': True, 'max_logit_change': 0.390625, 'kl_from_baseline': 0.0025687881279736757, 'probability_of_baseline_top': 0.46358126401901245}


    {'head': 6, 'top': 12095, 'top_matches': True, 'max_logit_change': 0.5, 'kl_from_baseline': 0.013228322379291058, 'probability_of_baseline_top': 0.5502593517303467}


    {'head': 7, 'top': 12095, 'top_matches': True, 'max_logit_change': 0.65625, 'kl_from_baseline': 0.010645028203725815, 'probability_of_baseline_top': 0.5338183641433716}


    {'head': 8, 'top': 12095, 'top_matches': True, 'max_logit_change': 0.44140625, 'kl_from_baseline': 0.0037784334272146225, 'probability_of_baseline_top': 0.5151084065437317}


    {'head': 9, 'top': 12095, 'top_matches': True, 'max_logit_change': 0.8125, 'kl_from_baseline': 0.006234012544155121, 'probability_of_baseline_top': 0.46532970666885376}


    {'head': 10, 'top': 12095, 'top_matches': True, 'max_logit_change': 0.65625, 'kl_from_baseline': 0.004519915208220482, 'probability_of_baseline_top': 0.4935947060585022}


    {'head': 11, 'top': 12095, 'top_matches': True, 'max_logit_change': 0.59375, 'kl_from_baseline': 0.003290880238637328, 'probability_of_baseline_top': 0.46681326627731323}


    {'head': 12, 'top': 12095, 'top_matches': True, 'max_logit_change': 2.625, 'kl_from_baseline': 0.08773686736822128, 'probability_of_baseline_top': 0.6324759721755981}


    {'head': 13, 'top': 12095, 'top_matches': True, 'max_logit_change': 1.578125, 'kl_from_baseline': 0.008476750925183296, 'probability_of_baseline_top': 0.5068079829216003}


    {'head': 14, 'top': 12095, 'top_matches': True, 'max_logit_change': 0.5, 'kl_from_baseline': 0.010766636580228806, 'probability_of_baseline_top': 0.4517630934715271}


    {'head': 15, 'top': 12095, 'top_matches': True, 'max_logit_change': 0.5, 'kl_from_baseline': 0.004214978776872158, 'probability_of_baseline_top': 0.5216839909553528}
    head sweep seconds on this CPU: 158.61754875001498
    heads changing greedy token: []
    largest-KL head: {'head': 12, 'top': 12095, 'top_matches': True, 'max_logit_change': 2.625, 'kl_from_baseline': 0.08773686736822128, 'probability_of_baseline_top': 0.6324759721755981}


```python
fig, axes = plt.subplots(2, 1, figsize=(10, 6), sharex=True)
heads = [row["head"] for row in head_rows]
axes[0].bar(heads, [row["kl_from_baseline"] for row in head_rows], color="#8da0cb")
axes[0].set_ylabel("KL(baseline || ablated)")
axes[1].bar(heads, [row["max_logit_change"] for row in head_rows],
            color=["#fc8d62" if not row["top_matches"] else "#66c2a5" for row in head_rows])
axes[1].set_ylabel("maximum absolute logit change")
axes[1].set_xlabel("ablated layer-zero query head")
axes[1].set_xticks(heads)
axes[1].set_title("orange = greedy token changed; green = greedy token survived")
for ax in axes:
    ax.grid(axis="y", alpha=0.25)
show(318, "head_ablation_effects")
```


    
![png](18_qwen_interventions_10_0.png)
    


## 4. Remove a shared V head or an entire MLP branch

Layer zero has two V heads. Zeroing one V-projection segment changes the value input for eight query heads, unlike the single-query-head lesions above. Separately, zero a complete MLP branch at layers 0, 17, or 35 while leaving its residual path intact.

These interventions are not directly comparable in parameter count or norm. We report their measured effects without declaring a universal importance ranking.

```python
value_rows = []
for kv_head in range(model.config.num_key_value_heads):
    def zero_value_head(module, inputs, output, kv_head=kv_head):
        modified = output.clone()
        modified[..., kv_head * head_width:(kv_head + 1) * head_width] = 0
        return modified
    result = run_with_hook(model.model.layers[ABLATE_LAYER].self_attn.v_proj, zero_value_head)
    row = {"kv_head": kv_head, **distribution_metrics(result.logits)}
    value_rows.append(row)
    print("V-head ablation", row)

mlp_rows = []
for layer_index in (0, 17, 35):
    def zero_mlp(module, inputs, output):
        return torch.zeros_like(output)
    result = run_with_hook(model.model.layers[layer_index].mlp, zero_mlp)
    row = {"layer": layer_index, **distribution_metrics(result.logits)}
    mlp_rows.append(row)
    print("MLP ablation", row)
```

    V-head ablation {'kv_head': 0, 'top': 12095, 'top_matches': True, 'max_logit_change': 4.265625, 'kl_from_baseline': 0.09900344163179398, 'probability_of_baseline_top': 0.4601500928401947}


    V-head ablation {'kv_head': 1, 'top': 59604, 'top_matches': False, 'max_logit_change': 10.0703125, 'kl_from_baseline': 1.3910071849822998, 'probability_of_baseline_top': 0.050321292132139206}


    MLP ablation {'layer': 0, 'top': 12095, 'top_matches': True, 'max_logit_change': 4.328125, 'kl_from_baseline': 0.14984633028507233, 'probability_of_baseline_top': 0.3493337333202362}


    MLP ablation {'layer': 17, 'top': 12095, 'top_matches': True, 'max_logit_change': 2.56640625, 'kl_from_baseline': 0.06808905303478241, 'probability_of_baseline_top': 0.6075860857963562}


    MLP ablation {'layer': 35, 'top': 12095, 'top_matches': True, 'max_logit_change': 7.6484375, 'kl_from_baseline': 0.6060318946838379, 'probability_of_baseline_top': 0.8113464117050171}


## 5. Use the instruct interface with deterministic generation

The previous experiments use a raw completion prompt to keep the input tiny. Now render “Name one color.” with the checkpoint's chat template and generate greedily. Disable sampling and set repetition penalty to one explicitly; the checkpoint's default generation settings otherwise include sampling and a repetition penalty.

This is one interface demonstration, not a comparison of base and instruct training. Both runs in this lab use the same instruct weights.

```python
messages = [{"role": "user", "content": "Name one color."}]
chat_text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
chat_ids = tokenizer.apply_chat_template(messages, tokenize=True, add_generation_prompt=True, return_tensors="pt")
generation_config = GenerationConfig(
    max_new_tokens=8, do_sample=False, repetition_penalty=1.0,
    pad_token_id=tokenizer.eos_token_id, eos_token_id=tokenizer.eos_token_id,
)
with torch.no_grad():
    generated = model.generate(chat_ids, attention_mask=torch.ones_like(chat_ids),
                               generation_config=generation_config, use_cache=True)
new_ids = generated[0, chat_ids.size(1):]
print("chat prompt:")
print(chat_text)
print("generated IDs:", new_ids.tolist())
print("generated text:", repr(tokenizer.decode(new_ids, skip_special_tokens=False)))
print("generation stopped after", len(new_ids), "tokens")
```

    chat prompt:
    <|im_start|>system
    You are Qwen, created by Alibaba Cloud. You are a helpful assistant.<|im_end|>
    <|im_start|>user
    Name one color.<|im_end|>
    <|im_start|>assistant
    
    generated IDs: [6033, 151645]
    generated text: 'Red<|im_end|>'
    generation stopped after 2 tokens


## 6. Save observations and separate evidence from interpretation

Save branch RMS, attention rows and entropy, every ablation result, and the chat generation. The notebook and NPZ artifacts contain small measurements only.

The branch-RMS plot describes scale; the attention figure describes normalized weights. The head and V/MLP interventions supply causal output effects under their specific lesions. A surviving greedy token does not mean an intervention had no effect: KL and logit errors can still change. Conversely, a changed token under one prompt does not identify a general-purpose head or prove an interpretable concept.

A natural next step is a multi-prompt intervention study with preregistered controls, followed by real serving measurements on this GQA checkpoint. This lab stops before drawing a circuit-level or human-semantic conclusion.

```python
record(318, "baseline_and_branch_rms", repository=np.array(REPO), revision=np.array(REVISION),
       prompt=np.array(prompt_text), input_ids=ids.numpy(),
       baseline_top=np.array(baseline_top), baseline_top_text=np.array(tokenizer.decode([baseline_top])),
       residual_rms=residual_rms, attention_branch_rms=attention_rms, mlp_branch_rms=mlp_rms)
record(318, "attention_diagnostics", normalized_entropy=entropy,
       layer_zero_last_query=layer_zero_attention,
       prompt_pieces=np.array(tokenizer.convert_ids_to_tokens(ids[0])))
record(318, "query_head_ablations", layer=np.array(ABLATE_LAYER),
       head=np.array([row["head"] for row in head_rows]),
       top=np.array([row["top"] for row in head_rows]),
       top_matches=np.array([row["top_matches"] for row in head_rows]),
       max_logit_change=np.array([row["max_logit_change"] for row in head_rows]),
       kl_from_baseline=np.array([row["kl_from_baseline"] for row in head_rows]),
       probability_of_baseline_top=np.array([row["probability_of_baseline_top"] for row in head_rows]),
       sweep_seconds=np.array(head_sweep_seconds))
record(318, "value_head_ablations", kv_head=np.array([row["kv_head"] for row in value_rows]),
       top=np.array([row["top"] for row in value_rows]),
       top_matches=np.array([row["top_matches"] for row in value_rows]),
       max_logit_change=np.array([row["max_logit_change"] for row in value_rows]),
       kl_from_baseline=np.array([row["kl_from_baseline"] for row in value_rows]))
record(318, "mlp_ablations", layer=np.array([row["layer"] for row in mlp_rows]),
       top=np.array([row["top"] for row in mlp_rows]),
       top_matches=np.array([row["top_matches"] for row in mlp_rows]),
       max_logit_change=np.array([row["max_logit_change"] for row in mlp_rows]),
       kl_from_baseline=np.array([row["kl_from_baseline"] for row in mlp_rows]))
record(318, "chat_generation", chat_prompt=np.array(chat_text), generated_ids=new_ids.numpy(),
       generated_text=np.array(tokenizer.decode(new_ids, skip_special_tokens=False)))
print("saved six NPZ artifacts in checkpoints/lab318")
print("figures:", sorted(path.name for path in Path("figures/lab318").glob("*.png")))
```

    saved six NPZ artifacts in checkpoints/lab318
    figures: ['attention_rows.png', 'branch_rms_by_layer.png', 'head_ablation_effects.png']

