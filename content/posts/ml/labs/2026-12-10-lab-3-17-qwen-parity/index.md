---
title:  "Lab 3.17: Can We Reproduce Qwen2.5 3B from IDs to Logits?"
date:   2026-12-10T00:00:00+05:30
categories: ["ml"]
tags: ["ml","lab","qwen","transformer","rope","gqa","kv-cache","llm"]
---

# Lab 3.17: Can We Reproduce Qwen2.5 3B from IDs to Logits?

**LLM internals series.** The [Qwen architecture note](/posts/ml/2026-12-10-24-qwen25-3b-architecture/) derived the checkpoint's shapes and exact parameter count. [Lab 3.4](/posts/ml/labs/2026-11-24-lab-3-4-gpt2-from-text-to-logits/) established the method: do not claim to understand a real model until a readable computation can reproduce it.

We will now:

1. pin the checkpoint and inspect its tokenizer and chat template;
2. map the tensors and verify all 3,085,938,688 parameters;
3. manually apply RoPE, grouped-query attention, residual blocks, and SwiGLU;
4. compare every decoder-block boundary and the final logits with Transformers;
5. verify cached decoding and deliberately break one position offset and KV-head expansion.

The claim is limited to numerical parity for one short CPU prompt in BF16. This is not an optimized implementation, a benchmark of assistant quality, or evidence about every dtype and attention backend.

## 0. Load the pinned local checkpoint

The weights are ignored by Git and downloaded separately at full revision `aa8e72537993ba99e69dfaafa59ed015b17504d1`. To reproduce the input, use `huggingface_hub.snapshot_download` with that repository and revision. The notebook itself uses `local_files_only=True`, so an execution cannot silently select a newer checkpoint.

No gradients are needed. We use the eager attention implementation so the reference follows the same explicit attention operations as our readable path.

```python
from pathlib import Path
import json
import math
import time

import matplotlib.pyplot as plt
import numpy as np
import torch
from torch.nn import functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

from llm_lab.experiments import record, show

SEED = 317
np.random.seed(SEED)
torch.manual_seed(SEED)
torch.set_num_threads(4)
REPO = "Qwen/Qwen2.5-3B-Instruct"
REVISION = "aa8e72537993ba99e69dfaafa59ed015b17504d1"
ROOT = Path("data/qwen2.5-3b-instruct")
assert (ROOT / "model-00001-of-00002.safetensors").is_file()
assert (ROOT / "model-00002-of-00002.safetensors").is_file()
load_start = time.perf_counter()
tokenizer = AutoTokenizer.from_pretrained(ROOT, local_files_only=True)
model = AutoModelForCausalLM.from_pretrained(
    ROOT, local_files_only=True, dtype=torch.bfloat16, attn_implementation="eager"
)
model.eval()
for parameter in model.parameters():
    parameter.requires_grad_(False)
load_seconds = time.perf_counter() - load_start
config = model.config
print("loaded:", REPO, "revision:", REVISION)
print("load seconds on this CPU run:", load_seconds)
print("layers/heads/KV heads/width:", config.num_hidden_layers, config.num_attention_heads,
      config.num_key_value_heads, config.hidden_size)
print("parameter dtype:", next(model.parameters()).dtype, "attention backend:", config._attn_implementation)
print("tied input/output weights:", model.lm_head.weight is model.model.embed_tokens.weight)
```

    /Users/sanketh.bk/sanketh/blog/labs/ml/mnist-internals/.venv/lib/python3.14/site-packages/tqdm/auto.py:21: TqdmWarning: IProgress not found. Please update jupyter and ipywidgets. See https://ipywidgets.readthedocs.io/en/stable/user_install.html
      from .autonotebook import tqdm as notebook_tqdm


    
Loading checkpoint shards:   0%|          | 0/2 [00:00<?, ?it/s]

    
Loading checkpoint shards: 100%|██████████| 2/2 [00:00<00:00, 31.27it/s]

    loaded: Qwen/Qwen2.5-3B-Instruct revision: aa8e72537993ba99e69dfaafa59ed015b17504d1
    load seconds on this CPU run: 0.26141254196409136
    layers/heads/KV heads/width: 36 16 2 2048
    parameter dtype: torch.bfloat16 attention backend: eager
    tied input/output weights: True


    


## 1. Separate raw tokenization from the chat interface

The raw parity prompt contains no chat control tokens. Separately, render one user message with the instruct template to expose the default system message, role wrappers, and assistant generation prompt. The neural network receives only the resulting token IDs.

```python
prompt_text = "The capital of France is"
ids = tokenizer(prompt_text, return_tensors="pt", add_special_tokens=False).input_ids
print("raw text:", repr(prompt_text))
print("raw IDs:", ids.tolist())
print("raw pieces:", tokenizer.convert_ids_to_tokens(ids[0]))
messages = [{"role": "user", "content": "Name one color."}]
chat_text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
chat_ids = tokenizer.apply_chat_template(messages, tokenize=True, add_generation_prompt=True)
print("chat prompt:")
print(chat_text)
print("chat token count:", len(chat_ids))
print("chat control IDs present:", {token_id: token_id in chat_ids for token_id in (151644, 151645)})
print("decoded raw IDs round trip:", tokenizer.decode(ids[0]) == prompt_text)
assert tokenizer.decode(ids[0]) == prompt_text
```

    raw text: 'The capital of France is'
    raw IDs: [[785, 6722, 315, 9625, 374]]
    raw pieces: ['The', 'Ġcapital', 'Ġof', 'ĠFrance', 'Ġis']
    chat prompt:
    <|im_start|>system
    You are Qwen, created by Alibaba Cloud. You are a helpful assistant.<|im_end|>
    <|im_start|>user
    Name one color.<|im_end|>
    <|im_start|>assistant
    
    chat token count: 33
    chat control IDs present: {151644: True, 151645: True}
    decoded raw IDs round trip: True


## 2. Map the checkpoint and derive its byte count

The parameter total uses `model.parameters()`, which does not double-count the tied output matrix. Independently sum the two safetensors files' bytes from the index and compare with two bytes per parameter. Also assert the first block's less familiar shapes: K/V projections are width 256, not 2,048.

```python
index_data = json.loads((ROOT / "model.safetensors.index.json").read_text())
parameter_count = sum(parameter.numel() for parameter in model.parameters())
index_bytes = index_data["metadata"]["total_size"]
first = model.model.layers[0]
expected_shapes = {
    "q_proj.weight": (2048, 2048), "q_proj.bias": (2048,),
    "k_proj.weight": (256, 2048), "k_proj.bias": (256,),
    "v_proj.weight": (256, 2048), "v_proj.bias": (256,),
    "o_proj.weight": (2048, 2048),
}
for name, shape in expected_shapes.items():
    tensor = first.self_attn
    for part in name.split("."):
        tensor = getattr(tensor, part)
    assert tuple(tensor.shape) == shape, (name, tensor.shape)
assert first.mlp.gate_proj.weight.shape == (11008, 2048)
assert first.mlp.down_proj.weight.shape == (2048, 11008)
assert first.self_attn.o_proj.bias is None
assert first.mlp.gate_proj.bias is None
assert parameter_count == 3_085_938_688
assert index_bytes == parameter_count * 2
print("parameter count:", parameter_count)
print("index bytes / two bytes per parameter:", index_bytes, index_bytes / parameter_count)
print("weight-map tensors:", len(index_data["weight_map"]))
print("first-block shapes verified; Q/K/V biases present, O and MLP biases absent")
```

    parameter count: 3085938688
    index bytes / two bytes per parameter: 6171877376 2.0
    weight-map tensors: 434
    first-block shapes verified; Q/K/V biases present, O and MLP biases absent


## 3. Implement the mechanisms around the real tensors

We reuse the checkpoint's linear and RMSNorm modules, then explicitly write the operations whose conventions matter:

- split and rotate Q/K by the first-half/second-half RoPE rule;
- expand two KV heads in groups of eight query heads;
- apply causal masks for both prefill and cached offsets;
- perform softmax in float32 before returning to BF16;
- assemble both residual branches and the SwiGLU product.

The cache stores rotated K and unexpanded V heads, just as the reference does.

```python
def rotate_half(x):
    first, second = x.chunk(2, dim=-1)
    return torch.cat([-second, first], dim=-1)

def expand_kv(x):
    batch, kv_heads, length, width = x.shape
    groups = config.num_attention_heads // kv_heads
    return x[:, :, None].expand(batch, kv_heads, groups, length, width).reshape(
        batch, kv_heads * groups, length, width
    )

@torch.no_grad()
def attention(layer, x, cos, sin, past=None, wrong_expand=False):
    batch, length, _ = x.shape
    heads = config.num_attention_heads
    kv_heads = config.num_key_value_heads
    width = config.hidden_size // heads
    q = layer.self_attn.q_proj(x).view(batch, length, heads, width).transpose(1, 2)
    k = layer.self_attn.k_proj(x).view(batch, length, kv_heads, width).transpose(1, 2)
    v = layer.self_attn.v_proj(x).view(batch, length, kv_heads, width).transpose(1, 2)
    cos = cos.unsqueeze(1)
    sin = sin.unsqueeze(1)
    q = q * cos + rotate_half(q) * sin
    k = k * cos + rotate_half(k) * sin
    if past is not None:
        k = torch.cat([past[0], k], dim=-2)
        v = torch.cat([past[1], v], dim=-2)
    keys = expand_kv(k)
    values = expand_kv(v)
    if wrong_expand:
        groups = heads // kv_heads
        keys = k.repeat(1, groups, 1, 1)
        values = v.repeat(1, groups, 1, 1)
    scores = q @ keys.transpose(-1, -2) * layer.self_attn.scaling
    query_positions = torch.arange(q.size(-2))[:, None] + (k.size(-2) - q.size(-2))
    key_positions = torch.arange(k.size(-2))[None, :]
    scores = scores.masked_fill(key_positions > query_positions, -torch.inf)
    probabilities = scores.softmax(dim=-1, dtype=torch.float32).to(q.dtype)
    mixed = (probabilities @ values).transpose(1, 2).contiguous().reshape(batch, length, heads * width)
    return layer.self_attn.o_proj(mixed), (k, v)

@torch.no_grad()
def manual_forward(input_ids, caches=None, position_shift=0):
    past_length = 0 if caches is None else caches[0][0].size(-2)
    length = input_ids.size(1)
    positions = torch.arange(past_length, past_length + length).unsqueeze(0) + position_shift
    x = model.model.embed_tokens(input_ids)
    cos, sin = model.model.rotary_emb(x, positions)
    hidden = [x]
    updated = []
    for layer_index, layer in enumerate(model.model.layers):
        past = None if caches is None else caches[layer_index]
        branch, kv = attention(layer, layer.input_layernorm(x), cos, sin, past)
        x = x + branch
        normalized = layer.post_attention_layernorm(x)
        mlp = layer.mlp.down_proj(F.silu(layer.mlp.gate_proj(normalized)) * layer.mlp.up_proj(normalized))
        x = x + mlp
        hidden.append(x)
        updated.append(kv)
    final_hidden = model.model.norm(x)
    logits = model.lm_head(final_hidden)
    hidden.append(final_hidden)
    return logits, hidden, updated
```

## 4. Compare every block, the final norm, and logits

Run the reference once with hidden-state and cache outputs, then our full 36-layer path. The library replaces its last returned hidden state with the final RMSNorm output, so a forward hook separately retains block 35's pre-norm output. Our 38 comparison points are the embedding, 36 block outputs, and final normalized state. BF16 rounding can accumulate differently when operation shapes differ, so record absolute and relative errors rather than expecting a universal bitwise guarantee.

```python
last_block_output = []
last_block_hook = model.model.layers[-1].register_forward_hook(lambda module, inputs, output: last_block_output.append(output.detach()))
with torch.no_grad():
    reference_start = time.perf_counter()
    reference = model(ids, output_hidden_states=True, use_cache=True)
    reference_seconds = time.perf_counter() - reference_start
    manual_start = time.perf_counter()
    manual_logits, manual_hidden, manual_caches = manual_forward(ids)
    manual_seconds = time.perf_counter() - manual_start
last_block_hook.remove()
assert len(last_block_output) == 1
reference_boundaries = list(reference.hidden_states[:-1]) + [last_block_output[0], reference.hidden_states[-1]]

hidden_max_errors = []
hidden_mean_errors = []
hidden_relative_errors = []
for manual, ref in zip(manual_hidden, reference_boundaries):
    difference = (manual.float() - ref.float()).abs()
    hidden_max_errors.append(float(difference.max()))
    hidden_mean_errors.append(float(difference.mean()))
    hidden_relative_errors.append(float(difference.max() / ref.float().abs().max()))
logit_difference = (manual_logits.float() - reference.logits.float()).abs()
final_logit_error = float(logit_difference.max())
reference_next = reference.logits[:, -1].argmax(dim=-1)
manual_next = manual_logits[:, -1].argmax(dim=-1)
print("reference/manual forward seconds:", reference_seconds, manual_seconds)
print("embedding, last-block, and final-norm maximum errors:", hidden_max_errors[0], hidden_max_errors[-2], hidden_max_errors[-1])
print("final logits maximum/mean absolute error:", final_logit_error, float(logit_difference.mean()))
print("next-token IDs, reference/manual:", reference_next.tolist(), manual_next.tolist())
print("next-token text:", repr(tokenizer.decode(reference_next)))
assert len(manual_hidden) == len(reference_boundaries) == 38
assert final_logit_error < 0.5
assert torch.equal(reference_next, manual_next)

fig, ax = plt.subplots(figsize=(9, 3.8))
ax.plot(range(38), hidden_max_errors, "o-", markersize=3)
ax.set_xlabel("0 = embedding; 1–36 = blocks; 37 = final RMSNorm")
ax.set_ylabel("maximum absolute BF16 difference")
ax.set_yticks([0])
ax.set_title("All 38 hidden-state comparisons are exactly zero in this run")
ax.grid(alpha=0.25)
show(317, "hidden_state_parity")
```

    reference/manual forward seconds: 9.425000707968138 10.507745834009256
    embedding, last-block, and final-norm maximum errors: 0.0 0.0 0.0
    final logits maximum/mean absolute error: 0.0 0.0
    next-token IDs, reference/manual: [12095] [12095]
    next-token text: ' Paris'



    
![png](17_qwen_from_ids_to_logits_10_1.png)
    


```python
with torch.no_grad():
    probabilities = reference.logits[0, -1].float().softmax(dim=-1)
top_values, top_ids = probabilities.topk(10)
print("reference top-10 next-token distribution")
for token_id, probability in zip(top_ids.tolist(), top_values.tolist()):
    print(token_id, repr(tokenizer.decode([token_id])), probability)
fig, ax = plt.subplots(figsize=(9, 4))
labels = [repr(tokenizer.decode([token_id])) for token_id in top_ids.tolist()]
ax.barh(labels[::-1], top_values.tolist()[::-1], color="#8da0cb")
ax.set_xlabel("softmax probability")
ax.set_title("Reference next-token top 10 for the raw prompt")
show(317, "next_token_distribution")
```

    reference top-10 next-token distribution
    12095 ' Paris' 0.48535460233688354
    264 ' a' 0.04514501243829727
    1304 ' __' 0.04514501243829727
    7407 ' located' 0.03984033316373825
    279 ' the' 0.03102768026292324
    2130 '____' 0.027381833642721176
    32671 ' ______' 0.027381833642721176
    198 '\n' 0.018819240853190422
    1083 ' also' 0.018819240853190422
    30743 ' ____' 0.016607921570539474



    
![png](17_qwen_from_ids_to_logits_11_1.png)
    


## 5. Verify one cached decode and fail a position control

The reference and manual prefill caches both contain the prompt. Feed the same reference-selected next token to each and compare the following logits. Then repeat only the manual decode with its RoPE positions shifted by one: cached K/V and token IDs remain unchanged, but the new Q/K rotation is wrong.

At the first block, also test alternating KV-head repetition instead of grouped expansion. These negative controls check that our parity assertions can fail.

```python
with torch.no_grad():
    reference_decode = model(reference_next.reshape(1, 1), past_key_values=reference.past_key_values,
                             use_cache=True)
    decode_logits, _, decode_caches = manual_forward(reference_next.reshape(1, 1), manual_caches)
    wrong_offset_logits, _, _ = manual_forward(reference_next.reshape(1, 1), manual_caches, position_shift=1)
cache_decode_error = float((decode_logits.float() - reference_decode.logits.float()).abs().max())
wrong_offset_error = float((wrong_offset_logits.float() - reference_decode.logits.float()).abs().max())
cache_top_match = torch.equal(decode_logits[:, -1].argmax(dim=-1), reference_decode.logits[:, -1].argmax(dim=-1))
print("prompt/reference decode cache lengths:", ids.size(1), reference_decode.past_key_values.get_seq_length())
print("manual decode cache length:", decode_caches[0][0].size(-2))
print("cached decode maximum logit error:", cache_decode_error)
print("wrong-offset maximum logit error:", wrong_offset_error)
print("cached top-token match:", cache_top_match)
assert cache_decode_error < 0.5
assert wrong_offset_error > cache_decode_error
assert cache_top_match

layer = model.model.layers[0]
embedded = model.model.embed_tokens(ids)
positions = torch.arange(ids.size(1)).unsqueeze(0)
cos, sin = model.model.rotary_emb(embedded, positions)
wrong_cos, wrong_sin = model.model.rotary_emb(embedded, positions + 1)
with torch.no_grad():
    correct_attention, _ = attention(layer, layer.input_layernorm(embedded), cos, sin)
    offset_attention, _ = attention(layer, layer.input_layernorm(embedded), wrong_cos, wrong_sin)
    wrong_group_attention, _ = attention(layer, layer.input_layernorm(embedded), cos, sin, wrong_expand=True)
first_rope_control_error = float((correct_attention.float() - offset_attention.float()).abs().max())
first_group_control_error = float((correct_attention.float() - wrong_group_attention.float()).abs().max())
print("first-block wrong RoPE offset error:", first_rope_control_error)
print("first-block alternating KV expansion error:", first_group_control_error)
assert first_rope_control_error > 1e-3
assert first_group_control_error > 1e-3
```

    prompt/reference decode cache lengths: 5 6
    manual decode cache length: 6
    cached decode maximum logit error: 0.0
    wrong-offset maximum logit error: 0.8984375
    cached top-token match: True
    first-block wrong RoPE offset error: 0.02734375
    first-block alternating KV expansion error: 2.0390625


## 6. Save small artifacts and state what parity establishes

Save hidden-boundary errors, next-token probabilities, cached-decode controls, parameter arithmetic, and timings. The six-GB checkpoint stays outside Git. The saved arrays contain no model weights beyond tiny hidden-state snapshots and require no pickle.

On this run, every block boundary and final logits agree within the recorded BF16 errors, the reference and manual paths select the same next token, and one cached decode preserves that agreement. Both deliberate convention errors change outputs. This validates the tested computation graph only. It does not establish numerical parity across hardware, kernels, longer contexts, or sampling configurations; nor does next-token fluency explain the model's internal representations.

```python
record(317, "checkpoint_and_prompt", repository=np.array(REPO), revision=np.array(REVISION),
       prompt=np.array(prompt_text), input_ids=ids.numpy(), chat_prompt=np.array(chat_text),
       parameter_count=np.array(parameter_count), index_bytes=np.array(index_bytes),
       load_seconds=np.array(load_seconds))
record(317, "hidden_state_parity", maximum=np.array(hidden_max_errors),
       mean=np.array(hidden_mean_errors), relative=np.array(hidden_relative_errors),
       final_logit_maximum=np.array(final_logit_error),
       reference_next=reference_next.numpy(), manual_next=manual_next.numpy(),
       reference_seconds=np.array(reference_seconds), manual_seconds=np.array(manual_seconds),
       manual_embedding=manual_hidden[0].float().numpy(),
       manual_final_block=manual_hidden[-2].float().numpy(),
       manual_final_normalized=manual_hidden[-1].float().numpy())
record(317, "next_token_distribution", token_ids=top_ids.numpy(), probabilities=top_values.numpy(),
       token_text=np.array([tokenizer.decode([token_id]) for token_id in top_ids.tolist()]))
record(317, "cache_and_negative_controls", cache_decode_error=np.array(cache_decode_error),
       wrong_offset_error=np.array(wrong_offset_error), cache_top_match=np.array(cache_top_match),
       first_rope_control_error=np.array(first_rope_control_error),
       first_group_control_error=np.array(first_group_control_error),
       prompt_length=np.array(ids.size(1)),
       manual_decode_length=np.array(decode_caches[0][0].size(-2)))
print("saved four NPZ artifacts in checkpoints/lab317")
print("figures:", sorted(path.name for path in Path("figures/lab317").glob("*.png")))
```

    saved four NPZ artifacts in checkpoints/lab317
    figures: ['hidden_state_parity.png', 'next_token_distribution.png']

