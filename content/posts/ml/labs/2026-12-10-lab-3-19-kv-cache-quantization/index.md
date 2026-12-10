---
title:  "Lab 3.19: What Does a Four-Bit KV Cache Preserve?"
date:   2026-12-10T00:00:00+05:30
categories: ["ml"]
tags: ["ml","lab","inference","kv-cache","quantization","qwen","llm"]
---

# Lab 3.19: What Does a Four-Bit KV Cache Preserve?

**LLM internals series.** [Lab 3.16](/posts/ml/labs/2026-12-10-lab-3-16-speculative-decoding/) changed how many tokens we propose while preserving the target distribution. [Lab 3.17](/posts/ml/labs/2026-12-10-lab-3-17-qwen-parity/) then reproduced Qwen's exact cache. The remaining question is what happens when the cache itself becomes approximate.

We will:

1. capture a real Qwen2.5 3B prompt cache and verify an exact reconstruction control;
2. implement symmetric per-token, per-head INT8 and INT4 quantization;
3. quantize K and V separately, then measure one teacher-forced cached decode;
4. account for packed payloads and scales from 128 to 32,768 cached tokens.

The claim to test is narrow: lower-precision caches reduce the memory payload, but even small rounding errors can change logits or the greedy token. The opposite outcome is also possible on one easy prediction. This experiment does not establish long-generation quality or a latency improvement: we dequantize before the ordinary BF16 attention kernel rather than implementing a quantized kernel.

## 0. Load the pinned checkpoint and capture a real cache

We use the same local revision and raw prompt as Labs 3.17–3.18. Prefill produces rotated K tensors and V tensors with two KV heads. We then feed the predicted token back for one decode step so every variant sees exactly the same query and prompt history.

```python
from pathlib import Path
import math

import matplotlib.pyplot as plt
import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from transformers.cache_utils import DynamicCache

from llm_lab.experiments import record, show

SEED = 319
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
prompt = "The capital of France is"
ids = tokenizer(prompt, return_tensors="pt", add_special_tokens=False).input_ids
with torch.no_grad():
    prefill = model(ids, use_cache=True)
next_ids = prefill.logits[0, -1].argmax().view(1, 1)
legacy_cache = prefill.past_key_values.to_legacy_cache()
print("prompt IDs:", ids.tolist(), "next ID/text:", int(next_ids[0, 0]), repr(tokenizer.decode(next_ids[0])))
print("cache layers:", len(legacy_cache), "K shape:", tuple(legacy_cache[0][0].shape),
      "V shape:", tuple(legacy_cache[0][1].shape), "dtype:", legacy_cache[0][0].dtype)
```

    /Users/sanketh.bk/sanketh/blog/labs/ml/mnist-internals/.venv/lib/python3.14/site-packages/tqdm/auto.py:21: TqdmWarning: IProgress not found. Please update jupyter and ipywidgets. See https://ipywidgets.readthedocs.io/en/stable/user_install.html
      from .autonotebook import tqdm as notebook_tqdm


    
Loading checkpoint shards:   0%|          | 0/2 [00:00<?, ?it/s]

    
Loading checkpoint shards: 100%|██████████| 2/2 [00:00<00:00, 30.68it/s]

    


    prompt IDs: [[785, 6722, 315, 9625, 374]] next ID/text: 12095 ' Paris'
    cache layers: 36 K shape: (1, 2, 5, 128) V shape: (1, 2, 5, 128) dtype: torch.bfloat16


## 1. Define the quantization and its exact control

For one token in one KV head, let $x$ be its width-128 K or V vector. With $Q=127$ for INT8 and $Q=7$ for signed symmetric INT4,

$$s=\frac{\max_d|x_d|}{Q},\qquad q=\operatorname{clip}(\operatorname{round}(x/s),-Q,Q),\qquad \hat{x}=sq.$$

Each token/head vector gets its own scale. We use float32 scales in the memory accounting and dequantize back to BF16 for attention. The exact control reconstructs the `DynamicCache` without quantization; its decode must match the unmodified cache bitwise. Zero vectors must also remain zero without dividing by zero.

```python
def quantize(x, bits):
    levels = 2 ** (bits - 1) - 1
    scale = x.float().abs().amax(dim=-1, keepdim=True) / levels
    safe_scale = torch.where(scale == 0, torch.ones_like(scale), scale)
    integers = torch.round(x.float() / safe_scale).clamp(-levels, levels)
    restored = (integers * safe_scale).to(x.dtype)
    return integers.to(torch.int8), scale, restored

def make_cache(cache_spec):
    cache = DynamicCache()
    for layer, (keys, values) in enumerate(cache_spec):
        cache.update(keys, values, layer)
    return cache

probe = torch.tensor([[[[0.0, 1.0, -2.0, 3.0]]]], dtype=torch.bfloat16)
zero = torch.zeros_like(probe)
for bits in (8, 4):
    integers, scale, restored = quantize(probe, bits)
    zero_integers, _, zero_restored = quantize(zero, bits)
    assert int(integers.min()) >= -(2 ** (bits - 1) - 1)
    assert int(integers.max()) <= 2 ** (bits - 1) - 1
    assert torch.equal(zero_restored, zero)
    print(f"INT{bits} probe: scale={float(scale[0, 0, 0, 0]):.6f}",
          "integers=", integers.flatten().tolist(), "restored=", restored.flatten().tolist())

with torch.no_grad():
    direct = model(next_ids, past_key_values=prefill.past_key_values, use_cache=True, logits_to_keep=1)
    control = model(next_ids, past_key_values=make_cache(legacy_cache), use_cache=True, logits_to_keep=1)
control_error = float((direct.logits.float() - control.logits.float()).abs().max())
assert control_error == 0.0
baseline_log_probs = direct.logits[0, -1].float().log_softmax(dim=-1)
baseline_top = int(baseline_log_probs.argmax())
print("exact reconstruction maximum logit error:", control_error)
print("decode baseline next token:", baseline_top, repr(tokenizer.decode([baseline_top])))
```

    INT8 probe: scale=0.023622 integers= [0, 42, -85, 127] restored= [0.0, 0.9921875, -2.015625, 3.0]
    INT4 probe: scale=0.428571 integers= [0, 2, -5, 7] restored= [0.0, 0.85546875, -2.140625, 3.0]


    exact reconstruction maximum logit error: 0.0
    decode baseline next token: 13 '.'


## 2. Quantize K and V independently

K rounding changes attention scores and therefore the mixing weights. V rounding changes the vectors being mixed while leaving the original scores intact. Running K-only and V-only interventions separates those paths; K+V combines them. Every run starts from the same saved prefill tensors, not from a previously quantized variant.

We report maximum and mean absolute logit error, $\mathrm{KL}(p_{exact}\|p_{quantized})$, and whether the greedy token survives. A surviving token is only a ranking result, not evidence of an unchanged distribution.

```python
def relative_rms(original, restored):
    original = original.float()
    restored = restored.float()
    return float((original - restored).pow(2).mean().sqrt() / original.pow(2).mean().sqrt())

variants = [("exact", None, "")]
for bits in (8, 4):
    variants.extend([(f"INT{bits} K", bits, "k"),
                     (f"INT{bits} V", bits, "v"),
                     (f"INT{bits} K+V", bits, "kv")])

rows = []
layer_errors = {}
for name, bits, target in variants:
    specification = []
    key_layers, value_layers = [], []
    for keys, values in legacy_cache:
        restored_keys, restored_values = keys, values
        if bits is not None:
            if "k" in target:
                restored_keys = quantize(keys, bits)[2]
            if "v" in target:
                restored_values = quantize(values, bits)[2]
        key_layers.append(relative_rms(keys, restored_keys))
        value_layers.append(relative_rms(values, restored_values))
        specification.append((restored_keys, restored_values))
    layer_errors[name] = (np.array(key_layers), np.array(value_layers))
    with torch.no_grad():
        result = model(next_ids, past_key_values=make_cache(specification), use_cache=True, logits_to_keep=1)
    log_probs = result.logits[0, -1].float().log_softmax(dim=-1)
    top = int(log_probs.argmax())
    difference = result.logits[0, -1].float() - direct.logits[0, -1].float()
    row = {
        "variant": name, "top": top, "text": tokenizer.decode([top]),
        "top_matches": top == baseline_top,
        "max_logit_error": float(difference.abs().max()),
        "mean_logit_error": float(difference.abs().mean()),
        "kl_from_exact": float((baseline_log_probs.exp() * (baseline_log_probs - log_probs)).sum()),
        "probability_of_exact_top": float(log_probs.exp()[baseline_top]),
        "key_relative_rms": float(np.mean(key_layers)),
        "value_relative_rms": float(np.mean(value_layers)),
    }
    rows.append(row)
    print(row)
```

    {'variant': 'exact', 'top': 13, 'text': '.', 'top_matches': True, 'max_logit_error': 0.0, 'mean_logit_error': 0.0, 'kl_from_exact': 0.0, 'probability_of_exact_top': 0.5650516152381897, 'key_relative_rms': 0.0, 'value_relative_rms': 0.0}


    {'variant': 'INT8 K', 'top': 13, 'text': '.', 'top_matches': True, 'max_logit_error': 0.25, 'mean_logit_error': 0.0459330752491951, 'kl_from_exact': 0.001912320381961763, 'probability_of_exact_top': 0.5410012602806091, 'key_relative_rms': 0.01268771771962444, 'value_relative_rms': 0.0}


    {'variant': 'INT8 V', 'top': 13, 'text': '.', 'top_matches': True, 'max_logit_error': 0.1875, 'mean_logit_error': 0.03120272047817707, 'kl_from_exact': 0.00023165815218817443, 'probability_of_exact_top': 0.5642977356910706, 'key_relative_rms': 0.0, 'value_relative_rms': 0.009332753097017607}


    {'variant': 'INT8 K+V', 'top': 13, 'text': '.', 'top_matches': True, 'max_logit_error': 0.265625, 'mean_logit_error': 0.04168136045336723, 'kl_from_exact': 0.0019370572408661246, 'probability_of_exact_top': 0.5444256067276001, 'key_relative_rms': 0.01268771771962444, 'value_relative_rms': 0.009332753097017607}


    {'variant': 'INT4 K', 'top': 13, 'text': '.', 'top_matches': True, 'max_logit_error': 1.96484375, 'mean_logit_error': 0.3037760853767395, 'kl_from_exact': 0.011245456524193287, 'probability_of_exact_top': 0.5241926312446594, 'key_relative_rms': 0.2107880339026451, 'value_relative_rms': 0.0}


    {'variant': 'INT4 V', 'top': 13, 'text': '.', 'top_matches': True, 'max_logit_error': 1.015625, 'mean_logit_error': 0.1503797173500061, 'kl_from_exact': 0.005187890492379665, 'probability_of_exact_top': 0.5321760773658752, 'key_relative_rms': 0.0, 'value_relative_rms': 0.15874124711586368}


    {'variant': 'INT4 K+V', 'top': 13, 'text': '.', 'top_matches': True, 'max_logit_error': 2.52734375, 'mean_logit_error': 0.3865329921245575, 'kl_from_exact': 0.02128186635673046, 'probability_of_exact_top': 0.5628237128257751, 'key_relative_rms': 0.2107880339026451, 'value_relative_rms': 0.15874124711586368}


```python
fig, axes = plt.subplots(2, 1, figsize=(10, 7), sharex=True)
names = [row["variant"] for row in rows]
colors = ["#66c2a5" if row["top_matches"] else "#fc8d62" for row in rows]
axes[0].bar(names, [row["max_logit_error"] for row in rows], color=colors)
axes[0].set_ylabel("maximum absolute logit error")
axes[1].bar(names, [row["kl_from_exact"] for row in rows], color=colors)
axes[1].set_ylabel("KL(exact || quantized)")
axes[1].set_title("green = greedy token survived; orange = token changed")
for ax in axes:
    ax.grid(axis="y", alpha=0.25)
    ax.tick_params(axis="x", rotation=25)
show(319, "quantized_decode_effects")

fig, axes = plt.subplots(1, 2, figsize=(11, 4), sharey=True)
for name, linestyle in (("INT8 K+V", "--"), ("INT4 K+V", "-")):
    key_errors, value_errors = layer_errors[name]
    axes[0].plot(range(36), key_errors, linestyle, label=name)
    axes[1].plot(range(36), value_errors, linestyle, label=name)
axes[0].set_title("relative RMS error in K")
axes[1].set_title("relative RMS error in V")
for ax in axes:
    ax.set_xlabel("decoder layer")
    ax.grid(alpha=0.25)
    ax.legend()
axes[0].set_ylabel("per-layer relative RMS error")
show(319, "cache_tensor_errors")
```


    
![png](19_kv_cache_quantization_7_0.png)
    



    
![png](19_kv_cache_quantization_7_1.png)
    


## 3. Account for payload and scales

For $T$ cached tokens, this checkpoint has $36\times2\times2\times T\times128$ scalar values: layers, K/V, KV heads, tokens, and head width. BF16 uses two bytes per value. INT8 uses one; INT4 uses a derived packed half-byte even though our simulation stores its integer witnesses in INT8.

Per-token, per-head scales are not free. We count one float32 scale for every K or V vector. The curves below are exact payload arithmetic for this configuration, not measurements of allocator overhead, bandwidth, or end-to-end memory.

```python
config = model.config
lengths = np.array([128, 1024, 4096, 16384, 32768])
def memory_rows(token_counts):
    token_counts = np.asarray(token_counts)
    values = (config.num_hidden_layers * 2 * config.num_key_value_heads
              * token_counts * (config.hidden_size // config.num_attention_heads))
    scales = config.num_hidden_layers * 2 * config.num_key_value_heads * token_counts
    bf16 = values * 2
    int8 = values + scales * 4
    int4 = (values + 1) // 2 + scales * 4
    return values, scales, bf16, int8, int4

values, scales, bf16_bytes, int8_bytes, int4_bytes = memory_rows(lengths)
prompt_values, prompt_scales, prompt_bf16, prompt_int8, prompt_int4 = memory_rows([ids.size(1)])
actual_bf16 = sum(keys.numel() * keys.element_size() + values.numel() * values.element_size()
                  for keys, values in legacy_cache)
assert actual_bf16 == int(prompt_bf16[0])
print("prompt BF16 bytes / INT8 payload / packed INT4 payload:",
      actual_bf16, int(prompt_int8[0]), int(prompt_int4[0]))
for index, length in enumerate(lengths):
    print(f"T={length:5d}: BF16={bf16_bytes[index] / 2**30:.4f} GiB",
          f"INT8={int8_bytes[index] / 2**30:.4f} GiB",
          f"INT4+scales={int4_bytes[index] / 2**30:.4f} GiB")

fig, ax = plt.subplots(figsize=(9, 4.5))
ax.plot(lengths, bf16_bytes / 2**30, "o-", label="BF16")
ax.plot(lengths, int8_bytes / 2**30, "o-", label="INT8 + float32 scales")
ax.plot(lengths, int4_bytes / 2**30, "o-", label="packed INT4 + float32 scales")
ax.set_xlabel("cached tokens per sequence")
ax.set_ylabel("KV payload (GiB)")
ax.set_yscale("log")
ax.grid(alpha=0.25)
ax.legend()
show(319, "cache_memory_payload")
```

    prompt BF16 bytes / INT8 payload / packed INT4 payload: 184320 95040 48960
    T=  128: BF16=0.0044 GiB INT8=0.0023 GiB INT4+scales=0.0012 GiB
    T= 1024: BF16=0.0352 GiB INT8=0.0181 GiB INT4+scales=0.0093 GiB
    T= 4096: BF16=0.1406 GiB INT8=0.0725 GiB INT4+scales=0.0374 GiB
    T=16384: BF16=0.5625 GiB INT8=0.2900 GiB INT4+scales=0.1494 GiB
    T=32768: BF16=1.1250 GiB INT8=0.5801 GiB INT4+scales=0.2988 GiB



    
![png](19_kv_cache_quantization_9_1.png)
    


## 4. What this establishes—and what it does not

Every quantized variant preserved the greedy token `.` on this run, but none except the exact control preserved the distribution. INT8 K+V had maximum logit error 0.265625 and KL 0.001937; INT4 K+V increased those to 2.52734375 and 0.021281866. Top-token survival is therefore not numerical parity. The exact control isolates quantization from cache-container differences, while K-only and V-only runs identify which tensor family causes each measured change. The layer plot exposes rounding that a surviving greedy token would otherwise hide. The memory plot includes scales, so INT4 is not advertised as an unconditional exact fourfold reduction.

This is one teacher-forced decode on one prompt with simulated quantization. It does not measure perplexity, long-generation drift, batched serving throughput, kernel latency, or other models and quantization layouts. Those require a persistent quantized cache and a multi-prompt evaluation. The small NPZ files preserve the measurements and arithmetic needed to reproduce this bounded result.

At 32,768 cached tokens, the derived payloads are 1.1250 GiB for BF16, 0.5801 GiB for INT8 plus scales, and 0.2988 GiB for packed INT4 plus scales. These figures include per-token, per-head float32 scales.

```python
record(319, "quantized_decode_effects", repository=np.array(REPO), revision=np.array(REVISION),
       prompt=np.array(prompt), input_ids=ids.numpy(), teacher_forced_id=next_ids.numpy(),
       exact_top=np.array(baseline_top), exact_top_text=np.array(tokenizer.decode([baseline_top])),
       variant=np.array([row["variant"] for row in rows]),
       top=np.array([row["top"] for row in rows]),
       top_text=np.array([row["text"] for row in rows]),
       top_matches=np.array([row["top_matches"] for row in rows]),
       max_logit_error=np.array([row["max_logit_error"] for row in rows]),
       mean_logit_error=np.array([row["mean_logit_error"] for row in rows]),
       kl_from_exact=np.array([row["kl_from_exact"] for row in rows]),
       probability_of_exact_top=np.array([row["probability_of_exact_top"] for row in rows]),
       key_relative_rms=np.array([row["key_relative_rms"] for row in rows]),
       value_relative_rms=np.array([row["value_relative_rms"] for row in rows]))
record(319, "cache_tensor_errors", variant=np.array(list(layer_errors)),
       key_by_layer=np.stack([layer_errors[name][0] for name in layer_errors]),
       value_by_layer=np.stack([layer_errors[name][1] for name in layer_errors]))
record(319, "cache_memory_payload", token_counts=lengths, values=values, scales=scales,
       bf16_bytes=bf16_bytes, int8_bytes=int8_bytes, int4_bytes=int4_bytes,
       prompt_values=prompt_values, prompt_scales=prompt_scales,
       prompt_bf16_bytes=prompt_bf16, prompt_int8_bytes=prompt_int8,
       prompt_int4_bytes=prompt_int4)
print("saved three NPZ artifacts in checkpoints/lab319")
print("figures:", sorted(path.name for path in Path("figures/lab319").glob("*.png")))
```

    saved three NPZ artifacts in checkpoints/lab319
    figures: ['cache_memory_payload.png', 'cache_tensor_errors.png', 'quantized_decode_effects.png']

