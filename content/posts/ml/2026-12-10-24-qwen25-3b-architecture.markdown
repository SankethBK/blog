---
title: "Qwen2.5 3B: What Does the Checkpoint Actually Contain?"
date: 2026-12-10T00:00:00+05:30
description: "Reconstruct Qwen2.5-3B-Instruct from its pinned configuration and weight map, derive every parameter and KV-cache byte, and separate architecture from chat and generation conventions."
categories: ["ml"]
tags: ["ml", "qwen", "transformer", "architecture", "rope", "gqa", "llm"]
---

# Qwen2.5 3B: What Does the Checkpoint Actually Contain?

The [prefill/decode performance note]({{< relref "posts/ml/2026-12-09-23-prefill-decode-performance.markdown" >}}) treated a three-billion-parameter model as an abstract weight and KV-cache budget. We now want to open such a model and follow one real prompt through it. The risk is replacing the actual checkpoint with a generic description of “a modern transformer.”

Our reference is **`Qwen/Qwen2.5-3B-Instruct` at revision `aa8e72537993ba99e69dfaafa59ed015b17504d1`**. Everything structural below comes from that revision's `config.json`, tokenizer configuration, and safetensors index. Qwen2.5 should not be confused with a Qwen3 checkpoint: names alone do not establish biases, normalization, or head layout.

The complete path is:

```text
chat messages (optional instruct interface)
      │ chat template, outside the neural network
      ▼
token IDs → tied token embedding
      │
      ├─ 36 identical block shapes, different learned weights
      │    RMSNorm → RoPE + grouped-query attention → residual add
      │    RMSNorm → SwiGLU MLP                  → residual add
      ▼
final RMSNorm → tied embedding as output head → logits
```

This is a dense decoder-only language model. There is no expert router, learned position table, Q/K-normalization tensor, or separate output-head weight in this checkpoint.

---

## 1. Read the configuration as tensor shapes

The pinned configuration supplies:

| quantity | value |
|---|---:|
| vocabulary $V$ | 151,936 |
| residual width $D$ | 2,048 |
| layers $L$ | 36 |
| query heads $H$ | 16 |
| KV heads $H_{KV}$ | 2 |
| MLP intermediate width $I$ | 11,008 |
| head width $d=H_{dim}/H=2048/16$ | 128 |
| RoPE base $\theta$ | 1,000,000 |
| RMSNorm $\epsilon$ | $10^{-6}$ |
| maximum position embeddings | 32,768 |
| stored dtype | BF16 |
| tied word embeddings | true |

Each KV head serves $H/H_{KV}=8$ query heads. The MLP ratio is $I/D=5.375$; it is not the four-times expansion in our original GPT-2-shaped miniature.

The configuration also contains `sliding_window: 32768` and `max_window_layers: 70`, but `use_sliding_window` is false. The presence of those fields does not activate sliding-window attention.

---

## 2. Token embeddings and logits share one matrix

The token embedding has shape

$$E\in\mathbb R^{V\times D}=\mathbb R^{151936\times2048}.$$

A token ID selects one row and produces a residual vector of width 2,048. There is no additive learned position embedding. Position enters inside attention through RoPE.

At the output, `tie_word_embeddings: true` means the same matrix produces every vocabulary logit:

$$\operatorname{logits}=h_{\text{final}}E^\top.$$

For one position, $h_{\text{final}}\in\mathbb R^{D}$ and the result has 151,936 entries. Tying avoids a second $VD$ matrix, but it also couples the input representation and output classifier. A weight intervention on $E$ can therefore affect both ends of the model.

The special-token IDs matter at this boundary. The checkpoint uses 151643 for its end-of-text token, 151644 for the chat-start token, and 151645 for the chat-end token. They are vocabulary entries, not architectural layers.

---

## 3. RMSNorm changes scale before each branch

Both branches start with [RMSNorm]({{< relref "posts/ml/2026-11-30-15-rmsnorm.markdown" >}}). For a residual vector $x\in\mathbb R^D$,

$$\operatorname{RMS}(x)=\sqrt{\frac1D\sum_{j=1}^{D}x_j^2+\epsilon},$$

$$y=x\odot\frac{g}{\operatorname{RMS}(x)}.$$

The learned gain $g$ has 2,048 entries. There is no mean subtraction and no bias vector in this normalization.

RMSNorm appears three times per layer boundary in the full model path: before attention, before the MLP, and once more after the final block. The first two belong to each block; the last is a separate `model.norm.weight`.

Scaling every input component by a positive constant changes the normalized output only through rounding in exact arithmetic. That does not make the entire network scale-invariant: residual additions and other branches preserve absolute scale.

---

## 4. Attention has 16 queries but only two K/V heads

For one token with normalized input $x\in\mathbb R^{2048}$, the projection shapes are:

| projection | weight shape | bias shape | output shape |
|---|---:|---:|---:|
| $W_Q$ | $(2048,2048)$ | $(2048,)$ | 16 heads $\times$ 128 |
| $W_K$ | $(256,2048)$ | $(256,)$ | 2 heads $\times$ 128 |
| $W_V$ | $(256,2048)$ | $(256,)$ | 2 heads $\times$ 128 |
| $W_O$ | $(2048,2048)$ | none | residual width 2,048 |

PyTorch stores linear weights as output by input, hence the table's orientation. Q/K/V biases are present in the weight map; the attention output projection has no bias.

### RoPE supplies relative position

[Rotary position embeddings]({{< relref "posts/ml/2026-11-30-13-rotary-positions.markdown" >}}) rotate pairs within every query and key vector. For pair $i$ at position $t$, the angle is

$$t\theta^{-2i/d},\qquad d=128.$$

The same position-dependent rotation applies across all 16 query heads and both KV heads. Values are not rotated. RoPE changes attention scores through query–key products; it is not an embedding added to the residual stream.

### Grouped queries reuse each K/V head

[Grouped-query attention]({{< relref "posts/ml/2026-11-30-14-grouped-query-attention.markdown" >}}) computes scores separately for each query head, but each group of eight query heads reads one shared K/V head:

```text
query heads  0 … 7   → KV head 0
query heads  8 … 15  → KV head 1
```

Attention still has request- and head-specific softmax distributions. The grouped heads share K/V payloads, not their queries or attention rows. After attention, the 16 head outputs are concatenated back to width 2,048 and projected by $W_O$.

This checkpoint has no Q/K-normalization weights. Adding them because another Qwen-family model uses them would change the computation.

---

## 5. SwiGLU uses three large matrices

The MLP's normalized input $x\in\mathbb R^{2048}$ enters two up-projections:

$$G=xW_{\text{gate}}^\top,\qquad U=xW_{\text{up}}^\top,$$

where both outputs have width 11,008. [SwiGLU]({{< relref "posts/ml/2026-11-30-16-swiglu.markdown" >}}) forms

$$Z=\operatorname{SiLU}(G)\odot U,\qquad \operatorname{SiLU}(g)=g\,\sigma(g).$$

A down-projection returns to the residual width:

$$\operatorname{MLP}(x)=ZW_{\text{down}}^\top.$$

All three matrices have shape $(11008,2048)$ or its transpose in the mathematical expression. None has a bias in the checkpoint.

The gate does not discard the up-projection's information or produce a discrete routing decision. It is a smooth elementwise multiplicative nonlinearity, unlike the top-$k$ routing in our [Mixture-of-Experts lab]({{< relref "posts/ml/labs/2026-11-24-lab-3-7-mixture-of-experts" >}}).

---

## 6. Assemble one residual block

The complete block follows pre-normalization and two residual additions:

$$u=x+\operatorname{Attn}\big(\operatorname{RMSNorm}_1(x)\big),$$

$$y=u+\operatorname{MLP}\big(\operatorname{RMSNorm}_2(u)\big).$$

The attention and MLP outputs are added back to unnormalized residual states. After 36 blocks, a final RMSNorm and tied output matrix produce logits.

The [modern decoder lab]({{< relref "posts/ml/labs/2026-11-24-lab-3-9-modern-decoder-block" >}}) assembled these same mechanism families in miniature. The new challenge is not an unfamiliar block diagram. It is mapping a real checkpoint's exact tensor names, shapes, dtype, biases, head grouping, and generation interface without silently substituting our miniature's conventions.

---

## 7. Account for every parameter

One layer contains:

| component | arithmetic | parameters |
|---|---:|---:|
| Q projection | $2048^2+2048$ | 4,196,352 |
| K projection | $256(2048)+256$ | 524,544 |
| V projection | $256(2048)+256$ | 524,544 |
| attention output | $2048^2$ | 4,194,304 |
| three MLP matrices | $3(11008)(2048)$ | 67,633,152 |
| two RMSNorm gains | $2(2048)$ | 4,096 |
| **one layer** |  | **77,076,992** |

Thus the 36 layers contain

$$36(77{,}076{,}992)=2{,}774{,}771{,}712$$

parameters. Add the tied embedding and final normalization:

$$P=2{,}774{,}771{,}712+151{,}936(2{,}048)+2{,}048
=\boxed{3{,}085{,}938{,}688}.$$

The safetensors index reports 6,171,877,376 bytes. Two-byte BF16 storage gives

$$2P=6{,}171{,}877{,}376\text{ bytes},$$

an exact match. This confirms the accounting, not that every runtime will use only that much memory. FP32 conversion would require four bytes per parameter before gradients, optimizer state, activations, or allocator overhead.

---

## 8. Derive the KV-cache bill from GQA

For every cached token and layer, the model stores one K and one V vector for each of two KV heads:

$$2H_{KV}d=2(2)(128)=512\text{ elements}.$$

Across 36 layers in BF16, the payload per request token is

$$2_{\mathrm{K/V}}(36)(2)(128)(2_{\mathrm{bytes}})
=36{,}864\text{ bytes}=36\text{ KiB}.$$

For one 2,048-token request:

$$36{,}864(2048)=75{,}497{,}472\text{ bytes}=72\text{ MiB}.$$

Four such requests have 288 MiB of ideal KV payload. Block tables, padding, temporary attention storage, and runtime alignment are additional.

This is where architecture meets serving. Sixteen query heads do not imply sixteen KV heads: GQA reduces the cache by a factor of eight relative to a 16-KV-head design with the same head width. Paged allocation can manage the resulting 36 KiB-per-token payload, but it cannot reduce that ideal payload itself.

---

## 9. Chat and generation settings are not extra layers

The instruct checkpoint supplies a chat template. With no explicit system message, it inserts a default system prompt, wraps messages in `<|im_start|>role` and `<|im_end|>`, and can append `<|im_start|>assistant\n` to elicit a response. These strings become token IDs; the template does not add neural-network computation.

The generation configuration separately enables sampling with temperature 0.7, top-$p$ 0.8, top-$k$ 20, and repetition penalty 1.05. Those are default decoding controls, not learned architecture and not requirements for forward-pass parity. A parity lab can use deterministic greedy decoding without contradicting the checkpoint's defaults.

There is also a numerical boundary worth retaining: `config.json` declares 32,768 maximum position embeddings, while the tokenizer configuration declares a larger model length. A tokenizer metadata field alone does not prove that the checkpoint supports the longer context.

---

## 10. What “playing with the internals” should test

A useful investigation can now proceed in order:

1. Reproduce tokenization and the chat prompt exactly.
2. Map every checkpoint tensor and assert the parameter total.
3. Compare embedding, attention, MLP, block, final-norm, and logit outputs with a trusted implementation.
4. Verify cached decoding and deliberately fail one RoPE offset or KV-head expansion.
5. Measure residual and branch statistics across layers.
6. Ablate or rescale one component while holding weights, prompts, and decoding fixed.
7. Connect GQA and dtype to measured cache memory and serving behavior.

Attention maps can be useful diagnostics, but they are not complete explanations of a prediction. A head ablation measures a causal effect on model output under that intervention; it still does not establish human-interpretable knowledge or generalize from one prompt without more evidence.

---

## 11. Summary

- This pinned Qwen2.5 checkpoint is a 36-layer dense decoder with width 2,048, 16 query heads, two KV heads, and SwiGLU width 11,008.
- RoPE supplies positions; there is no learned position table or Q/K-normalization tensor.
- Q/K/V projections have biases; attention output and MLP projections do not.
- One exact embedding matrix serves both token lookup and vocabulary logits.
- The checkpoint contains 3,085,938,688 parameters, exactly matching its BF16 byte count.
- GQA gives a 36 KiB ideal KV payload per request token across all layers.
- Chat templates and generation defaults surround the network; they are not additional layers.
- Configuration fields and model-family familiarity cannot substitute for a staged forward-pass parity check.

### Exercises

1. Why does tied embedding reduce the parameter count by $VD$ relative to an untied output head?
2. A checkpoint has 32 query heads and four KV heads. How many query heads share each KV head?
3. Derive this checkpoint's attention parameter count without looking at the table.
4. Why do Q/K/V biases add only 2,304 parameters per layer?
5. Compute the three-MLP-matrix parameter count and explain why a two-matrix GELU MLP with the same widths would have fewer.
6. At sequence length 8,192, what is the ideal BF16 KV payload for one request?
7. Why does RoPE avoid a $TD$ learned position-embedding parameter term?
8. Why can changing the tied embedding affect both input and output behavior?
9. Why is a chat template unnecessary when comparing raw logits for a fixed token-ID row?
10. Which configuration details would you check before reusing this note for a Qwen3 checkpoint?

### Where this leads

The architecture is now specific enough to implement. Lab 3.17 will load the pinned weights and ask whether a readable forward pass can reproduce the reference from token IDs to logits. Only after that parity check will Lab 3.18 rescale, ablate, and measure the model's internal branches.

**Reading:**

- [Pinned Qwen2.5-3B-Instruct configuration](https://huggingface.co/Qwen/Qwen2.5-3B-Instruct/blob/aa8e72537993ba99e69dfaafa59ed015b17504d1/config.json).
- [Pinned model card](https://huggingface.co/Qwen/Qwen2.5-3B-Instruct/tree/aa8e72537993ba99e69dfaafa59ed015b17504d1).
- Su et al., [*RoFormer: Enhanced Transformer with Rotary Position Embedding*](https://arxiv.org/abs/2104.09864).
- Ainslie et al., [*GQA: Training Generalized Multi-Query Transformer Models from Multi-Head Checkpoints*](https://arxiv.org/abs/2305.13245).
- Shazeer, [*GLU Variants Improve Transformer*](https://arxiv.org/abs/2002.05202).
