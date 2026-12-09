---
title: "Read nanochat end to end — One reply token and one weight update"
date: 2026-11-30T00:08:00+05:30
description: "Trace a chat prompt through prefill, the modern decoder, sampling and cached decode, then follow base-training data through gradients, Muon and AdamW, and checkpoint resume."
categories: ["ml"]
tags: ["ml", "nanochat", "architecture", "training"]
---

# Read Nanochat End to End: One Reply Token and One Weight Update

The [assembled-block note]({{< relref "posts/ml/2026-11-30-17-assembling-a-decoder-block.markdown" >}}) gave us a dependency ledger for a modern decoder. We can now use it on a real repository, where the familiar mechanisms share the code with new architectural choices, mixed precision, distributed communication, and two different optimizers.

We will follow two complete paths:

```text
INFERENCE
chat text
   → chat token IDs
   → prefill and K/V allocation
   → embedding and decoder blocks
   → final vocabulary logits
   → first reply token
   → one-token cached decode
   → next reply token

BASE TRAINING
documents
   → packed rows of T + 1 IDs
   → shifted inputs and targets
   → mean cross-entropy
   → accumulated backward passes
   → scheduled optimizer settings
   → Muon or AdamW, depending on the parameter
   → checkpoint with model, optimizer, data, and loop state
```

The central skill is not memorizing nanochat's class names. It is being able to answer two precise questions from the call chain:

1. **Which hidden state scores the first reply token, and when does that token enter the cache?**
2. **Which optimizer updates a particular weight, and what state must be restored to resume its trajectory?**

Every source link in this note points to revision [`92d63d4`](https://github.com/karpathy/nanochat/tree/92d63d4e8bb4df75c3b71618f31ddde2378b2bcd). Pinning matters: line numbers and architecture can move between revisions.

This is a **source reading, not an executed nanochat benchmark**. We will derive shapes and control flow from the code. The actual reply text depends on the loaded checkpoint, tokenizer, sampling settings, and random draw.

---

## 1. Keep the callers and callees open

Two files anchor the investigation:

- [`scripts/chat_cli.py`](https://github.com/karpathy/nanochat/blob/92d63d4e8bb4df75c3b71618f31ddde2378b2bcd/scripts/chat_cli.py) owns interactive chat.
- [`scripts/base_train.py`](https://github.com/karpathy/nanochat/blob/92d63d4e8bb4df75c3b71618f31ddde2378b2bcd/scripts/base_train.py) owns base pretraining.

They call into shared model code but use different checkpoints and data objectives. The chat CLI defaults to an SFT checkpoint and can also load RL; `base_train.py` trains a base model from documents. We must not describe the base-training loop as if it were the chat fine-tuning loop.

Use this source map while reading:

| concern | pinned source |
|---|---|
| chat state and prompt construction | `scripts/chat_cli.py` |
| prefill, sampling, decode, tool state, KV cache | `nanochat/engine.py` |
| model configuration, blocks, logits, optimizer groups | `nanochat/gpt.py` |
| BPE special tokens and chat supervision masks | `nanochat/tokenizer.py` |
| base-data packing and resume positions | `nanochat/dataloader.py` |
| base-training loop and schedules | `scripts/base_train.py` |
| fused AdamW and Muon updates | `nanochat/optim.py` |
| model, optimizer, and metadata persistence | `nanochat/checkpoint_manager.py` |

A useful reading rule is to keep one tab for the caller and one for the callee. When `chat_cli.py` calls `engine.generate`, switch to `engine.py`. When the engine calls `model.forward`, switch to `gpt.py`. Return to the caller after establishing what the function returns.

We will use $D$ for residual width, $V$ for unpadded vocabulary size, $L$ for layer count, $H_q$ and $H_{kv}$ for query and KV head counts, and $d_h=D/H_q$ for head width.

---

# Part I — From a chat prompt to generated tokens

## 2. Load a checkpoint and construct the first prompt

The CLI selects a device and calls:

```python
model, tokenizer, meta = load_model(
    args.source, device, phase="eval",
    model_tag=args.model_tag, step=args.step,
)
```

The default source is `sft`; the alternatives exposed here are `rl` and, through the shared loader elsewhere, `base`. If a model tag or step is omitted, the checkpoint manager chooses a default from the available checkpoint directory. It also checks that the tokenizer vocabulary size agrees with the model configuration.

A fresh conversation starts with one ID:

```text
[BOS]
```

Suppose the user enters `Hello`, and the tokenizer encodes that text into $k$ ordinary token IDs. The CLI appends:

```text
[BOS,
 user_start,
 Hello token 0, ..., Hello token k−1,
 user_end,
 assistant_start]
```

The total prompt length is therefore:

$$
T=1+1+k+1+1=k+4.
$$

No vocabulary IDs need to be guessed to derive that shape.

The final `assistant_start` token is not decorative. It marks whose turn comes next. Its position supplies the hidden state that will score the first assistant token after it.

The CLI then calls `Engine.generate` with one sample by default, a maximum of 256 generated tokens, temperature 0.6, and top-$k$ 50. For a deterministic mental trace, we will later set temperature to zero and use argmax instead. Those are different settings; temperature zero is not the CLI default.

Source: [chat setup and token construction](https://github.com/karpathy/nanochat/blob/92d63d4e8bb4df75c3b71618f31ddde2378b2bcd/scripts/chat_cli.py), [special-token encoding](https://github.com/karpathy/nanochat/blob/92d63d4e8bb4df75c3b71618f31ddde2378b2bcd/nanochat/tokenizer.py).

---

## 3. Distinguish configuration defaults from the loaded checkpoint

Before entering `GPT.forward`, separate three sources of configuration:

1. `GPTConfig` supplies class defaults.
2. `base_train.py` constructs a configuration from its command-line arguments.
3. A loaded checkpoint supplies the configuration saved in its metadata.

The third determines a particular chat run. The first two are useful for reading the architecture, but neither should override the checkpoint in our mental model.

For comparison:

| setting | `GPTConfig` default | default construction in `base_train.py` |
|---|---:|---:|
| layers $L$ | 12 | 20 |
| residual width $D$ | 768 | $20\times64=1280$ |
| target head width $d_h$ | derived | 128 |
| query heads $H_q$ | 6 | $1280/128=10$ |
| KV heads $H_{kv}$ | 6 | 10 |
| sequence length | 2048 | 2048 |
| window pattern | `SSSL` | `SSSL` |

The training script computes width as `depth * aspect_ratio`, rounds it up to a multiple of the requested head width, and sets:

$$
H_q=D/d_h.
$$

It sets `n_kv_head = n_head`, so its default construction uses ordinary multi-head attention even though the attention class supports GQA. A checkpoint with fewer KV heads would exercise the grouped path instead.

The window pattern is tiled across layers. `L` means long or full-context attention; `S` uses a shorter causal window, and the final layer is always forced to `L`. In the implementation's formula, the short window is one quarter of the configured sequence length rounded up to a multiple of 128. At sequence length 2048, that is 512 positions.

Source: [model configuration](https://github.com/karpathy/nanochat/blob/92d63d4e8bb4df75c3b71618f31ddde2378b2bcd/nanochat/gpt.py), [training-model construction](https://github.com/karpathy/nanochat/blob/92d63d4e8bb4df75c3b71618f31ddde2378b2bcd/scripts/base_train.py).

---

## 4. Prefill the whole prompt and allocate the cache

`Engine.generate` receives a Python list of integer IDs. It begins with a batch-1 prefill:

```python
ids = torch.tensor([tokens], dtype=torch.long, device=device)
logits = self.model.forward(ids, kv_cache=kv_cache_prefill)
logits = logits[:, -1, :].expand(num_samples, -1)
```

The ID tensor has shape:

$$
(1,T).
$$

The model returns vocabulary logits with shape:

$$
(1,T,V).
$$

The engine keeps only the final row, shape $(1,V)$, because that row scores the token following `assistant_start`. It expands this row to `num_samples` so every sampled branch starts from the same prompt distribution.

### Cache layout

The cache allocates two tensors for keys and values:

```text
K cache: (L, B, T_capacity, H_kv, d_h)
V cache: (L, B, T_capacity, H_kv, d_h)
```

Notice the layout $(B,T,H,d_h)$ inside each layer, not the $(B,H,T,d_h)$ layout used in our lab. The layout serves the Flash Attention interface; it does not change the attention mechanism.

For prefill:

- $B=1$;
- `T_capacity = len(tokens)`;
- $L,H_{kv},d_h$ come from the loaded model configuration;
- `cache_seqlens` starts at zero and advances during the model call.

After prefill, the engine allocates a larger decode cache with capacity `len(tokens) + max_tokens` when a maximum is supplied. It copies the prompt K/V into this new cache and replicates them across `num_samples` rows. It also replicates the previous-embedding state needed by smear.

This gives every sample the same prompt history without rerunning prefill for each one.

Source: [KVCache and prefill](https://github.com/karpathy/nanochat/blob/92d63d4e8bb4df75c3b71618f31ddde2378b2bcd/nanochat/engine.py).

---

## 5. Enter GPT.forward: positions, embeddings, and smear

The model first determines the current rotary position:

```python
T0 = 0 if kv_cache is None else kv_cache.get_pos()
cos_sin = self.cos[:, T0:T0+T], self.sin[:, T0:T0+T]
```

For prefill after an empty cache, $T_0=0$ and the positions are $0,\ldots,T-1$. For a later one-token decode, $T=1$ and $T_0$ is the cached length. This is the same absolute-position requirement derived in the RoPE note.

Nanochat precomputes rotary angles with base 100,000. It pairs the two halves of each head and applies a negative rotation. Our lab used base 10,000, adjacent coordinate pairs, and positive rotation. These conventions should be read from the checkpoint's implementation rather than silently interchanged.

### Normalize the token embedding

Token IDs index an embedding table:

$$
\operatorname{wte}(idx):(B,T)\longrightarrow(B,T,D).
$$

The result is converted to the compute dtype and RMS-normalized. Nanochat's `norm` is parameter-free RMSNorm: no learned gain and no mean subtraction.

The token embedding and output `lm_head` are separate matrices; their weights are **untied**.

### Smear mixes the previous normalized embedding

Before the decoder layers, nanochat adds a gated contribution from the previous token's embedding:

$$
x_t \leftarrow x_t+
\lambda_{\mathrm{smear}}\,
\sigma(w_{\mathrm{smear}}^\top x_{t,:24})\,x_{t-1},
\qquad t\ge1.
$$

Position 0 has no previous embedding and remains unchanged. The gate reads the first 24 embedding channels and emits one scalar per token. `smear_lambda` is learned and initialized to zero, so this path begins disabled at initialization.

For prefill or training, the complete sequence is available and slicing computes all previous-neighbor contributions at once. One-token decode has no `x[:, :-1]` neighbor available. The KV cache therefore stores the last normalized, pre-smear embedding from the preceding call:

```text
previous call:
    save current normalized embedding before smear

next one-token call:
    read that saved embedding as x_{t−1}
    compute the new token's smear gate
    save the new pre-smear embedding for the following call
```

This is why `prev_embedding` lives beside K/V in the inference state even though it is not itself a K/V tensor.

Source: [rotary setup, embedding, and smear](https://github.com/karpathy/nanochat/blob/92d63d4e8bb4df75c3b71618f31ddde2378b2bcd/nanochat/gpt.py), [smear cache state](https://github.com/karpathy/nanochat/blob/92d63d4e8bb4df75c3b71618f31ddde2378b2bcd/nanochat/engine.py).

---

## 6. Follow the trunk: residual mixing and value embeddings

After smear, the model saves the initial representation:

```python
x0 = x
```

Before each block $i$, it mixes the current stream with that initial representation:

$$
x\leftarrow \alpha_i x+\beta_i x_0,
$$

where $\alpha_i$ is `resid_lambdas[i]` and $\beta_i$ is `x0_lambdas[i]`. These are learned per-layer scalars. Their actual initialization is nonzero: residual scales move from 1.15 toward 1.05 across depth, while initial-stream mixing moves from 0.20 toward 0.05.

The block itself has the familiar two pre-norm writes:

$$
x\leftarrow x+A(\operatorname{RMSNorm}(x)),
$$

$$
x\leftarrow x+M(\operatorname{RMSNorm}(x)).
$$

The second normalization reads the after-attention stream, preserving the dependency ledger from the previous note.

### Value embeddings enter selected attention layers

On alternating layers, with the final layer always included, the model also looks up a token-specific **value embedding**. Its width is $H_{kv}d_h$, so it can be reshaped like V.

Inside attention, a gate reads the first 12 input channels and produces one value per KV head:

$$
g_{ve}=3\sigma(\operatorname{ve\_gate}(x_{:,:12})),
\qquad g_{ve}\in(0,3).
$$

The value path becomes:

$$
v\leftarrow v+g_{ve}\odot ve.
$$

This is a value-side residual contribution. It is not another K/V cache, and it is not SwiGLU: the gate controls how much token-specific value embedding is added to attention's value projection.

Source: [trunk and value-embedding setup](https://github.com/karpathy/nanochat/blob/92d63d4e8bb4df75c3b71618f31ddde2378b2bcd/nanochat/gpt.py).

---

## 7. Read attention with the lab's conventions beside it

For each attention layer, separate bias-free projections produce:

```text
Q: (B, T, H_q,  d_h)
K: (B, T, H_kv, d_h)
V: (B, T, H_kv, d_h)
```

There is no transpose into $(B,H,T,d_h)$ because the attention backend accepts the native $(B,T,H,d_h)$ layout.

The order of operations is:

1. Add gated value embeddings on selected layers.
2. Apply rotary rotation to Q and K, not V.
3. RMS-normalize Q and K independently over each head's feature axis.
4. Multiply both Q and K by 1.2.
5. Run causal full-window or sliding-window attention.
6. Join the query heads and apply the output projection.

The two 1.2 factors multiply the raw Q/K score by:

$$
1.2\times1.2=1.44
$$

relative to the normalized, unscaled vectors. The attention backend still applies its own attention scaling and causal/window mask.

Training uses a direct causal attention call without a KV cache. Inference calls `flash_attn_with_kvcache`, passing the layer's cache views and new K/V. The backend updates the cache in place.

### Advance the token clock once, not once per layer

Every layer receives the same `kv_cache` object and reads its shared starting position. Only the final layer executes:

```python
kv_cache.advance(T)
```

If every layer advanced it, a 12-layer model would advance the apparent token clock 12 times for one token. Advancing after the last layer makes the next model call start at the correct position.

Source: [attention and cache advance](https://github.com/karpathy/nanochat/blob/92d63d4e8bb4df75c3b71618f31ddde2378b2bcd/nanochat/gpt.py).

---

## 8. Replace SwiGLU with squared ReLU

Nanochat's MLP has two matrices, not the three used by SwiGLU:

$$
U=XW_{fc},\qquad
H=\operatorname{ReLU}(U)^2,\qquad
Y=HW_{proj}.
$$

The hidden width is $4D$. For one hidden scalar $a$, the activation is:

$$
\phi(a)=\max(0,a)^2.
$$

There is no second up projection supplying a gate and no elementwise value–gate product. The down projection still mixes hidden channels independently at each token position.

The rest of the residual structure remains recognizable: normalize the after-attention row, apply the position-wise MLP, and add the result back to that row.

Source: [MLP and residual writes](https://github.com/karpathy/nanochat/blob/92d63d4e8bb4df75c3b71618f31ddde2378b2bcd/nanochat/gpt.py).

---

## 9. Leave the trunk and form bounded logits

The model saves the residual stream after the middle block, at `n_layer // 2`. After all blocks finish, it subtracts a learned multiple of that saved stream:

$$
x\leftarrow x-\lambda_{\mathrm{backout}}x_{\mathrm{backout}}.
$$

It then applies final RMSNorm and the separate output matrix:

$$
Z=xW_{\mathrm{lm\_head}}.
$$

The output matrix has padded vocabulary width $V_{\mathrm{pad}}$, rounded up to a multiple of 64 for computational efficiency. The model immediately slices back to the true vocabulary size $V$:

$$
Z\leftarrow Z_{:V}.
$$

Finally, it converts logits to float32 and applies **logit softcapping**:

$$
\widetilde z_c=15\tanh(z_c/15).
$$

This smoothly bounds every logit to the open interval $(-15,15)$. It is not a hard clipping operation: small logits remain nearly linear, while large magnitudes asymptotically approach the cap.

The resulting inference tensor has shape:

$$
(B,T,V).
$$

Source: [backout, final norm, output projection, and softcap](https://github.com/karpathy/nanochat/blob/92d63d4e8bb4df75c3b71618f31ddde2378b2bcd/nanochat/gpt.py).

---

## 10. Locate the first reply token exactly

Return to `Engine.generate` after prefill. The state is:

```text
prompt IDs                    (1, T)
prefill logits                (1, T, V)
selected logits               last prompt row, (1, V)
cache                         prompt K/V + previous embedding
```

At temperature zero:

```python
next_ids = torch.argmax(logits, dim=-1, keepdim=True)
```

For the CLI's nonzero-temperature path with top-$k$:

1. Select the $k$ largest logit entries.
2. Divide those selected logits by temperature.
3. Apply softmax over only those $k$ entries.
4. Draw one index with `torch.multinomial`.
5. Gather the corresponding vocabulary ID.

The generator's random seed is initialized to 42 unless the caller changes it.

The important timing is:

```text
1. Prefill scores the first reply token using assistant_start's final row.
2. sample_next_token selects the first reply ID.
3. Engine yields that ID to the CLI.
4. CLI decodes and prints it.
5. Only then does Engine pass that ID through a one-token model call.
6. That call appends its K/V and scores the following token.
```

**The first emitted token is not fed through the model before it is emitted.** Its own hidden state is needed to predict its successor, not to justify its already-completed selection.

Source: [sampling and generation loop](https://github.com/karpathy/nanochat/blob/92d63d4e8bb4df75c3b71618f31ddde2378b2bcd/nanochat/engine.py).

---

## 11. Follow one-token decode back through the same model

After yielding a token column, the engine constructs:

$$
ids:(B,1)
$$

where $B$ is `num_samples`, then calls:

```python
logits = self.model.forward(ids, kv_cache=kv_cache_decode)[:, -1, :]
```

During this call:

- the rotary offset is the current cached length;
- the previous normalized embedding supplies smear;
- every block computes new Q/K/V for the one token;
- each layer's backend appends or writes its new K/V into its own cache;
- only the final layer advances the shared cache position by 1;
- the final logits score the next token.

The output shape is $(B,V)$ after selecting the single new position.

No old query is read. No old MLP output is cached. Every new token still travels through embedding, smear, every decoder block, final normalization, and the output projection. Caching removes old-token recomputation, not the new token's forward pass.

The main generation loop stops when all rows are completed or `max_tokens` is reached. A row completes when it emits `assistant_end` or BOS.

Back in the CLI, generated tokens are appended to `response_tokens`. After generation, the CLI ensures that `assistant_end` is the final response token, appending it if the loop stopped for another reason such as the token limit. It then extends `conversation_tokens`, allowing the next user turn to include the assistant's response in the prompt history.

Source: [decode loop](https://github.com/karpathy/nanochat/blob/92d63d4e8bb4df75c3b71618f31ddde2378b2bcd/nanochat/engine.py), [CLI conversation update](https://github.com/karpathy/nanochat/blob/92d63d4e8bb4df75c3b71618f31ddde2378b2bcd/scripts/chat_cli.py).

---

## 12. Account for forced tool tokens in the generation stream

The engine also implements a small calculator state machine. This means a yielded token need not always be a fresh model sample.

When a row emits `python_start`, the engine collects subsequent expression tokens until `python_end`. It decodes the expression, evaluates it through the restricted calculator helper, and, if evaluation succeeds, queues:

```text
output_start, result token IDs..., output_end
```

These IDs enter `forced_tokens`. On later iterations they take priority over the model's sampled ID.

The engine yields a mask beside every token column:

```text
mask 1: token was sampled from the model
mask 0: token was forced into the stream
```

This distinction matters when interpreting generated transcripts or training on tool use. The model still receives forced tokens on subsequent forward passes, so tool output becomes part of its visible context.

The chat tokenizer's conversation renderer mirrors this supervision boundary: assistant text and Python call tokens are marked for training, while Python output tokens and their surrounding output markers are not. Those outputs come from the tool rather than behavior the assistant is asked to imitate.

Source: [tool state and forced tokens](https://github.com/karpathy/nanochat/blob/92d63d4e8bb4df75c3b71618f31ddde2378b2bcd/nanochat/engine.py), [conversation masks](https://github.com/karpathy/nanochat/blob/92d63d4e8bb4df75c3b71618f31ddde2378b2bcd/nanochat/tokenizer.py).

---

# Part II — From training text to a weight update

## 13. Start with base pretraining, not the chat checkpoint

Switch callers to `scripts/base_train.py`. This path learns from tokenized documents and writes base checkpoints. The chat CLI normally loads a later SFT or RL checkpoint, so the two paths are connected by the shared model architecture but distinct in data and training stage.

The script builds the model on the meta device, allocates real storage with `to_empty`, and initializes weights in one explicit `init_weights` function. Linear layers are bias-free. Their master weights remain fp32 and are cast to the activation dtype for matrix multiplication; embeddings may be stored in the compute dtype on non-fp16 paths.

Attention and MLP output projections start at zero. The learned residual, smear, and backout scalars are initialized explicitly rather than being incidental buffers.

For this walkthrough, the essential training tensor is not a chat conversation. It is a packed row of document token IDs.

Source: [base-model construction and initialization](https://github.com/karpathy/nanochat/blob/92d63d4e8bb4df75c3b71618f31ddde2378b2bcd/scripts/base_train.py), [weight initialization](https://github.com/karpathy/nanochat/blob/92d63d4e8bb4df75c3b71618f31ddde2378b2bcd/nanochat/gpt.py).

---

## 14. Pack documents into overlapping input and target rows

Let $B$ be the per-device batch size and $T$ the training context length. The loader builds each row with capacity:

$$
T+1.
$$

Every document is prefixed with BOS. The BOS-aligned best-fit loader fills each row by:

1. choosing the largest buffered document that fits entirely;
2. repeating while another document fits;
3. when none fits, cropping a document to fill the remaining capacity exactly.

Every row starts with BOS and uses all positions without padding. The source documents this as trading cropped tokens for rows in which each token can attend back to a document-start boundary.

For a toy row:

```text
packed row: [BOS, A, B, C]
```

with $T=3$, the loader takes:

```text
input  = row[:-1] = [BOS, A, B]
target = row[1:]  = [A,   B, C]
```

Both tensors have shape $(B,T)$. At input position 0, the target is the ID at packed position 1. This is the same next-token alignment used in our earlier GPT training note.

The loader yields a state dictionary containing parquet-file, row-group, and epoch positions. In distributed operation, row groups are sharded by rank. That state is later saved for resume.

Source: [document iteration and BOS-bestfit loader](https://github.com/karpathy/nanochat/blob/92d63d4e8bb4df75c3b71618f31ddde2378b2bcd/nanochat/dataloader.py).

---

## 15. Turn logits into one mean cross-entropy loss

`GPT.forward` receives both inputs and targets. It follows the same embedding, smear, residual blocks, backout, final norm, output projection, vocabulary crop, and softcap used in inference.

When targets are present, however, it does not return logits. It flattens:

$$
(B,T,V)\longrightarrow(BT,V),
\qquad
(B,T)\longrightarrow(BT,),
$$

and returns `F.cross_entropy` with the requested reduction. The default is mean, with `ignore_index=-1` available for callers that use masked targets.

For ordinary unmasked base rows, the scalar is:

$$
\mathcal L=-\frac1{BT}
\sum_{r=1}^{BT}\log p_{r,y_r}.
$$

Every row contributes $T$ next-token targets, so one microbatch contributes $BT$ target positions.

This also explains why training and sampling must diverge at the model interface. Training needs the full vocabulary distribution for every target position. Autoregressive generation needs only the latest row at each step and discards the distribution after selecting IDs.

### Chat fine-tuning uses a different supervision mask

The tokenizer's `render_conversation` returns both IDs and a mask. BOS, user content, and `assistant_start` are unsupervised. Assistant content and `assistant_end` are supervised. Python calls are supervised; Python outputs are not.

That is separate from the base loader above, which supplies document targets throughout. When reading another training script, locate how this mask becomes target IDs or ignored labels before applying the base-data mental model.

Source: [loss branch](https://github.com/karpathy/nanochat/blob/92d63d4e8bb4df75c3b71618f31ddde2378b2bcd/nanochat/gpt.py), [conversation rendering](https://github.com/karpathy/nanochat/blob/92d63d4e8bb4df75c3b71618f31ddde2378b2bcd/nanochat/tokenizer.py).

---

## 16. Accumulate microbatches into one optimizer step

Let $W$ be the distributed world size and $B_{\mathrm{total}}$ the desired total batch size measured in **tokens**.

One forward/backward microbatch on one rank contains:

$$
BT\text{ target tokens}.
$$

Across all ranks, one micro-step covers:

$$
BTW\text{ tokens}.
$$

The script therefore requires:

$$
A=\frac{B_{\mathrm{total}}}{BTW}
$$

to be an integer and performs $A$ gradient-accumulation micro-steps per optimizer update.

For each equally sized microbatch:

```python
loss = model(x, y)
loss = loss / grad_accum_steps
loss.backward()
x, y, dataloader_state_dict = next(train_loader)
```

Because each microbatch loss is a mean over the same number of targets, dividing by $A$ and summing backward contributions reconstructs the mean over the full accumulated batch:

$$
\mathcal L_{\mathrm{total}}
=\frac1A\sum_{a=1}^{A}\mathcal L_a.
$$

No optimizer step occurs inside this loop. After all $A$ backward passes, the accumulated `.grad` tensors represent the full-batch objective up to floating-point reduction order and distributed averaging.

The loss kept for logging is detached before division and comes from the latest microbatch; it is not itself the average of all accumulated microbatch losses.

Source: [batch-size calculation and accumulation loop](https://github.com/karpathy/nanochat/blob/92d63d4e8bb4df75c3b71618f31ddde2378b2bcd/scripts/base_train.py).

---

## 17. Set schedules before the optimizer writes

After backward, the script updates every parameter group's learning rate:

```python
group["lr"] = group["initial_lr"] * lr_multiplier
```

The learning-rate schedule has:

1. linear warmup;
2. a constant region;
3. linear warmdown toward a final fraction of the initial rate.

Muon receives two additional schedules:

- momentum warms from 0.85 toward 0.97 over the first 400 steps, remains there, then moves toward 0.90 during learning-rate warmdown;
- weight decay follows a cosine decay toward zero over training.

These settings explain why a checkpoint's current learning rate cannot be inferred from `setup_optimizer` defaults alone. The actual rate depends on model width, command-line rates, batch-size scaling, and the current schedule position.

The base-training loop does **not** apply a global gradient-norm cap like the one derived in our [gradient-clipping note]({{< relref "posts/ml/2026-11-30-11-gradient-clipping.markdown" >}}). Gradient accumulation, mixed-precision loss scaling, and gradient clipping are three different operations; only the first two appear on this path.

Source: [learning-rate, momentum, and decay schedules](https://github.com/karpathy/nanochat/blob/92d63d4e8bb4df75c3b71618f31ddde2378b2bcd/scripts/base_train.py).

---

## 18. Assign each parameter to AdamW or Muon

`model.setup_optimizer` partitions parameters before constructing one combined `MuonAdamW` optimizer.

| parameter family | optimizer | notable settings in `setup_optimizer` |
|---|---|---|
| output `lm_head` | AdamW | betas $(0.8,0.96)$, weight decay 0.01 |
| token embedding `wte` | AdamW | betas $(0.8,0.995)$, weight decay 0.001 |
| value embeddings | AdamW | half the embedding base rate, weight decay 0.01 |
| `resid_lambdas` | AdamW | scalar rate $\times0.01$, weight decay 0.05 |
| `x0_lambdas` | AdamW | betas $(0.96,0.95)$, no weight decay |
| smear gate/lambda and backout lambda | AdamW | base rate 0.2, no weight decay |
| matrices inside `transformer.h` | **Muon** | grouped by shape; five Polar Express steps, beta2 0.9 |

AdamW groups use epsilon $10^{-10}$. The base learning rates for `lm_head`, token embeddings, and value embeddings are scaled by:

$$
\left(\frac{D}{768}\right)^{-1/2}.
$$

The training script additionally applies its command-line rates, batch-size scaling, and current schedule multiplier. Muon matrix parameters receive the scheduled matrix rate and weight decay.

Choose two witnesses:

- An entry of `lm_head` follows the AdamW path, so the moment and decoupled-decay equations from the [one-GPT-update note]({{< relref "posts/ml/2026-11-30-12-one-gpt-update.markdown" >}}) remain the right starting point.
- An entry of `attn.c_q` belongs to a Muon matrix group. A coordinate-wise AdamW prediction would use the wrong update mechanism.

Source: [optimizer groups](https://github.com/karpathy/nanochat/blob/92d63d4e8bb4df75c3b71618f31ddde2378b2bcd/nanochat/gpt.py).

---

## 19. Why Muon cannot be reduced to independent scalar updates

The Muon path operates on whole matrices grouped by shape. At a high level, its fused update performs:

```text
stacked gradients
   → Nesterov momentum
   → row equilibration
   → five Polar Express iterations
   → Frobenius-norm renormalization
   → factored second-moment variance reduction
   → cautious weight decay and parameter update
```

The middle iterations approximately orthogonalize the momentum-derived matrix update. Matrix products and norm reductions couple entries across rows and columns. The update to one query-weight entry therefore depends on other entries in its matrix, not only on that entry's gradient and second moment.

This is the key contrast with AdamW:

```text
AdamW on lm_head:
    coordinate gradient + coordinate moments
    → coordinate-wise adaptive update

Muon on c_q:
    full matrix gradient + momentum
    → matrix-level transformation
    → coupled matrix update
```

The implementation also scales the effective Muon learning rate with matrix shape and applies a cautious decay mask. Those details matter for reproducing an exact update, but they do not change the immediate reading conclusion: **locate the parameter's optimizer group before deriving its update.**

A full derivation of Polar Express, orthogonalized momentum, and the variance-reduction state is a natural separate note. Here we stop at the call-chain fact needed to avoid applying the wrong equations.

Source: [fused Muon update](https://github.com/karpathy/nanochat/blob/92d63d4e8bb4df75c3b71618f31ddde2378b2bcd/nanochat/optim.py).

---

## 20. Separate loss scaling, gradient averaging, and distributed sharding

Three pieces of infrastructure can obscure the training arithmetic.

### Mixed-precision loss scaling

On the fp16 path, a `GradScaler` multiplies the loss before backward to improve gradient range. Before the optimizer step:

```python
scaler.unscale_(optimizer)
```

reverses that numerical multiplier. The scaler checks for overflow, skips an unsafe update when necessary, and updates its scale. In distributed training, ranks all-reduce the overflow flag so every rank agrees on whether to skip.

BF16 and fp32 paths do not use this scaler. This loss scaling is unrelated to dividing the microbatch loss by $A$.

### Gradient averaging across ranks

Nanochat does not wrap the model in ordinary DDP. The combined optimizer performs gradient communication itself:

- small AdamW parameters use all-reduce;
- large AdamW parameters use reduce-scatter, update local slices, then all-gather;
- Muon groups stack same-shaped matrices, distribute chunks across ranks, update owned matrices, and gather the results.

Reductions use averaging. On a single rank, these communication paths disappear and the rank owns the complete update.

### Optimizer-state sharding

Large AdamW moment buffers and Muon state are sharded across ranks in a ZeRO-2-style design. This affects where state lives and how updates are communicated. It does not turn Muon into AdamW or change which parameter family receives which rule.

Source: [training-loop scaler path](https://github.com/karpathy/nanochat/blob/92d63d4e8bb4df75c3b71618f31ddde2378b2bcd/scripts/base_train.py), [optimizer communication](https://github.com/karpathy/nanochat/blob/92d63d4e8bb4df75c3b71618f31ddde2378b2bcd/nanochat/optim.py).

---

## 21. Save enough state to resume more than the weights

A base checkpoint contains three kinds of state.

### Model state

The uncompiled model's `state_dict` is saved to `model_<step>.pt`. This includes learned matrices and architectural scalars.

### Optimizer state

`optimizer.state_dict()` is saved separately for each rank because optimizer state may be sharded. Restoring trained weights while creating a fresh optimizer would discard AdamW moments, Muon momentum and second-moment buffers, and optimizer step counters.

### Metadata and loop state

JSON metadata records:

- the current step;
- model and user configuration;
- device, sequence, and total batch settings;
- the dataloader's file, row-group, and epoch state;
- validation and smoothed-loss values;
- total training time and best validation result.

On resume, the script:

1. loads model parameters with a strict state-dict load;
2. constructs the optimizer and loads its state;
3. restores the dataloader position;
4. restores the step and loop variables;
5. continues applying schedules from that step.

This is why “resume training” and “load weights for inference” are different operations. Inference calls `load_checkpoint(..., load_optimizer=False)` and needs no moments or data position. A training resume needs the surrounding state as well.

The checkpoint manager also handles practical compatibility concerns: removing compile prefixes, patching selected missing keys from older checkpoints, rebuilding nonpersistent rotary buffers, and checking tokenizer/model vocabulary agreement.

Source: [save and resume](https://github.com/karpathy/nanochat/blob/92d63d4e8bb4df75c3b71618f31ddde2378b2bcd/scripts/base_train.py), [checkpoint manager](https://github.com/karpathy/nanochat/blob/92d63d4e8bb4df75c3b71618f31ddde2378b2bcd/nanochat/checkpoint_manager.py).

---

# Part III — Compare the implementation with our miniature

## 22. Recognize the same block without forcing an exact match

Nanochat is not our lab model with a larger width. It is a different architecture built from recognizable mechanisms.

| mechanism | our lab series | pinned nanochat |
|---|---|---|
| position | adjacent-pair RoPE, base 10,000 | split-half negative RoPE, base 100,000 |
| Q/K normalization | none in the RoPE lab | RMSNorm on Q and K, each scaled by 1.2 |
| KV heads | explicit GQA probes | GQA supported; base constructor sets $H_{kv}=H_q$ |
| residual normalization | RMSNorm with learned gain | parameter-free RMSNorm |
| MLP | three-matrix SwiGLU | two-matrix $D\to4D\toD$ MLP with squared ReLU |
| token/output matrices | tied in the earlier miniature GPT | untied embedding and `lm_head` |
| attention history | full causal context in the miniature | full and sliding causal windows by layer |
| extra token paths | none | smear and selected value embeddings |
| residual mixing | ordinary pre-norm bypasses | additional residual/x0 scalars and final backout |
| output logits | unbounded projection | padded then cropped, float32, softcap 15 |
| optimizer in our detailed trace | AdamW for the selected witness | Muon for hidden matrices, AdamW elsewhere |

The comparison prevents two opposite mistakes:

- assuming nanochat is incomprehensible because it has extra features;
- assuming our simpler formulas apply unchanged to every nanochat component.

The two residual writes, causal K/V history, next-token loss, and prefill/decode boundary survive. The surrounding conventions require fresh attention.

---

## 23. Reconstruct both paths with the source closed

Before calling this source reading complete, try to reconstruct the following without looking at the file names.

### Inference checklist

1. Which special ID is last in the initial chat prompt?
2. Why does prefill return $T$ logit rows when generation needs only one?
3. Which row scores the first assistant token?
4. What are the K/V cache axes, and why is there one cache per layer?
5. Why must `prev_embedding` survive a one-token call?
6. Why does only the final layer advance `cache_seqlens`?
7. When is the first emitted ID passed through the model?
8. What changes at temperature zero versus nonzero top-$k$ sampling?
9. Why can a yielded token have mask 0?
10. What does the CLI append to the conversation before the next user turn?

### Training checklist

1. Why does the loader produce $T+1$ IDs for a context of length $T$?
2. Which slices become input and target?
3. Why does `GPT.forward` return a scalar when targets are present?
4. Why is each equally sized microbatch loss divided by $A$?
5. Where do distributed gradients get averaged?
6. What schedules are applied before `optimizer.step()`?
7. Which optimizer updates `lm_head`, `wte`, `attn.c_q`, and `resid_lambdas`?
8. Why can't one scalar AdamW calculation reproduce a Muon matrix update?
9. What is the difference between accumulation normalization and fp16 loss scaling?
10. Which model, optimizer, dataloader, and loop states are restored on resume?

If these answers are recoverable from the call chain, the exact line numbers have done their job. A later revision can move the lines without destroying the underlying map.

---

## 24. What this source reading does not establish

The call chain is evidence about implementation, not evidence about model quality.

- We did not execute a pinned checkpoint, so we make no claim about which token a particular prompt emits.
- The configuration defaults are not measurements of every released nanochat checkpoint.
- The base-training trace does not describe every detail of SFT or RL training.
- Shape and optimizer-group analysis does not establish that one architectural extra improves language quality.
- Mixed-precision and distributed paths describe execution, not a measured throughput or memory advantage on our hardware.
- A saved checkpoint enables the intended resume path, but bitwise reproduction can still depend on hardware, kernels, scheduling, and other runtime state.

Those are separate experiments. The accomplishment here is narrower and useful: we can locate the data, state, and equations responsible for one generated token and one weight update.

---

## 25. Summary

- A fresh `Hello` prompt with $k$ text tokens contains $k+4$ IDs: BOS, user markers, text, and `assistant_start`.
- The last prompt position, `assistant_start`, produces the logits used to select the first reply token during prefill.
- The first reply is emitted before it is fed back into the model. The following one-token call caches its K/V and scores its successor.
- KV caches have layer, batch, capacity, KV-head, and head-width axes. Smear adds a separate previous-embedding state.
- Nanochat uses split-half negative RoPE, Q/K RMSNorm and scaling, sliding-window options, untied embeddings, parameter-free RMSNorm, squared-ReLU MLPs, and softcapped logits.
- The base constructor sets $H_{kv}=H_q$ even though the layer supports GQA. Loaded checkpoint configuration is authoritative.
- The two pre-norm residual writes remain recognizable, with additional smear, value-embedding, residual-scaling, initial-stream, and backout paths.
- Base training packs documents into rows of $T+1$ IDs, uses `row[:-1]` as input and `row[1:]` as target, and computes mean next-token cross-entropy.
- Chat conversation rendering has a separate supervision mask for assistant and tool behavior; it should not be confused with base-document packing.
- Gradient accumulation divides each equally sized microbatch loss by $A$ and steps only after all microbatches.
- Learning rate, Muon momentum, and Muon weight decay are scheduled before the optimizer write.
- `lm_head`, embeddings, value embeddings, and scalar parameters use AdamW. Hidden transformer matrices use Muon with matrix-coupled updates.
- Mixed-precision loss scaling, distributed gradient averaging, and optimizer-state sharding are separate mechanisms from accumulation and parameter update rules.
- Training resume restores model weights, optimizer state, dataloader position, schedule position, and loop state. Inference loading needs only the model and tokenizer-facing state.

---

## 26. Exercises — source reasoning

1. A user message tokenizes into seven IDs. How long is the first chat prompt? Which position scores the first reply token?
2. Why would it be incorrect to say that the model generates its first reply only when it receives that reply token as input?
3. A model has 12 layers, six KV heads, head width 128, and a 100-position prompt. Write the prefill K-cache shape for batch 1. What changes when four samples share the prefill?
4. Why must every layer read the same cache position at the beginning of a forward pass? What bug follows if each layer advances it?
5. Why does one-token decode need `prev_embedding` in addition to K/V? Which representation of the current token is stored for the next call?
6. Nanochat scales normalized Q and K by 1.2 each. What is their combined raw-score multiplier? Why is this not the same as RoPE's position offset?
7. Does `base_train.py` use GQA by default in this revision? Which constructor assignment answers that question?
8. How many input projection matrices does nanochat's squared-ReLU MLP need compared with SwiGLU? Why does the MLP remain position-wise?
9. A packed row is `[BOS, A, B, C, D]` and $T=4`. Write its input and target rows and their shapes for batch size 1.
10. With $B=4,T=1024,W=2$, and $B_{\mathrm{total}}=32768$ tokens, calculate the gradient-accumulation count $A$. What loss scaling should each equal microbatch receive?
11. Why is dividing a loss by $A$ not the same operation as `GradScaler.scale(loss)`? What is the purpose of each?
12. Which optimizer updates `lm_head`, `value_embeds`, `attn.c_q`, `mlp.c_fc`, and `x0_lambdas`? Why must we check before predicting a new weight value?
13. Why can a Muon update couple two coordinates whose AdamW updates would be independent given their own moments?
14. A resume restores `model_<step>.pt` but not `optim_<step>_rank*.pt`. Which training histories have been lost? Is this the same as loading weights for inference?
15. Why are Python output tokens forced during generation, and how does the chat mask distinguish them from assistant-written Python calls?
16. Does $15\tanh(z/15)$ behave exactly like `clamp(z, -15, 15)` for small and large $z$? Explain the difference.

---

## 27. Where this leads

This completes the current arc from one attention head to a real decoder's inference and training paths. The remaining large mechanism in this source reading is **Muon**.

The [Muon note]({{< relref "posts/ml/2026-12-09-19-muon.markdown" >}}) picks up this thread by freezing one small matrix gradient and following it through momentum, matrix orthogonalization, variance reduction, and the final write. [Lab 3.10]({{< relref "posts/ml/labs/2026-12-09-lab-3-10-muon" >}}) then compares the mechanism with AdamW under controlled initial weights and batches.

**Reading:**

- Karpathy, [*nanochat* at revision `92d63d4`](https://github.com/karpathy/nanochat/tree/92d63d4e8bb4df75c3b71618f31ddde2378b2bcd) — the complete pinned source used in this note.
- Jordan, [*Muon: An optimizer for hidden layers in deep learning*](https://kellerjordan.github.io/posts/muon/) — background for the matrix-update path used by nanochat.
