---
title: "Read nanochat end to end — One reply token and one weight update"
date: 2026-11-30T00:08:00+05:30
description: "Walk from chat input to the first generated token, then from training text to an optimizer update in a pinned nanochat revision."
categories: ["ml"]
tags: ["ml", "nanochat", "architecture", "training"]
---

The [assembled block]({{< relref "posts/ml/2026-11-30-17-assembling-a-decoder-block.markdown" >}}) left you with two questions for a real repository. Where does the first reply token come from? Which optimizer eventually writes to the matrices that produced it? Keep two source tabs open, one for the caller and one for the function it calls. Every source link below points to revision `92d63d4`. This is a source reading. The exact token emitted depends on the loaded weights, tokenizer and sampling settings. [Pinned repository](https://github.com/karpathy/nanochat/tree/92d63d4e8bb4df75c3b71618f31ddde2378b2bcd)

## 1. Turn a question into model input

Trace a fresh conversation containing the word `Hello`. In `chat_cli.py`, the checkpoint loader returns a model and tokenizer. The CLI starts the ID list with the beginning-of-sequence ID, then appends user-start, the tokenizer's encoding of the text, user-end and assistant-start. The last input position is therefore an instruction about **whose turn is next**. If the tokenizer returns $k$ IDs for the text, this first prompt has $T=k+4$ positions. You can count them without guessing any vocabulary IDs. [Chat CLI](https://github.com/karpathy/nanochat/blob/92d63d4e8bb4df75c3b71618f31ddde2378b2bcd/scripts/chat_cli.py#L27-L89) · [Tokenizer encoding](https://github.com/karpathy/nanochat/blob/92d63d4e8bb4df75c3b71618f31ddde2378b2bcd/nanochat/tokenizer.py#L90-L129)

Follow the call into `Engine.generate`. It builds an integer tensor of shape $(1,T)$, allocates the prompt cache using the configured KV head count, and calls the model on the **whole prompt**. This is prefill. Define $D$ as residual width and $V$ as vocabulary size. You are following a $(1,T,D)$ stream toward a $(1,T,V)$ tensor of logits. [Prefill and cache allocation](https://github.com/karpathy/nanochat/blob/92d63d4e8bb4df75c3b71618f31ddde2378b2bcd/nanochat/engine.py#L194-L221)

## 2. Recognize the block and read the differences

Start at `GPT.forward`. The cache position selects the rotary angles. The token embedding is RMS-normalized. A learned gate can add a contribution from the previous token's embedding, called *smear* here. This explains a cache field you might otherwise skip: during one-token decode, the previous embedding must survive the call boundary. Enter the layer loop. Two learned scalars per layer mix the current stream and the initial stream. Some layers also look up token-specific value embeddings. [Input and trunk](https://github.com/karpathy/nanochat/blob/92d63d4e8bb4df75c3b71618f31ddde2378b2bcd/nanochat/gpt.py#L459-L509)

Inside attention, queries, keys and values use separate projections. The class supports fewer KV heads, but the base training constructor sets the two head counts equal. Rotary pairs coordinates across two halves of a head and uses a negative rotation angle. [Lab 3.8]({{< relref "posts/ml/labs/2026-11-24-lab-3-8-modernizing-attention" >}}) uses adjacent pairs and a positive angle. When interpreting existing weights, follow the convention they were trained with. Nanochat then normalizes Q and K per head and scales each by 1.2. The score multiplier from those two factors is $1.2^2$. A selected layer can mix an extra value embedding through a gate before attention, and each layer receives its configured attention window. [Attention implementation](https://github.com/karpathy/nanochat/blob/92d63d4e8bb4df75c3b71618f31ddde2378b2bcd/nanochat/gpt.py#L53-L128) · [Head counts chosen for training](https://github.com/karpathy/nanochat/blob/92d63d4e8bb4df75c3b71618f31ddde2378b2bcd/scripts/base_train.py#L129-L142)

Read the MLP by counting its matrices. You find two, with a squared ReLU between them: a hidden scalar $a$ becomes $\max(0,a)^2$. There is no second input projection to supply a SwiGLU gate. Both pre-normalized residual additions from [Lab 3.9]({{< relref "posts/ml/labs/2026-11-24-lab-3-9-modern-decoder-block" >}}) are recognizable. After the stack, the model subtracts a learned multiple of a saved intermediate residual and applies a final RMSNorm. Its separate output matrix maps to padded vocabulary width. Slicing removes padding, and $15\tanh(z/15)$ smoothly bounds each scalar logit $z$. [MLP and residual writes](https://github.com/karpathy/nanochat/blob/92d63d4e8bb4df75c3b71618f31ddde2378b2bcd/nanochat/gpt.py#L131-L154) · [Logit projection](https://github.com/karpathy/nanochat/blob/92d63d4e8bb4df75c3b71618f31ddde2378b2bcd/nanochat/gpt.py#L494-L524)

## 3. Locate the first reply

```text
prompt IDs (1,T) -> prefill -> logits (1,T,V) -> last row (1,V)
                                                     |
                                                  sample ID
                                                     |
                             emit to CLI <-----------+
                                                     |
                                   one-token decode for the next ID
```

Set temperature to zero for your mental trace. The engine keeps the final prompt row, the sampler takes its argmax, and the CLI decodes the emitted ID into text. The model has already scored the first reply token **during prefill**. The next model call consumes the selected ID with the populated cache to score its successor. Inside cached attention, the final layer advances the shared cache position; doing that in every layer would advance the token clock several times per token. [Sampling](https://github.com/karpathy/nanochat/blob/92d63d4e8bb4df75c3b71618f31ddde2378b2bcd/nanochat/engine.py#L141-L158) · [Yield and decode](https://github.com/karpathy/nanochat/blob/92d63d4e8bb4df75c3b71618f31ddde2378b2bcd/nanochat/engine.py#L230-L275) · [Cache position](https://github.com/karpathy/nanochat/blob/92d63d4e8bb4df75c3b71618f31ddde2378b2bcd/nanochat/gpt.py#L110-L128)

## 4. Follow one base-training update

Switch callers to `base_train.py`. This path learns from tokenized documents; the chat CLI can load a later chat-tuned checkpoint. Let $B$ now be the per-device microbatch size and $T$ its context length. The loader packs rows of $T+1$ IDs and takes two overlapping slices. Inputs and targets both have shape $(B,T)$. Position zero's target is the ID at position one in the packed row. The model receives both slices and takes its targets-present branch: flatten logits to $(BT,V)$ and targets to $(BT,)$, then return a scalar cross-entropy loss. Sampling would discard the vocabulary scores needed for this objective. [Training loader](https://github.com/karpathy/nanochat/blob/92d63d4e8bb4df75c3b71618f31ddde2378b2bcd/nanochat/dataloader.py#L104-L161) · [Loss branch](https://github.com/karpathy/nanochat/blob/92d63d4e8bb4df75c3b71618f31ddde2378b2bcd/nanochat/gpt.py#L511-L525)

In the training loop, count backward calls between optimizer steps. The loop divides each equally sized microbatch loss by the accumulation count, runs backward, and fetches the next batch. After accumulation it sets each group's learning rate from its initial rate and the current multiplier. On the scaled-precision path it also unscales gradients and checks for overflow. Unscaling reverses the numerical loss multiplier; the loop here has no global norm cap like Lab 3.14. Then one optimizer step consumes the accumulated gradients, and the loop clears them. [Training step](https://github.com/karpathy/nanochat/blob/92d63d4e8bb4df75c3b71618f31ddde2378b2bcd/scripts/base_train.py#L505-L541)

Which update does a particular weight receive? Pick an entry of the output matrix: its parameter group is labeled AdamW. Pick an entry in a block's query projection: its matrix group is labeled Muon. Muon takes a momentum-derived update and approximately orthogonalizes it as a matrix, coupling its entries. A scalar AdamW calculation for the query weight would miss that coupling. For a later math session, connect this operation to the polar factor of a matrix through its SVD. On checkpoint resume, look for both the model-state load and the optimizer-state load so those histories survive. [Optimizer groups](https://github.com/karpathy/nanochat/blob/92d63d4e8bb4df75c3b71618f31ddde2378b2bcd/nanochat/gpt.py#L419-L457) · [Matrix update](https://github.com/karpathy/nanochat/blob/92d63d4e8bb4df75c3b71618f31ddde2378b2bcd/nanochat/optim.py#L112-L181) · [Model restore](https://github.com/karpathy/nanochat/blob/92d63d4e8bb4df75c3b71618f31ddde2378b2bcd/scripts/base_train.py#L154-L164) · [Optimizer restore](https://github.com/karpathy/nanochat/blob/92d63d4e8bb4df75c3b71618f31ddde2378b2bcd/scripts/base_train.py#L313-L321)

## 5. Close the source and reconstruct both paths

Pause theory here. Reopen [Lab 3.9]({{< relref "posts/ml/labs/2026-11-24-lab-3-9-modern-decoder-block" >}}) and mark where you would replace its gated MLP with nanochat's activation. Then revisit Lab 3.15 and pick a witness weight that actually belongs to an AdamW group in this revision. Finally, return to the CLI with a pencil: name the input ID whose hidden state scores the first reply, the line that selects that row, and the next ID written to the cache. If you can recover those three locations from the call chain, you can read the next revision even after its line numbers move.
