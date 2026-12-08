# LLM internals — lab series

Hands-on labs for the [ML notes](../../../content/posts/ml/), starting with one
causal attention head and building toward a small decoder and its inference loop.

| # | Notebook | Question | Post |
|---|---|---|---|
| 3.1 | [One head, content lookup](01_one_head_content_lookup.ipynb) | Can one head learn content-based retrieval? Compare against a query-only control and uniform mixing, inspect query–key geometry, test prompt edits, and probe an ambiguous duplicate key. | [Lab 3.1](../../../content/posts/ml/labs/2026-11-24-lab-3-1-one-head-content-lookup/index.md) |
| 3.2 | [One-block decoder with two heads](02_tiny_decoder.ipynb) | Can attention beat a count bigram, and do two heads learn different routing preferences? Compare identical initial parameters and training batches, verify packed attention against a loop, inspect lag profiles, and remove each head. | [Lab 3.2](../../../content/posts/ml/labs/2026-11-24-lab-3-2-tiny-decoder/index.md) |
| 3.3 | [Decoding and KV caching](03_decoding_one_checkpoint.ipynb) | Which choices change generated text, and which only reduce computation? Compare temperature, top-p, greedy and sampled forks, verify cached attention and logits at every step, and test sliding-window invalidation. | [Lab 3.3](../../../content/posts/ml/labs/2026-11-24-lab-3-3-decoding/index.md) |
| 3.4 | [From text to GPT-2 logits](04_gpt2_from_text_to_logits.ipynb) | Can the same computation graph reproduce GPT-2 end to end? Learn byte-pair merges, inspect real tokenization, derive the parameter count, map the checkpoint, and compare every block boundary and logit. | [Lab 3.4](../../../content/posts/ml/labs/2026-11-24-lab-3-4-gpt2-from-text-to-logits/index.md) |
| 3.5 | [One GPT training update](05_one_gpt_training_update.ipynb) | Can we account for one update and then predict a trajectory? Verify unequal-microbatch gradients, clipping, and one AdamW coordinate; train a shared base; compare schedules and a gradient-spike fork. | [Lab 3.5](../../../content/posts/ml/labs/2026-11-24-lab-3-5-one-gpt-training-update/index.md) |
| 3.6 | [Full fine-tuning versus LoRA](06_full_finetuning_vs_lora.ipynb) | Can a low-rank adapter match full tuning on the same task? Compare controlled training and retention curves, ranks 1/4/16, post-hoc SVD compression, and measured AdamW state. | [Lab 3.6](../../../content/posts/ml/labs/2026-11-24-lab-3-6-full-finetuning-vs-lora/index.md) |
| 3.7 | [Mixture of Experts](07_mixture_of_experts.ipynb) | Where do tokens and gradients go? Trace top-one dispatch, compare balancing coefficients, test collapse and load preservation, and lesion token–expert assignments to probe specialization. | [Lab 3.7](../../../content/posts/ml/labs/2026-11-24-lab-3-7-mixture-of-experts/index.md) |
| 3.8 | [RoPE and grouped-query attention](08_modernizing_attention.ipynb) | Can relative-position rotations and shared KV heads preserve cached attention? Derive rotary scores, compare grouped and expanded attention, test every decode step and a wrong offset, measure cache payloads, and probe lossy MHA conversion. | [Lab 3.8](../../../content/posts/ml/labs/2026-11-24-lab-3-8-modernizing-attention/index.md) |
| 3.9 | [Modern decoder block](09_modern_decoder_block.ipynb) | What changes inside a block with RMSNorm, SwiGLU, RoPE, and GQA? Probe normalization and gate gradients, match MLP parameter budgets, test causal edits with branch controls, and verify full-block caching. | [Lab 3.9](../../../content/posts/ml/labs/2026-11-24-lab-3-9-modern-decoder-block/index.md) |

Lab 3.1 has saved outputs from sequential CPU execution. `figures/lab31/` contains
the training comparison, query–key geometry, and prompt-intervention plots.
`checkpoints/lab31/` contains initial and trained weights, control and evaluation
traces, prompt probes, and their JSON manifest. It generates its lookup data from
scratch. Lab 3.2 reuses the Tiny Shakespeare file from Lab 2.2 and downloads it on first use if needed. It compares one-head and two-head decoders with identical initial parameters and training windows against a smoothed count bigram. `figures/lab32/` contains the paired training traces, prompt attention maps, aggregate lag profiles, and head-lesion results. `checkpoints/lab32/` contains the shared initial state, both trained models, all measured traces and probes, and the JSON manifest. The original `tiny_decoder.npz` remains the one-head checkpoint for compatibility; `two_head_decoder.npz` stores the comparison model used by Lab 3.3. The former standalone multi-head lab is merged into Lab 3.2, and its old post URL aliases to the combined lab.

Lab 3.3 loads the two-head Lab 3.2 checkpoint. It combines decoding and KV caching into one investigation. `figures/lab33/` contains the temperature comparison, first-fork distributions, cache parity errors, work counts, and memory trace. `checkpoints/lab33/` contains the measured decoding and cache traces plus their manifest. The former standalone KV-cache lab is merged into Lab 3.3, and its old post URL aliases to the combined lab.

Lab 3.4 combines tokenization, architecture, and checkpoint parity into one end-to-end investigation. `figures/lab34/` contains the tokenization comparison, miniature residual and parameter traces, and staged GPT-2 parity plot. `checkpoints/lab34/` contains the BPE, miniature, and parity measurements plus their manifest. It uses the pinned public GPT-2 tokenizer and downloads the 523 MiB GPT-2 small checkpoint into ignored `data/gpt2/` on first use. The reference library and our PyTorch implementation run side by side on CPU. The former standalone BPE, miniature-GPT, and checkpoint posts alias to this combined lab.

Lab 3.5 combines dense training, one-update accounting, learning-rate schedules, and gradient clipping. `figures/lab35/` contains the one-update check, memorization and base-training curves, schedule comparison, and spike ratios. `checkpoints/lab35/` contains the update, schedule, and spike measurements plus `dense_base.npz`, the shared starting weights for later adaptation labs. The former standalone Labs 3.9 and 3.13–3.15 alias to this combined lab.

Lab 3.6 combines full fine-tuning and LoRA into one controlled adaptation experiment. `figures/lab36/` contains training-distribution and held-out curves, the update spectrum, rank sweep, and optimizer-memory comparison. `checkpoints/lab36/` contains full-tuned weights, adapter weights for ranks 1, 4, and 16, learned deltas, original-case retention probes, post-hoc compression measurements, and their manifest. The former standalone Labs 3.10 and 3.11 alias to this combined lab.

Lab 3.7 expands routing and load balancing into a complete Mixture-of-Experts investigation. `figures/lab37/` contains coefficient training curves, hard-versus-soft load comparisons, character-route profiles, route-permutation lesions, and expert-update distances. `checkpoints/lab37/` contains every coefficient's expert and router weights, combined traces, specialization measurements, and their manifest. The former standalone Lab 3.12 aliases to this combined lab.

Lab 3.8 combines rotary positions and grouped queries into one cached-attention investigation. `figures/lab38/` contains rotation and position probes, grouped attention rows and parameter counts, cached-decoding parity and offset-failure plots, and checkpoint-conversion and memory comparisons. `checkpoints/lab38/` contains the fixed attention weights, all measured scores and traces, conversion outputs, and their manifest. The former standalone Labs 3.16 and 3.17 alias to this combined lab.

Lab 3.9 combines RMSNorm, SwiGLU, and block assembly into the capstone modern-decoder investigation. `figures/lab39/` contains normalization comparisons, scalar gate outputs and derivatives, causal-edit and branch-control traces, and full-block cache parity. `checkpoints/lab39/` contains the fixed block weights, normalization and gradient probes, causal interventions, cached traces, and their manifest. The former standalone Labs 3.18–3.20 alias to this combined lab.

Lab 3.5 trains the small Shakespeare base. Lab 3.6 compares full tuning and LoRA using the same base and adaptation data. Lab 3.7 branches from 3.5 to study routing independently. Lab 3.8 uses fixed attention weights to isolate RoPE, grouped queries, and cache behavior without a training confound. Lab 3.9 extends that fixed-weight approach to a complete modern decoder block. `llm_lab/gpt.py` contains the shared GPT architecture and `llm_lab/experiments.py` contains the batch, evaluation, artifact, and base-loading helpers.

## Run it

From this directory, reuse the MNIST lab environment for CPU execution:

```bash
source ../mnist-internals/.venv/bin/activate
python -m pip install -r requirements.txt
jupyter lab
```

Select the environment's Python kernel. For a fresh environment, create a venv
and install `requirements.txt`. To run the notebook headlessly:

```bash
python -m nbconvert --to notebook --execute --inplace \
    --ExecutePreprocessor.kernel_name=python3 01_one_head_content_lookup.ipynb
```

## Generate the blog post

From the repository root with the environment active:

```bash
python scripts/nb2post.py labs/ml/llm-internals/01_one_head_content_lookup.ipynb \
    --category ml/labs --fm-category ml --slug 2026-11-24-lab-3-1-one-head-content-lookup \
    --title "Lab 3.1: Can One Attention Head Learn to Look Up an Answer?" \
    --date 2026-11-24 --tags ml,lab,attention,transformer,llm
```

For Lab 3.2, run:

```bash
python scripts/nb2post.py labs/ml/llm-internals/02_tiny_decoder.ipynb \
    --category ml/labs --fm-category ml --slug 2026-11-24-lab-3-2-tiny-decoder \
    --title "Lab 3.2: What Does a Second Attention Head Add to a Tiny Decoder?" \
    --date 2026-11-24 --tags ml,lab,attention,transformer,llm
```

For Lab 3.3, run:

```bash
python scripts/nb2post.py labs/ml/llm-internals/03_decoding_one_checkpoint.ipynb \
    --category ml/labs --fm-category ml --slug 2026-11-24-lab-3-3-decoding \
    --title "Lab 3.3: What Changes the Text, and What Only Makes Generation Cheaper?" \
    --date 2026-11-24 --tags ml,lab,decoding,kv-cache,transformer,llm
```

For Lab 3.4, run:

```bash
python scripts/nb2post.py labs/ml/llm-internals/04_gpt2_from_text_to_logits.ipynb \
    --category ml/labs --fm-category ml --slug 2026-11-24-lab-3-4-gpt2-from-text-to-logits \
    --title "Lab 3.4: Can We Reproduce GPT-2 from Text to Logits?" \
    --date 2026-11-24 --tags ml,lab,bpe,transformer,gpt2,llm
```

For Lab 3.5, run:

```bash
python scripts/nb2post.py labs/ml/llm-internals/05_one_gpt_training_update.ipynb \
    --category ml/labs --fm-category ml --slug 2026-11-24-lab-3-5-one-gpt-training-update \
    --title "Lab 3.5: What Actually Happens in One GPT Training Update?" \
    --date 2026-11-24 --tags ml,lab,training,adamw,gradient-clipping,learning-rate,llm
```

For Lab 3.6, run:

```bash
python scripts/nb2post.py labs/ml/llm-internals/06_full_finetuning_vs_lora.ipynb \
    --category ml/labs --fm-category ml --slug 2026-11-24-lab-3-6-full-finetuning-vs-lora \
    --title "Lab 3.6: Can a Low-Rank Adapter Match Full Fine-Tuning?" \
    --date 2026-11-24 --tags ml,lab,fine-tuning,lora,transformer,llm
```

For Lab 3.7, run:

```bash
python scripts/nb2post.py labs/ml/llm-internals/07_mixture_of_experts.ipynb \
    --category ml/labs --fm-category ml --slug 2026-11-24-lab-3-7-mixture-of-experts \
    --title "Lab 3.7: Where Do Tokens and Gradients Go in a Mixture of Experts?" \
    --date 2026-11-24 --tags ml,lab,mixture-of-experts,routing,transformer,llm
```

For Lab 3.8, run:

```bash
python scripts/nb2post.py labs/ml/llm-internals/08_modernizing_attention.ipynb \
    --category ml/labs --fm-category ml --slug 2026-11-24-lab-3-8-modernizing-attention \
    --title "Lab 3.8: How Do RoPE and Grouped Queries Modernize Cached Attention?" \
    --date 2026-11-24 --tags ml,lab,attention,rope,gqa,kv-cache,transformer,llm
```

For Lab 3.9, run:

```bash
python scripts/nb2post.py labs/ml/llm-internals/09_modern_decoder_block.ipynb \
    --category ml/labs --fm-category ml --slug 2026-11-24-lab-3-9-modern-decoder-block \
    --title "Lab 3.9: What Changes Inside a Modern Decoder Block?" \
    --date 2026-11-24 --tags ml,lab,transformer,rmsnorm,swiglu,attention,llm
```

The converter overwrites the post's Markdown. If you've added handwritten notes,
export to a temporary slug and merge the changes into the annotated post.
