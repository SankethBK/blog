# LLM internals — lab series

Hands-on labs for the [ML notes](../../../content/posts/ml/). Milestone 1 starts
with one causal attention head and builds toward a modern decoder and nanochat.
Milestone 2 continues from matrix optimization to tokenization, resumable training,
and held-out evaluation. Milestone 3 tests scheduling, paged KV storage, speculative
decoding, KV-cache quantization, and a pinned Qwen2.5 3B checkpoint from forward-pass
parity to interventions.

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
| 3.10 | [Muon matrix updates](10_muon_matrix_updates.ipynb) | How does Muon transform a whole matrix? Verify the polar factor and quintic singular-value polynomial, reproduce nanochat's single-matrix update, route parameters, and compare one controlled Muon/AdamW trace. | [Lab 3.10](../../../content/posts/ml/labs/2026-12-09-lab-3-10-muon/index.md) |
| 3.11 | [Data and supervision](11_data_and_supervision.ipynb) | Which text becomes a target? Train byte-level BPE on train documents only, verify round trips, pack rows, compare padding, align chat masks, and test a shifted-mask negative control. | [Lab 3.11](../../../content/posts/ml/labs/2026-12-09-lab-3-11-data-and-supervision/index.md) |
| 3.12 | [Resumable training](12_resumable_training.ipynb) | What state restores a trajectory? Train a tiny GPT, verify accumulation, restore a complete checkpoint with bitwise CPU parity, compare a weights-only restart, and account for state memory. | [Lab 3.12](../../../content/posts/ml/labs/2026-12-09-lab-3-12-resumable-training/index.md) |
| 3.13 | [Evaluation and scaling](13_evaluation_and_scaling.ipynb) | What does lower loss establish? Select on validation, report test loss/perplexity/BPB, preserve a below-uniform negative result, inspect generated text, and derive parameter/token/FLOP budgets. | [Lab 3.13](../../../content/posts/ml/labs/2026-12-09-lab-3-13-evaluation-and-scaling/index.md) |
| 3.14 | [Continuous batching](14_continuous_batching.ipynb) | Can requests join and leave without changing outputs? Verify padded prefill and variable-cache attention, compare fixed and continuous admission, and test slot and KV-token limits. | [Lab 3.14](../../../content/posts/ml/labs/2026-12-10-lab-3-14-continuous-batching/index.md) |
| 3.15 | [PagedAttention](15_paged_attention.ipynb) | Can scattered blocks reconstruct a flat cache? Check attention parity, copy-on-write prefix forks, randomized allocation, forced exhaustion, and memory accounting. | [Lab 3.15](../../../content/posts/ml/labs/2026-12-10-lab-3-15-paged-attention/index.md) |
| 3.16 | [Speculative decoding](16_speculative_decoding.ipynb) | When does speculation pay? Prove categorical distribution preservation, roll back real greedy caches, and sweep draft quality and proposal length using explicit call counts. | [Lab 3.16](../../../content/posts/ml/labs/2026-12-10-lab-3-16-speculative-decoding/index.md) |
| 3.17 | [Qwen2.5 3B from IDs to logits](17_qwen_from_ids_to_logits.ipynb) | Can a readable path reproduce a pinned real checkpoint? Map tensors, compare every block and final logits, verify cached decode, and break RoPE and GQA controls. | [Lab 3.17](../../../content/posts/ml/labs/2026-12-10-lab-3-17-qwen-parity/index.md) |
| 3.18 | [Qwen interventions](18_qwen_interventions.ipynb) | What changes under internal lesions? Measure branch RMS and attention diagnostics, ablate query/value heads and MLP branches, and test deterministic chat generation. | [Lab 3.18](../../../content/posts/ml/labs/2026-12-10-lab-3-18-qwen-interventions/index.md) |
| 3.19 | [KV-cache quantization](19_kv_cache_quantization.ipynb) | What does a lower-precision cache preserve? Compare exact, INT8, and INT4 K/V interventions, inspect tensor and logit errors, and account for packed payloads and scales. | [Lab 3.19](../../../content/posts/ml/labs/2026-12-10-lab-3-19-kv-cache-quantization/index.md) |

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

Lab 3.10 starts Milestone 2. `figures/lab310/` contains singular-value trajectories, nanochat update matrices, and controlled training traces. `checkpoints/lab310/` contains exact-SVD witnesses, the single-matrix nanochat write, update spectra, and final comparison weights. `llm_lab/training.py` holds the minimal Muon and readable single-matrix nanochat update; it does not implement distributed communication.

Lab 3.11 trains a 24-merge byte-level BPE tokenizer on training documents only. `figures/lab311/` contains token lengths, packing occupancy, and chat masks. `checkpoints/lab311/` contains merge tables, document IDs and packed rows, supervision labels, and masked-loss controls.

Lab 3.12 trains the 28,576-parameter Shakespeare GPT for 120 updates. `checkpoints/lab312/resume_step40.pt` contains model, optimizer, schedule, data-order, configuration, and RNG state. NPZ snapshots at updates 0/40/80/120, training traces, and the weights-only control share the same directory and manifest. `figures/lab312/` contains base-training and resume comparisons. The restored run reproduces all later records and checked tensors bitwise on the saved CPU path; this is not a cross-hardware guarantee.

Lab 3.13 loads those snapshots without retraining. It selects update 120 on validation and then reports test loss, perplexity, and bits per byte. The model remains worse than a uniform-character reference and generates runs of periods; this negative result is intentional evidence about the tiny budget, not a claim of a useful model. `checkpoints/lab313/` contains evaluation metrics, generated text, and scaling arithmetic. `figures/lab313/` contains checkpoint comparisons and the hypothetical compute budget.

Lab 3.14 starts Milestone 3 with a real tiny-GPT cached-attention path and a logical-iteration scheduler. `checkpoints/lab314/` contains the request workload, exact outputs, fixed/continuous traces, attention controls, and capacity sweeps. Logical iterations are not wall times. Lab 3.15 isolates a float64 paged allocator; `checkpoints/lab315/` stores layout and attention parity, copy-on-write witnesses, a seeded stress trace, and reservation/payload accounting. Lab 3.16 separates speculative correctness from cost: `checkpoints/lab316/` contains the categorical identity and samples, greedy rollback measurements, and proposal-cost sweeps rather than invented latency.

Labs 3.17–3.19 use `Qwen/Qwen2.5-3B-Instruct` pinned to `aa8e72537993ba99e69dfaafa59ed015b17504d1`. The ignored `data/qwen2.5-3b-instruct/` directory holds the 6.17 GB checkpoint; Git artifacts contain only small measurements. `checkpoints/lab317/` contains parameter/tokenizer witnesses, per-boundary parity, next-token probabilities, and cache/negative controls. `checkpoints/lab318/` contains branch RMS, attention diagnostics, head and MLP intervention results, and one deterministic chat generation. Their figures are in `figures/lab317/` and `figures/lab318/`.

Lab 3.19 applies symmetric per-token, per-head INT8 and INT4 quantization to the real prompt cache. All variants preserve the one-step greedy token, but the logit and KL measurements expose distribution changes. `checkpoints/lab319/` contains those output effects, per-layer tensor errors, and payload arithmetic including float32 scales. The experiment dequantizes before the ordinary BF16 kernel and does not claim a speedup.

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

For the Milestone 2 labs, run these in order; Lab 3.13 reads Lab 3.12's snapshots:

```bash
python scripts/nb2post.py labs/ml/llm-internals/10_muon_matrix_updates.ipynb \
    --category ml/labs --fm-category ml --slug 2026-12-09-lab-3-10-muon \
    --title "Lab 3.10: What Does Muon Change About a Matrix Update?" \
    --date 2026-12-09 --tags ml,lab,training,optimization,muon,svd,llm

python scripts/nb2post.py labs/ml/llm-internals/11_data_and_supervision.ipynb \
    --category ml/labs --fm-category ml --slug 2026-12-09-lab-3-11-data-and-supervision \
    --title "Lab 3.11: Which Text Becomes a Training Target?" \
    --date 2026-12-09 --tags ml,lab,training,tokenization,bpe,sft,llm

python scripts/nb2post.py labs/ml/llm-internals/12_resumable_training.ipynb \
    --category ml/labs --fm-category ml --slug 2026-12-09-lab-3-12-resumable-training \
    --title "Lab 3.12: What Must We Save to Resume the Same Training Run?" \
    --date 2026-12-09 --tags ml,lab,training,checkpoints,adamw,mixed-precision,llm

python scripts/nb2post.py labs/ml/llm-internals/13_evaluation_and_scaling.ipynb \
    --category ml/labs --fm-category ml --slug 2026-12-09-lab-3-13-evaluation-and-scaling \
    --title "Lab 3.13: What Does the Trained Model Actually Predict?" \
    --date 2026-12-09 --tags ml,lab,evaluation,perplexity,bits-per-byte,scaling,llm
```

For the Milestone 3 labs, run:

```bash
python scripts/nb2post.py labs/ml/llm-internals/14_continuous_batching.ipynb \
    --category ml/labs --fm-category ml --slug 2026-12-10-lab-3-14-continuous-batching \
    --title "Lab 3.14: Who Gets the Next Decoder Iteration?" \
    --date 2026-12-10 --tags ml,lab,inference,continuous-batching,kv-cache,llm

python scripts/nb2post.py labs/ml/llm-internals/15_paged_attention.ipynb \
    --category ml/labs --fm-category ml --slug 2026-12-10-lab-3-15-paged-attention \
    --title "Lab 3.15: Where Does the Next Token's KV Block Live?" \
    --date 2026-12-10 --tags ml,lab,inference,paged-attention,kv-cache,memory,llm

python scripts/nb2post.py labs/ml/llm-internals/16_speculative_decoding.ipynb \
    --category ml/labs --fm-category ml --slug 2026-12-10-lab-3-16-speculative-decoding \
    --title "Lab 3.16: When Does Speculation Actually Pay?" \
    --date 2026-12-10 --tags ml,lab,inference,speculative-decoding,kv-cache,performance,llm

python scripts/nb2post.py labs/ml/llm-internals/17_qwen_from_ids_to_logits.ipynb \
    --category ml/labs --fm-category ml --slug 2026-12-10-lab-3-17-qwen-parity \
    --title "Lab 3.17: Can We Reproduce Qwen2.5 3B from IDs to Logits?" \
    --date 2026-12-10 --tags ml,lab,qwen,transformer,rope,gqa,kv-cache,llm

python scripts/nb2post.py labs/ml/llm-internals/18_qwen_interventions.ipynb \
    --category ml/labs --fm-category ml --slug 2026-12-10-lab-3-18-qwen-interventions \
    --title "Lab 3.18: What Changes When We Intervene Inside Qwen?" \
    --date 2026-12-10 --tags ml,lab,qwen,attention,intervention,interpretability,llm

python scripts/nb2post.py labs/ml/llm-internals/19_kv_cache_quantization.ipynb \
    --category ml/labs --fm-category ml --slug 2026-12-10-lab-3-19-kv-cache-quantization \
    --title "Lab 3.19: What Does a Four-Bit KV Cache Preserve?" \
    --date 2026-12-10 --tags ml,lab,inference,kv-cache,quantization,qwen,llm
```

Before executing the Qwen notebooks, download the exact checkpoint from the repository root:

```bash
python - <<'PY'
from huggingface_hub import snapshot_download
snapshot_download(
    repo_id="Qwen/Qwen2.5-3B-Instruct",
    revision="aa8e72537993ba99e69dfaafa59ed015b17504d1",
    local_dir="labs/ml/llm-internals/data/qwen2.5-3b-instruct",
    allow_patterns=["*.json", "*.safetensors", "*.txt", "*.jinja"],
)
PY
```

The converter overwrites the post's Markdown. If you've added handwritten notes,
export to a temporary slug and merge the changes into the annotated post.
