# Writing guide for ML notes and labs

This repository is a learning journal, not a collection of generic tutorials. The writing should help the reader rebuild an idea from a small mechanism, a calculation, or an experiment. Continuity, clarity, diagrams, and honest evidence matter more than coverage.

Use Labs 1.1–1.4 and 2.1–2.3 as the canonical lab references. For theory-note style, use the KV-cache, decoding-strategies, and speculative-decoding notes, along with the rewritten continuous-batching, PagedAttention, AdamW, and learning-rate-schedule notes. Later drafts are not automatically better style references.

## Blockquotes belong to the author

Markdown blockquotes are the reader's own annotations, questions, derivations, and learning notes. This includes blockquotes containing headings, tables, code, diagrams, or LaTeX.

- Treat every existing line beginning with `>` and its nested content as user-owned writing.
- Preserve those annotations verbatim when editing or regenerating a post. Do not silently rewrite, correct, reformat, summarize, or delete them.
- Do not add new blockquotes to imitate the reader's voice. Put assistant-written explanations, central claims, and summaries in ordinary paragraphs, using bold text when emphasis is needed.
- Do not insert new AI-written questions or reflections into an existing annotation.
- If an annotation appears incorrect, leave it intact and mention the concern separately rather than correcting it in place without being asked.
- `nb2post.py` replaces generated Markdown. When a post contains annotations, export to a temporary slug or temporary output and merge the generated body without losing any user-owned blockquotes.

This rule takes precedence over any stylistic temptation to use a blockquote for a takeaway.

## Voice and explanation style

Write as a technically rigorous learning companion.

- Prefer a direct, curious **we**: “We already know X. The unresolved question is Y.” Use “you” when asking the reader to predict or calculate something.
- Start from a concrete question or loose thread, not a broad definition or a list of everything the topic could include.
- Explain the mechanism before naming surrounding jargon. When a term is introduced, define it plainly and use it consistently.
- Introduce theory **just in time**: enough mathematics to explain the next observation, not a detached survey of the field.
- Make claims earn their place through a derivation, shape check, numerical example, baseline, controlled experiment, or measurement.
- Distinguish exact mathematical statements, empirical observations, useful analogies, and open questions. Never present one as another.
- Prefer precise claims over slogans. For example, convolution is translation-equivariant; it does not automatically make a network translation-invariant.
- Keep failed hypotheses and negative results when they teach the boundary of an idea. Do not cherry-pick only the run that matches the expected story.
- State the honest ceiling: what the method does not solve, where the experiment stops generalizing, and which conclusion still needs another test.
- Use restrained emphasis. Avoid hype, filler, emoji, repeated conclusions, and inflated claims about intelligence or understanding.
- There is no target word count. Depth should come from evidence and explanation, not padding.

## Structure of a theory note

A theory note should read as one continuous argument, not a glossary.

1. **Frontmatter and title**
   - Keep the existing Hugo frontmatter shape: title, date, categories, tags, and optional description.
   - Prefer a title that names the idea and the question being answered.
2. **Opening and continuity**
   - Link to the previous note and identify the specific unanswered question it left behind.
   - State the central mechanism early, usually with a small text or Mermaid diagram.
3. **A concrete starting example**
   - Use one tiny request, token sequence, weight, schedule, or tensor throughout the note where possible.
   - State all assumptions needed for the arithmetic. Do not disguise hypothetical timings or toy values as measurements.
4. **Numbered mechanism sections**
   - Build from the simple case to the full mechanism.
   - Define variables and tensor shapes when they are used.
   - Follow formulas with a numerical example or a plain-language reading of the result.
   - Use subsections only when they separate a genuinely new question.
5. **Connections and boundaries**
   - Show how the idea differs from neighboring techniques and how it composes with them.
   - Include what the mechanism does not guarantee.
6. **Ending**
   - Usually include a compact summary, reasoning exercises, a link to the next note or lab, and a short curated reading list.
   - The next-note transition should follow from a specific limitation or new question, not “now we will learn X.”

Notes do not require a notebook. If a natural next step is hands-on, point to an existing lab or describe a small reasoning exercise rather than creating unrequested scaffolding.

## Structure of a lab

A lab is the practical companion to the notes. It should test a claim, inspect a mechanism, and leave reproducible artifacts.

1. **Question-driven opening**
   - Identify the series and link to the previous lab or prerequisite theory note.
   - Recall the previous result and name the loose thread this lab picks up.
   - Give a short numbered list of what will be built, measured, or compared.
   - State the claim to test precisely, including a plausible way the claim could fail.
2. **Setup**
   - Usually begin at `## 0. Setup` or with the smallest controlled task.
   - Show imports, seeds, devices, data shapes, artifact paths, and relevant environment details.
   - Reuse the existing data pipeline and helpers when changing only the model or framework.
3. **Mechanism before training**
   - Put the model and important gradients or equations on paper first when implementing from scratch.
   - Check the implementation with finite differences, a reference implementation, shape assertions, or an exact invariant before trusting downstream claims.
4. **Controlled experiment**
   - Establish a baseline and change one main variable at a time.
   - Keep initialization, data order, training budget, and evaluation sets controlled when comparing mechanisms.
   - Use a microworld or tiny model when known ground truth makes the result verifiable.
5. **Inspect the mechanism**
   - Do not stop at accuracy or loss. Open the weights, hidden states, gates, caches, gradients, feature maps, or individual predictions that explain the metric.
   - Pair figures with guidance on what to look at and what the observed pattern means.
   - Include failure analysis, a lesion/ablation, a negative control, or a boundary case when that is what establishes causality.
6. **Conclusion**
   - Answer the opening question using the evidence actually obtained.
   - Separate what was established from what remains a hypothesis or scale-dependent observation.
   - Preserve informative failures and explain why the initial expectation was wrong.
   - Link naturally to the next lab and finish with reproduction instructions and artifact locations.

Section names and counts are flexible. Follow the investigation rather than forcing every lab into an identical template.

## Experimental standards

- Use the smallest model and dataset that expose the mechanism clearly.
- Prefer plain NumPy when a framework would hide the arithmetic being studied. Introduce PyTorch or another library when it enables the next question, and first verify agreement with the previous implementation where practical.
- Reuse dependencies and idioms already present in the lab's requirements and neighboring notebooks. Do not add a library merely because it is common.
- Set and report seeds where relevant. Report the execution device when hardware or numerical behavior matters.
- Never invent outputs, measurements, plots, or experiment results. Execute the notebook and keep its real saved outputs.
- Verify important identities numerically when possible: analytic versus finite-difference gradients, cached versus uncached decoding, NumPy versus PyTorch updates, or predicted versus observed optimizer changes.
- Treat a single training run as one trace, not a universal law. Avoid causal conclusions from correlations without a control.
- Keep enough intermediate snapshots and measurements that another reader can reconstruct the argument.

## Notebook and artifact conventions

Each lab series keeps its source notebooks and reusable artifacts together:

- MNIST: `labs/ml/mnist-internals/`
- Language-model internals: `labs/ml/lm-internals/`
- LLM internals: `labs/ml/llm-internals/`

Follow the existing series README and neighboring notebooks for exact names. The established pattern is:

```text
NN_descriptive_name.ipynb       executed notebook with outputs saved inline
<series>_lab/                   shared loading, plotting, and artifact helpers
data/                           input data, often ignored or downloaded on first use
figures/labXX/                  exported PNG figures
checkpoints/labXX/              NPZ snapshots or measurements plus manifest.json
requirements.txt                existing environment dependencies
```

The exact lab directory number may be `lab01`, `lab21`, or `lab313`; match the series rather than inventing a new convention.

When adding or substantially changing a lab:

- Keep the notebook executed from top to bottom with outputs inline.
- Export important figures as PNGs in addition to displaying them in the notebook.
- Save relevant weights and measured traces as NPZ artifacts with a JSON manifest where the series already does so.
- Update the series README table and run instructions if the notebook or artifact layout changes.
- Generate the Hugo page bundle with `scripts/nb2post.py` from the repository root, using the existing environment and the series' slug, title, date, and tags.
- Preserve bundle-relative image paths and the generated frontmatter.
- Merge user annotations safely after conversion; never regenerate them away.
- Build the Hugo site and inspect the generated post, image links, internal links, and mathematical notation.

## Markdown and diagrams

- Use `$...$` for inline mathematics and `$$...$$` for display mathematics, matching the Hugo configuration.
- Use fenced `text` diagrams for schedules, memory layouts, tensor flows, and small state machines. Use fenced `mermaid` diagrams when nodes and edges make the mechanism clearer.
- A diagram should answer a question that prose alone would make awkward. Do not add decorative diagrams.
- Use tables for compact comparisons, not for material better explained as a worked example.
- Keep heading nesting shallow, normally no deeper than `###`.
- Use existing internal-link conventions and verify them with Hugo.
- Preserve code cells and their real output in generated lab posts. Do not replace evidence with a claim that the code “should” produce it.

## Before finishing

- Read the previous and next item in the series and check that the handoff still makes sense.
- Check that every opening promise is answered or explicitly left unresolved.
- Confirm that formulas use defined symbols, numerical examples are arithmetically correct, and observations are labeled separately from guarantees.
- Search the diff for accidental changes to user-owned blockquotes.
- Run the relevant notebook checks for a lab and the Hugo build for any post.
- Run `git diff --check` and inspect the final status for unrelated or generated files.
