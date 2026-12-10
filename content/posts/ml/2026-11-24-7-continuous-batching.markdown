---
title:  "Continuous Batching: Who Gets the Next GPU Iteration?"
date:   2026-11-24T00:00:00+05:30
categories: ["ml"]
tags: ["ml", "language-models", "transformers", "inference", "serving", "continuous-batching", "kv-cache"]
---

# Continuous Batching: Who Gets the Next GPU Iteration?

The [speculative-decoding note](/posts/ml/2026-11-21-6-speculative-decoding-verifying-several-tokens-in-parallel) made one request's decode loop more efficient: a draft model proposes several tokens, and the target verifies them together. But a serving system rarely has just one request. While one user is receiving an answer, new prompts keep arriving and earlier requests keep finishing.

This creates a different problem. The model weights are already on the GPU, so several requests can use them together. But their prompts have different lengths, their KV caches grow independently, and nobody knows in advance which request will emit `<EOS>` first.

**Continuous batching** rebuilds the active batch at every engine iteration. A finished request leaves immediately, and a waiting request can take its place at the next iteration boundary. The batch is no longer a fixed group that must survive until its longest answer finishes.

The central idea fits in one picture:

```text
fixed batch:       start together → wait for the slowest → start the next batch
continuous batch:  run one iteration → remove finished requests → admit new work
                     ↑                                             │
                     └─────────────────────────────────────────────┘
```

That small change in scheduling removes a large amount of avoidable waiting. It also forces us to be precise about what can be batched, what must remain request-specific, and why an empty batch slot does not automatically mean there is enough GPU memory.


> **What is Prefilling?**
>
> So far we've been thinking of LLM's as next word generator. But how does it gets the first word? 
>
> Let's say the user's prompt is "The cat sat on the", in this case the user's prompt makes LLM's work more like a next word predictor. But what if he asks "Can you write a poem?" can it still be treated as next word generator? 
>
> The answer is yes. Because from training, the model has actually learnt what a poem means and attention will enrich the last word "poem" with previous keys and values which will be used to generate the next token. This is called prefilling. Notice how prefilling is more like training without backpropagation because we are processing several tokens at once. 
>
> We can see that prefilling step is different than normal next token generation step. Because we need to parse whole sentence, generate its keys and values which will enrich the last token and prefix the next token. Although prefilling ends up predicting a next token as well, the work involved is more. But once prefilling is done, all the keys and values are cached and each next token will have pretty much constant cost (it will slightly increase with increasing k and v's).
>
> 
> While scheduling multiple requests, we previous learnt passing them at once has advantages as GPU gets more parallel compute work. It sounds like a natural choice to vacate the slot of a request which completed and load it with a new request rather than waiting for everyone to complete to load a full new batch (here requests mean prompts). 
>
> The advantage of fixed batching is its simplicity we load a set of prompts and keep running them iteratively until all of them are completed. We can already see things we need to do if we want to load a new prompt in between
> - The prefilling step for new prompt will take more work. genrating keys and values which won't naturally fit in with operations of other requests which just generating next tokens, so some GPU paralleism is lost for performing this extra work solely for this. 
> - Discard the old prompt's KV cache and rebuild it for the new one.


---

## 1. Start with three requests

Suppose requests A and B have already finished prefill and are decoding. C arrives with a one-token prompt and joins the waiting queue.

For a completed trace, suppose:

- A needs **1** more output token;
- B needs **4** more output tokens;
- C needs **2** output tokens.

The server does not know these lengths in advance. It discovers that A is finished only when A emits its final token. We are using the completed trace to compare scheduling policies.

C's prompt contains one token, so its prefill is one position. That prefill also produces the logits for C's first output token. After that, C needs one ordinary decode step.

### Fixed batching

With fixed batching, A and B remain the batch until both are complete. C cannot enter merely because A has finished.

```text
iteration                 1       2       3       4       5       6
                       ┌───────┬───────┬───────┬───────┬───────┬───────┐
first slot             │  A*   │   ·   │   ·   │   ·   │   C   │  C*   │
                       ├───────┼───────┼───────┼───────┼───────┼───────┤
second slot            │   B   │   B   │   B   │  B*   │   ·   │   ·   │
                       └───────┴───────┴───────┴───────┴───────┴───────┘

*  emits the request's final token
·  the slot is unused
```

A finishes in iteration 1, but its slot stays unused for three iterations. B finishes in iteration 4. Only then can the server form a new batch containing C.

The wasted resource is not just the empty rectangle in the diagram. C's user is waiting for a first token even though the model could have started working on C earlier.

### Continuous batching

Now let the scheduler reconsider the active set after every iteration:

```text
iteration                 1       2       3       4
                       ┌───────┬───────┬───────┬───────┐
first slot             │  A*   │   C   │  C*   │   ·   │
                       ├───────┼───────┼───────┼───────┤
second slot            │   B   │   B   │   B   │  B*   │
                       └───────┴───────┴───────┴───────┘
```

The sequence of events is:

1. Iteration 1 runs A and B. A finishes; B remains active.
2. Before iteration 2, the scheduler removes A and admits C.
3. Iteration 2 runs B's next decode and C's one-token prefill.
4. C finishes in iteration 3. B continues alone in iteration 4.

B still receives exactly four decode opportunities. C starts in iteration 2 instead of iteration 5. No request had its generated text changed; only the order in which work entered the GPU changed.

This is **iteration-level scheduling**, one of the key ideas in [Orca](https://www.usenix.org/conference/osdi22/presentation/yu). The scheduling boundary is between model iterations, not in the middle of a matrix multiplication or attention kernel.

### A small timing calculation

Take time zero to be just before iteration 1, with C already queued. Temporarily pretend every iteration takes 10 ms, regardless of its composition. Then:

| quantity | fixed batch | continuous batch |
|---|---:|---:|
| A's first-token time | 10 ms | 10 ms |
| B's final-token time | 40 ms | 40 ms |
| C's first-token time | 50 ms | 20 ms |
| total time for all 7 output tokens | 60 ms | 40 ms |
| output throughput over the trace | 116.7 tokens/s | 175 tokens/s |

The throughput calculation is just $7$ tokens divided by $0.060$ or $0.040$ seconds.

These are not benchmark results. Real iteration durations depend on batch size, prefill length, cache lengths, kernels, and hardware. The arithmetic shows why the schedule can help; it does not replace measuring the actual system.

> The math here just shows what we read in theory: utilizing the gap right after A's request is completed gives better throughput. B took 40ms in both, becuase it had to generate 4 tokens.

---

## 2. What exactly is an engine iteration?

A simplified serving engine repeats the following loop:

```mermaid
flowchart TB
    Q["waiting requests"] --> S["scheduler<br/>choose work for this iteration"]
    R["active requests<br/>with their own KV caches"] --> S
    S --> F["one model forward pass<br/>over the selected token positions"]
    F --> L["one next-token distribution<br/>per position that needs an output"]
    L --> D["apply each request's decoding rule"]
    D --> E["emit tokens<br/>append valid K/V entries"]
    E --> X{"request finished?"}
    X -->|"yes"| Z["remove request<br/>release its resources"]
    X -->|"no"| R
    Z --> S
```

One iteration can contain different kinds of work:

- a long prompt may contribute many **prefill** positions;
- an ordinary decoding request usually contributes **one** new position;
- a speculative-decoding request may contribute a short candidate suffix;
- a request that has just emitted `<EOS>` contributes nothing further.

The scheduler chooses the work. The model executes it. The sampler chooses tokens independently for the relevant rows. Then the engine updates each request's text and cache before choosing the next batch.

Continuous batching means this loop can change membership every time around. It does **not** mean that a running GPU kernel is interrupted whenever a new HTTP request arrives.

> This is hinting at an upcoming problem, because of unequal work share, prompts which just need one simple deocidng on each step gets needlessly stalled (for eg: when a large user prompt joins in between and there is huge prefilling work).

---

## 3. What can two conversations actually share?

Suppose iteration 2 runs B and C together. Each supplies one new input position: B's most recently generated token and C's one prompt token.

Let the model width be $d$. Stack the two input representations into:

$$X\in\mathbb{R}^{2\times d}$$

For one attention head, if $W_Q\in\mathbb{R}^{d\times h}$, then:

$$XW_Q\in\mathbb{R}^{2\times h}$$

One matrix multiplication computes both requests' queries. The same idea applies to the key and value projections, the output projection, and the feedforward network. The requests share **model weights and dense matrix operations**.

That sharing is the computational reason for batching. A GPU can usually execute one larger matrix operation more efficiently than many tiny, separate ones, although the benefit eventually saturates.

### Attention still has request boundaries

B and C must not attend to each other's tokens. C may have only 2 visible positions after its current key and value are appended, while B may have 103.

For request $r$, let its decode query be $q_r$ with shape $(1,h)$, and let its cached keys and values have shapes $(n_r,h)$. Its attention calculation is:

$$o_r=\operatorname{softmax}\left(\frac{q_rK_r^\top}{\sqrt h}\right)V_r$$

The score row has shape $(1,n_r)$, and the output has shape $(1,h)$. Once B and C have been processed separately, their outputs can be stacked back into shape $(2,h)$.

```text
shared projection:       [ row for B ]  @  W_Q  →  [ query for B ]
                         [ row for C ]             [ query for C ]

separate attention:      query for B  →  B's K/V cache, length 103
                         query for C  →  C's K/V cache, length 2

stack again:             [ attention output for B ]
                         [ attention output for C ]
```

Allowing C's softmax to include B's keys would not be an optimization. It would compute a different model over a different context.

An implementation can pad and mask the ragged sequences, or call an attention kernel that accepts separate sequence boundaries and cache references. Orca calls the ability to batch the other operations while handling attention selectively **selective batching**.

> This is exactly what i imagined. Any step which operates on input individually like `x -> x'` can be stacked, but attention step is different, there is dot product of different lengths involved at each steps. But once its done, the inputs are back to their original dimensions and can be stacked again. FFN by design works on individual inputs, so no issue stacking there.

### The row number is not the request identity

Every request carries state that cannot be merged just because its tensor rows are adjacent:

- its token history and position indices;
- its KV cache at every layer;
- its temperature, top-p, and other sampling settings;
- its stopping conditions and maximum output length;
- the destination to which output tokens should be streamed.

If C occupies row 0 in one iteration and row 1 in the next, that is fine. The scheduler and cache manager must map the row back to C. The visible text and the invisible cache must always describe the same conversation.

---

## 4. Why long prompts complicate the schedule

So far, C had a one-token prompt. Now change only that: C arrives with **800 prompt tokens** while B is decoding.

The [KV-cache note](/posts/ml/2026-11-10-4-kv-cache-making-autoregressive-generation-practical) separated inference into prefill and decode:

- **prefill** processes known prompt positions in parallel and builds the cache;
- **decode** processes newly chosen tokens serially, one position per ordinary step.

Parallel prefill is still real work. If the engine places all 800 prompt positions and B's next decode in the same iteration, B might wait much longer than usual for its next token. C gets a fast start, but B's otherwise smooth stream develops a visible pause.

One possible response is a **token budget**: limit the number of new input positions admitted to an iteration. Another is **chunked prefill**: process a long prompt in several causal chunks, saving each chunk's K/V entries for the next one.

Suppose the budget is 256 positions per iteration, and we reserve one position for B's decode. C can contribute at most 255 prompt positions at a time:

```text
iteration       B's work             C's work                    input positions
    1           decode 1 token       prefill positions 1–255          256
    2           decode 1 token       prefill positions 256–510         256
    3           decode 1 token       prefill positions 511–765         256
    4           decode 1 token       prefill positions 766–800         221
                                      → first output token
    5           decode 1 token       decode next token                  2
```

C cannot emit its first answer token after chunk 1. The final prompt position has not yet been processed, so the model does not yet have the distribution that follows the complete prompt. After iteration 4, C's prompt cache is complete and its first output token exists. In iteration 5, C joins the ordinary decode set.

Meanwhile, B received a decode opportunity in every iteration.

This schedule is an example, not a requirement of continuous batching. Some engines separate prefill and decode batches; some support mixed batches; some chunk prompts; some use more sophisticated cost models. A token budget alone is not a perfect predictor of runtime either, because attending over a long cache costs more than attending over a short one.

The useful mental model is:

```text
continuous batching  = when can the active set change?
token budget         = how much input work can this iteration contain?
chunked prefill      = how can a long prompt be split across iterations?
```

They are related scheduling tools, but they are not synonyms.

> Token budget and chunked prefill sounded like same idea but they're different
>
> A **token budget** is the scheduler’s limit on how many **new input tokens** it can process in one iteration, across all requests. **Chunked prefill** lets a single prompt use part of that budget now and resume later.
>
> Say the budget is **8 tokens per iteration**. B needs **1** token for decode, leaving **7** positions for C’s **12-token prompt**.
>
> - The **budget** tells the scheduler that only 7 of C’s prompt tokens fit alongside B this iteration.
> - **Chunked prefill** lets it process those 7 now, save their keys and values, and process the remaining 5 next time.
>
> You can have a budget without chunking. In that case, the scheduler can admit only **whole prompts** that fit. C’s 12-token prompt would need an iteration that allows at least 12 positions.

---

## 5. The metrics pull in different directions

Serving discussions often use "latency" and "throughput" as if each had one meaning. A single request trace already contains several distinct measurements.

### Time to first token (TTFT)

The time from request arrival to the first generated token reaching the user. It includes queueing and prefill.

In the first trace, continuous batching reduced C's TTFT by admitting it after A finished instead of making it wait for B.

### Inter-token latency (ITL)

The time between successive output tokens for one request. It determines how smooth streaming feels. You may also see **time per output token (TPOT)**, an average over these gaps.

A long, unchunked prefill can improve overall utilization while causing a large ITL spike for every other active request.

### End-to-end latency

The time from arrival until the request's final token. TTFT can look excellent while a long answer still takes a long time to finish.

### Output throughput

The total number of generated output tokens divided by elapsed wall time, usually aggregated across requests. Input tokens processed during prefill are accounted separately when needed; otherwise a server could appear fast by doing prompt work that users do not experience as generated output.

A schedule can improve one metric and hurt another:

```text
admit more work
      │
      ├── larger matrix operations → possibly higher total throughput
      │
      ├── longer iterations        → possibly worse ITL
      │
      └── more queue competition   → possibly worse TTFT for later arrivals
```

This is why "maximize batch size" is not a complete serving policy. An interactive product may accept lower peak throughput to keep token streams smooth. An offline batch job may make the opposite choice.

A useful evaluation reports the distribution, not just the average: median and tail TTFT, ITL, end-to-end latency, and throughput under a stated arrival pattern. Two schedules with the same mean latency can feel very different if one has much worse tail behavior.

> This is the batch API that AI providers give discount for: you bundle the requests for submission, and the provider handles the GPU batching. It can take as long as 1 day. 
>
> An offline job can wait, so the provider has more flexibility about when to run it. A live chat cares about how soon the first token arrives and how smoothly the rest stream in.
>
> There are two levels of “batching” here:
> - At the API level, you group requests into a job. Each request can still have its own prompt. For example, OpenAI’s Batch API takes a file of individual requests, runs them asynchronously, and offers a 50% discount with a 24-hour completion window. OpenAI Batch API docs
> - At the GPU level, the provider’s scheduler decides what runs together in each forward pass. Your job might contain 1,000 requests, and the scheduler can work through them in smaller groups. Continuous batching is one way to manage those groups, and it can also group live requests that arrived separately

---

## 6. A scheduler is more than a batch-size counter

At each iteration boundary, the engine has several questions to answer:

1. **Which running requests should advance?** A simple policy runs all of them. Other policies include priorities or fairness rules.
2. **Which waiting requests may enter?** FIFO is one choice, not a law.
3. **How much prefill and decode work fits the token budget?** A long prompt may need chunking.
4. **Is there enough KV-cache memory?** Admitting C requires space not only now but as its answer grows.
5. **Which requests finished or were cancelled?** Their resources should become reusable.

A compact pseudocode view is:

```text
while work remains:
    remove finished and cancelled requests
    reclaim their cache space

    choose running decode work
    choose waiting prefill work within the remaining budgets

    run the model over the selected positions
    sample or verify tokens separately for each request
    append tokens and their valid K/V entries
    stream outputs and record stopping conditions
```

The first and last steps matter as much as the large forward pass. If a finished request's cache is not reclaimed, the engine eventually refuses work despite having idle compute. If a request is reordered but its cache is not mapped correctly, it may attend to another conversation.

Continuous batching also does not prescribe a fairness policy. Admitting every short request ahead of a long one may improve average TTFT while starving the long request. Production schedulers have to combine capacity with queueing policy and service-level goals.

---

## 7. Memory can fill before the batch does

Return to the moment A finishes. It is tempting to say that C can enter because "one slot is free." But a slot is only a scheduling abstraction.

From the KV-cache note, one request with $n$ cached tokens needs approximately:

$$2LnH_{\text{kv}}d_{\text{head}}\times\text{bytes per element}$$

where $L$ is the number of layers and $H_{\text{kv}}$ is the number of KV heads. Across requests, the logical cache demand grows with the **sum** of their cached lengths:

$$\text{total cache demand}\propto\sum_r n_r$$

Every decode appends more keys and values. A new long prompt can require a large allocation before it produces even one output token.

Therefore the admission test is closer to:

```text
Can the scheduler fit this work into the iteration?
AND
Can the memory manager accommodate its current and future KV cache?
```

A may leave behind exactly the memory C needs, but only if the allocator can reuse it. If each request reserves one large contiguous region sized for its maximum possible sequence, memory can be stranded inside partially used reservations. If freed regions have incompatible sizes or locations, free memory can also be fragmented.

Continuous batching makes requests arrive, grow, finish, and leave at different times. That is excellent for utilization, but it makes cache management harder. This is the opening that PagedAttention addresses.

---

## 8. How this fits with KV caching and speculative decoding

The last few notes optimize different parts of the same serving loop:

| technique | what it changes | what it does not change |
|---|---|---|
| KV caching | reuses earlier keys and values instead of recomputing old positions | the model's next-token function |
| speculative decoding | lets a target verify several proposed tokens in one pass | the target distribution, when verification is exact |
| continuous batching | changes which requests participate in each engine iteration | each request's context and decoding rule |
| PagedAttention | organizes KV-cache memory in blocks | the attention formula and request boundaries |

They can operate together. A continuous batch may contain one request doing ordinary decode, another verifying a speculative suffix, and a third processing a prefill chunk. The scheduler must account for their different amounts of work and cache growth.

Speculative decoding also makes the phrase "one iteration means one token per request" untrue in general. A verification round can emit several tokens. Continuous batching is still useful because membership is reconsidered after that round; the meaning of an iteration has simply become more general.

Most importantly, batching does not give requests shared context. The weights are shared. The computations can be packed together. The causal histories remain separate.

---

## 9. What continuous batching does not guarantee

### It does not guarantee a speedup for every workload

If requests arrive rarely, there may be nothing to batch. If the GPU is already saturated, adding work may mostly increase iteration time. The benefit depends on arrival patterns, sequence lengths, hardware, and the scheduler.

### It does not make iteration count equal to wall time

Four iterations are not automatically faster than six. A mixed prefill/decode iteration can cost much more than a one-token decode iteration. Always attach a clock to the trace.

### It does not eliminate head-of-line blocking everywhere

It removes the specific rule that a request must wait for every member of an older fixed batch. A long prefill, an overloaded queue, or a large active request can still delay other work.

### It does not solve memory management by itself

Removing a finished request from the scheduler and making its cache memory reusable are separate operations. The second needs an allocator.

### It should not change the answer distribution

In exact arithmetic, running B alone or beside C should produce the same logits for B. Practical floating-point reductions and batch-dependent kernels can introduce small numerical differences, but cross-request attention or a changed decoding distribution is not an intended consequence of continuous batching.

---

## 10. Summary

- Fixed batching can waste capacity when one request finishes before the rest of its batch. Waiting requests cannot use that capacity until the whole batch completes.
- Continuous batching reconsiders the active set at every engine iteration. Finished requests leave, waiting requests enter, and running requests continue.
- Batching shares model weights and dense matrix operations. Attention still uses each request's own causal mask, positions, and KV cache.
- A row in the current tensor is temporary. Request identity, sampling state, stopping rules, and cache mappings must survive batch reconfiguration.
- Long prompts make scheduling harder. Token budgets and chunked prefill can prevent one prefill from creating a long pause in other requests' streams, but they are separate mechanisms from continuous batching.
- TTFT, ITL, end-to-end latency, and throughput measure different goals. Improving one can worsen another.
- Admission depends on memory as well as compute. Continuous batching's dynamic request lifetimes lead directly to the KV-cache allocation problem addressed by PagedAttention.

---

## 11. Exercises — reasoning only

1. In the first trace, why does B produce its final token at iteration 4 under both policies even though C starts earlier under continuous batching?
2. Suppose A finishes but C needs 300 prompt tokens and the iteration budget is 128 positions. Can C emit its first token in the next iteration? What else must happen first?
3. Why can the query projections for B and C be computed with one matrix multiplication while their attention score matrices cannot simply be concatenated along the context axis?
4. A request moves from row 0 to row 3 when the active batch is rebuilt. Which pieces of request state must the engine preserve, and which tensor indices may safely change?
5. Give one schedule that improves aggregate throughput but worsens ITL for an existing request. Then give one change that could reduce that ITL spike.
6. Why is output throughput over the trace $7/0.040$ tokens per second in the simplified continuous schedule, rather than $8/0.040$? Count the emitted tokens in the diagram.
7. A server has only two scheduling slots, but both requests have very short caches. A third request arrives with a 100,000-token prompt. Why might it still be impossible to admit after one request finishes?
8. Does continuous batching require chunked prefill? Does chunked prefill require continuous batching? Explain using their separate responsibilities.
9. Why is "the average TTFT is 100 ms" insufficient to compare two serving systems? Which additional measurements would you request?
10. In a system combining speculative decoding with continuous batching, why can two active requests emit different numbers of tokens in the same engine iteration?

---

## 12. What comes next

A has finished, so the scheduler has room to admit C. The next question is more concrete: **where do A's cached keys and values go, and can C actually reuse that memory while B's cache keeps growing?**

That leads to [PagedAttention]({{< relref "posts/ml/2026-11-24-8-paged-attention.markdown" >}}): managing KV caches in fixed-size blocks rather than treating every sequence as one large contiguous allocation.

**Reading:**

- Yu et al., [*Orca: A Distributed Serving System for Transformer-Based Generative Models*](https://www.usenix.org/conference/osdi22/presentation/yu) (OSDI 2022) — iteration-level scheduling and selective batching.
- Kwon et al., [*Efficient Memory Management for Large Language Model Serving with PagedAttention*](https://arxiv.org/abs/2309.06180) (SOSP 2023) — the memory-management problem created by dynamic serving workloads.
- Agrawal et al., [*Taming Throughput-Latency Tradeoff in LLM Inference with Sarathi-Serve*](https://arxiv.org/abs/2403.02310) (OSDI 2024) — chunked prefill and throughput–latency trade-offs.
