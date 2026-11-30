---
title:  "Lab 3.17 — Can four queries read two KV heads?"
date:   2026-11-30T00:00:00+05:30
categories: ["ml"]
tags: ["ml","lab","attention"]
---

# Lab 3.17 — Can four queries read two KV heads?

Decode one token with four query heads. Store six past-and-current positions in two KV heads. Before you run anything, draw the mapping from query heads 0, 1, 2, 3 to cache heads. Which heads share information? Which outputs must agree?

```python
import matplotlib.pyplot as plt
import numpy as np
from llm_lab.experiments import record, show

rng = np.random.default_rng(317)
heads, groups, length, width = 4, 2, 6, 8
per_group = heads // groups
q = rng.normal(size=(heads, width)).astype(np.float32)
k, v = rng.normal(size=(2, groups, length, width)).astype(np.float32)
queries = q.reshape(groups, per_group, width)
scores = queries @ k.transpose(0, 2, 1) / np.sqrt(float(width))
def probabilities(scores):
    weights = np.exp(scores - scores.max(axis=-1, keepdims=True))
    return weights / weights.sum(axis=-1, keepdims=True)

weights = probabilities(scores)
outputs = (weights @ v).reshape(heads, width)
print("Queries, cache keys, grouped scores, merged heads:",
      q.shape, k.shape, scores.shape, outputs.shape)
print("Head 0:", weights[0, 0].round(3), "Head 1:", weights[0, 1].round(3))
```

    Queries, cache keys, grouped scores, merged heads: (4, 8) (2, 6, 8) (2, 2, 6) (4, 8)
    Head 0: [0.063 0.023 0.803 0.043 0.01  0.058] Head 1: [0.015 0.089 0.072 0.028 0.785 0.011]


## Pay for duplication once to check your indexing

Build a deliberately wasteful reference by repeating each KV head for its two query heads. Check the resulting outputs and count bytes for keys and values together. A correct grouped calculation should match this reference for every coordinate. This equivalence assumes the repeated heads have identical K and V.

```python
expanded_k = np.repeat(k, per_group, axis=0)
expanded_v = np.repeat(v, per_group, axis=0)
reference_scores = q[:, None, :] @ expanded_k.transpose(0, 2, 1) / np.sqrt(float(width))
reference = (probabilities(reference_scores) @ expanded_v)[:, 0]
np.testing.assert_allclose(outputs, reference, rtol=1e-5, atol=1e-6)
compact_bytes = k.nbytes + v.nbytes
expanded_bytes = expanded_k.nbytes + expanded_v.nbytes
assert expanded_bytes == per_group * compact_bytes
print("Cache payload in bytes, grouped and expanded:", compact_bytes, expanded_bytes)
print("Largest output discrepancy:", np.abs(outputs - reference).max())
plt.imshow(weights.reshape(heads, length), aspect="auto", vmin=0)
plt.yticks(range(heads), ["Q0 / KV0", "Q1 / KV0", "Q2 / KV1", "Q3 / KV1"])
plt.xlabel("Cached token position")
plt.colorbar(label="Attention probability")
show(317, "shared_kv")
record(317, "grouped_decode", weights=weights, outputs=outputs, reference=reference,
       cache_bytes=[compact_bytes, expanded_bytes])
```

    Cache payload in bytes, grouped and expanded: 768 1536
    Largest output discrepancy: 1.4697767003468698e-07



    
![png](17_grouped_queries_3_1.png)
    





    PosixPath('checkpoints/lab317/grouped_decode.npz')



Look at the first two rows of the heatmap. They read identical keys and values, yet they assign different probabilities to the six positions. Change the second query to a copy of the first and predict both output rows before rerunning. The byte count measures cache payload only. Timing a real kernel would be a separate experiment.
