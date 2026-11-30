---
title:  "Lab 3.16 — Can you move a prompt without changing its scores?"
date:   2026-11-30T00:00:00+05:30
categories: ["ml"]
tags: ["ml","lab","attention"]
---

# Lab 3.16 — Can you move a prompt without changing its scores?

Hold four projected queries and keys fixed. Change only the positions that RoPE assigns them. Predict which edit will leave every dot product unchanged: moving all four tokens twenty slots, or restarting the newest token at position zero while the cached keys keep their old positions?

```python
import matplotlib.pyplot as plt
import numpy as np
from llm_lab.experiments import record, show

rng = np.random.default_rng(316)
q, k = rng.normal(size=(2, 4, 8))
positions = np.arange(len(q))

def rotate(rows, positions):
    width = rows.shape[-1]
    pairs = rows.reshape(len(rows), width // 2, 2)
    frequencies = 10000.0 ** (-np.arange(0, width, 2) / width)
    angle = positions[:, None] * frequencies
    x, y = pairs[..., 0], pairs[..., 1]
    return np.stack([x * np.cos(angle) - y * np.sin(angle),
                     x * np.sin(angle) + y * np.cos(angle)], axis=-1).reshape(rows.shape)

unit = rotate(np.array([[1., 0.]]), np.array([np.pi / 2]))
np.testing.assert_allclose(unit, [[0, 1]], atol=1e-12)
keys = rotate(k, positions)
scores = rotate(q, positions) @ keys.T / np.sqrt(q.shape[-1])
shifted = rotate(q, positions + 20) @ rotate(k, positions + 20).T / np.sqrt(q.shape[-1])
np.testing.assert_allclose(scores, shifted, atol=1e-12)
print("Largest score change under the common shift:", np.abs(scores - shifted).max())
```

    Largest score change under the common shift: 4.440892098500626e-16


## Decode the last token with a cache

Cache the three rotated keys for the prefix. Perform the fourth query as a one-row decode. Its length is one, but its position in the prompt is three. Include its own key, just as a causal attention row includes its diagonal. Use position zero for both new projections in a second decode to model a realistic offset mistake.

```python
def last_row(new_position):
    new_pos = np.array([new_position])
    cache = np.concatenate([keys[:3], rotate(k[-1:], new_pos)])
    return (rotate(q[-1:], new_pos) @ cache.T / np.sqrt(q.shape[-1]))[0]

correct = last_row(3)
restarted = last_row(0)
np.testing.assert_allclose(correct, scores[-1], atol=1e-12)
np.testing.assert_allclose(restarted[-1], correct[-1], atol=1e-12)
assert not np.allclose(restarted[:-1], correct[:-1])
plt.plot(positions, correct, "o-", label="Correct offset")
plt.plot(positions, restarted, "x--", label="Restart at zero")
plt.xticks(positions)
plt.xlabel("Key position")
plt.ylabel("Scaled dot product")
plt.legend()
show(316, "decode_offset")
record(316, "position_scores", positions=positions, scores=scores, shifted=shifted,
       cached=correct, restarted=restarted)
```


    
![png](16_rotary_positions_3_0.png)
    





    PosixPath('checkpoints/lab316/position_scores.npz')



Why do the two lines meet at the newest key? Both the query and that key underwent the same rotation, even in the faulty decode. A test that checked only the diagonal would pass. Inspect a prefix key to catch the error. These are pre-softmax scores from fixed projections, so the experiment isolates the positional mechanism.
