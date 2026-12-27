[CelebMatch](../README.md) · [Section index](README.md)

# Replay the notebook without losing the evidence

The [source notebook](../../celeb_lookalike.ipynb) mixes code and outputs from earlier edits. Cell numbers below count all cells, starting at zero. Use the section names and code fragments if your editor numbers them differently.

| Cells | What to do in a scratch copy |
|---|---|
| 1, 4 · Download and path | Download code is commented. Resolve the [specific release](../datasets/download-guide.md), then point `data_dir` at the reviewed working view rather than the author's cache. |
| 6–9 · Cleanup | Skip both `unlink` loops in 7 and 9. Run a [non-destructive scan](../datasets/quality-and-cleaning.md) first. |
| 12–17 · Import and preview | Verify 224×224 RGB, batch 32, split seed 42, class order and sample labels. Record any mismatch. |
| 19–21 · Build | For the historical shape omit the unresolved normalization call. For the intended variant use `layers.BatchNormalization()`. Record which variant ran. |
| 24, 26 · Fit | Start a fresh model, run ten epochs then continue to at most 25 with the documented callbacks. Repeating the second cell on an old model changes the experiment. |
| 27 · Plot | Combine both histories and mark restored and final epochs separately. |

```python
import matplotlib.pyplot as plt
fig, axes = plt.subplots(1, 2, figsize=(10, 4))
for ax, key in zip(axes, ["accuracy", "loss"]):
    for prefix in ["", "val_"]:
        values = history.history[prefix + key] + history2.history[prefix + key]
        ax.plot(range(1, len(values) + 1), values, label=prefix + key)
    ax.set_xlabel("Epoch")
    ax.legend()
plt.show()
```

Record actual yields, initialization seed and package versions. The old logs do not establish full reproducibility. Compare counts and shapes first, then report differences in performance without promising identical accuracy. See [reported results](../experiments/01-baseline-cnn.md).
