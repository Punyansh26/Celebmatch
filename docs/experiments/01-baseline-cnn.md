[CelebMatch](../README.md) · [Section index](README.md)

# 01 · Why restore epoch 11?

**Recorded experiment** · [Notebook](../../celeb_lookalike.ipynb), zero-based cells 13, 15, 19–21, 24, 26 and 27. These observations describe a saved session. They have not been independently reproduced.

The task was to predict a directory label for each resized photograph. The loader reports 28,773 training images, 7,193 validation images and 333 classes. The recorded split used 20% validation, seed 42 and batches of 32. There is no separate test set, human rating or out-of-gallery evaluation here.

![Classifier learning curves with restored epoch marked](../assets/baseline.svg)

## Recover the whole curve

The plot in cell 27 reads only `history`. The second call to `fit` writes `history2`. The table joins the final logged line of each epoch across both cells. Accuracy is a fraction, and loss is sparse categorical cross-entropy.

| Epoch | Train accuracy | Train loss | Validation accuracy | Validation loss |
|---:|---:|---:|---:|---:|
| 1 | 0.0109 | 5.6353 | 0.0364 | 5.2422 |
| 2 | 0.0602 | 4.9207 | 0.1476 | 4.3110 |
| 3 | 0.1690 | 3.9539 | 0.2910 | 3.5221 |
| 4 | 0.2916 | 3.1059 | 0.4119 | 2.9812 |
| 5 | 0.4015 | 2.4648 | 0.4823 | 2.6931 |
| 6 | 0.4823 | 2.0368 | 0.5377 | 2.5058 |
| 7 | 0.5393 | 1.7462 | 0.5764 | 2.3809 |
| 8 | 0.5824 | 1.5358 | 0.5984 | 2.3576 |
| 9 | 0.6178 | 1.3776 | 0.6130 | 2.3964 |
| 10 | 0.6430 | 1.2603 | 0.6232 | 2.3315 |
| **11** | 0.6672 | 1.1444 | **0.6360** | **2.3298** |
| 12 | 0.6863 | 1.0664 | 0.6406 | 2.3870 |
| 13 | 0.7015 | 1.0230 | 0.6434 | 2.4259 |
| 14 | 0.7368 | 0.8822 | 0.6508 | 2.4941 |
| 15 | 0.7537 | 0.8050 | **0.6567** | 2.5529 |

Adam starts at 0.001. After ten epochs, the second fit resumes the same model with `initial_epoch=10` and a ceiling of 25. Its [learning-rate callback](https://keras.io/api/callbacks/reduce_lr_on_plateau/) halves the rate at the ends of 13 and 15. The latter change has no subsequent training epoch in this log.

Four consecutive epochs fail to improve validation loss. [EarlyStopping](https://keras.io/api/callbacks/early_stopping/) restores epoch 11 weights. Its 63.60% is the accuracy logged then. No fresh post-restore evaluation or exported checkpoint is present.

## Verify the stopping decision without training

Run this read-only Python exercise from the repository root. It reads the saved text outputs directly. It needs neither the dataset nor TensorFlow. The indices and log pattern refer to the current notebook, so check them again after edits.

```python
from pathlib import Path
import json
import re

nb = json.loads(Path("celeb_lookalike.ipynb").read_text(encoding="utf-8"))
rows = []
for index in (24, 26):
    for output in nb["cells"][index]["outputs"]:
        log = "".join(output.get("text", []))
        for acc, loss in re.findall(r"val_accuracy: ([0-9.]+) - val_loss: ([0-9.]+)", log):
            rows.append((len(rows) + 1, float(acc), float(loss)))
assert len(rows) == 15, "Inspect the saved output format and cell order"
best_loss = min(rows[10:], key=lambda row: row[2])
best_accuracy = max(rows, key=lambda row: row[1])
print(best_loss, best_accuracy)
```

Expect `(11, 0.636, 2.3298)` and `(15, 0.6567, 2.5529)`. Why slice at ten? Only the second fit has the early stopping callback. Change the selection metric and predict which epoch would win *among these logged values*. A real run with different callbacks could follow a different trajectory.

## What changed in those four epochs?

Training loss fell by 0.3394 while validation loss rose by 0.2231. Validation accuracy still gained 2.07 percentage points. This pattern is consistent with overfitting. A few very confident errors could outweigh many small gains. We would need per-image predictions to check that explanation. [Work through a counterexample](../research/03-training-and-optimization.md).

Two further puzzles matter for reproduction. The dataset title says 332 but the loader found [333 folder labels](../datasets/current-dataset.md). The [recorded 11,211,917-parameter model](../architecture/layer-by-layer.md) lacks the batch normalization call now in the source. Record the variant before comparing runs.

**Next test** · [Change only the pooling head](02-improved-cnn.md). That one edit removes over 11 million parameters on paper. Whether it improves generalization is open.
