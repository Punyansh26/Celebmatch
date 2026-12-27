[CelebMatch](../README.md) · [Section index](README.md)

# 02 · Can channel averages replace eleven million weights?

**Proposed controlled experiment.** The dense head may be memorizing spatial details. A smaller head could generalize better, or it could discard informative geometry. Start with the [two model variants](../architecture/cnn-from-scratch.md).

| Variant | Head | Calculated parameters for 333 labels |
|---|---|---:|
| A | Flatten → Dense(128) | 11,211,917 |
| B | Global average pooling → Dense(128) | 152,717 |

## Paired protocol

1. Freeze a [group-aware split](../datasets/quality-and-cleaning.md). For each represented class aim for 70/15/15 train, validation and test by source groups. Document deviations or exclusions. Use identical assignments for both variants. This creates a fresh control.
2. Use 224² RGB, batch 32, Adam 0.001, sparse cross-entropy, dropout 0.5, no batch normalization and no random augmentation. Reset the seed before each build. Use seeds 42, 43 and 44 for paired repeats. Start with 42 as a smoke run.
3. Use the same single-phase 25-epoch ceiling, validation-loss selection, learning-rate patience 2 and stop patience 4 for both. [Save selected and recovery models](../training/checkpointing.md).
4. Report validation-loss differences per seed, best-epoch accuracy, parameter count, peak memory and warm throughput. Compare to the new control, keeping historical figures in a separate row.

**Decision** · Prefer the lower mean validation loss. If equal to four decimals, take the smaller head. Log when seeds disagree. Next, test batch normalization on the chosen head, then [augmentation](../datasets/augmentation.md) independently. Keep the test set sealed until the classifier recipe is locked.

[Why this changes the parameter count](../architecture/layer-by-layer.md)
