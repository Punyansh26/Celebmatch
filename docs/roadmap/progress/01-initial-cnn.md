[CelebMatch](../../README.md) · [Section index](README.md)

# 01 · What survived the original training session?

**Retrospective** · The [notebook](../../../celeb_lookalike.ipynb) preserves outputs from an earlier Colab-style run. Its exact runtime versions and split manifest are unavailable. This entry records what can be established without re-executing it.

**Observation.** The loader reports 333 labels. The softmax width agrees. Validation accuracy improves through epoch 15, while minimum validation loss occurs at epoch 11. The stop callback reports restoring those earlier weights. The displayed plot covers ten epochs because it reads only the first history.

**Architecture question.** The saved summary lists 11,211,917 parameters, most in one dense layer. The source now contains an unresolved batch normalization reference absent from that summary. Treat a model with the corrected layer as a new variant.

**What remains unknown.** There are no held-out resemblance judgments, exported trained weights or proof of how many independent photographs each class contains. The log cannot answer whether the representation transfers to new people.

**Next action.** Preserve the raw files, freeze an audited split and pair the [recorded architecture](../../architecture/cnn-from-scratch.md) with the [pooling alternative](../../experiments/02-improved-cnn.md). Keep the [historical log](../../experiments/01-baseline-cnn.md) separate from the new control.
