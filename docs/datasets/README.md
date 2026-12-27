[CelebMatch](../README.md)

# Data · Three collections, three jobs

A directory of celebrities can teach a classifier to assign labels. It supplies no judgments about which *different* people look similar. A generator can learn from unlabeled crops. Decide what evidence the experiment needs before downloading anything.

| Job | Start with | Keep separate |
|---|---|---|
| Reproduce the classifier | [Recorded dataset](current-dataset.md) | Fresh split versus historical log |
| Retrieve three references | [Curated gallery](dataset-selection.md) | Evaluation identities and unpublished images |
| Study reconstruction and sampling | [FFHQ or CelebA](dataset-comparison.md) | Unseen real images for comparison |
| Evaluate perception | [AVFS and a local rating panel](evaluation-datasets.md) | Development judgments versus final votes |

**Before acquisition** · [Source research](dataset-research.md) → [rights review](licensing-and-ethics.md) → [download guide](download-guide.md).

**Before training** · [Clean and group](quality-and-cleaning.md) → [preprocess](preprocessing.md) → [augment](augmentation.md). No dataset or weights are supplied by this documentation.
