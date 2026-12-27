# CelebMatch · Learning computer vision through faces

Can a network that learns **who** is in a photograph also tell us **who looks similar**? The [first notebook](../celeb_lookalike.ipynb) gives us a classifier, a set of training logs and a way to start testing that question.

**Today** · One historical CNN run. **Goal** · For one photo, suggest three different Indian or international celebrities, each with the reference photo that best illustrates the resemblance. People will judge the quality of the suggestions. No matching service, generative model or website has been built yet.

![Training and validation over 15 epochs. Validation accuracy rose even as validation loss deteriorated after epoch 11.](assets/baseline.svg)

**Start with the puzzle.** At epoch 11, validation accuracy was 63.60%. At epoch 15 it was 65.67%. Why did Keras restore epoch 11? [Verify the result with standard Python](experiments/01-baseline-cnn.md), then [try the two-photo calculation](research/03-training-and-optimization.md).

## Choose a path

| If you have… | Follow this route |
|---|---|
| Five minutes to review the project | [Design question](plan/project-vision.md) → [saved results](experiments/01-baseline-cnn.md) → [what counts as success](plan/performance-strategy.md) |
| A notebook and an afternoon | [AIML setup](deployment/local-environment.md) → [safe data preparation](datasets/preprocessing.md) → [trace one image](architecture/layer-by-layer.md) → [replace Flatten](experiments/02-improved-cnn.md) |
| A question about resemblance | [Human judgments](research/13-human-perceived-resemblance.md) → [rank photos by hand](architecture/embedding-pipeline.md) → [design a blinded comparison](experiments/10-human-evaluation.md) |
| Curiosity about generation | [Compare the objectives](architecture/generative-models.md) → [reconstruct](experiments/07-autoencoder.md) → [sample](experiments/08-vae.md) → [train two networks](experiments/09-dcgan.md) |

## Explore the project

[Research lessons](research/README.md) · [Architecture](architecture/README.md) · [Dataset choices](datasets/README.md) · [Experiments](experiments/README.md) · [Training](training/README.md) · [Reproduction and showcase](deployment/README.md) · [Project plan](plan/README.md) · [Roadmap and progress](roadmap/README.md)

**How to read evidence.** Recorded values come from saved notebook outputs. Worked examples use illustrative numbers or arithmetic derived from the architecture. Proposed experiments have no measured results yet. Literature results belong to their original datasets and protocols.

> **Before running anything** · Avoid Run All. Two cleanup cells delete files. The saved summary and current source differ, and the inspected local TensorFlow installation has a dependency conflict. Start with the [reproduction checklist](deployment/reproducibility.md).
