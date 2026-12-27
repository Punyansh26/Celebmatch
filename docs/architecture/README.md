[CelebMatch](../README.md)

# Architecture · Follow one photo

[Build the classifier](cnn-from-scratch.md) → [trace shapes and costs](layer-by-layer.md) → [follow the training loop](training-pipeline.md) → [extract an intermediate feature](feature-extraction.md).

```mermaid
flowchart LR
    A[Photo] --> B[Convolution blocks]
    B --> C[Spatial features]
    C --> D[Dense representation]
    D --> E[Recorded classifier]
    D --> F[Proposed similarity search]
    G[Reference photos] --> H[Same encoder]
    H --> F
    F --> I[Three distinct suggestions]
```

The first branch has saved measurements. The [retrieval branch](embedding-pipeline.md) asks whether the representation is useful outside the training labels. The [generative branch](generative-models.md) changes the learning objective itself. Use the [model evolution guide](model-evolution.md) to decide which comparison answers which question.
