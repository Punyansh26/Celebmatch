[CelebMatch](../README.md) · [Section index](README.md)

# One batch through the training loop

```mermaid
flowchart TD
    A[Folder labels and files] --> B[Seeded image split]
    B --> C[Training batches]
    C --> D[Forward pass with dropout]
    D --> E[Cross-entropy]
    E --> F[Gradients and Adam update]
    F --> D
    B --> G[Validation batches]
    F --> H[End of epoch]
    G --> I[Inference with fixed weights]
    H --> I
    I --> J[Record loss and apply callbacks]
```

The [directory loader](https://www.tensorflow.org/api_docs/python/tf/keras/preprocessing/image_dataset_from_directory) infers a class order. Save that order with the weights. A correct model paired with a reordered label list can print the wrong person for every image.

**Check the logs.** Dividing 28,773 by 32 gives 899 full batches and a final batch of five. This explains the 900 steps printed each epoch. The validation split contains 224 full batches and a final 25. Compute aggregate accuracy by counting correct images, since those small batches deserve less weight.

During training, dropout randomly masks features and rescales surviving activations. Inference uses all features. Training accuracy also accumulates while the weights change. This helps explain why early validation accuracy can exceed training accuracy. It does not prove that the split is clean.

**Next run** · Separate the validation input pipeline, augment training images only and keep test labels untouched until selection ends. See [training strategies](../training/training-strategies.md).
