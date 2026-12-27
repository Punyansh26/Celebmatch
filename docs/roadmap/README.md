[CelebMatch](../README.md)

# Roadmap · From the first CNN to a visual explanation

The [historical run](progress/01-initial-cnn.md) is the only completed training evidence. Start next with the local dependency check, a reviewed dataset manifest and a reproducible control. The generative branch can proceed independently once a suitable crop set is available.

```mermaid
flowchart TD
    A[Read the saved log] --> B[Reproduce a clean classifier]
    B --> C[Compare heads and inspect features]
    C --> D[Compare pretrained encoders]
    D --> E[Rank a balanced celebrity gallery]
    E --> F[Measure human preference]
    B --> G[Prepare approved generative crops]
    G --> H[Train AE and VAE]
    G --> I[Study DCGAN training]
    H --> J[Curate portfolio evidence]
    I --> J
    F --> J
    J --> K[Interactive showcase]
```

[Study sequence](learning-path.md) · [Milestones and evidence](milestones.md) · [Progress journal](progress/README.md)
