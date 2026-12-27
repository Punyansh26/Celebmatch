[CelebMatch](../README.md) · [Section index](README.md)

# Three ways to learn from an unlabeled face

Imagine hiding the labels and showing the network the same crop each time. What signal tells it to improve?

| Model | Input → output | Training signal | Diagnostic |
|---|---|---|---|
| [Autoencoder](../research/09-autoencoders.md) | Photo → code → reconstruction | Pixel error against a target | What detail disappears first? |
| [VAE](../research/10-variational-autoencoders.md) | Photo → distribution → sampled code → reconstruction | Reconstruction plus a penalty for departing from a prior | Do nearby codes decode smoothly? |
| [DCGAN](../research/11-generative-adversarial-networks.md) | Random code → generated image | A discriminator learns to separate generated from real samples | Do different codes produce distinct faces? |

A fair first demonstration uses the same 64×64 RGB crop manifest. Record normalization separately. A sigmoid decoder can target [0,1], whereas a tanh generator usually targets [−1,1]. Convert outputs back to a common display range before comparing grids.

The first two models have explicit encoders. A basic DCGAN provides no inverse mapping from a new image to its generating code. Discriminator features are a separate candidate representation requiring a separate retrieval test. Pixel fidelity, believable samples and visual resemblance answer different questions.

[Experiment order](../roadmap/learning-path.md) · [Dataset selection](../datasets/dataset-selection.md)
