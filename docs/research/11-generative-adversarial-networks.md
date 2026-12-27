[CelebMatch](../README.md) · [Section index](README.md)

# 11 · Learning from a moving opponent

A generator converts noise to images. A discriminator learns a real-versus-generated decision. As one gets better, the other faces a different training problem. In a DCGAN, convolutional layers let both networks operate on spatial patterns.

```mermaid
flowchart LR
    Z[Noise] --> G[Generator]
    G --> F[Generated crop]
    R[Real crop] --> D[Discriminator]
    F --> D
    D --> L[Logits]
    L --> U[Separate gradient updates]
```

For discriminator probabilities $D$, a common generator loss is $-\log D(G(z))$. Raising the probability from 0.1 to 0.5 drops this loss from 2.303 to 0.693. Use logits for numerically stable binary cross-entropy.

```python
import tensorflow as tf
bce = tf.keras.losses.BinaryCrossentropy(from_logits=True)
real, fake = tf.constant([[2.]]), tf.constant([[-2.]])
d_loss = .5 * (bce(tf.ones_like(real), real) +
               bce(tf.zeros_like(fake), fake))
g_loss = bce(tf.ones_like(fake), fake)
print(d_loss.numpy(), g_loss.numpy())  # approximately 0.127, 2.127
```

In the discriminator step, detach generated images and update only its weights. In the generator step, differentiate through the discriminator toward the generator, leaving discriminator weights and moving statistics fixed. Recompute the forward pass for each step.

**Check yourself** · Can both losses look stable while every generated photo looks alike? Yes. Inspect fixed-noise grids and nearest training examples for collapse or memorization. Watch for [checkerboard artifacts](https://distill.pub/2016/deconv-checkerboard/).

[GAN paper](https://arxiv.org/abs/1406.2661) · [DCGAN](https://arxiv.org/abs/1511.06434) · [Training experiment](../experiments/09-dcgan.md)
