[CelebMatch](../README.md) · [Section index](README.md)

# 08 · Can we sample a plausible unseen crop?

**Proposed lab** · Compare the deterministic 128-unit autoencoder with a 128-dimensional VAE on the [same 64² manifest](07-autoencoder.md). Replace the encoder head with mean and log-variance outputs. Follow the [reparameterization example](../research/10-variational-autoencoders.md).

Use a unit Gaussian prior. Define reconstruction as the sum of squared errors per image, sum KL across latent dimensions, then average their weighted sum across the batch. This is a chosen training objective. Compare KL coefficients 0.1 and 1.0 under the same Adam 0.001, batch 64, 20-epoch ceiling and seed.

| View | Hold fixed | Inspect |
|---|---|---|
| Mean-code reconstruction | Same validation panel | Missing fine detail |
| Interpolation | Same two means and 11 evenly spaced points | Abrupt changes or unrealistic midpoints |
| Prior sampling | Same 16 standard-normal vectors | Variety and structure away from encoded points |
| Code shuffle | Same inputs, permuted codes | Whether the decoder uses image-specific information |

Log reconstruction and KL separately. Their weighted totals are not directly comparable across coefficients. Report the tradeoff and show failure grids. A smooth interpolation has no guaranteed semantic axis. Compare retrieval using deterministic means to avoid random ranking changes.

[TensorFlow CVAE tutorial](https://www.tensorflow.org/tutorials/generative/cvae)
