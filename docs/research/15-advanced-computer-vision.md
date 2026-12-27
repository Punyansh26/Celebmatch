[CelebMatch](../README.md) · [Section index](README.md)

# 15 · When is another model worth trying?

Add complexity only when a measured failure suggests a testable reason. The following are reading exercises, beyond the first round of experiments.

## The model matches backgrounds

[SimCLR](https://arxiv.org/abs/2002.05709) learns from pairs of transformed views. Two crops from one photograph can be treated as positives. Crop too aggressively and the only shared cue might be a watermark. Try a foreground-preserving crop policy. Measure whether the representation still responds to expression changes.

## Distant features interact

A [Vision Transformer](https://arxiv.org/abs/2010.11929) can compare patch tokens directly. A 224-pixel square split into 16-pixel patches gives $14^2=196$ tokens before any class token. Halve the patch width and there are 784 tokens. Pairwise attention scores grow sixteenfold.

```python
import tensorflow as tf
x = tf.zeros((1, 224, 224, 3))
patches = tf.image.extract_patches(x, [1, 16, 16, 1], [1, 16, 16, 1],
                                  [1, 1, 1, 1], "VALID")
print(tf.reshape(patches, [1, 196, 768]).shape)
```

Compare a frozen transformer with a frozen CNN under the same gallery and ratings. Include cost per image. A different pretraining corpus remains a confounder.

## Generated samples lack variety

[Diffusion models](https://arxiv.org/abs/2006.11239) learn to reverse progressive corruption. Compare a single denoising autoencoder step with noise prediction conditioned on time. Count inference steps and inspect diverse seeds. First rule out a broken generator input or repeated training examples in the [DCGAN protocol](../experiments/09-dcgan.md).

**Decision** · Pick one failure to investigate. What observation would make you keep the simpler model?
