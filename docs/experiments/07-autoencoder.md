[CelebMatch](../README.md) · [Section index](README.md)

# 07 · What does a 32-number face lose?

**Proposed reconstruction lab** · After checking permission, use a subset of [FFHQ thumbnails](../datasets/dataset-comparison.md). Exclude every reserved perception-test image and its near-duplicates. Start with 5,000 distinct training crops, 500 validation and 500 test crops where available. Group duplicates first. Record downscaled counts if permission or compute limits the sample.

Train the [64×64 convolutional autoencoder](../research/09-autoencoders.md) at code widths 32, 128 and 512. Keep the split, Adam 0.001, batch 64, seed 42 and 20-epoch ceiling constant. Use unit-range RGB and validation MSE to select weights. A wider code also changes dense weight count, so report model sizes.

**Three observations to collect**

1. For the same 12 validation images, show input, reconstruction and absolute error with a common color scale. Inspect glasses, hair boundaries and small highlights.
2. Compare validation PSNR and SSIM. Run a separate denoising variant with clipped Gaussian noise of standard deviation 0.1 on inputs and clean targets.
3. Freeze the encoder, normalize codes and compare development query neighbors with CNN rankings. Do better reconstructions improve rated similarity?

Use fresh held-out images after selecting the width. Check whether a near-duplicate training image explains an unusually good result. Reuse the clean manifest in the [VAE trial](08-vae.md).
