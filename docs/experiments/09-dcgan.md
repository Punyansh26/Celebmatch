[CelebMatch](../README.md) · [Section index](README.md)

# 09 · What can go wrong when two networks learn together?

**Proposed DCGAN lab** · Use the [AE training split](07-autoencoder.md) at 64×64, rescaled to [−1,1]. Keep a separate held-out real set. Start with the [Keras face generation example](https://keras.io/examples/generative/dcgan_overriding_train_step/) as an implementation reference.

| Component | Initial design |
|---|---|
| Generator | 100 Gaussian inputs → 4×4×256 projection → four stride-2 upsampling blocks ending in 64×64×3 tanh |
| Discriminator | Four stride-2 convolution blocks with LeakyReLU → one real/fake logit |
| Training | Separate Adam optimizers at 0.0002, first moment decay 0.5, batch 64, 20-epoch pilot |
| Monitoring | Fixed 16-vector grid every epoch plus an independently sampled grid |

Alternate one discriminator update and one generator update. Verify gradients reach the intended weights. Save both networks and optimizer states together with the step count. The [classifier checkpoint example](../training/checkpointing.md) alone cannot resume this two-optimizer loop.

Watch for repeated faces, a saturated discriminator, copied training images and [checkerboard artifacts](https://distill.pub/2016/deconv-checkerboard/). For artifacts, replace transposed convolution with resize followed by convolution as a separate run. For collapse, check noise draws and training diversity first.

Keep failed grids and nearest-training-neighbor checks private until reviewed. Use FID only with matched preprocessing and sample counts. Describe its uncertainty on a small pilot. [GAN training problems](https://developers.google.com/machine-learning/gan/problems)
