[CelebMatch](../README.md) · [Section index](README.md)

# 10 · Give each image a distribution

A deterministic encoder places each face at a point. A variational encoder predicts a center $\mu$ and log variance $v$ for each latent dimension. Sampling with $z=\mu+\exp(v/2)\epsilon$, where $\epsilon$ is standard normal, moves randomness into a separate input. Gradients can still reach the encoder.

```python
import tensorflow as tf
mu = tf.constant([[1., 0.]])
log_var = tf.zeros_like(mu)
eps = tf.random.stateless_normal(tf.shape(mu), seed=[7, 2])
z = mu + tf.exp(.5 * log_var) * eps
kl = .5 * tf.reduce_sum(tf.square(mu) + tf.exp(log_var)
                        - 1 - log_var, axis=-1)
print(z, kl)  # KL is 0.5 for this example
```

For a diagonal Gaussian and unit normal prior, minimize a reconstruction term plus $\beta$ times this KL divergence. Choose and record the reconstruction reduction. Summing over 12,288 values versus averaging changes the relative scale by 12,288. With a matching likelihood and $\beta=1$, the objective corresponds to the negative evidence lower bound.

**Explore the space** · Use means for deterministic retrieval. Compare decoding a line between two means to decoding fresh prior samples. Smooth blends alone do not demonstrate a useful prior. If KL stays near zero while reconstructions look almost identical, check whether the decoder ignores the code. Shuffle codes and measure the change.

[Original paper](https://arxiv.org/abs/1312.6114) · [Keras VAE](https://keras.io/examples/generative/vae/) · [Proposed experiment](../experiments/08-vae.md)
