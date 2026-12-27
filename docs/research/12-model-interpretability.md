[CelebMatch](../README.md) · [Section index](README.md)

# 12 · What changed the score?

A feature map shows a channel's response to one input. Feature visualization can optimize an input to excite that channel. Grad-CAM asks which spatial locations contributed positively to a particular class score. These are different questions. [Distill illustrates the distinction](https://distill.pub/2017/feature-visualization/).

**Worked idea** · If two channels have mean gradients +0.5 and −0.25 and activations 4 and 2 at a location, the rectified weighted sum is $\max(0,2-0.5)=1.5$. This is a relative heat value.

The following fragment expects the [named classifier](../architecture/cnn-from-scratch.md) and a single batched photo `images[:1]`. Reconstruct the final logits from the dense input and weights to avoid a saturated softmax.

```python
import tensorflow as tf
head = model.layers[-1]
view = tf.keras.Model(model.inputs, [model.get_layer("conv3").output, head.input])
with tf.GradientTape() as tape:
    maps, h = view(images[:1], training=False)
    logits = tf.matmul(tf.cast(h, head.kernel.dtype), head.kernel) + head.bias
    score = tf.reduce_max(logits[0])
grad = tape.gradient(score, maps)
weights = tf.reduce_mean(grad, axis=(1, 2), keepdims=True)
heat = tf.nn.relu(tf.reduce_sum(maps * weights, axis=-1))
heat = tf.math.divide_no_nan(heat, tf.reduce_max(heat))
```

Resize the 52×52 map to the model input frame before overlaying it. A bright patch suggests a hypothesis. Mask it, compare an equal-area control patch and measure the change in the **same class** logit. Randomize the head and check whether the map changes. [Saliency sanity checks](https://arxiv.org/abs/1810.03292) · [Grad-CAM](https://arxiv.org/abs/1610.02391) · [Experiment](../experiments/03-feature-visualization.md)
