[CelebMatch](../README.md) · [Section index](README.md)

# Turn a classifier into a feature probe

**Proposed exercise** · Start with a trained instance of the [named model](cnn-from-scratch.md). Inspect the last convolution for spatial evidence and the 128-unit dense output for retrieval. The saved notebook has no reusable trained-weight file and uses different automatic layer names.

```python
import tensorflow as tf
from tensorflow import keras

probe = keras.Model(model.inputs, [model.get_layer("conv3").output,
                                  model.get_layer("features").output])
images, labels = next(iter(val_ds))
maps, features = probe(images, training=False)
tf.debugging.assert_all_finite(features, "Invalid features")
tf.debugging.assert_positive(tf.norm(features, axis=1))
unit = tf.math.l2_normalize(features, axis=1)
print(maps.shape, unit.shape)
```

For a batch of 32 expect `(32, 52, 52, 128)` and `(32, 128)`. The former preserves positions. The latter summarizes the whole photo. Use inference mode so dropout and any batch normalization behave consistently.

**Probe the representation.** Compare the cosine score for an image with itself, a slightly darker version and an unrelated image. The first should be near one for a valid unit vector. Record the other two before interpreting them. A high background-only score would motivate a controlled crop experiment.

Freeze the encoder, preprocessing recipe and class order when building a gallery. Store the original feature dimension and model version with the index. Equal vector length alone does not establish compatibility. [Try the ranking exercise](embedding-pipeline.md).
