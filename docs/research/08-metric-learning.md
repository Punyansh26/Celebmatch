[CelebMatch](../README.md) · [Section index](README.md)

# 08 · Which neighbor should move closer?

A Siamese model applies the same encoder to multiple inputs. Triplet loss compares an anchor $a$, a desired neighbor $p$ and an alternative $n$. With squared distances and margin $m$ the loss is

$$
L=\max(0, d^2(a,p)-d^2(a,n)+m).
$$

For distances squared of 0.30 and 0.42 with margin 0.20, the loss is 0.08. If the alternative moves to 0.60 the constraint is satisfied and the loss becomes zero.

```python
import tensorflow as tf
def triplet(a, p, n, margin=.2):
    pos = tf.reduce_sum(tf.square(a - p), axis=-1)
    neg = tf.reduce_sum(tf.square(a - n), axis=-1)
    return tf.nn.relu(pos - neg + margin)

a = tf.constant([[0., 0.]])
print(triplet(a, tf.constant([[.5, 0.]]), tf.constant([[.6, 0.]])))
```

This second example gives 0.09. Easy triplets have zero gradient. Extremely hard ones may be mislabeled or genuinely ambiguous. Inspect a sample before mining only the hardest.

**Why labels matter** · Identity training might pull together the same celebrity across decades. Human resemblance training might favor someone else with a similar expression. For an odd-one-out judgment, the other two form the preferred pair. Preserve rater disagreement and keep all permutations of a triplet in one split.

[Keras triplet implementation](https://keras.io/examples/vision/siamese_network/) · [Human judgments](13-human-perceived-resemblance.md)
