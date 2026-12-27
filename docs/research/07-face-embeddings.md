[CelebMatch](../README.md) · [Section index](README.md)

# 07 · An image becomes a point

Think of an embedding as coordinates learned for a task. Softmax coordinates summarize competition among known labels. A feature vector before the head can be compared with new images, even when those people have no output unit.

For vectors $a=(3,4)$ and $b=(4,3)$ the dot product is 24. Both lengths are 5, so cosine similarity is $24/25=0.96$. For unit vectors, squared Euclidean distance is $2-2\cos\theta=0.08$. The two measures therefore give equivalent orderings after normalization.

```python
import tensorflow as tf
u, v = tf.unstack(tf.math.l2_normalize([[3., 4.], [4., 3.]], axis=1))
print(tf.reduce_sum(u * v).numpy(), tf.reduce_sum((u - v)**2).numpy())
```

[FaceNet](https://arxiv.org/abs/1503.03832) learns a geometry using triplets. [ArcFace](https://arxiv.org/abs/1801.07698) makes identity classes more separable with an angular margin. Both make useful comparison baselines. Neither training target determines whether two different people look alike to an observer.

**Try it** · Double vector $b$. Raw dot product doubles but cosine stays fixed. Why reject an all-zero vector? It has no direction. Compare [CNN features](../architecture/feature-extraction.md) and [reference ranking](../architecture/embedding-pipeline.md) under identical queries.
