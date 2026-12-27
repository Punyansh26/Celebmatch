[CelebMatch](../README.md) · [Section index](README.md)

# 03 · Why accuracy and loss disagree

Accuracy counts correct winners. Cross-entropy measures the surprise of the correct class, $L=-\log p_y$. With two binary examples whose true label is 1, consider these hypothetical predictions.

| Model | True-class probabilities | Accuracy | Mean loss |
|---|---|---:|---:|
| A | 0.49, 0.49 | 0% | 0.713 |
| B | 0.51, 0.01 | 50% | 2.639 |

```python
import tensorflow as tf
for p in (tf.constant([.49, .49]), tf.constant([.51, .01])):
    print(tf.reduce_mean(tf.cast(p > .5, tf.float32)).numpy(),
          -tf.reduce_mean(tf.math.log(p)).numpy())
```

A tiny improvement flips the first decision, but the second error becomes extremely expensive. This explains a possible mechanism behind [epochs 11–15](../experiments/01-baseline-cnn.md). The logs alone cannot tell us which examples changed.

## How the model updates

Softmax converts logits $z$ into $p_i=e^{z_i}/\sum_j e^{z_j}$. With cross-entropy the derivative for logit $i$ is $p_i-y_i$ for a one-hot target. For a correct class with probability 0.2 the derivative is −0.8. Gradient descent therefore pushes its logit up. Backpropagation applies the chain rule through the dense and convolutional weights.

[Adam](https://arxiv.org/abs/1412.6980) tracks moving averages of gradients and squared gradients to adapt updates. Dropout perturbs activations during training. [Batch normalization](https://arxiv.org/abs/1502.03167) uses batch statistics during training and moving statistics for inference. Early stopping decides when to keep a previous solution.

**Experiment** · Save true-class probabilities for both epochs and sort by change in loss. Which images contribute most to the increase? Inspect labels and crops before attributing it to architecture.
