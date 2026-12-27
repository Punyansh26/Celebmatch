[CelebMatch](../README.md) · [Section index](README.md)

# 02 · Slide a filter across an edge

Consider a small patch with a bright right edge. Multiply corresponding entries and sum them. The usual deep-learning operation is cross-correlation, conventionally called convolution.

![Filter with three rows of minus one, zero, one. A rising edge scores 9, a falling edge scores minus 9 and is clipped to zero.](../assets/edge-response.svg)

Multiply **element by element**. On the top row, the contribution is $0(-1)+1(0)+3(1)=3$. Three identical rows give 9. Predict the second patch before running the cell.

```python
import tensorflow as tf
x = tf.reshape(tf.constant([0., 1., 3.] * 3), (1, 3, 3, 1))
k = tf.reshape(tf.constant([-1., 0., 1.] * 3), (3, 3, 1, 1))
for patch in (x, tf.reverse(x, [2])):
    y = tf.nn.conv2d(patch, k, strides=1, padding="VALID")
    print(float(y[0, 0, 0, 0]), float(tf.nn.relu(y)[0, 0, 0, 0]))
```

Reversing the patch gives −9. ReLU clips it to zero. A second filter of the opposite sign can capture that orientation. During training, gradients adjust the kernel values. We do not have to specify an eyebrow detector.

An edge of length $n$ with kernel $k$, padding $p$, stride $s$ and dilation one yields $\lfloor(n+2p-k)/s\rfloor+1$ positions. With $109,2,0,2$ the output is 54. Max pooling keeps the strongest activation in each window and sacrifices precise location.

**Try it** · Shift the vertical edge by one pixel and compare overlapping activations before and after pooling. Can you recover the exact location from the maximum? [Trace the CNN](../architecture/layer-by-layer.md) · [Stanford CS231n](https://cs231n.github.io/convolutional-networks/)
