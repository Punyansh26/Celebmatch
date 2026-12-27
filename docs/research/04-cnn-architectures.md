[CelebMatch](../README.md) · [Section index](README.md)

# 04 · Depth, shortcuts and the cost of a classifier

With one stride and no pooling between them, two 3×3 convolutions cover a 5×5 neighborhood. For the same channel width $C$, ignoring biases, they use $18C^2$ weights versus $25C^2$ for a single 5×5. They also allow an extra nonlinearity. This is one design idea behind [VGG](https://arxiv.org/abs/1409.1556).

[ResNet](https://arxiv.org/abs/1512.03385) learns a correction $F(x)$ to a shortcut $x$. When $F(x)=0$, the sum returns the input. A gradient can travel along the shortcut. Branches need matching shapes, so changing resolution or width may require a projection.

```python
from tensorflow.keras import Input, Model, layers
x = Input((26, 26, 128))
h = layers.Conv2D(128, 3, padding="same", activation="relu")(x)
h = layers.Conv2D(128, 3, padding="same")(h)
block = Model(x, layers.Add()([x, h]))
print(block.output_shape)
```

[EfficientNet](https://arxiv.org/abs/1905.11946) studies coordinated growth in depth, width and image resolution. Doubling both spatial dimensions alone roughly quadruples convolution work at fixed channels. Comparing architectures at different resolutions can therefore obscure the cost of the design.

**CelebMatch test** · First try [global average pooling](../experiments/02-improved-cnn.md) in the existing network. Later compare a frozen EfficientNetB0 and ResNet50 at matched 224×224 resolution with each model's required input transformation. Which model can meet the target within one session? Measure elapsed time as well as parameters.
