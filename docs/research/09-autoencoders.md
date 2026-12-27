[CelebMatch](../README.md) · [Section index](README.md)

# 09 · What survives a bottleneck?

An encoder compresses the input and a decoder reconstructs it. A 64×64 RGB crop contains 12,288 scalar values. A 128-value code reduces the scalar count by 96×. This ignores the decoder and numeric precision, so it is not a file compression ratio.

```text
64×64×3 → 32×32×16 → 16×16×32 → 128 numbers → 16×16×32 → 64×64×3
```

```python
from tensorflow import keras
from tensorflow.keras import layers as L
x = keras.Input((64, 64, 3))
h = L.Conv2D(16, 3, 2, padding="same", activation="relu")(x)
h = L.Conv2D(32, 3, 2, padding="same", activation="relu")(h)
z = L.Dense(128, name="code")(L.Flatten()(h))
h = L.Reshape((16, 16, 32))(L.Dense(8192, activation="relu")(z))
h = L.Conv2DTranspose(16, 4, 2, padding="same", activation="relu")(h)
out = L.Conv2DTranspose(3, 4, 2, padding="same", activation="sigmoid")(h)
ae = keras.Model(x, out)
ae.compile(optimizer="adam", loss="mse")
```

Use scaled [0,1] images as both inputs and targets. For a denoising variant, corrupt only the input. Under squared error, the best output for two equally likely pixel values 0 and 1 is 0.5. Averaging uncertain details can explain smooth-looking outputs.

**Question** · Does lower pixel error improve human resemblance retrieval? Compare the code's neighbors with those of the CNN on the same queries. [Autoencoder experiment](../experiments/07-autoencoder.md) · [Keras explanation](https://blog.keras.io/building-autoencoders-in-keras.html) · [Denoising example](https://keras.io/examples/vision/autoencoder/)
