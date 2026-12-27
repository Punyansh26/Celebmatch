[CelebMatch](../README.md) · [Section index](README.md)

# 05 · Borrow features, then test what they buy

A pretrained backbone has already learned transformations of natural images. A linear head tests whether those existing features separate the labels. Fine-tuning asks whether small updates can adapt them to faces.

**Proposed example** · This cell requests ImageNet weights on the first use. Run only in a prepared training session. For Keras EfficientNetB0 feed RGB floats in [0,255] because the network includes its own input rescaling.

```python
from tensorflow import keras
base = keras.applications.EfficientNetB0(
    include_top=False, weights="imagenet", input_shape=(224, 224, 3))
base.trainable = False
x = keras.Input((224, 224, 3))
v = keras.layers.GlobalAveragePooling2D()(base(x, training=False))
y = keras.layers.Dense(333, activation="softmax", dtype="float32")(v)
probe = keras.Model(x, y)
probe.compile(optimizer="adam", loss="sparse_categorical_crossentropy",
              metrics=["accuracy"])
```

For the recorded 333 labels a 1,280-dimensional feature needs $(1280+1)\times333=426{,}573$ head parameters. Replace 333 with the actual class count. Train the head before unfreezing the last block. Recompile with a low learning rate after changing trainability. Keep batch normalization in inference mode.

**Check yourself** · Can we attribute an improvement to pretraining if the backbone also changed? Only a same-backbone random-weight control isolates that factor. Record whether that control was affordable.

[Fine-tuning experiment](../experiments/04-transfer-learning.md) · [Keras transfer guide](https://keras.io/guides/transfer_learning/) · [EfficientNet input contract](https://keras.io/api/applications/efficientnet/)
