[CelebMatch](../README.md) · [Section index](README.md)

# Rebuild the recorded classifier

**Worked reconstruction.** This function follows the layers printed by `model.summary()` in [cell 21](../../celeb_lookalike.ipynb). It initializes fresh weights. Its named layers make later inspection easier. Use a scratch notebook after the [environment check](../deployment/local-environment.md).

```python
from tensorflow import keras
from tensorflow.keras import layers

def build_classifier(n_classes, *, gap=False, bn=False):
    inputs = keras.Input(shape=(224, 224, 3))
    x = layers.Rescaling(1 / 255.0)(inputs)
    for i, width in enumerate((32, 64, 128), 1):
        x = layers.Conv2D(width, 3, activation="relu", name=f"conv{i}")(x)
        x = layers.MaxPooling2D()(x)
        if bn and i == 1:
            x = layers.BatchNormalization()(x)
    x = layers.GlobalAveragePooling2D()(x) if gap else layers.Flatten()(x)
    x = layers.Dense(128, activation="relu", name="features")(x)
    x = layers.Dropout(0.5)(x)
    out = layers.Dense(n_classes, activation="softmax", dtype="float32")(x)
    model = keras.Model(inputs, out)
    model.compile(optimizer="adam", loss="sparse_categorical_crossentropy",
                  metrics=["accuracy"])
    return model

model = build_classifier(333)
assert model.count_params() == 11_211_917
```

Use `len(train_ds.class_names)` for real data. The assertion tests the historical shape only. Integer labels pair with sparse cross-entropy. Supplying logits would require changing both the last activation and loss configuration.

**Why an option for normalization?** The saved source calls an undefined namespace after pool 1. Choosing `bn=True` uses the intended Keras layer and creates a separate variant. Its moving statistics affect inference. Switching this on during the pooling comparison would change two things at once.

[Check every layer by hand](layer-by-layer.md) · [Keras Functional API](https://keras.io/guides/functional_api/)
