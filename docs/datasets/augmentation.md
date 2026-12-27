[CelebMatch](../README.md) · [Section index](README.md)

# Which changes should preserve a prediction?

In classification, a mild brightness change should usually preserve the label. In a photo-dependent comparison, lighting or expression may legitimately change the nearest reference. Treat invariance as a hypothesis.

```python
from tensorflow import keras
augment = keras.Sequential([
    keras.layers.RandomFlip("horizontal", seed=11),
    keras.layers.RandomRotation(0.02, fill_mode="reflect", seed=12),
    keras.layers.RandomContrast(0.1, seed=13),
])
```

A rotation factor of 0.02 corresponds to about 7.2 degrees in either direction. Preview a fixed panel before accepting it. Watch for mirrored letters, doubled edges from reflection padding or clipped hair. Compare a flip-only run, then add rotation, then contrast. Use identical splits, initialization seeds and epoch budgets.

Apply random transformations after deterministic caching and splitting. Set `training=False` for validation, retrieval and display. If caching after augmentation, each epoch can repeat the same transformed samples. For robustness testing, save a separate fixed perturbation set labeled by severity.

**Decision** · Keep an augmentation when it improves held-out validation behavior without hiding failures on the original images. Report clean and altered performance separately. [TensorFlow augmentation tutorial](https://www.tensorflow.org/tutorials/images/data_augmentation)
