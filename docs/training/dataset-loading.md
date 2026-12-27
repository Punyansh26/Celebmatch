[CelebMatch](../README.md) · [Section index](README.md)

# Build batches that you can inspect

**Historical-style loader** · Use a reviewed working directory called `clean_dir`, containing one directory per class. This reproduces the split recipe only. For the improved group-aware split, load separate manifest-approved directories with the same explicit class order and no additional random split.

```python
import tensorflow as tf
train, val = tf.keras.utils.image_dataset_from_directory(
    clean_dir, validation_split=.2, subset="both", seed=42,
    image_size=(224, 224), color_mode="rgb", batch_size=32)
names = list(train.class_names)
assert names == list(val.class_names)
images, labels = next(iter(train))
print(images.shape, images.dtype, tf.reduce_min(images), tf.reduce_max(images))
print([names[i] for i in labels[:5].numpy()])
tf.debugging.assert_shapes([(images, (None, 224, 224, 3)), (labels, (None,))])
train_ds = train.prefetch(tf.data.AUTOTUNE)
val_ds = val.prefetch(tf.data.AUTOTUNE)
```

Capture filenames and labels together before any shuffling when exporting per-image predictions. Iterating a shuffled dataset twice can silently scramble pairings. For evaluation from a separate validation directory, use `shuffle=False` and pass `class_names=names`.

**Memory check** · Decoding the historical training split to float32 all at once would take about 16.1 GiB. Cache only after measuring memory. When constructing a custom pipeline, decode and resize deterministically, optionally cache, shuffle training examples, augment, batch and prefetch. Change cache paths when the manifest or preprocessing changes.

[Loader reference](https://www.tensorflow.org/api_docs/python/tf/keras/preprocessing/image_dataset_from_directory) · [tf.data performance](https://www.tensorflow.org/guide/data_performance)
