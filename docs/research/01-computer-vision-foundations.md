[CelebMatch](../README.md) · [Section index](README.md)

# 01 · A photograph becomes a tensor

An RGB image is three overlapping grids of light intensities. A tensor shaped `(32, 224, 224, 3)` holds 32 images, with channels last. One photo contains 150,528 numbers. A float32 batch occupies $32\times224\times224\times3\times4=19{,}267{,}584$ bytes before model activations.

## A color sanity check

```python
import tensorflow as tf
pixel = tf.constant([[[[255, 128, 0]]]], dtype=tf.uint8)
scaled = tf.keras.layers.Rescaling(1 / 255)(pixel)
print(scaled.numpy().round(3))       # orange, [1.000, 0.502, 0.000]
print(tf.reverse(pixel, [-1]))       # what an RGB/BGR swap would do
```

OpenCV commonly decodes color in BGR order. Passing those numbers unchanged to an RGB classifier turns orange toward blue. The notebook already has a rescaling layer. Feeding it floats in [0,1] would shrink a white channel from 1 to about 0.00392.

## An experiment with geometry

Draw a circle on a 400×200 image. Direct resizing to 224×224 multiplies horizontal lengths by 0.56 and vertical lengths by 1.12. A face can stretch the same way. Compare direct resize, centered crop and aspect-preserving padding. Keep a grid of the same inputs so differences remain visible.

**Check yourself** · Which version preserves geometry but can introduce a border shortcut? Padding. A border correlated with a dataset source could become a clue to the label.

[TensorFlow image loader](https://www.tensorflow.org/api_docs/python/tf/keras/preprocessing/image_dataset_from_directory) · [Preprocessing exercise](../datasets/preprocessing.md)
