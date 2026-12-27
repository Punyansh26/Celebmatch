[CelebMatch](../README.md) · [Section index](README.md)

# Spend the first epoch on debugging

**General control** · Preserve a fixed validation partition. Use the same image list, resolution, optimizer settings and epoch ceiling for paired comparisons. Set the [random seed](https://www.tensorflow.org/api_docs/python/tf/keras/utils/set_random_seed) before model construction. Document nondeterministic operations.

1. **Inspect labels.** Display five examples from several classes. Decode their integer labels using the saved mapping. Look for group photos and filenames accidentally rendered in the image.
2. **Check a forward pass.** For the classifier, expect one probability vector per image, finite values and row sums close to one. Uniform predictions across 333 classes would yield loss $\log(333)\approx5.81$.
3. **Fit a tiny subset.** Use 16 inspected examples spanning several classes with augmentation off. Try to memorize them. If loss stays flat, check learning rate, trainable variables, input range and label indexing. Discard these debug weights.
4. **Run the control.** For the historical-style comparison use Adam at 0.001 and a fixed 10-epoch first phase. For prospective variants compare under the [same callback rules](../experiments/02-improved-cnn.md).
5. **Inspect failures.** Record per-class counts and wrong predictions. A rare class may have too little independent validation data for a stable estimate.

Change one factor per run. A new encoder, a cleaner dataset and a new evaluation protocol together answer only whether the combined process changed. [Run journal](experiment-tracking.md)
