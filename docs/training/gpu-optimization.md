[CelebMatch](../README.md) · [Section index](README.md)

# Make the next GPU minute useful

Begin with a representative 224×224 batch. Log the GPU model, image size, precision, batch size and whether input decoding is included. Warm up ten steps, then time 50 completed steps. At batch 32 in 20 seconds that would be $50\times32/20=80$ images per second. This is an example, not a measured CelebMatch speed.

| Symptom | Controlled change | What to compare |
|---|---|---|
| Device waits for files | Stage data locally, parallelize deterministic mapping, prefetch | Real versus synthetic input throughput |
| Out of memory | Halve the batch, then inspect feature sizes | Peak memory and step time |
| Large dense optimizer state | Compare the pooling head | Parameter memory and validation loss |
| Compute dominates | Benchmark mixed precision on compatible hardware | Images/s, finite gradients and validation metrics |

With float32, the recorded weights alone need roughly 42.77 MiB. Adam also keeps moment estimates, and gradients and activations consume additional memory. The first convolution alone produces $32\times222^2\times32$ values, roughly 193 MiB in float32.

**Optional GPU run** · Apply `tf.keras.mixed_precision.set_global_policy("mixed_float16")` before constructing a new model. Keep final probabilities in float32 and use a compatible optimizer with loss scaling. Rebuild under `"float32"` for the control. Compare after warmup. Do not assume a speedup on CPU or every GPU.

[Mixed precision guide](https://www.tensorflow.org/guide/mixed_precision) · [Input pipeline](dataset-loading.md)
