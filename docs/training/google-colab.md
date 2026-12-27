[CelebMatch](../README.md) · [Section index](README.md)

# A Colab session you can restart

**Proposed workflow** · Use an approved project account and an authorized working copy of the notebook. Keep the original notebook as evidence. Choose a GPU in the runtime settings when available. The saved notebook metadata mentions a T4. The [Colab FAQ](https://research.google.com/colaboratory/faq.html) explains why a specific accelerator or duration cannot be assumed.

## First cells

Inspect the hosted environment before installing anything. A hosted kernel has its own packages and filesystem. Local `conda activate AIML` affects only your machine.

```python
import sys
import tensorflow as tf
print(sys.version, tf.__version__)
gpus = tf.config.list_physical_devices("GPU")
print(gpus)
for device in gpus:
    print(tf.config.experimental.get_device_details(device))
tf.keras.utils.set_random_seed(42)
```

If imports needed by the experiment are missing, use a separate setup cell with `%pip install` for the recorded compatible packages. Restart the runtime when required, then rerun imports. Keep credentials in Colab Secrets. Never paste tokens into cells or output logs.

## Run order

1. Verify the release and [split manifest](../datasets/quality-and-cleaning.md). Stage only the required data on runtime storage. Confirm enough space before extraction.
2. Display a few decoded inputs and labels. Run one forward pass, one optimizer update and a small overfit test on a disposable model.
3. Rebuild from the intended initial state. Save configuration and verify an actual [round trip](checkpointing.md) to approved persistent storage.
4. Train in bounded segments. After each one inspect metrics and save logs. Download a verified copy of the selected model, class mapping and configuration before ending the session.
5. On reconnect inspect files and completed epochs first. A resumed browser tab does not prove runtime memory survived.

If no GPU is offered, use the session for shape tests and small CPU comparisons. Record timing only for the actual hardware used.
