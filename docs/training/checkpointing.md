[CelebMatch](../README.md) · [Section index](README.md)

# Recover the run and select the model separately

A power loss requires the latest complete training state. Model selection requires the best validation result. They may differ by many epochs, as in the [recorded classifier](../experiments/01-baseline-cnn.md).

The following example assumes `run_dir` is a fresh `pathlib.Path` on approved persistent storage, with a compiled classifier, datasets and a verified write path. Use a distinct run directory for each configuration.

```python
from tensorflow import keras
run_dir.mkdir(parents=True, exist_ok=False)
callbacks = [
    keras.callbacks.ModelCheckpoint(str(run_dir / "best.keras"),
        monitor="val_loss", mode="min", save_best_only=True),
    keras.callbacks.CSVLogger(str(run_dir / "epochs.csv"), append=True),
    keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=.5,
                                      patience=2, min_lr=1e-6),
    keras.callbacks.EarlyStopping(monitor="val_loss", patience=4,
                                  restore_best_weights=True),
    keras.callbacks.ModelCheckpoint(str(run_dir / "epoch-{epoch:03d}.keras")),
]
history = model.fit(train_ds, validation_data=val_ds, epochs=25,
                    callbacks=callbacks)
```

This shows a **new single-phase schedule**. The historical run enabled adaptive callbacks only in its second phase. Keep the comparison protocol consistent. Per-epoch files can consume substantial space. Retain verified recent recovery copies and the selected checkpoint within a stated storage budget.

## Recovery rehearsal

Before a long run, train for one epoch and reload the trusted full-model file via `keras.models.load_model`. Compare predictions on the same saved validation batch with `numpy.testing.assert_allclose` using tolerances appropriate to the precision. Check optimizer iteration count, input shape and class mapping.

After interruption, inspect the latest readable checkpoint, CSV and recorded learning rate. Resume from its completed epoch count via `initial_epoch` and an absolute `epochs` ceiling. Use a fresh segment directory. Preserve the prior best file, compare segment minima and note reset callback patience and shuffle state. A full model alone cannot guarantee an identical random sequence or callback history.

[Keras ModelCheckpoint](https://keras.io/api/callbacks/model_checkpoint/) · [BackupAndRestore for interrupted fits](https://keras.io/api/callbacks/backup_and_restore/)
