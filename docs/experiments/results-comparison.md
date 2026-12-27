# Model comparison

## Offline verification run

The run used 240 procedurally drawn portraits of 24 fictional people. Fourteen people went into training, five into development, and five into test. The test set contained 40 query images and 10 distinct reference images. Each learned model trained for eight epochs on CPU with seed 42. The epoch shown is the one selected by development mean reciprocal rank.

| Model | Selected epoch | Test Recall@1 | Test Recall@3 | Test MRR |
|---|---:|---:|---:|---:|
| HOG | — | 57.5% | 90.0% | 0.754 |
| Contrastive CNN | 8 | 95.0% | 100.0% | 0.975 |
| Denoising autoencoder | 2 | 32.5% | 65.0% | 0.540 |
| Variational autoencoder | 2 | 45.0% | 90.0% | 0.671 |
| Adversarial autoencoder | 1 | 40.0% | 82.5% | 0.617 |
| DCGAN | 4 | 32.5% | 65.0% | 0.548 |
| WGAN-GP | 1 | 30.0% | 72.5% | 0.551 |

The contrastive CNN led this run with a **37.5 percentage-point** Recall@1 improvement over HOG. The paired bootstrap interval was 10.0 to 67.5 points. Five test people and one seed support a workflow verification. Portrait accuracy and human resemblance quality remain unmeasured.

| Model | Reconstruction MAE ↓ | Reconstruction PSNR ↑ | Generation HOG MMD² ↓ |
|---|---:|---:|---:|
| Denoising autoencoder | 0.180 | 13.40 dB | — |
| Variational autoencoder | 0.164 | 14.00 dB | 4.105 |
| Adversarial autoencoder | 0.179 | 13.45 dB | 4.396 |
| DCGAN | — | — | 4.357 |
| WGAN-GP | — | — | 4.404 |

The VAE had the lowest reconstruction error and the smallest gradient-distribution discrepancy in this fixture. Generation estimates compare 50 prior samples per model with 50 held-out drawn portraits at the selected retrieval checkpoint. Visual sample grids and full metrics are available in the local run directory.

### Reproduce

From the repo root in `AIML`, use fresh output directories.

```bash
python -m src.celebmatch.lab fixture data/verification-source --people 24 --photos 10
python -m src.celebmatch.lab prepare data/verification-source data/verification-faces \
  --already-cropped --synthetic --gallery-size 2
python -m src.celebmatch.lab benchmark data/verification-faces runs/offline-verification \
  --epochs 8 --batch-size 32 --width 12 --dimension 48 --critic-steps 3 --threads 4 --device cpu
```

Manifest fingerprint `1c018f49109162049236b5c851c4644eec6b4048aa07b472bba7754f0a0d01df`. The [bundled summary](../../src/celebmatch/web/verification.json) contains the measured aggregate values. Set `CELEBMATCH_REPORT=runs/offline-verification/report.json` to see generated and reconstructed grids in the app.

## Real portraits

The [benchmark guide](../architecture/portrait-benchmark.md) documents datasets and the held-out portrait protocol. Follow it with a [blinded human resemblance study](10-human-evaluation.md) to compare matches for different people. The [historical classifier experiment](01-baseline-cnn.md) remains in the research record and measured closed-set validation accuracy on a different task.
