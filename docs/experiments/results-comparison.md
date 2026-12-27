# Model comparison

## Offline verification run

The run used 240 procedurally drawn portraits of 24 fictional people. Fourteen people went into training, five into development, and five into test. The test set contained 40 query images and 10 distinct reference images. Each learned model trained for 40 epochs on CPU with seed 42. The epoch shown is the one selected by development mean reciprocal rank.

| Model | Selected epoch | Test Recall@1 | Test Recall@3 | Test MRR |
|---|---:|---:|---:|---:|
| HOG | — | 57.5% | 90.0% | 0.754 |
| Contrastive CNN | 11 | 97.5% | 100.0% | 0.988 |
| Denoising autoencoder | 2 | 30.0% | 60.0% | 0.517 |
| Variational autoencoder | 1 | 40.0% | 90.0% | 0.645 |
| Adversarial autoencoder | 2 | 50.0% | 75.0% | 0.662 |
| DCGAN | 36 | 35.0% | 65.0% | 0.550 |
| WGAN-GP | 8 | 22.5% | 67.5% | 0.487 |

The contrastive CNN led this run with a **40 percentage-point** Recall@1 improvement over HOG. The paired bootstrap interval was 15.0 to 67.5 points. Five test people and one seed support a workflow verification. Portrait accuracy and human resemblance quality remain unmeasured.

| Model | Reconstruction epoch | MAE ↓ | PSNR ↑ | Generation epoch | HOG MMD² ↓ |
|---|---:|---:|---:|---:|---:|
| Denoising autoencoder | 38 | 0.114 | 16.49 dB | — | — |
| Variational autoencoder | 39 | 0.131 | 15.55 dB | 40 | 3.941 |
| Adversarial autoencoder | 40 | 0.134 | 15.55 dB | 40 | 3.879 |
| DCGAN | — | — | — | 2 | 4.137 |
| WGAN-GP | — | — | — | 39 | 3.873 |

The denoising autoencoder had the lowest reconstruction error. WGAN-GP and the adversarial autoencoder had similar HOG MMD² values. The generated grids show limited facial structure, so these metrics offer a weak basis for choosing a generator. Each generation estimate uses 50 prior samples and 50 held-out drawn portraits. Development PSNR picks the reconstruction checkpoint and development HOG MMD² picks the generation checkpoint.

### Reproduce

From the repo root in `AIML`, use fresh output directories.

```bash
python -m src.celebmatch.lab fixture data/verification-source --people 24 --photos 10
python -m src.celebmatch.lab prepare data/verification-source data/verification-faces \
  --already-cropped --synthetic --gallery-size 2
python -m src.celebmatch.lab benchmark data/verification-faces runs/offline-verification-tasks \
  --epochs 40 --batch-size 32 --width 12 --dimension 48 --critic-steps 3 --threads 4 --device cpu
```

Manifest fingerprint `1c018f49109162049236b5c851c4644eec6b4048aa07b472bba7754f0a0d01df`. The [bundled summary](../../src/celebmatch/web/verification.json) contains the measured aggregate values. Set `CELEBMATCH_REPORT=runs/offline-verification-tasks/report.json` to see generated and reconstructed grids in the app.

## Real portraits

The [benchmark guide](../architecture/portrait-benchmark.md) documents datasets and the held-out portrait protocol. Follow it with a [blinded human resemblance study](10-human-evaluation.md) to compare matches for different people. The [historical classifier experiment](01-baseline-cnn.md) remains in the research record and measured closed-set validation accuracy on a different task.
