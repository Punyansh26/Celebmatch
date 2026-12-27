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

The contrastive CNN led this run with a **40 percentage-point** Recall@1 improvement over HOG. The paired bootstrap interval was 15.0 to 67.5 points. Five test people and one seed support a workflow verification. The separate LFW pilot below evaluates real portraits. Human resemblance remains unmeasured.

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

## LFW real-portrait pilot

A seeded selection of 120 LFW identities produced usable crops for 119 people. The LBP detector and duplicate checks admitted 491 photos. There were 71 training people, 24 development people, and 24 test people. The test used 64 queries and 48 references, with two references per test identity. This is the project's separate-person retrieval protocol. [LFW dataset and original protocol](https://people.cs.umass.edu/~elm/papers/lfw.pdf)

| Model | Retrieval epoch | Recall@1 | Recall@3 | MRR |
|---|---:|---:|---:|---:|
| HOG | — | 42.7% | 70.8% | 0.585 |
| Contrastive CNN | 14 | 51.4% | 73.3% | 0.642 |
| Denoising autoencoder | 20 | 24.7% | 42.0% | 0.393 |
| Variational autoencoder | 15 | 15.3% | 36.5% | 0.318 |
| Adversarial autoencoder | 1 | 20.8% | 30.6% | 0.324 |
| DCGAN | 10 | 4.9% | 12.5% | 0.186 |
| WGAN-GP | 3 | 6.9% | 18.4% | 0.211 |

The contrastive CNN led HOG by **8.7 percentage points**, with a paired 95% bootstrap interval of **−4.5 to +22.9 points**. The interval includes zero. The benchmark averaged over people and conditioned on accepted crops. Preparation skipped 136 photos, so detector coverage also matters when interpreting these estimates.

| Model | Reconstruction MAE ↓ | PSNR ↑ | Generation HOG MMD² ↓ |
|---|---:|---:|---:|
| Denoising autoencoder | 0.129 | 15.53 dB | — |
| Variational autoencoder | 0.136 | 15.16 dB | 1.579 |
| Adversarial autoencoder | 0.146 | 14.55 dB | 1.841 |
| DCGAN | — | — | 2.080 |
| WGAN-GP | — | — | 1.759 |

The denoising autoencoder led image reconstruction. The VAE had the lowest gradient-distribution distance in generation. These metrics measure different properties from same-person retrieval. The local experiment holds the real-image grids, source filenames, and per-query ranks. The public portfolio contains aggregate metrics and synthetic sample grids. [Published aggregate report](../../src/celebmatch/web/portfolio/lfw.json)

### Reproduce the pilot

Use the extracted LFW image directory containing named subdirectories. The exact path below is the structure of the Kaggle archive used for this run. [LFW archive](https://www.kaggle.com/datasets/jessicali9530/lfw-dataset)

```bash
python -m src.celebmatch.lab prepare data/lfw/lfw-deepfunneled/lfw-deepfunneled data/lfw-portfolio-faces \
  --gallery-size 2 --max-people 120 --max-photos-per-person 8 --seed 42
python -m src.celebmatch.lab benchmark data/lfw-portfolio-faces runs/lfw-portfolio \
  --epochs 20 --batch-size 48 --width 12 --dimension 48 --threads 4 --device cpu
```

Manifest fingerprint `171858928fdd8b3eed3d0a1c8e23d60aca77ecbe0db6b476e791534239282cfc`. The [benchmark guide](../architecture/portrait-benchmark.md) documents dataset use and the [human evaluation plan](10-human-evaluation.md) defines the separate test of perceived resemblance.
