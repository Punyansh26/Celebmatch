# CelebMatch

CelebMatch is a local portrait-matching application and a reproducible comparison of face representations. The browser compares a query against a reference gallery and returns its top three distinct visual matches. The training pipeline builds each learned model from scratch in PyTorch.

## Open the portfolio

```bash
conda activate AIML
python -m src.celebmatch.showcase dist/portfolio
```

Open `dist/portfolio/index.html` in a browser or publish that directory to a static host. Visitors can choose a photo, adjust the face crop, and compare it against Eileen Collins and Grace Hopper. The browser computes HOG features locally, so the tester also works offline. The case study includes the match walkthrough, model diagrams, LFW and synthetic results, and vision lessons. [Presentation guide and résumé entry](docs/portfolio-demo.md)

## Run the studio

```bash
conda activate AIML
python -m pip install -r requirements.txt
python -m uvicorn src.celebmatch.app:app --host 127.0.0.1 --port 8000
```

Open the [portfolio](http://127.0.0.1:8000) or go to the [upload studio](http://127.0.0.1:8000/match). The studio starts with two credited demo portraits and a CPU HOG matcher. Upload a single-face JPEG, PNG or WebP up to 8 MB, or try the example. The sample query is also in the demo gallery, so its first result is a workflow check. Uploads are processed in memory. Cosine scores measure feature-vector proximity and have no probability calibration.

The portfolio shows the LFW and synthetic aggregate results. To display a full local experiment in the upload studio, point the app at it with `CELEBMATCH_REPORT=runs/my-run/report.json` before starting it. A report can show retrieval metrics, reconstructed portraits, and generated sample grids.

## Compare models

Use the existing `AIML` Conda environment. If PyTorch is absent, install the ML dependencies with `python -m pip install -r requirements-ml.txt`. Local training requires one directory per person. CelebA's separate identity annotation file is also supported. Dataset sources, permissions and experiment details are documented in the [benchmark guide](docs/architecture/portrait-benchmark.md).

```bash
python -m src.celebmatch.lab prepare data/portraits data/faces --gallery-size 2
python -m src.celebmatch.lab train data/faces runs/portrait-study --epochs 30 --device auto
python -m src.celebmatch.lab evaluate data/faces runs/portrait-study --split dev
python -m src.celebmatch.lab evaluate data/faces runs/portrait-study --split test
```

Train and evaluate in one command with `python -m src.celebmatch.lab benchmark data/faces runs/portrait-study --epochs 30`. Start each experiment in a new directory. To resume after an interruption, repeat the training command with its original settings and add `--resume`. `--max-people` and `--max-photos-per-person` create a smaller, seeded pilot when added to `prepare`. Training uses CUDA when available and runs on CPU otherwise.

| Model | Representation used for retrieval | Generative output |
|---|---|---|
| HOG | Local gradient histograms | — |
| Contrastive CNN | Supervised contrastive embedding of augmented photos | — |
| Denoising autoencoder | Deterministic bottleneck | Reconstruction |
| Variational autoencoder | Posterior mean with a KL-regularized training objective | Reconstruction and prior samples |
| Adversarial autoencoder | Bottleneck with adversarial Gaussian prior matching | Reconstruction and prior samples |
| DCGAN | Penultimate discriminator features | Samples from the generator |
| WGAN-GP | Penultimate Wasserstein critic features | Samples from the generator |

The benchmark uses separate people for training, development and test. The test checks same-person retrieval across photos as a repeatable proxy. Human-rated resemblance across different people is the product measure. [Measured results and limitations](docs/experiments/results-comparison.md)

## Serve a trained matcher

Build a gallery from photos you have permission to use. Each top-level directory under `data/references` becomes a display name, with optional multiple photographs in that directory. Use the checkpoint you select from development and the same cropper for preparation, indexing and serving.

```bash
export CELEBMATCH_CHECKPOINT=runs/portrait-study/metric/best.pt
python -m src.celebmatch.index data/references data/portrait-gallery.sqlite --photos-per-person 8
export CELEBMATCH_INDEX=data/portrait-gallery.sqlite
export CELEBMATCH_REPORT=runs/portrait-study/report.json
python -m uvicorn src.celebmatch.app:app --host 127.0.0.1 --port 8000
```

For landmark alignment, prepare the dataset with `--yunet models/face_detection_yunet_2023mar.onnx` and set `CELEBMATCH_YUNET` to that file before indexing and serving. The gallery records the encoder and cropper signature and rejects a mismatched checkpoint or model file. The existing SFace integration is also available with local `CELEBMATCH_YUNET` and `CELEBMATCH_SFACE` weights and no learned checkpoint. Checkpoints trained on drawn fixtures or supplied crops are for research and verification.

## Lessons and tests

Open [the vision lessons](http://127.0.0.1:8000/lessons/) from the portfolio. The standalone export includes them under `lessons/`.

```bash
python -m pip install httpx
python -m unittest discover -s tests -v
```

The example portraits are Eileen Collins from the scikit-image astronaut sample and Grace Hopper from Matplotlib's U.S. Navy portrait. [NASA Great Images](https://flic.kr/p/r9qvLn)
