# Portrait matching and model benchmark

## Dataset selection

**Labeled Faces in the Wild** is the first candidate for a named-portrait research run because its images are already grouped by person. It has 13,233 images and a skewed number of photos per person. Use a pilot with multiple distinct captures per identity. Check the intended use of source images independently before using any in a distributed gallery. The project split and metrics differ from the official LFW verification protocol. [LFW paper](https://people.cs.umass.edu/~elm/papers/lfw.pdf) · [LFW Kaggle archive](https://www.kaggle.com/datasets/jessicali9530/lfw-dataset)

**CelebA** is the larger modeling option with 202,599 images and 10,177 identities. Its terms restrict use to non-commercial research and limit redistribution. The creators release identity annotations on request. Use the official image archive and `identity_CelebA.txt` under an approved account. A local reference gallery can use independently licensed, labeled portraits. [CelebA project and agreement](https://mmlab.ie.cuhk.edu.hk/projects/CelebA.html)

The repo's account rules apply to downloads. Keep source images, checkpoints, generated comparisons containing source images, gallery files, and experiment outputs under ignored local directories.

### Input examples

For LFW, pass the extracted directory that contains one folder per person.

```bash
python -m src.celebmatch.lab prepare data/lfw/lfw-deepfunneled data/lfw-pilot \
  --gallery-size 2 --max-people 200 --max-photos-per-person 12 --seed 42
```

For CelebA, pass the directory that directly contains the JPEGs and the whitespace-delimited identity file.

```bash
python -m src.celebmatch.lab prepare data/celeba/img_align_celeba data/celeba-pilot \
  --identity-file data/celeba/identity_CelebA.txt --gallery-size 2 \
  --max-people 500 --max-photos-per-person 16 --seed 42
```

Default preprocessing detects exactly one face with the bundled LBP detector. Use a compatible local YuNet ONNX file to align from five landmarks. `--already-cropped` accepts supplied crops for offline research. A serving checkpoint must record the detector used at query time.

The builder hashes prepared face pixels and compares perceptual hashes within each identity. It records unreadable images, detection failures, and duplicate skips without editing source files. It raises an error on identical crops assigned to different identities. Photo directories need to describe the actual person and should be checked for near duplicates across names, repeated crops from the same shoot, and mislabels before freezing a benchmark.

## Protocol

1. Fix the dataset, cropper, duplicate threshold, and gallery photos before running experiments. People are disjoint across the training, development and test splits. Eligible held-out people need at least one query in addition to the fixed number of gallery photos. The rest go into training.
2. Train separately with identical data and a recorded seed. Select the retrieval checkpoint by development mean reciprocal rank, then recall at one, then earliest epoch. Select separate reconstruction and generation checkpoints by development PSNR and HOG MMD², respectively. Review `history.json` to diagnose instability. Use `evaluate --split dev` during model development.
3. Freeze the design before opening the test results. Rerun at multiple training seeds with the same manifest for a production decision. Identify each run by the manifest fingerprint, cropper, model, seed and hardware.
4. Serve the selected representation with a separate gallery of permissioned portraits. Index and query with the same checkpoint and cropper. Evaluate actual visual resemblance with a blinded, participant-disjoint panel. [Human evaluation plan](../experiments/10-human-evaluation.md)

## Metrics

| Task | Measurement |
|---|---|
| Retrieval | Mean per-person recall at one and three, mean reciprocal rank, embedding coverage, and per-person bootstrap intervals for recall and the paired difference from HOG. Ranking retains the best photo per person. |
| Reconstruction | Pixel MAE and PSNR on held-out images with a common RGB scale. Input and reconstruction pairs use checkpoints selected on development PSNR. |
| Generation | Unbiased polynomial MMD squared between unit-normalized HOG descriptors of prior samples and held-out crops, plus mean nearest training HOG cosine. Fixed-seed sample grids support visual inspection. HOG measures gradients and has limited sensitivity to high-level realism or fine-grained memorization. |

The retrieval report includes per-query ranks and encoding time per photo. The timer starts after loading prepared crops and includes image conversion, model inference, and moving features back to CPU. It excludes detection, gallery search, upload and browser time. The benchmark conditions on images admitted by preprocessing. The manifest logs skipped inputs separately.

The workbench receives aggregate metrics from the report and serves local sample grids. Per-query identities and filenames stay in the local experiment files.
