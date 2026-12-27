# CelebMatch

CelebMatch is an interactive computer vision case study. Follow a photo from pixels to a ranked gallery, try a convolution filter, compare CNN parameter counts, and explore why the original training run restored epoch 11. The site uses the notebook’s saved training metrics and labels synthetic exercises separately.

## Build the portfolio site

```bash
conda activate AIML
python -m src.celebmatch.showcase
python -m http.server 8000 --bind 127.0.0.1 --directory dist
```

Preview the exported site at [localhost:8000](http://127.0.0.1:8000). Publish the contents of `dist/` as a static site to get a link for a résumé or portfolio. The export works under a project subpath and needs only a browser after hosting. Visitors can use every lesson without an account, dataset, or photo upload. [Showcase deployment plan](docs/deployment/interactive-showcase.md)

## Run locally

From the repository root, use the existing `AIML` Conda environment.

```bash
conda activate AIML
python -m pip install -r requirements.txt
python -m uvicorn src.celebmatch.app:app --host 127.0.0.1 --port 8000
```

Open the [lessons](http://127.0.0.1:8000) or go to the [photo lab](http://127.0.0.1:8000/match). Choose or drop a photo with one visible face, or select **Try an example**. The demo compares against two bundled portraits and uses a simple gradient-based descriptor. The example photo also appears in the demo gallery, so it serves as a check that the matching flow works.

Photo results can change with the angle, expression, lighting, or hairstyle. The app accepts single-frame JPEG, PNG, and WebP files up to 8 MB and 24 million decoded pixels. Matching runs in the local Python process and the app does not write uploads to disk. The browser keeps the current photo preview until you clear it, change it, or leave the page.

## Use your own reference gallery

Place photos you have permission to use in `data/references/`, with one directory per person. The directory name becomes the display name. Use several clear photos per person where possible.

```text
data/references/
  Person A/
    portrait-01.jpg
    portrait-02.jpg
  Person B/
    portrait-01.png
```

```bash
python -m src.celebmatch.index data/references data/gallery.sqlite --photos-per-person 8
CELEBMATCH_INDEX=data/gallery.sqlite python -m uvicorn src.celebmatch.app:app --host 127.0.0.1 --port 8000
```

The builder walks filenames in order and indexes up to the requested number of usable photos per person. It reports unreadable photos and photos without exactly one detected face. It stores a face vector and a cropped preview per reference. Restart the app after rebuilding the index.

By default, the app uses an LBP face detector and HOG descriptors. For landmark alignment and learned face embeddings, provide local copies of compatible OpenCV YuNet and SFace ONNX weights. Set both variables before building the index, and use the same weights when starting the app.

```bash
export CELEBMATCH_YUNET=models/face_detection_yunet_2023mar.onnx
export CELEBMATCH_SFACE=models/face_recognition_sface_2021dec.onnx
```

CelebMatch ranks up to three distinct people by their best reference photo. Each displayed score is cosine similarity on a scale from −1 to 1. It describes the comparison between two feature vectors and has no probability calibration. See the [embedding pipeline](docs/architecture/embedding-pipeline.md) for implementation and evaluation details.

## Tests

```bash
python -m pip install httpx
python -m unittest discover -s tests -v
```

## Historical notebook

[celeb_lookalike.ipynb](celeb_lookalike.ipynb) is the original TensorFlow/Keras classification experiment. To run it, use the existing `AIML_TF` Conda environment.

```bash
conda activate AIML_TF
python -m pip install jupyter tensorflow matplotlib kagglehub
jupyter notebook celeb_lookalike.ipynb
```

Point `data_dir` to a local copy of the dataset's `dataset` folder and replace `batch_normalization.BatchNormalization()` with `layers.BatchNormalization()` in the model cell. The cleanup cells delete files, so run them only against a disposable dataset copy. The dataset is about 5.4 GB and is distributed separately. [Celebrity Database (332 Names) by MHM Aslam](https://www.kaggle.com/datasets/mhmaslam/celebrity-database-332-names/data)

## Demo portrait credits

- Eileen Collins photograph by NASA, from the scikit-image `astronaut` sample. Cropped for the demo. [NASA Great Images](https://flic.kr/p/r9qvLn)
- Grace Hopper U.S. Navy portrait, from Matplotlib's `grace_hopper.jpg` sample. Cropped and resized for the demo.
