# CelebMatch

CelebMatch is a work in progress that aims to find a celebrity who looks like the person in an uploaded photo. The match is based on **the photo**, so the same person may get a different result with a different angle, expression, lighting, or hairstyle. A result is a visual comparison, not a claim that the person in the photo is the celebrity.

## Current status

The repository currently contains a [Jupyter notebook](celeb_lookalike.ipynb) for experimenting with a celebrity image classifier. It downloads and cleans a celebrity photo dataset, loads images at 224 × 224 pixels, trains a TensorFlow/Keras CNN, and plots training and validation accuracy.

There is no photo upload interface or look-alike search yet. The notebook classifies an image into one of the dataset's celebrity labels; it does not yet compare a user's photo with celebrity photos or return a similarity score.

## Getting started

You will need Python 3, Jupyter, and enough disk space for the dataset (the notebook's recorded download is about 5.4 GB).

1. Create a virtual environment and install the notebook dependencies:

   ```bash
   python3 -m venv .venv
   source .venv/bin/activate
   python -m pip install jupyter tensorflow matplotlib kagglehub
   ```

2. Start Jupyter:

   ```bash
   jupyter notebook celeb_lookalike.ipynb
   ```

3. In the first code cell, uncomment the `kagglehub.dataset_download(...)` lines to download the [Celebrity Database (332 Names)](https://www.kaggle.com/datasets/mhmaslam/celebrity-database-332-names/data). Set `data_dir` in the next section to the `dataset` folder inside the returned path. The path currently saved in the notebook points to the original author's Kaggle cache and will need to be changed on another machine.

4. Before running the model-building cell, replace `batch_normalization.BatchNormalization()` with `layers.BatchNormalization()`. The former name is currently undefined in the notebook.

5. Run the remaining cells in order to load the images, train the model, and view the accuracy plot. The image-cleanup cells **delete files** that TensorFlow cannot decode from the local dataset folder.

## How the notebook works

The dataset is organized into one folder per celebrity. The notebook splits the images into training and validation sets, rescales pixel values, and trains a CNN to predict a celebrity label. Its saved outputs show results from an earlier run; running the notebook on your machine may produce different metrics.

## Planned direction

The intended app flow is: upload a photo, extract a face representation, compare it with celebrity photos, and show the closest visual match. That comparison would make the result depend on the submitted image, as intended. The upload flow, face comparison, and result display still need to be built.

## Dataset credit

The notebook uses [Celebrity Database (332 Names) by MHM Aslam](https://www.kaggle.com/datasets/mhmaslam/celebrity-database-332-names/data). The dataset is downloaded separately and is not included in this repository.
