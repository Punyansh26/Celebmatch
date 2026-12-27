[CelebMatch](../README.md) · [Section index](README.md)

# Compare coverage, storage and supervision

| Collection | Reported scale | Data representation | Best first use | Main constraint |
|---|---:|---|---|---|
| [Current Kaggle](current-dataset.md) | 35,966 files | Mixed photos, resized to 224² by loader | CNN control | 332 title vs 333 labels, rights unclear |
| [IMFDB](https://cvit.iiit.ac.in/projects/IMFDB/) | 34,512 / 100 actors | Variable movie crops | Pose and lighting stress test | Shared frames, source permissions |
| [Pins](https://www.kaggle.com/datasets/hereisburak/pins-face-recognition) | 17,534 / 105 reported | Cropped web photos | Candidate international coverage | Original attribution and duplicates |
| [CelebA](https://mmlab.ie.cuhk.edu.hk/projects/CelebA.html) | 202,599 | Aligned and original face images | AE, VAE, DCGAN | Research terms, publication restrictions |
| [FFHQ](https://github.com/NVlabs/ffhq-dataset) | 70,000 | 128² thumbnails or 1024² PNG | Generative study and AVFS inputs | Separate image and dataset terms |
| [AVFS](https://zenodo.org/records/7878655) | 638,180 judgments | Triplet annotations | Perceptual agreement | Images obtained separately |
| [VGGFace2](https://github.com/ox-vgg/vgg_face2) | 3.31 million / 9,131 identities | Identity-labeled photos | Literature comparison | Original download unavailable |

## Disk and memory are different budgets

FFHQ lists **1.95 GB** of compressed thumbnails and **89.1 GB** of full aligned PNGs. For 64×64 generative exercises, start from thumbnails. Decoding 70,000 thumbnails to float32 in memory would cost about $70{,}000\times128^2\times3\times4/2^{30}=12.82$ GiB. Stream batches instead. Keep free space for extraction, preprocessing and checkpoints.

No quality score here comes from training. Compare coverage after cleaning, active reference counts and performance on the same query panel before expanding. [Selection procedure](dataset-selection.md)
