[CelebMatch](../README.md) · [Section index](README.md)

# Reading a dataset release critically

**Source review** · The following recommendations use public dataset pages, papers and repository documentation. No archive was downloaded or inspected in this review. The two celebrity Kaggle cards exposed limited metadata, so their permissions remain unresolved.

## Building a gallery

- [IMFDB, IIIT Hyderabad](https://cvit.iiit.ac.in/images/ConferencePapers/2013/Shankar2013Indian.pdf) describes 34,512 images of 100 Indian actors from roughly 103 films. Variations in pose, makeup and illumination offer a useful stress test. Adjacent video frames are highly correlated. The original pages were indexed but direct access could not be verified during review. Check the [project page](https://cvit.iiit.ac.in/projects/IMFDB/) for access before considering the [Kaggle listing](https://www.kaggle.com/datasets/anirudhsimhachalam/indian-movie-faces-datasetimfdb-face-recognition).
- [Pins Face Recognition](https://www.kaggle.com/datasets/hereisburak/pins-face-recognition) describes cropped Pinterest images. Treat its reported 105 celebrities and 17,534 faces as catalog figures pending a file audit. Crops make quick comparisons possible but limit control over alignment and framing. Check source rights independently.
- [Wikimedia Commons](https://commons.wikimedia.org/wiki/Commons:Reusing_content_outside_Wikimedia) is a source for individually reviewed photographs. Record each file page, creator, license and modifications. This takes more curation but makes attribution traceable.

## Learning representations

[CUHK CelebA](https://mmlab.ie.cuhk.edu.hk/projects/CelebA.html) has 202,599 images and 10,177 identities. Its landmarks and attributes support controlled experiments. The terms limit use to non-commercial research and restrict publication. The [Kaggle mirror](https://www.kaggle.com/datasets/jessicali9530/celeba-dataset) does not settle rights.

[NVIDIA FFHQ](https://github.com/NVlabs/ffhq-dataset) provides aligned faces, smaller thumbnails and per-image metadata. [AVFS](https://github.com/SonyResearch/a_view_from_somewhere) connects human triplet judgments to FFHQ identifiers. Keep those identifiers through every resize.

**Why skip VGGFace2 as a dependency?** [Oxford](https://www.robots.ox.ac.uk/~vgg/data/vgg_face2/) says its dataset download links are no longer available there. The [research repository](https://github.com/ox-vgg/vgg_face2) is useful for understanding scale and pose variation. An unverified mirror is a poor basis for a reproducible learning project.
