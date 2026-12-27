[CelebMatch](../README.md) · [Section index](README.md)

# Prepare a clean working view

**Safety first** · Cells 7 and 9 of the [notebook](../../celeb_lookalike.ipynb) call `unlink()`. Skip them. Cell 8 tries decoding with three output channels. A valid grayscale photo can be converted successfully. Failure here does not establish that the file was merely non-RGB.

Keep an immutable raw collection, a reviewed manifest and a separate derived view. For each image, retain original relative path, digest, person ID, duplicate group, split, transformation version and any exclusion reason. Train only from approved rows. A directory loader reading the raw tree will ignore a separate rejection list.

| Track | Transform | Sanity check |
|---|---|---|
| Historical classifier | RGB, direct 224×224 resize, [0,255] floats | Rescale exactly once inside the model |
| Face retrieval | Correct orientation, detect, align, apply encoder-specific recipe | Reference and query follow identical code |
| AE / VAE | Square crops → 64×64 RGB, divide by 255 | Sigmoid target in [0,1] |
| DCGAN | Same crops, divide by 127.5 and subtract 1 | Tanh target in [−1,1] |

For a new experiment, review EXIF orientation before cropping. Apply rotations once and strip location metadata from derived display files. A second rotation can invalidate previously computed landmarks.

**Visual check** · Show one source photo next to the decoded image, crop and inverse-scaled tensor. Look for swapped colors, distorted aspect ratio and a missing chin. Record counts at every transition. [Augment training only](augmentation.md).
