[CelebMatch](../README.md) · [Section index](README.md)

# Build two independent tests of resemblance

## Geometry check

Use [AVFS](https://zenodo.org/records/7878655) triplet ratings with the corresponding [FFHQ files](https://github.com/NVlabs/ffhq-dataset). Confirm the release's indexing and split definitions before joining. For each triplet, choose the most similar of its three pairs. The remaining photo is the predicted odd one out. [Worked example](../research/13-human-perceived-resemblance.md).

Preserve supplied held-out assignments when evaluating released models. For a new split, partition source IDs first and keep only triplets wholly inside one partition. Record discarded cross-partition triplets and annotator disagreement. When model training overlap is unknown, label the comparison exploratory.

## Gallery test

For a pilot, recruit consenting adults outside the reference gallery. Aim for 10 development and 30 held-out participants with two photos each. Keep the two photos of a participant in one partition. Vary expression or lighting to study how rankings move. Count participants and images separately.

Freeze a panel of eligible gallery IDs, a display format and an evaluation rubric. Remove query names and location metadata. Store consent and deletion requests separately from pseudonymous ratings. A private pilot does not grant permission to publish participants' photos.

**Interpretation** · High triplet agreement can coexist with poor top-three results when a suitable celebrity is absent. Inspect gallery coverage separately from model quality. [Rating procedure](../experiments/10-human-evaluation.md)
