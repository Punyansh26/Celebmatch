[CelebMatch](../README.md) · [Section index](README.md)

# 05 · Compare the geometry of different encoders

**Proposed test** · Compare the 128-unit CNN representation, the best transfer backbone's pooled features and OpenCV SFace. Add FaceNet-style, ArcFace-style or AVFS checkpoints only when provenance, input contracts and use permissions are recorded. The papers describe methods, not interchangeable weight files.

1. Freeze the [gallery](../datasets/dataset-selection.md) and the development queries. Record the model identifier, weights digest, color order, alignment and feature width.
2. Check that self-comparison gives approximately one, each embedding is finite and nonzero, and repeated inference is stable. Verify a channel-swapped negative control on a synthetic image.
3. Run the [alignment comparison](../research/06-face-detection-and-alignment.md) before selecting the crop. Compare detectors on all inputs. Compare encoders on shared successful crops with their required preprocessing.
4. On a separate eligible subset of [AVFS](../datasets/evaluation-datasets.md), report vote-weighted odd-one-out agreement. For exact score ties divide credit equally across tied predictions. Record excluded and missing files.
5. On development queries, compare the [human-rated top three](10-human-evaluation.md). Save difficult examples where triplet agreement and celebrity retrieval tell different stories.

**Failure to inspect** · A representation trained to make pose irrelevant might ignore an expression that human observers use. Review paired photos of the same participant. Changed rankings can be desirable if raters prefer them. Choose by development ratings and retain encoder cost as a tie-breaker.
