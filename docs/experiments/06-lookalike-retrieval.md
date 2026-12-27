[CelebMatch](../README.md) · [Section index](README.md)

# 06 · Three different people from a gallery of photos

**Proposed trial** · A gallery with varied references may offer a closer expression or viewing angle than one canonical portrait. Extra photos can also increase accidental high scores.

Build nested one-, three- and five-image sets for each person in the [balanced pilot](../datasets/dataset-selection.md). Fix the order before seeing queries. Keep the same people across all conditions. Use the selected encoder, normalized vectors and exact cosine search.

**Control** · Compare maximum per-photo similarity with cosine to a normalized mean vector per celebrity. Reject zero centroids. When ranking by centroid, show the closest actual photo for each winning person and label the centroid score distinctly. Do not display a score as a percentage of likeness.

Run the [synthetic A/A/B/C/D example](../architecture/embedding-pipeline.md) first. Test equal scores, invalid vectors, empty input, few candidates and images with zero or multiple faces. A valid list has no repeated people. A missing slot stays visible in the evaluation denominator.

**Evidence** · Save rankings and runtime for each configuration, then compare blinded development ratings. Inspect frequent winners for overrepresentation, duplicated photos or shared background. Lock the reference count and aggregation rule before the [held-out panel](10-human-evaluation.md).
