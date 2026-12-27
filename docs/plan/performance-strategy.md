[CelebMatch](../README.md) · [Section index](README.md)

# What counts as a better matcher?

**Primary target** · Increase the fraction of submitted photos for which a majority of reviewers approve at least one of the three distinct celebrity suggestions. Track how many slots are approved, how often the system rejects photos, and whether reviewers prefer the complete list.

## Choose one change at a time

1. Freeze the [candidate gallery](../datasets/dataset-selection.md), participant split and photo display rules. Run exact similarity search over CNN features as the baseline. Add a random three-person reference using a fixed seed to check how much the gallery itself contributes.
2. On development queries compare representation choices with fixed reference counts. Select the highest human hit rate, breaking ties by approved slots and then lower median CPU latency.
3. Holding the encoder fixed, compare reference counts and aggregation. Report latency on the same device after warmup with model loading timed separately. Keep unprocessed queries in the success denominator.
4. Lock the challenger and compare once against the baseline on [held-out participants](../experiments/10-human-evaluation.md). Publish the paired difference and uncertainty interval. If the interval spans zero, call the result inconclusive.

Report gallery coverage and failure examples along with the averages. An identity classifier can improve while look-alike preferences deteriorate. A lower FID or lower MSE cannot settle a resemblance comparison. The [metric guide](../research/14-evaluation-metrics.md) keeps these distinctions explicit.
