[CelebMatch](../README.md) · [Section index](README.md)

# 10 · Would someone actually choose these matches?

**Primary proposed test** · For an eligible query, a successful list contains at least one convincing resemblance among three distinct celebrity photos. Also report how often two or all three qualify. This measures the visitor experience directly.

## Before seeing results

Use the [development and held-out panel](../datasets/evaluation-datasets.md). Lock two systems, the gallery, presentation, eligibility and scoring rules after development. Use the scratch CNN embedding as the reference system and the chosen challenger as the second. Keep all images from a participant in one split. A pilot supports exploratory conclusions.

## Rating sheet

Show the query next to one candidate photo at a time. Hide names, ranks, system and scores. Randomize order. Rate identical query–photo pairs only once per reviewer, then reuse that rating wherever the same pair appears. Use three independent reviewers per pair.

> Looking at these two photos, how strong is the visual resemblance? Consider the visible face, expression and angle. Choose 0 for none, 1 for slight, 2 for convincing or 3 for very strong. Skip if you cannot judge.

Collect a replacement independent rating for a skip. If three valid ratings cannot be obtained, mark the pair unresolved and count it as unapproved in the conservative primary result. Report missing ratings separately. A candidate qualifies when at least two of three give 2 or 3. A failed detection gives zero approved slots. Never replace it with a different query.

## Compute and compare

- **Hit rate at three** · Divide queries with at least one approved candidate by all eligible submitted queries. For example, 36 hits out of 60 is 60%.
- **Approved slots** · Divide total approved candidates by three times the query count. Report this alongside the hit rate so a single good match cannot hide two weak ones.
- **Disagreement** · Report unanimous versus split decisions on the binary cutoff and the score distribution. Split out no-face and multi-face failures.
- **Separate preference task** · Present both lists with randomized left and right placement. Record A, B or tie. Keep these votes separate from per-candidate ratings.
- **Uncertainty** · Compute the paired difference on the same queries. Resample participants with replacement 2,000 times using seed 42, retaining both photos and systems together. Report the 2.5th and 97.5th percentiles. This interval describes participant sampling conditional on this panel of raters.

Report results even if the challenger loses. Do not tune the system on this panel afterwards and call it a fresh test. [What each metric measures](../research/14-evaluation-metrics.md)
