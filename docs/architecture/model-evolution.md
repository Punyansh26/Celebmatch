[CelebMatch](../README.md) · [Section index](README.md)

# Which change answers the next question?

Use the smallest change that can distinguish plausible explanations. Record a negative result when it rules out an idea.

| Observation or question | Controlled change | Evidence to inspect |
|---|---|---|
| Dense weights dominate the recorded model | Replace flattening with channel averages | Parameter count, validation loss, runtime |
| Predictions may use scenery | Compare face crop with whole photo | Paired predictions and occlusion maps |
| A small model may struggle with variation | Freeze a pretrained backbone, then fine-tune its last block | Learning curves and class-level errors |
| A fixed class list cannot add strangers | Reuse an intermediate vector against a gallery | Ranking changes on identity-disjoint queries |
| Face recognition may ignore visible resemblance | Compare recognition and perception-oriented embeddings | Blinded human judgments |
| Reconstruction preserves some visual cues | Compare AE codes against CNN features | Same gallery, same query panel, new ranking |

Keep data cleanup in its own experiment. Once near-duplicate groups change, rerun the control on the new split. Comparing the old metric directly with the new one mixes data quality and model effects.

[Review all experiment protocols](../experiments/README.md)
