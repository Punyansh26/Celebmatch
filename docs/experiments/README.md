[CelebMatch](../README.md)

# Experiments · Change one thing and look again

Only experiment 01 has recorded metrics. The other pages are proposed protocols. Each describes a result worth keeping even if the hypothesis fails. Start a [run record](experiment-template.md) before changing code.

| Sequence | Question | Evidence to produce |
|---|---|---|
| [01 · Baseline](01-baseline-cnn.md) | Which weights were restored? | Existing 15-epoch log |
| [02 · Pooling](02-improved-cnn.md) | Are dense weights worth their cost? | Paired curves and counts |
| [03 · Features](03-feature-visualization.md) | Does scenery affect the label? | Occlusion controls and activation maps |
| [04 · Transfer](04-transfer-learning.md) | Can pretrained features help? | Frozen and adapted comparisons |
| [05 · Embeddings](05-face-embeddings.md) | Which representation preserves resemblance? | Agreement and coverage |
| [06 · Retrieval](06-lookalike-retrieval.md) | Does a larger photo set improve the three suggestions? | Ranked grids with one photo per celebrity |
| [07 · AE](07-autoencoder.md) | What survives compression? | Reconstruction panels |
| [08 · VAE](08-vae.md) | Can a model sample from a prior? | Interpolations and prior samples |
| [09 · DCGAN](09-dcgan.md) | Do samples become more diverse? | Fixed-noise progression |
| [10 · Human evaluation](10-human-evaluation.md) | Which results do people actually prefer? | Blinded, paired ratings |

[Results ledger](results-comparison.md) · [Training workflow](../training/README.md) · [Research questions](../plan/research-questions.md)
