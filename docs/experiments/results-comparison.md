[CelebMatch](../README.md) · [Section index](README.md)

# Results ledger

Only the classifier has measured project values. Each row below comes from [the same saved training log](01-baseline-cnn.md). The test partition, inference latency and human ratings were never recorded.

| Point in the run | Train accuracy | Validation accuracy | Validation loss | Meaning |
|---|---:|---:|---:|---|
| Epoch 10 | 64.30% | 62.32% | 2.3315 | End of first fit |
| Epoch 11 | 66.72% | 63.60% | 2.3298 | Weights selected by validation loss |
| Epoch 15 | 75.37% | 65.67% | 2.5529 | Final logged epoch and highest validation accuracy |

## Comparisons waiting for evidence

| Decision | Required control | Evidence before claiming progress |
|---|---|---|
| Replace dense head | [Rerun using the same split](02-improved-cnn.md) | Paired validation losses, model size and throughput |
| Transfer features | [Frozen backbone](04-transfer-learning.md) | Frozen versus adapted metrics and errors |
| Choose a matcher | [CNN feature baseline](05-face-embeddings.md) | Held-out human hit rate, approved slots, coverage and uncertainty |
| Compare reconstructions | [Shared images](07-autoencoder.md) | Same range, pixel metrics and example grid |
| Evaluate generated samples | [Fixed seeds](09-dcgan.md) | Diversity, memorization checks and documented sample counts |

For every added result include the run ID, manifest version, seed count and a link to its evidence. Report unsuccessful trials. Keep model-selection values separate from held-out estimates. Never rank classifiers, matchers and generators on a single percentage.
