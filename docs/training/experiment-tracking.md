[CelebMatch](../README.md) · [Section index](README.md)

# Record enough to challenge a result

Choose a stable ID such as `cnn-gap-s42-r01`. The suffix identifies a repeat, not proof of a completed run. Keep raw logs and checkpoints outside version control. Commit reviewed summaries and plots only where intended.

| Record | Include |
|---|---|
| Question | One hypothesis, control ID, variable changed, stopping rule |
| Data | Source versions, manifest digest, label map, duplicate policy, skipped counts |
| Compute | Runtime, accelerator, package versions, precision, peak memory |
| Model | Architecture options, starting weights, trainable parameters, preprocessing |
| Fit | Batch, seed, optimizer, learning rate by epoch, callbacks, interruptions |
| Outcome | Selected epoch and metric, final epoch, per-class errors or ratings, cost |
| Evidence | Artifact identifiers, integrity checks, caveats, failed predictions and next test |

**Example interpretation** · If a smaller classifier saves 80% of training time but loses two accuracy points, record both quantities. Retrieval still needs its own evaluation. Avoid hiding failed seeds or selecting the best one for presentation.

For generative runs, keep a fixed latent grid and its seed along with reconstruction targets or training-neighbor checks. For retrieval runs, keep the gallery version, aggregation method and anonymized rating protocol. Redact paths containing personal identifiers and all credentials.

[Copy the experiment template](../experiments/experiment-template.md) · [Compare outcomes](../experiments/results-comparison.md)
