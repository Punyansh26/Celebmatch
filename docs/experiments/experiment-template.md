[CelebMatch](../README.md) · [Section index](README.md)

# Reusable experiment record

Copy this page into the progress journal for a real run. Write the first section before training. Mark unknown values explicitly and leave proposed numbers out of the observed results.

## Before the run

- **Question and prediction** — Which measurable change do you expect, and what would contradict it?
- **Control and variant** — Name the control ID and the one variable changed.
- **Dataset** — Record release, manifest fingerprint, split unit, exclusions and class order.
- **Setup** — Record seed, runtime, hardware, package versions, model, preprocessing, batch size and optimizer.
- **Decision rule** — Name the metric, direction, stopping criterion and compute budget.

## During the run

Record start time, device, examples per second, epoch logs, interruptions and recovery points. Preserve exact error messages after redacting credentials and personal data. Log any departure from the original protocol and why it happened.

## After the run

| Observation to record | Interpretation to test |
|---|---|
| Selected and final values for control and variant | Did the difference repeat across seeds? |
| One success and one failure under identical conditions | Could a crop, label or data source explain it? |
| Cost and artifact IDs | Could another person reproduce the comparison? |

End with one defensible conclusion, one limitation, one next experiment and the visual you would show a visitor. Include sources and display permissions. [Run tracking](../training/experiment-tracking.md)
