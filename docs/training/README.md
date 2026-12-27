[CelebMatch](../README.md)

# Training · From a five-image check to a full run

The [local AIML environment](../deployment/local-environment.md) is the starting point for code and data checks. The proposed training environment is a [hosted Colab runtime](google-colab.md). The [Colab MCP bridge](colab-mcp.md) is an optional control channel with account and setup prerequisites.

| Stage | Evidence before continuing |
|---|---|
| 1 · [Load](dataset-loading.md) | One contact sheet, split counts, ranges and class mapping |
| 2 · [Sanity checks](training-strategies.md) | One forward pass, finite loss, tiny subset fit |
| 3 · [Measure cost](gpu-optimization.md) | Actual device, steady-state speed and memory headroom |
| 4 · [Protect work](checkpointing.md) | A model reloaded successfully from durable storage |
| 5 · [Record](experiment-tracking.md) | Configuration, both learning curves, failures and next hypothesis |

Run the smallest control first. If the labels on a five-photo grid are wrong, a faster accelerator only gets you to the wrong answer sooner. Keep [troubleshooting](troubleshooting.md) beside the notebook.
