[CelebMatch](../README.md) · [Section index](README.md)

# Diagnose before rerunning

| Symptom | First check | Recovery |
|---|---|---|
| TensorFlow fails during import | Compare generated and runtime Protobuf versions | Follow [AIML dependency diagnosis](../deployment/local-environment.md) |
| Notebook shows unexpected packages | Print `sys.executable` | Select the AIML kernel or restart the hosted runtime after installs |
| No GPU | Inspect physical devices and current runtime type | Use a CPU smoke test or select an available hosted accelerator |
| Folder count changed | Compare archive version, folder nesting and manifest | Preserve the new release as a separate run |
| `batch_normalization` undefined | Read cell 19 and summary together | Select the [recorded or corrected variant](../architecture/cnn-from-scratch.md) |
| Decoder raises an error mid-epoch | Identify the file and transformation | Audit it, quarantine in a new manifest and report exclusions |
| Flat loss near 5.81 | Examine label IDs, double rescaling and frozen variables | Fit a small hand-checked subset |
| GAN outputs repeat | Check fixed versus fresh noise, duplicates and gradient updates | Compare diversity across checkpoints before tuning rates |
| Colab disconnects | Inspect durable artifacts and latest complete epoch | Use the [recovery rehearsal](checkpointing.md) |
| MCP connected with no tools | Refresh tool discovery in the client | Check the [bridge sequence](colab-mcp.md) before retrying |

Stop after the first failing stage. Record the minimum reproducible input, error class and the one change that fixed it. Avoid pasting personal photos, access tokens or raw connection links into a public issue.
