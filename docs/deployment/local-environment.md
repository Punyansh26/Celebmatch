[CelebMatch](../README.md) · [Section index](README.md)

# Local setup · Conda AIML

The inspected machine has a case-sensitive environment named **AIML**. Its Jupyter kernel ID is `aiml` and its display name is **Python 3.12 (AIML)**. Start in the project root.

```bash
conda activate AIML
python -c "import sys; print(sys.executable, sys.version)"
python -m pip check
python -m jupyter kernelspec list
```

The inspected environment lists Python 3.12.13, TensorFlow 2.21.0, Keras 3.15.1, NumPy 2.4.6, Matplotlib 3.11.1, JupyterLab 4.6.2 and KaggleHub 1.0.2. These versions describe an installation with a known failure. They are not a tested lockfile.

## Current import blocker

TensorFlow failed while loading `attr_value.proto`. Its generated code requires Protobuf 6.31.1 or newer. The installed runtime is 5.29.6. TensorFlow and TensorBoard specify `>=6.31.1,<8`. Installed `grpcio-status` and `google-ai-generativelanguage` constrain Protobuf below 6. A single in-place Protobuf upgrade can break other workloads. [Protobuf compatibility](https://protobuf.dev/support/cross-version-runtime-guarantee/)

**Repair rehearsal for a future maintenance session**

1. Inspect `python -m pip show tensorflow tensorboard protobuf grpcio-status google-ai-generativelanguage`. Capture a package export outside the repository and review it for private URLs.
2. Use a [Conda clone](https://docs.conda.io/projects/conda/en/stable/user-guide/tasks/manage-environments.html) to test resolution independently of the shared environment. For example, `conda create --name AIML-celebcheck --clone AIML`. Verify the cloned inventory before testing.
3. In the clone, preview a joint resolver operation using `python -m pip install --dry-run --upgrade "tensorflow==2.21.0" "tensorboard==2.21.0" "protobuf>=6.31.1,<8" grpcio-status google-ai-generativelanguage`. Check reverse dependencies too. A dry run does not certify compatibility. If constraints still conflict, use the hosted runtime while resolving them.
4. Only after reviewing an acceptable solution in isolation, test the resolved versions there, run `pip check` and smoke-test the other affected libraries. Apply a verified solution to AIML only in a separately authorized environment change. No packages were changed for this guide.

## Verify before opening a training copy

```bash
python -c "import tensorflow as tf, keras, kagglehub, matplotlib; print(tf.__version__, tf.config.list_physical_devices('GPU'))"
jupyter lab
```

Inside the notebook, check `sys.executable` again. It should point to the same AIML Python. The local driver check did not establish GPU availability. An empty device list is acceptable for CPU checks. Follow [safe reproduction](reproducibility.md) before executing any cleanup cell.
