[CelebMatch](../README.md) · [Section index](README.md)

# Look for leakage before training

**Read-only audit** · Begin with the `data_dir` returned by the [acquisition guide](download-guide.md). This pass reports exact byte matches and decode errors. It deliberately leaves the source unchanged.

```python
from collections import defaultdict, Counter
from hashlib import sha256
import tensorflow as tf

groups, counts, rejected = defaultdict(list), Counter(), []
for path in sorted(data_dir.rglob("*")):
    if not path.is_file():
        continue
    rel = path.relative_to(data_dir)
    if len(rel.parts) < 2 or path.suffix.lower() not in {".jpg", ".jpeg", ".png", ".bmp", ".gif"}:
        rejected.append((str(rel), "unexpected layout or extension"))
        continue
    try:
        raw = path.read_bytes()
        rgb = tf.io.decode_image(raw, channels=3, expand_animations=False)
        tf.debugging.assert_rank(rgb, 3)
    except (OSError, ValueError, tf.errors.OpError) as exc:
        rejected.append((str(rel), type(exc).__name__))
        continue
    groups[sha256(raw).hexdigest()].append(str(rel))
    counts[rel.parts[0]] += 1
print(len(counts), sum(counts.values()), len(rejected))
print("duplicate groups", sum(len(v) > 1 for v in groups.values()))
```

A byte hash misses re-encodes, crops and adjacent movie frames. Generate candidate pairs using [near-duplicate retrieval](https://keras.io/examples/vision/near_dup_search/) and manually inspect uncertain pairs. Link connected duplicates into a single group. Quarantine cross-label conflicts until resolved. Compare the least and most frequent classes and inspect a random contact sheet per source.

**Split rule** · For classification, keep the same labels represented across partitions but assign each duplicate or source-event group to only one. Group movie frames by film where feasible. For resemblance evaluation, keep query people out of the reference gallery entirely. Report unsplittable classes instead of silently leaking.

[Why leakage matters](https://arxiv.org/abs/1902.00423) · [Decoder semantics](https://www.tensorflow.org/api_docs/python/tf/io/decode_image)
