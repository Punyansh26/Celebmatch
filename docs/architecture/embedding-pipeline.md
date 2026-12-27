[CelebMatch](../README.md) · [Section index](README.md)

# From one photograph to three references

The local app corrects EXIF orientation, decodes and bounds the image size, and requires one detectable face. The default encoder crops the LBP face box and extracts a HOG descriptor. The optional YuNet and SFace encoder aligns landmarks and extracts a learned face embedding. Gallery indexing and query processing share the same encoder and normalize the resulting vectors. [Configure the encoder and gallery](../../README.md#use-your-own-reference-gallery)

The gallery is a local SQLite index with one feature vector and cropped thumbnail per accepted reference photo. The service loads it into memory on startup. The index records the encoder version and, for ONNX models, the file digests. This keeps queries and references in the same feature space. An unsuccessful index build leaves the previous index in place.

Undecodable photos, photos without a detectable face, and photos with several detections receive specific feedback. The server processes uploads in memory. Browser previews are released when the user clears or replaces the photo.

## Ranking by hand

Suppose the unit query is $(1,0)$. Its dot product with any normalized reference is simply that reference's first coordinate.

| Photo | Celebrity | Cosine |
|---|---|---:|
| p1 | A | 0.96 |
| p2 | A | 0.91 |
| p3 | B | 0.87 |
| p4 | C | 0.80 |
| p5 | D | 0.71 |

Taking the first three photos gives A twice. Keep the maximum per person **before** taking three. Return A/p1, B/p3 and C/p4. A score of 0.96 measures vector alignment. It cannot establish identity or a 96% chance of resemblance.

```python
import numpy as np

def top_three(query, rows, people, photos):
    q, x = np.asarray(query, float), np.asarray(rows, float)
    if x.ndim != 2 or q.shape != (x.shape[1],) or len(people) != len(x) or len(photos) != len(x):
        raise ValueError("Incompatible gallery")
    norms, n = np.linalg.norm(x, axis=1), np.linalg.norm(q)
    if not np.isfinite(norms).all() or not np.isfinite(n) or n == 0 or (norms == 0).any():
        raise ValueError("Invalid embedding")
    scores = (x / norms[:, None]) @ (q / n)
    best = {}
    for i in sorted(range(len(x)), key=lambda i: (-scores[i], photos[i])):
        best.setdefault(people[i], (people[i], photos[i], float(scores[i])))
    return list(best.values())[:3]

s = np.array([.96, .91, .87, .80, .71])
rows = np.column_stack([s, np.sqrt(1 - s**2)])
hits = top_three([1, 0], rows, "AABCD", ["p1", "p2", "p3", "p4", "p5"])
assert [p for _, p, _ in hits] == ["p1", "p3", "p4"]
```

Use canonical person IDs and unique photo IDs. Equal scores break by photo ID. Return fewer results if fewer people are eligible and flag incomplete coverage in evaluation. Use equal reference budgets since a larger set has more chances to score highly.

**Why start with exact search?** A 35,966 × 128 float32 matrix occupies about 17.6 MiB before metadata. Compare every row first. Measure latency before adding a new index. [Evaluation protocol](../experiments/10-human-evaluation.md)
