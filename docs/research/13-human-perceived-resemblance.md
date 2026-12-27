[CelebMatch](../README.md) · [Section index](README.md)

# 13 · When observers choose different faces

Imagine a query with a grin and round glasses. Candidate A shares the grin. B shares the outline of the face. C has the same glasses. A recognition model was typically trained to ignore some of these changes. A person judging two photographs might actively use them.

[Sadovnik and colleagues](https://arxiv.org/abs/1806.05252) study this gap directly. [A View From Somewhere](https://arxiv.org/abs/2303.17176) records 638,180 judgments and models variation between observers. Its [release](https://github.com/SonyResearch/a_view_from_somewhere) references FFHQ images separately.

## Convert an odd-one-out judgment into a test

For three faces A, B and C, suppose five people mark C, C, B, C and B as least similar. Three votes favor pair AB, two favor AC and none favor BC. A model choosing AB agrees with 60% of judgments and with the majority. Counting majority agreement alone hides the dispute.

```python
from collections import Counter
votes = Counter("CCBCB")
pairs = {"C": "AB", "B": "AC", "A": "BC"}
print({pairs[x]: votes[x] / votes.total() for x in "ABC"})
```

For a triplet, pick the pair with highest similarity and compare its excluded member with the recorded choice. Keep repeated judgments together. This probes a representation's geometry. It does not test how good the three highest-ranked gallery results will be.

**Next question** · Do raters prefer tightly aligned faces or the same candidates shown with hair and pose visible? Run a [blinded comparison](../experiments/10-human-evaluation.md) with a fixed presentation format before testing that change.
