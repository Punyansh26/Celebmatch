[CelebMatch](../README.md) · [Section index](README.md)

# Acquire one version at a time

**Future workflow.** Use the project's approved account for authenticated services. Check the exact release, terms and available disk first. Keep archives, extracted data, secrets and derived vectors outside Git. If access is unavailable, mark the dataset unavailable for the experiment.

## Historical control

In a prepared scratch session, use the [KaggleHub version syntax](https://github.com/Kaggle/kagglehub) to request the notebook's release. This example performs a download when executed.

```python
from pathlib import Path
import kagglehub
handle = "mhmaslam/celebrity-database-332-names/versions/1"
root = Path(kagglehub.dataset_download(handle))
data_dir = root / "dataset"
if not data_dir.is_dir():
    raise FileNotFoundError(f"Inspect the release layout under {root}")
print(sum(p.is_dir() for p in data_dir.iterdir()), "top-level folders")
```

Keep the cache read-only in practice. Record the resolved release, archive checksum when available and a sorted file manifest. If the folder count differs from 333, inspect the contents before changing any label. A new release is a new experiment.

## Other tracks

- **Generation** · Read the [FFHQ structure](https://github.com/NVlabs/ffhq-dataset). Choose the thumbnail collection and metadata only. Preserve its numeric filenames. For [CelebA](https://mmlab.ie.cuhk.edu.hk/projects/CelebA.html), use the original aligned images and partition metadata if authorized.
- **Perception** · Obtain the [AVFS annotations](https://zenodo.org/records/7878655) and follow the [authors' image mapping](https://github.com/SonyResearch/a_view_from_somewhere). Confirm every referenced ID resolves. A thumbnail-based study is a lower-resolution variant.
- **Gallery** · Check [candidate sources](dataset-research.md) separately. Verify access, file permissions and creator credits before copying any candidate into a working collection.

[Next, audit the files](quality-and-cleaning.md)
