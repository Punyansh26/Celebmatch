[CelebMatch](../README.md) · [Section index](README.md)

# Audit of the saved Kaggle run

Source listed in the [notebook](../../celeb_lookalike.ipynb) is MHM Aslam's [Celebrity Database (332 Names)](https://www.kaggle.com/datasets/mhmaslam/celebrity-database-332-names/data). These are historical observations from version 1, independent of what a current download contains.

| Evidence | Observed value |
|---|---|
| Cell 1 | Archive progress printed 5.44G, extracted path ended in `versions/1` |
| Cells 6–7 | 13 decode failures reported and deletion messages recorded |
| Cells 8–9 | Additional RGB decode scan and deletion code, no recorded outputs |
| Cell 13 | 35,966 files, 28,773 training and 7,193 validation |
| Cell 15 | 333 distinct literal class strings |
| Cell 21 | Final dense layer width 333 |

**Why the difference of one?** A folder label may represent an alias, an extra person or a packaging change. The saved list contains different conventions for capitalization, spaces and underscores. The evidence does not establish the cause or the number of unique real people. Keep the original spellings and audit candidate aliases against photo contact sheets before merging.

A split seed controls file assignment under the same loader and ordered file list. Deleting a photo or downloading a different version can change the split. The notebook does not preserve file assignments, class frequencies, test data or a label audit. It would be misleading to infer these from counts alone.

[Reproduction checklist](../deployment/reproducibility.md) · [Read-only audit](quality-and-cleaning.md)
