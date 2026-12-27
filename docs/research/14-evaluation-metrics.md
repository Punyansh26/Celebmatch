[CelebMatch](../README.md) · [Section index](README.md)

# 14 · Choose a denominator first

A classifier knows the correct class for each test image. A look-alike query can have multiple good answers or none. Define the unit of success before looking at results.

| Task | Quantity | What can fool it? |
|---|---|---|
| Classification | Top-1, top-5, macro F1 | A large class can dominate accuracy |
| Detection | Eligible photos with exactly one usable face / submitted eligible photos | Dropping failures inflates downstream rates |
| Retrieval | Queries with at least one majority-approved match among three / all eligible queries | Showing only the best examples |
| List quality | Approved slots / three promised slots per query | One excellent face can mask two weak choices |
| Reconstruction | PSNR, SSIM on the same intensity range | Smooth outputs can hide missing detail |
| Generation | Fixed-seed grids, diversity, nearest neighbors, optional FID | Small samples and memorization |

Suppose four submitted queries yield two, zero, one and zero approved candidates. One zero came from a detection failure. The primary rate is 2/4. On successful detections alone it is 2/3. Slot quality is 3/12. All three numbers describe the same run.

```python
approved = [2, 0, 1, 0]
print(sum(n > 0 for n in approved) / len(approved))
print(sum(approved) / (3 * len(approved)))
```

For unit-range images with MSE 0.01, PSNR is $10\log_{10}(1/0.01)=20$ dB. SSIM considers local structure. Neither directly measures human resemblance. For generation, [FID](https://arxiv.org/abs/1706.08500) compares feature distributions and [depends on sample size](https://arxiv.org/abs/1911.07023). Keep the same real set, preprocessing, feature extractor and sample count.

**Check yourself** · If two submissions are from one person, should uncertainty calculations treat them as independent? Resample people together. [Full rubric](../experiments/10-human-evaluation.md)
