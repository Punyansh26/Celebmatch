[CelebMatch](../README.md) · [Section index](README.md)

# Where did eleven million weights come from?

Take a single RGB image. With unit stride and no padding, a 3×3 filter can start at 222 positions along a 224-pixel edge. The same filter is reused at all positions. A dense layer instead learns a separate weight for every input–output pair.

| Recorded operation | Output without batch axis | Parameters | Receptive field / step |
|---|---|---:|---|
| Rescale | 224 × 224 × 3 | 0 | 1 / 1 |
| Conv 3×3, ReLU | 222 × 222 × 32 | 896 | 3 / 1 |
| Max pool 2×2 | 111 × 111 × 32 | 0 | 4 / 2 |
| Conv 3×3, ReLU | 109 × 109 × 64 | 18,496 | 8 / 2 |
| Max pool 2×2 | 54 × 54 × 64 | 0 | 10 / 4 |
| Conv 3×3, ReLU | 52 × 52 × 128 | 73,856 | 18 / 4 |
| Max pool 2×2 | 26 × 26 × 128 | 0 | 22 / 8 |
| Flatten | 86,528 | 0 | Reorder |
| Dense, ReLU | 128 | 11,075,712 | Global |
| Dropout 0.5 | 128 | 0 | Global |
| Dense, softmax | 333 | 42,957 | Global |

A convolution with bias costs $(k^2 C_{in}+1)C_{out}$. For the first layer this is $(9\times3+1)\times32=896$. The final pooled map still has $26\times26\times128=86{,}528$ values. Flatten adds **zero** weights. The layer after it adds $(86{,}528+1)\times128=11{,}075{,}712$, or **98.79%** of 11,211,917.

## How much of the image can a unit see?

Starting at receptive field $r=1$ and spacing $j=1$, each layer updates $r'=r+(k-1)j$ and $j'=js$ for kernel width $k$ and stride $s$. The last pool sees a theoretical 22×22 patch. Adjacent outputs are eight input pixels apart. The dense layer combines locations across the face. [Distill explains the recurrence](https://distill.pub/2019/computing-receptive-fields/).

## Change one assumption

Average each channel over its 676 positions. The dense input now has 128 numbers. Its parameter count becomes $129\times128=16{,}512$. Keeping all other recorded layers gives **152,717 total**. We lose explicit position information, so this may hurt if the arrangement of features matters. [Test that tradeoff](../experiments/02-improved-cnn.md).

Adding batch normalization after pool 1 would introduce 32 scale factors, 32 offsets and 64 moving statistics. With the original head expect **11,212,045 total**, including 64 non-trainable values. The saved summary has zero non-trainable values.
