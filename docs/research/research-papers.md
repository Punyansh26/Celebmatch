[CelebMatch](../README.md) · [Section index](README.md)

# Reading list · Which paper changes our next experiment?

Start with the two studies of resemblance. For each paper, write down its training target, evaluation population and one claim that would require a new CelebMatch experiment. Published benchmark scores belong to their original protocols.

## The central question

| Read | Idea to keep | Question for CelebMatch |
|---|---|---|
| Sadovnik et al., 2018 · [Finding Your Lookalike](https://arxiv.org/abs/1806.05252) | Learn from perceived similarities between different people | Does an identity embedding rank look-alikes the way a panel does? |
| Andrews et al., 2023 · [A View From Somewhere](https://arxiv.org/abs/2303.17176) | Model human judgments and observer variation | How much does majority voting hide? Compare vote-level and majority agreement. |
| Schroff et al., 2015 · [FaceNet](https://arxiv.org/abs/1503.03832) | Learn a distance using triplets and sample selection | What changes when a positive pair shares appearance instead of identity? |
| Deng et al., 2019 · [ArcFace](https://arxiv.org/abs/1801.07698) | Add an angular margin to identity classification | Compare normalized angles on fixed cross-person queries. |
| Zhang et al., 2016 · [Joint Face Detection and Alignment](https://arxiv.org/abs/1604.02878) | Predict landmarks alongside detection | Which poses are lost before the encoder sees a crop? |

## Architecture and reliability

- Lin et al., 2013 · [Network in Network](https://arxiv.org/abs/1312.4400). Read the global average pooling section. Our proposed head retains a dense layer, so it tests only part of that design.
- Simonyan and Zisserman, 2014 · [Very Deep Convolutional Networks](https://arxiv.org/abs/1409.1556). Trace the effect of repeated small filters on receptive field and depth.
- He et al., 2016 · [Deep Residual Learning](https://arxiv.org/abs/1512.03385). Draw the shortcut and residual paths. Identify which updates remain possible when a residual branch starts near zero.
- Tan and Le, 2019 · [EfficientNet](https://arxiv.org/abs/1905.11946). Separate width, depth and resolution when interpreting throughput.
- Kingma and Ba, 2014 · [Adam](https://arxiv.org/abs/1412.6980). Relate moment buffers to the memory budget of the 11-million-weight dense layer.
- Ioffe and Szegedy, 2015 · [Batch Normalization](https://arxiv.org/abs/1502.03167). Explain why training and inference behave differently in the corrected variant.
- Selvaraju et al., 2017 · [Grad-CAM](https://arxiv.org/abs/1610.02391) and Adebayo et al., 2018 · [Sanity Checks for Saliency Maps](https://arxiv.org/abs/1810.03292). Generate a map, then test its dependence on learned weights.
- Barz and Denzler, 2019 · [Do We Train on Test Data?](https://arxiv.org/abs/1902.00423). Their duplicate study concerns CIFAR. Borrow its audit question without transferring its measured duplicate rate to celebrities.

## Generation and evaluation

1. Kingma and Welling, 2013 · [Auto-Encoding Variational Bayes](https://arxiv.org/abs/1312.6114). Derive the diagonal Gaussian KL and trace where gradients pass through a sample.
2. Goodfellow et al., 2014 · [Generative Adversarial Networks](https://arxiv.org/abs/1406.2661). Distinguish the adversarial game from the practical non-saturating generator update.
3. Radford et al., 2015 · [DCGAN](https://arxiv.org/abs/1511.06434). Compare generator and discriminator feature hierarchies with our supervised classifier.
4. Heusel et al., 2017 · [Two Time-Scale Update Rule](https://arxiv.org/abs/1706.08500) and Chong and Forsyth, 2020 · [Effectively Unbiased FID](https://arxiv.org/abs/1911.07023). Understand what a distribution metric measures and why limited sample counts complicate model comparison.

[Follow a paper into code](github-repositories.md) · [Find a visual explanation](articles-and-resources.md)
