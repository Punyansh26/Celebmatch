[CelebMatch](../README.md) · [Section index](README.md)

# Questions that could change a decision

| Hypothesis | Comparison | Evidence against it |
|---|---|---|
| The large dense head hurts validation | [Flatten versus global averages](../experiments/02-improved-cnn.md) | The smaller head repeatedly loses on identical splits |
| Scenery drives some labels | [Occlusion controls](../experiments/03-feature-visualization.md) | Background masking behaves like equal-area random controls |
| Alignment improves resemblance | [Wide versus aligned crops](../experiments/05-face-embeddings.md) | Reviewers prefer the wider context or detection failures cancel gains |
| More references help | [One, three and five per person](../experiments/06-lookalike-retrieval.md) | Extra images create frequent false favorites |
| Better reconstructions yield better neighbors | [AE codes versus CNN features](../experiments/07-autoencoder.md) | Lower MSE coincides with fewer human-approved matches |
| A structured prior helps sampling | [VAE compared with AE](../experiments/08-vae.md) | Prior samples remain repetitive or reveal no usable structure |

**Keep explanations tentative.** A weaker result could reflect the preprocessing recipe, data imbalance or a runtime bug. Write down one alternative explanation and the cheapest control that separates it from the headline hypothesis. Avoid using the held-out panel to design that control.
