[CelebMatch](../README.md) · [Section index](README.md)

# A future website that teaches through one example

**Storyboard** · Begin with a display-cleared photo and the question “What makes two faces look alike?” Give visitors a choice between trying an example and tracing the research.

| Scene | Visitor action | What changes on screen |
|---|---|---|
| One pixel | Swap RGB and BGR | Color patch and actual three values |
| One filter | Change a kernel and stride | Highlighted input patch, products and output grid |
| One network | Switch Flatten to pooling | Parameter counter and retained spatial information |
| Training | Drag from epoch 11 to 15 | Accuracy and loss move in opposite directions |
| Explanation | Mask a highlighted patch | Original class score versus a control occlusion |
| Retrieval | Toggle grouping by person | Two repeated reference photos give way to three different people |
| Reconstruction | Change bottleneck width | Same inputs, reconstructions and error maps |
| Sampling | Move between latent codes or training checkpoints | VAE interpolation or fixed-seed GAN progression |
| Human judgment | Pick a preferred list before seeing scores | Panel agreement and disagreement with the model |

Only the historical curves and illustrative arithmetic are currently backed by the project materials. Require a reviewed artifact and caption for every new scene. Label synthetic examples clearly. Render a table or text equivalent for each graphic and support keyboard controls and reduced motion.

Use [CNN Explainer](https://poloclub.github.io/cnn-explainer/) and [GAN Lab](https://poloclub.github.io/ganlab/) as teaching references. Build the smallest [static showcase](../deployment/interactive-showcase.md) first. A live upload remains optional until the quality, permissions and privacy checks pass.
