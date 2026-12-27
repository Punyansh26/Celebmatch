[CelebMatch](../README.md) · [Section index](README.md)

# 03 · Is the network looking at the background?

**Proposed diagnostic** · A recognizable scene, text or hairstyle could drive the classifier. Pick a fixed validation panel before generating maps. Include five correctly classified and five incorrect photos from different labels when available. Note this is a diagnostic sample.

1. Save the original prediction, runner-up and unnormalized class scores. Capture the first, second and third convolution outputs in inference mode.
2. For each layer display the same eight channel indices across the panel. Use a shared scale per channel and label dead channels. Avoid selecting only striking maps.
3. Compute [Grad-CAM](../research/12-model-interpretability.md) for the original predicted class. For mistakes add a second map for the true label.
4. Occlude the strongest region with a constant patch. Place the same size patch at five seeded control locations. Compare the drop in the original class logit with the median control drop. Repeat with a blurred patch to check occlusion artifacts.
5. Randomize the final head and rerun. Maps that barely change deserve skepticism.

**Keep** · One private contact sheet per case with input, map, masked image and score changes. For the portfolio use display-cleared photos or diagrams. Report counterexamples where background occlusion matters more than face occlusion. A heatmap alone cannot establish causality.
