[CelebMatch](../README.md) · [Section index](README.md)

# Milestones and exit checks

A box represents evidence a reviewer can inspect. An explanatory page alone does not complete its associated experiment.

- [x] **M0 · Historical audit.** Reconcile the two fits, report class counts, identify the source/summary difference and calculate parameter concentration. [Evidence](../experiments/01-baseline-cnn.md)
- [ ] **M1 · Reproducible control.** Verify runtime imports, preserve the raw data, save grouped assignments and reload a selected classifier checkpoint.
- [ ] **M2 · Understand the CNN.** Compare heads over paired seeds and record activation and occlusion examples including a failure.
- [ ] **M3 · Compare representations.** Run one transfer baseline and one aligned face encoder. Record preprocessing and similarity checks on held-out photographs.
- [ ] **M4 · Retrieve distinct people.** Review reference permissions and counts, verify grouping, manually check ranking math and report invalid-image behavior.
- [ ] **M5 · Evaluate resemblance.** Lock the model and gallery before the held-out review. Report coverage, paired ratings, disagreement and uncertainty even if the result is inconclusive.
- [ ] **M6 · Generative lab.** Use a reviewed crop manifest and save AE reconstructions, VAE prior samples and repeated DCGAN seed grids. Include a memorization check.
- [ ] **M7 · Showcase.** Publish only reviewed figures with evidence links, captions, text alternatives and clearly marked limitations.

M6 can branch after the data audit. If the gallery cannot yet be displayed, continue with the numeric examples and static curves. [Journal conventions](progress/README.md)
