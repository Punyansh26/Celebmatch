[CelebMatch](../README.md) · [Section index](README.md)

# Why CelebMatch?

Take two photos of the same person, one laughing in daylight and one looking away under stage lighting. If each photo reminds a viewer of a different celebrity, should the system return the same answer twice?

For this project, either outcome can be good. We want the ranking to make sense for the **submitted photograph**. A change in expression may deserve a different result. A change in file encoding alone should have little effect. That distinction suggests two paired tests before writing a website.

## What a visitor should see

A usable photo leads to three different celebrities, one reference image for each, and an explanation of how the comparison was made. A score describes similarity within a particular representation. No identity claim, verification threshold or probability of being that person belongs on the page.

A learner can follow the same example backward through the reference gallery, feature vector, network layers and data choices. The generative labs explore a separate question about what information a model can preserve or invent.

## Current boundary

The repository contains one [classification notebook](../../celeb_lookalike.ipynb). The [saved observations](../experiments/01-baseline-cnn.md) support a discussion of optimization and architecture. A new experiment is needed for every claim about ranking, reconstruction or generation. Start with the smallest useful comparison and publish the failures alongside successful examples.
