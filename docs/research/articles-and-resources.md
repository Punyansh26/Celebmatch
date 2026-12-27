[CelebMatch](../README.md) · [Section index](README.md)

# Articles and interactive study prompts

Choose a question before opening the link. Close the article and reproduce its idea using the CelebMatch shapes.

## Sketch a network

- [Stanford CS231n · Convolutional networks](https://cs231n.github.io/convolutional-networks/) — calculate the first convolution and pooling dimensions without running Keras.
- [CNN Explainer](https://poloclub.github.io/cnn-explainer/) — follow one activation from inputs to its weighted sum. Explain why channel count changes while the same filter is reused across locations.
- [Distill · Computing Receptive Fields](https://distill.pub/2019/computing-receptive-fields/) — verify the final pooled unit's 22-pixel span and eight-pixel spacing.
- [Keras · Transfer learning](https://keras.io/guides/transfer_learning/) — explain why changing trainable layers requires recompilation.

## Interrogate an image

- [Distill · Feature Visualization](https://distill.pub/2017/feature-visualization/) — contrast synthesizing a channel's preferred input with explaining an existing prediction.
- [Keras · Grad-CAM](https://keras.io/examples/vision/grad_cam/) — identify the tensor whose derivative is averaged across space.
- [Keras · Siamese triplets](https://keras.io/examples/vision/siamese_network/) — calculate a violating triplet and one that contributes zero loss.
- [OpenCV · Face detection and recognition](https://docs.opencv.org/4.x/d0/dd4/tutorial_dnn_face.html) — trace detection to alignment. Its verification thresholds belong to different evaluation tasks.

## Generate and critique

- [Keras blog · Building Autoencoders](https://blog.keras.io/building-autoencoders-in-keras.html) — predict what a denoising target should contain. Check older code against current Keras examples.
- [TensorFlow · Convolutional VAE](https://www.tensorflow.org/tutorials/generative/cvae) — locate the sampling operation and identify the likelihood assumption.
- [GAN Lab](https://poloclub.github.io/ganlab/) — compare changes in the generated distribution with changes in the decision boundary.
- [Distill · Checkerboard Artifacts](https://distill.pub/2016/deconv-checkerboard/) — sketch overlaps for stride two with kernels three and four.
- [Google · GAN failure modes](https://developers.google.com/machine-learning/gan/problems) — distinguish collapse from gradients that vanish. Choose a diagnostic grid for each.

**Finish the reading session** · Add one calculation and a falsifiable prediction to an [experiment record](../experiments/experiment-template.md).
