[CelebMatch](../README.md) · [Section index](README.md)

# Code reading guide

Read one function or data transformation at a time. Predict shapes before executing it. Keep the upstream revision, authors and license in the run record if adapting code. Code, checkpoint and training-data permissions may differ.

| Repository or file | Inspect first | Independent exercise |
|---|---|---|
| [Keras · convolutional autoencoder](https://github.com/keras-team/keras-io/blob/master/examples/vision/autoencoder.py) | How noisy inputs are paired with clean targets | Add a channel dimension check and adapt grayscale outputs to RGB |
| [Keras · VAE](https://github.com/keras-team/keras-io/blob/master/examples/generative/vae.py) | Sampling layer and loss reductions in the training step | Derive the change in KL weighting when the image size doubles |
| [Keras · DCGAN](https://github.com/keras-team/keras-io/blob/master/examples/generative/dcgan_overriding_train_step.py) | Variables updated by each optimizer | Trace which network receives gradients on each pass |
| [Keras · Grad-CAM](https://github.com/keras-team/keras-io/blob/master/examples/vision/grad_cam.py) | Intermediate outputs and pooling of gradients | Explain why a selected class score is needed |
| [OpenCV Zoo · YuNet](https://github.com/opencv/opencv_zoo/tree/main/models/face_detection_yunet) | Input dimensions and detection rows | Draw boxes and landmarks on a copy, then count rejected crops |
| [OpenCV Zoo · SFace](https://github.com/opencv/opencv_zoo/tree/main/models/face_recognition_sface) | Alignment and feature comparison | Verify self-similarity, then build an exact three-person ranking |
| [Sony Research · AVFS](https://github.com/SonyResearch/a_view_from_somewhere) | Triplet files, FFHQ mapping and released models | Reproduce vote counting on three synthetic examples before using real ratings |
| [NVIDIA · FFHQ](https://github.com/NVlabs/ffhq-dataset) | Metadata, thumbnail identifiers and attribution | Estimate disk costs for a fixed subset |
| [KaggleHub](https://github.com/Kaggle/kagglehub) | Versioned dataset handles and cache behavior | Make a manifest independent of the local cache root |

## Two website studies

[Poloclub CNN Explainer](https://github.com/poloclub/cnn-explainer) connects network layers to local arithmetic. For CelebMatch, make a visitor predict a filter response before revealing the weighted sum. [GAN Lab](https://github.com/poloclub/ganlab) animates the two-player game on simple distributions. Borrow the teaching sequence and show recorded outputs from our own training runs instead of browser training on visitor faces.

[Colab MCP](https://github.com/googlecolab/colab-mcp) is separate infrastructure. Read the [project connection boundary](../training/colab-mcp.md) before considering any live session.
