[CelebMatch](../README.md) · [Section index](README.md)

# 04 · What comes from pretraining?

**Proposed test** · Compare the selected scratch CNN with frozen ImageNet EfficientNetB0 and ResNet50 backbones. Keep [the new split](02-improved-cnn.md), seeds and 224² inputs fixed. Use average pooling and a softmax head per backbone.

| Stage | Trainable weights | Proposed budget |
|---|---|---|
| Linear probe | New classifier head | Adam 0.001 for up to 10 epochs |
| Adaptation | Head and final convolutional block | Adam 0.00001 for up to 10 more epochs |
| Isolation control | Randomly initialized copy of one backbone, frozen | Same head schedule as linear probe |

Use each model's input contract. [EfficientNet](https://keras.io/api/applications/efficientnet/) includes rescaling. For [ResNet50](https://keras.io/api/applications/resnet/) use `keras.applications.resnet.preprocess_input` on RGB pixels in [0,255]. Do not prepend the baseline rescaling layer. Keep batch normalization frozen. Recompile after changing trainable layers.

Select each stage by minimum validation loss. Preserve the frozen checkpoint if adaptation degrades validation. Record trainable and total parameters, time to best epoch, per-class F1 and mistakes on the fixed panel. Test the locked classifier once. A classifier win earns a retrieval trial, not a claim about resemblance.

[Build the probe](../research/05-transfer-learning.md) · [Evaluate its features](05-face-embeddings.md)
