[CelebMatch](../README.md) · [Section index](README.md)

# 06 · Make eye positions comparable

A detector finds a box. Landmarks locate points within the face. Alignment rotates, scales and translates the crop toward a template. These decisions determine how much pose, hair and scenery survive.

Suppose the detected eyes are at (30,40) and (70,50). The line is tilted by $\arctan(10/40)\approx14.0°$ and the separation is $\sqrt{1700}\approx41.23$ pixels. For a target separation of 50 pixels the scale factor is 1.213. A similarity transform can level the eyes without stretching one axis more than the other.

```python
import numpy as np
delta = np.array([70, 50]) - np.array([30, 40])
print(np.degrees(np.arctan2(delta[1], delta[0])))
print(50 / np.linalg.norm(delta))
```

Use the detector's full landmark set in real alignment. With OpenCV, set the input size to image width and height, run YuNet, require one detection and pass the selected row and original image to SFace's `alignCrop`. Draw the landmarks on a separate copy so the model never sees the dots. [OpenCV tutorial](https://docs.opencv.org/4.x/d0/dd4/tutorial_dnn_face.html) · [MTCNN paper](https://arxiv.org/abs/1604.02878)

**Question** · Would aligning every face remove a useful resemblance cue? Compare a tight aligned crop against a wider crop retaining hair, holding the encoder constant. Report both scores on shared successes and detection failures on the full set. [Test the pipeline](../experiments/05-face-embeddings.md).
