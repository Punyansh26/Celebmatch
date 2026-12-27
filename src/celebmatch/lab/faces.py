"""Shared face geometry for dataset preparation and query inference."""

import hashlib
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from ..vision import HogEncoder, PhotoError, portrait_crop, require_one_face

SIZE = 64
CROPPED = "provided-crop-v1"
ANCHORS = np.array(
    [[38.2946, 51.6963], [73.5318, 51.5014], [56.0252, 71.7366],
     [41.5493, 92.3655], [70.7299, 92.2041]], dtype=np.float32,
) * (SIZE / 112)


def file_digest(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def face_size(face: Image.Image) -> Image.Image:
    return face.resize((SIZE, SIZE), Image.Resampling.LANCZOS)


class FaceCropper:
    def __init__(self, yunet: Path | None = None):
        if yunet is None:
            self.signature = "lbp-square-64-v1"
            self.detector = HogEncoder()
        else:
            self.signature = f"yunet-landmarks-64-v1/{file_digest(yunet)}"
            self.detector = cv2.FaceDetectorYN.create(str(yunet), "", (320, 320))

    def crop(self, image: Image.Image) -> tuple[Image.Image, Image.Image]:
        if isinstance(self.detector, HogEncoder):
            x, y, width, height = box = self.detector.detect(image)
            return face_size(image.crop((x, y, x + width, y + height))), portrait_crop(image, box)

        if min(image.size) < 40:
            raise PhotoError("Choose a photo at least 40 pixels wide and tall.")
        rgb = np.asarray(image)
        bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
        self.detector.setInputSize(image.size)
        _, faces = self.detector.detect(bgr)
        face = require_one_face([] if faces is None else faces)
        landmarks = face[4:14].reshape(5, 2)
        matrix, inliers = cv2.estimateAffinePartial2D(landmarks, ANCHORS, method=cv2.LMEDS)
        if matrix is None or inliers.sum() < 3 or not np.isfinite(matrix).all():
            raise PhotoError("The facial landmarks could not be aligned. Try a frontal photo.")
        aligned = cv2.warpAffine(rgb, matrix, (SIZE, SIZE), borderMode=cv2.BORDER_REPLICATE)
        return Image.fromarray(aligned), portrait_crop(image, face[:4])
