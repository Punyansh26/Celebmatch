import hashlib
import io
import os
from pathlib import Path
from threading import Lock

import cv2
import numpy as np
from PIL import Image, ImageOps, UnidentifiedImageError
from skimage import data, feature

MAX_BYTES = 8 * 1024 * 1024
MAX_PIXELS = 24_000_000
FORMATS = {"JPEG", "PNG", "WEBP"}
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp"}
HOG_SETTINGS = {"pixels_per_cell": (12, 12), "cells_per_block": (2, 2)}


class PhotoError(ValueError):
    """An input photo needs to be replaced or cropped."""


def decode_photo(content: bytes) -> Image.Image:
    if not content or len(content) > MAX_BYTES:
        raise PhotoError("Choose a photo under 8 MB.")
    try:
        with Image.open(io.BytesIO(content)) as image:
            if image.format not in FORMATS:
                raise PhotoError("Choose a JPEG, PNG, or WebP photo.")
            if image.width * image.height > MAX_PIXELS:
                raise PhotoError("Choose a photo with fewer than 24 million pixels.")
            if getattr(image, "is_animated", False):
                raise PhotoError("Choose a still photo.")
            corrected = ImageOps.exif_transpose(image).convert("RGB")
            corrected.thumbnail((800, 800), Image.Resampling.LANCZOS)
            return corrected
    except Image.DecompressionBombError as exc:
        raise PhotoError("Choose a photo with fewer than 24 million pixels.") from exc
    except (UnidentifiedImageError, OSError, SyntaxError, OverflowError, ValueError) as exc:
        if isinstance(exc, PhotoError):
            raise
        raise PhotoError("This photo could not be opened. Try a fresh JPEG, PNG, or WebP.") from exc


def require_one_face(faces):
    if len(faces) == 0:
        raise PhotoError("No face found. Try a well-lit photo with a face looking at the camera.")
    if len(faces) > 1:
        raise PhotoError("More than one face found. Crop the photo to show one person.")
    return faces[0]


def portrait_crop(image: Image.Image, box) -> Image.Image:
    x, y, width, height = box
    side = min(int(max(width, height) * 1.65), image.width, image.height)
    left = max(0, min(round(x + width / 2 - side / 2), image.width - side))
    top = max(0, min(round(y + height / 2 - side / 2), image.height - side))
    return image.crop((left, top, left + side, top + side))


class HogEncoder:
    signature = "lbp-hog-v1"
    dimension = 1764

    def __init__(self):
        self.detector = feature.Cascade(data.lbp_frontal_face_cascade_filename())

    def detect(self, image: Image.Image) -> tuple[int, int, int, int]:
        gray = image.convert("L")
        extent = min(gray.size)
        if extent < 40:
            raise PhotoError("Choose a photo at least 40 pixels wide and tall.")
        detected = self.detector.detect_multi_scale(
            img=np.asarray(gray),
            scale_factor=1.2,
            step_ratio=1,
            min_size=(40, 40),
            max_size=(extent, extent),
            min_neighbor_number=8,
        )
        face = require_one_face(detected)
        return tuple(int(face[key]) for key in ("c", "r", "width", "height"))

    def encode(self, image: Image.Image) -> tuple[np.ndarray, Image.Image]:
        x, y, width, height = box = self.detect(image)
        face = image.crop((x, y, x + width, y + height))
        return hog_features(face), portrait_crop(image, box)


def hog_pixels(face: Image.Image) -> Image.Image:
    return face.convert("L").resize((96, 96), Image.Resampling.LANCZOS)


def hog_features(face: Image.Image) -> np.ndarray:
    return feature.hog(np.asarray(hog_pixels(face)), **HOG_SETTINGS)


class SFaceEncoder:
    dimension = 128

    def __init__(self, detector: Path, recognizer: Path):
        with detector.open("rb") as detector_file, recognizer.open("rb") as recognizer_file:
            self.signature = "yunet-sface-v1/" + "/".join(
                hashlib.file_digest(file, "sha256").hexdigest()
                for file in (detector_file, recognizer_file)
            )
        self.detector = cv2.FaceDetectorYN.create(str(detector), "", (320, 320))
        self.recognizer = cv2.FaceRecognizerSF.create(str(recognizer), "")

    def encode(self, image: Image.Image) -> tuple[np.ndarray, Image.Image]:
        bgr = cv2.cvtColor(np.asarray(image), cv2.COLOR_RGB2BGR)
        self.detector.setInputSize(image.size)
        _, faces = self.detector.detect(bgr)
        face = require_one_face([] if faces is None else faces)
        aligned = self.recognizer.alignCrop(bgr, face)
        return self.recognizer.feature(aligned).ravel(), portrait_crop(image, face[:4])


class Vision:
    def __init__(self, encoder):
        self.encoder = encoder
        self.lock = Lock()

    @classmethod
    def from_environment(cls):
        checkpoint = os.environ.get("CELEBMATCH_CHECKPOINT")
        detector = os.environ.get("CELEBMATCH_YUNET")
        recognizer = os.environ.get("CELEBMATCH_SFACE")
        if checkpoint:
            if recognizer:
                raise ValueError("Choose one of CELEBMATCH_CHECKPOINT and CELEBMATCH_SFACE.")
            from .lab.inference import CheckpointEncoder

            return cls(CheckpointEncoder(Path(checkpoint), Path(detector) if detector else None))
        if bool(detector) != bool(recognizer):
            raise ValueError("Set both CELEBMATCH_YUNET and CELEBMATCH_SFACE to use ONNX models.")
        return cls(SFaceEncoder(Path(detector), Path(recognizer)) if detector else HogEncoder())

    @property
    def signature(self) -> str:
        return self.encoder.signature

    def describe(self, content: bytes) -> tuple[np.ndarray, Image.Image]:
        image = decode_photo(content)
        if min(image.size) < 40:
            raise PhotoError("Choose a photo at least 40 pixels wide and tall.")
        with self.lock:
            vector, crop = self.encoder.encode(image)
        vector = np.asarray(vector, dtype=np.float32)
        norm = np.linalg.norm(vector)
        if vector.shape != (self.encoder.dimension,) or not np.isfinite(norm) or norm == 0:
            raise PhotoError("The face has too little visible detail. Try another photo.")
        return vector / norm, crop
