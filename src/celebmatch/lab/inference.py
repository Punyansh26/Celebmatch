"""Load a versioned checkpoint and serve the same representation used in evaluation."""

from pathlib import Path

import numpy as np
import torch

from .faces import CROPPED, FaceCropper, file_digest
from .models import MODEL_NAMES, FaceModel, ModelSpec, image_tensor

CHECKPOINT_VERSION = 1


def load_checkpoint(path: Path, device: torch.device) -> tuple[FaceModel, dict]:
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    if checkpoint.get("version") != CHECKPOINT_VERSION:
        raise ValueError("Unsupported model checkpoint format.")
    model = FaceModel(ModelSpec(**checkpoint["spec"]))
    model.load_state_dict(checkpoint["state"])
    return model.to(device).eval(), checkpoint


class CheckpointEncoder:
    def __init__(self, checkpoint_path: Path, yunet: Path | None):
        self.model, checkpoint = load_checkpoint(checkpoint_path, torch.device("cpu"))
        if checkpoint["dataset_kind"] != "portraits" or checkpoint["preprocessing"] == CROPPED:
            raise ValueError("Serving requires a portrait checkpoint trained with the query face cropper.")
        self.cropper = FaceCropper(yunet)
        if self.cropper.signature != checkpoint["preprocessing"]:
            raise ValueError("The checkpoint was trained with a different face cropper.")
        self.dimension = self.model.spec.dimension
        self.label = MODEL_NAMES[self.model.spec.name]
        self.signature = f"checkpoint-v1/{file_digest(checkpoint_path)}/{self.cropper.signature}"

    @torch.inference_mode()
    def encode(self, image):
        face, preview = self.cropper.crop(image)
        pixels = torch.from_numpy(np.array(face))[None]
        vector = self.model.embedding(image_tensor(pixels, torch.device("cpu")))[0]
        return vector.numpy(), preview
