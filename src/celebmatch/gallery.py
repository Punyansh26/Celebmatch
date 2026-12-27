import io
import sqlite3
from contextlib import closing
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .vision import MAX_BYTES, Vision

DEMO_PATH = Path(__file__).parent / "demo"
DEMO_PHOTOS = {
    "Eileen Collins": DEMO_PATH / "collins.jpg",
    "Grace Hopper": DEMO_PATH / "hopper.jpg",
}


@dataclass(frozen=True)
class Reference:
    name: str
    vector: np.ndarray
    portrait: bytes


def describe_reference(name: str, photo: Path, vision: Vision) -> Reference:
    with photo.open("rb") as source:
        vector, crop = vision.describe(source.read(MAX_BYTES + 1))
    preview = io.BytesIO()
    crop.thumbnail((256, 256))
    crop.save(preview, format="JPEG", quality=85)
    return Reference(name, vector, preview.getvalue())


class Gallery:
    def __init__(self, references: list[Reference], *, demo: bool = False):
        if not references:
            raise ValueError("The reference gallery is empty.")
        self.references = tuple(references)
        self.vectors = np.stack([reference.vector for reference in references])
        self.people = len({reference.name for reference in references})
        self.demo = demo

    @classmethod
    def example(cls, vision: Vision):
        return cls(
            [describe_reference(name, photo, vision) for name, photo in DEMO_PHOTOS.items()],
            demo=True,
        )

    @classmethod
    def from_index(cls, path: Path, vision: Vision):
        with closing(sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True)) as db:
            metadata = db.execute("SELECT encoder FROM metadata").fetchone()
            if metadata != (vision.signature,):
                raise ValueError("The gallery uses different face features. Rebuild the index with this encoder.")
            references = []
            for name, vector_data, portrait in db.execute(
                "SELECT name, vector, portrait FROM photos ORDER BY id"
            ):
                vector = np.frombuffer(vector_data, dtype="<f4")
                if vector.size != vision.encoder.dimension or not np.isclose(np.linalg.norm(vector), 1):
                    raise ValueError("The gallery contains an invalid vector. Rebuild the index.")
                references.append(Reference(name, vector, portrait))
        return cls(references)

    def match(self, vector: np.ndarray) -> list[dict]:
        scores = np.clip(self.vectors @ vector, -1, 1)
        ranked = np.argsort(-scores, kind="stable")
        seen = set()
        results = []
        for photo_id in ranked:
            reference = self.references[photo_id]
            if reference.name in seen:
                continue
            seen.add(reference.name)
            results.append({
                "name": reference.name,
                "score": round(float(scores[photo_id]), 4),
                "portrait": f"/api/portraits/{photo_id}",
            })
            if len(results) == 3:
                break
        return results
