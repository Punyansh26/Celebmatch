"""Prepare deterministic identity-disjoint face datasets without mutating the source."""

import hashlib
import json
import random
from collections import Counter
from dataclasses import asdict, dataclass
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from PIL import Image
from torch.utils.data import Dataset

from ..vision import IMAGE_EXTENSIONS, MAX_BYTES, PhotoError, decode_photo
from .faces import CROPPED, SIZE, FaceCropper, face_size

DATASET_VERSION = 1


@dataclass(frozen=True)
class Sample:
    key: str
    person: str
    source: str
    split: str = ""
    role: str = ""


def read_source(path: Path) -> Image.Image:
    with path.open("rb") as stream:
        return decode_photo(stream.read(MAX_BYTES + 1))


def pixels_key(image: Image.Image) -> str:
    return hashlib.sha256(image.tobytes()).hexdigest()


def perceptual_hash(image: Image.Image) -> int:
    pixels = np.asarray(image.convert("L").resize((17, 16), Image.Resampling.LANCZOS))
    horizontal = np.packbits((pixels[:, 1:] > pixels[:, :-1]).ravel())
    return int.from_bytes(horizontal.tobytes(), "big")


def manifest_key(manifest: dict) -> str:
    canonical = {field: value for field, value in manifest.items() if field != "fingerprint"}
    return hashlib.sha256(json.dumps(canonical, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def source_people(source: Path, identities: Path | None) -> dict[str, list[Path]]:
    people: dict[str, list[Path]] = {}
    if identities:
        names = set()
        for line_number, line in enumerate(identities.read_text().splitlines(), 1):
            if not line.strip():
                continue
            fields = line.split()
            if len(fields) != 2 or Path(fields[0]).name != fields[0] or fields[0] in names:
                raise ValueError(f"Expected a unique image filename and identity on line {line_number}.")
            filename, person = fields
            names.add(filename)
            people.setdefault(person, []).append(source / filename)
        return {person: sorted(paths) for person, paths in sorted(people.items())}
    for folder in sorted(source.iterdir()):
        if folder.is_dir() and not folder.name.startswith("."):
            people[folder.name] = [
                photo for photo in sorted(folder.rglob("*"))
                if photo.is_file() and photo.suffix.lower() in IMAGE_EXTENSIONS
            ]
    return people


def prepare(source: Path, output: Path, *, seed: int = 42, gallery_size: int = 1,
            duplicate_distance: int = 8, yunet: Path | None = None, cropped: bool = False,
            kind: str = "portraits", identities: Path | None = None,
            max_people: int | None = None, max_photos: int | None = None) -> dict:
    if not source.is_dir():
        raise ValueError(f"No source directory at {source}.")
    if output.exists() or output.resolve().is_relative_to(source.resolve()):
        raise ValueError("Choose a new dataset directory outside the source.")
    if gallery_size < 1 or not 0 <= duplicate_distance <= 256:
        raise ValueError("Use a positive gallery size and a duplicate distance between 0 and 256.")
    if kind not in {"portraits", "synthetic"} or (cropped and yunet):
        raise ValueError("Choose either existing crops or YuNet, and a supported dataset kind.")
    if max_people is not None and max_people < 6:
        raise ValueError("Use at least six people for an identity-disjoint pilot.")
    if max_photos is not None and max_photos <= gallery_size:
        raise ValueError("Allow at least one query photo beyond the per-person gallery size.")
    candidates = source_people(source, identities)
    if max_people is not None:
        sample_pool = [name for name, paths in candidates.items() if len(paths) > gallery_size]
        chosen = set(random.Random(seed).sample(sample_pool, min(max_people, len(sample_pool))))
        candidates = {name: paths for name, paths in candidates.items() if name in chosen}
    cropper = None if cropped else FaceCropper(yunet)
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as workspace:
        destination = Path(workspace) / "dataset"
        images = destination / "images"
        images.mkdir(parents=True)
        people: dict[str, list[Sample]] = {}
        seen: dict[str, Sample] = {}
        skipped = []
        for person, photos in candidates.items():
            hashes = []
            if max_photos is not None:
                random.Random(f"{seed}:{person}").shuffle(photos)
            for photo in photos:
                if photo.suffix.lower() not in IMAGE_EXTENSIONS:
                    continue
                relative = photo.relative_to(source).as_posix()
                try:
                    image = read_source(photo)
                    face = cropper.crop(image)[0] if cropper else face_size(image)
                except (OSError, PhotoError) as exc:
                    skipped.append({"source": relative, "reason": str(exc)})
                    continue
                key = pixels_key(face)
                previous = seen.get(key)
                if previous is not None:
                    if previous.person != person:
                        raise ValueError(f"The same crop occurs under different names: {previous.source} and {relative}.")
                    skipped.append({"source": relative, "reason": "Identical face crop."})
                    continue
                sample = Sample(key, person, relative)
                seen[key] = sample
                visual_hash = perceptual_hash(face)
                if any((visual_hash ^ other).bit_count() <= duplicate_distance for other in hashes):
                    skipped.append({"source": relative, "reason": "Near-duplicate face crop."})
                    continue
                hashes.append(visual_hash)
                people.setdefault(person, []).append(sample)
                face.save(images / f"{key}.png")
                if len(hashes) == max_photos:
                    break

        eligible = sorted(person for person, samples in people.items() if len(samples) > gallery_size)
        if len(people) < 6 or len(eligible) < 4:
            raise ValueError(
                f"Need at least six people total and four with at least {gallery_size + 1} distinct "
                f"usable photos. Found {len(people)} total and {len(eligible)} eligible "
                f"after skipping {len(skipped)} photos."
            )
        rng = random.Random(seed)
        rng.shuffle(eligible)
        heldout = min(max(2, round(len(people) * .2)), len(eligible) // 2, (len(people) - 2) // 2)
        assignments = dict.fromkeys(eligible[:heldout], "test") | dict.fromkeys(eligible[heldout:heldout * 2], "dev")
        rows = []
        for person, samples in people.items():
            rng.shuffle(samples)
            split = assignments.get(person, "train")
            for i, sample in enumerate(samples):
                role = "train" if split == "train" else ("gallery" if i < gallery_size else "query")
                rows.append(asdict(Sample(sample.key, person, sample.source, split, role)))
        manifest = {
            "version": DATASET_VERSION,
            "kind": kind,
            "preprocessing": cropper.signature if cropper else CROPPED,
            "size": SIZE,
            "seed": seed,
            "gallery_size": gallery_size,
            "duplicate_distance": duplicate_distance,
            "source_limits": {"people": max_people, "photos_per_person": max_photos},
            "samples": rows,
            "skipped": skipped,
            "counts": dict(Counter(f"{row['split']}/{row['role']}" for row in rows)),
            "people": dict(Counter(assignments.get(person, "train") for person in people)),
        }
        manifest["fingerprint"] = manifest_key(manifest)
        (destination / "dataset.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n")
        destination.rename(output)
    return manifest


def read_manifest(root: Path, *, verify_images: bool = False) -> dict:
    manifest = json.loads((root / "dataset.json").read_text())
    if manifest.get("version") != DATASET_VERSION or manifest.get("size") != SIZE:
        raise ValueError("Unsupported dataset format. Prepare this dataset again.")
    if manifest.get("fingerprint") != manifest_key(manifest):
        raise ValueError("The dataset manifest has changed. Prepare this dataset again.")
    if verify_images:
        for row in manifest["samples"]:
            key = row["key"]
            with Image.open(root / "images" / f"{key}.png") as image:
                if image.mode != "RGB" or image.size != (SIZE, SIZE) or pixels_key(image) != key:
                    raise ValueError(f"Invalid prepared image {key}. Prepare this dataset again.")
    return manifest


class Faces(Dataset):
    def __init__(self, root: Path, manifest: dict, split: str, role: str | None = None):
        self.root = root
        self.rows = [
            Sample(**row) for row in manifest["samples"]
            if row["split"] == split and (role is None or row["role"] == role)
        ]
        people = sorted({row.person for row in self.rows})
        self.labels = {person: index for index, person in enumerate(people)}

    def image(self, index: int) -> Image.Image:
        with Image.open(self.root / "images" / f"{self.rows[index].key}.png") as image:
            return image.copy()

    def __getitem__(self, index: int):
        row = self.rows[index]
        return np.array(self.image(index)), self.labels[row.person], index

    def __len__(self) -> int:
        return len(self.rows)
