"""Evaluate retrieval, reconstruction and generation as distinct tasks."""

from collections import defaultdict
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader

from ..vision import hog_features
from .data import Faces
from .faces import SIZE
from .models import image_tensor, rgb_pixels

FEATURE_LIMIT = 128
BOOTSTRAP_SAMPLES = 2000


def normalize(vectors: np.ndarray) -> np.ndarray:
    vectors = np.asarray(vectors, dtype=np.float32)
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    valid = np.isfinite(norms) & (norms > 1e-12)
    return np.divide(vectors, norms, out=np.zeros_like(vectors), where=valid)


@torch.inference_mode()
def describe(faces: Faces, model, device: torch.device, batch_size: int) -> tuple[np.ndarray, float]:
    vectors = []
    elapsed = 0.
    for pixels, _, _ in DataLoader(faces, batch_size=batch_size):
        start = perf_counter()
        if model is None:
            batch = [hog_features(Image.fromarray(image)) for image in pixels.numpy()]
        else:
            batch = model.embedding(image_tensor(pixels, device)).cpu().numpy()
        elapsed += perf_counter() - start
        vectors.extend(batch)
    return normalize(np.stack(vectors)), elapsed


def score_ranks(queries: np.ndarray, gallery: np.ndarray, query_people: list[str],
                gallery_people: list[str]) -> list[int]:
    """Return one-based ranks over people, with zero for an unavailable match."""
    people = sorted(set(gallery_people))
    groups = [np.flatnonzero(np.asarray(gallery_people) == person) for person in people]
    labels = {person: index for index, person in enumerate(people)}
    gallery_valid = np.any(gallery, axis=1)
    ranks = []
    for start in range(0, len(queries), 128):
        query = queries[start:start + 128]
        scores = query @ gallery.T
        scores[:, ~gallery_valid] = -np.inf
        best = np.stack([scores[:, group].max(axis=1) for group in groups], axis=1)
        for vector, row, person in zip(query, best, query_people[start:start + len(query)], strict=True):
            positive = labels[person]
            if not np.any(vector) or not np.isfinite(row[positive]):
                ranks.append(0)
            else:
                value = row[positive]
                ranks.append(1 + int(np.count_nonzero(row > value)) + int(np.count_nonzero(row[:positive] == value)))
    return ranks


def person_values(rows: list[dict]) -> dict[str, np.ndarray]:
    by_person = defaultdict(list)
    for row in rows:
        rank = row["rank"]
        by_person[row["person"]].append((rank == 1, 0 < rank <= 3, (1 / rank) if rank else 0, bool(rank)))
    return {person: np.mean(by_person[person], axis=0) for person in sorted(by_person)}


def interval(values: np.ndarray, seed: int) -> list[float]:
    rng = np.random.default_rng(seed)
    # Chunk the resampling so a large number of held-out people stays memory bounded.
    means = []
    for start in range(0, BOOTSTRAP_SAMPLES, 64):
        indices = rng.integers(len(values), size=(min(64, BOOTSTRAP_SAMPLES - start), len(values)))
        means.extend(values[indices].mean(axis=1))
    return [float(bound) for bound in np.quantile(means, [.025, .975])]


def retrieval(queries: Faces, gallery: Faces, model, device: torch.device, batch_size: int,
              seed: int, *, intervals: bool = False) -> dict:
    references, gallery_seconds = describe(gallery, model, device, batch_size)
    vectors, query_seconds = describe(queries, model, device, batch_size)
    ranks = score_ranks(vectors, references, [row.person for row in queries.rows], [row.person for row in gallery.rows])
    rows = [
        {"key": row.key, "person": row.person, "rank": rank}
        for row, rank in zip(queries.rows, ranks, strict=True)
    ]
    by_person = np.stack(list(person_values(rows).values()))
    metrics = dict(zip(("recall_at_1", "recall_at_3", "mrr", "coverage"), by_person.mean(axis=0).tolist(), strict=True))
    if intervals:
        metrics["recall_at_1_ci95"] = interval(by_person[:, 0], seed)
    return metrics | {
        "queries": len(queries),
        "gallery_photos": len(gallery),
        "people": len(by_person),
        "embedding_ms_per_query": 1000 * query_seconds / len(queries),
        "embedding_ms_per_gallery_photo": 1000 * gallery_seconds / len(gallery),
        "ranks": rows,
    }


def image_grid(images: np.ndarray, path: Path, columns: int = 8):
    gap = 2
    rows = (len(images) + columns - 1) // columns
    grid = Image.new("RGB", (SIZE * columns + gap * (columns - 1), SIZE * rows + gap * (rows - 1)),
                     color=(27, 25, 42))
    for index, pixels in enumerate(images):
        grid.paste(Image.fromarray(pixels), ((SIZE + gap) * (index % columns), (SIZE + gap) * (index // columns)))
    with TemporaryDirectory(dir=path.parent) as workspace:
        pending = Path(workspace) / path.name
        grid.save(pending)
        pending.replace(path)


def hog_matrix(images):
    return normalize(np.stack([hog_features(Image.fromarray(image)) for image in images]))


def polynomial_mmd(real: np.ndarray, generated: np.ndarray) -> float:
    """Unbiased squared MMD in unit-normalized HOG space."""
    n = len(real)
    rr = (real @ real.T + 1) ** 3
    gg = (generated @ generated.T + 1) ** 3
    rg = (real @ generated.T + 1) ** 3
    return float((rr.sum() - np.trace(rr) + gg.sum() - np.trace(gg)) / (n * (n - 1)) - 2 * rg.mean())


@torch.inference_mode()
def reconstruction_metrics(model, faces: Faces, device: torch.device, batch_size: int,
                           grid_path: Path | None = None) -> dict:
    absolute_error = squared_error = 0.
    grid = []
    for pixels, _, _ in DataLoader(faces, batch_size=batch_size):
        actual = image_tensor(pixels, device)
        reconstructed = model.reconstruct(actual)
        difference = (reconstructed - actual) / 2
        absolute_error += difference.abs().sum().item()
        squared_error += difference.square().sum().item()
        if grid_path is not None and len(grid) < 8:
            grid.extend(zip(pixels.numpy()[:8], rgb_pixels(reconstructed)[:8], strict=True))
    count = len(faces) * SIZE * SIZE * 3
    metrics = {"mae": absolute_error / count, "psnr_db": float(-10 * np.log10(max(squared_error / count, 1e-12))),
               "photos": len(faces)}
    if grid_path is not None:
        inputs, outputs = zip(*grid[:8], strict=True)
        image_grid(np.array(inputs + outputs), grid_path, len(inputs))
        metrics["grid"] = grid_path.name
    return metrics


def sampled_features(faces: Faces, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    indices = rng.choice(len(faces), min(len(faces), FEATURE_LIMIT), replace=False)
    return hog_matrix(np.array([faces[int(index)][0] for index in indices]))


@torch.inference_mode()
def generation_metrics(model, real_hog: np.ndarray, device: torch.device, batch_size: int,
                       seed: int, *, train_hog: np.ndarray | None = None, grid_path: Path | None = None) -> dict:
    n = len(real_hog)
    latent = torch.randn(max(n, 32), model.spec.dimension, generator=torch.Generator().manual_seed(seed))
    generated = np.concatenate([
        rgb_pixels(model.generator(part.to(device))) for part in latent.split(batch_size)
    ])
    generated_hog = hog_matrix(generated[:n])
    metrics = {"hog_mmd_squared": polynomial_mmd(real_hog, generated_hog), "sample_count": n}
    if train_hog is not None:
        scores = (generated_hog @ train_hog.T).max(axis=1)
        metrics.update(mean_nearest_train_hog_cosine=float(scores.mean()), train_comparison_photos=len(train_hog))
    if grid_path is not None:
        image_grid(generated[:32], grid_path)
        metrics["grid"] = grid_path.name
    return metrics
