"""Render the portfolio's fixed HOG trace and publishable synthetic sample grids."""

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image
from skimage import feature

from .gallery import DEMO_PHOTOS, Gallery
from .showcase import WEB
from .vision import HOG_SETTINGS, HogEncoder, Vision, decode_photo, hog_pixels

OUTPUT = WEB / "portfolio"


def export_trace(output: Path):
    encoder = HogEncoder()
    vision = Vision(encoder)
    gallery = Gallery.example(vision)
    rows = {}
    for name, source in DEMO_PHOTOS.items():
        content = source.read_bytes()
        image = decode_photo(content)
        x, y, width, height = encoder.detect(image)
        face = hog_pixels(image.crop((x, y, x + width, y + height)))
        _, angles = feature.hog(np.asarray(face), visualize=True, **HOG_SETTINGS)
        clip = max(float(np.percentile(angles, 99.5)), 1e-12)
        scaled = np.sqrt(np.clip(angles / clip, 0, 1))[:, :, None]
        ink = np.array([19, 30, 45])
        bright = np.array([218, 247, 124])
        Image.fromarray((ink + (bright - ink) * scaled).astype(np.uint8)).save(output / f"{source.stem}-hog.png")
        face.save(output / f"{source.stem}-crop.png")
        vector, _ = vision.describe(content)
        rows[source.stem] = {
            "name": name,
            "box": [x / image.width, y / image.height, width / image.width, height / image.height],
            "size": list(image.size),
            "vector": vector.astype(float).round(8).tolist(),
            "ranking": [
                {"portrait": DEMO_PHOTOS[row["name"]].stem, "score": row["score"]}
                for row in gallery.match(vector)
            ],
        }
    trace = {"encoder": encoder.signature, "dimension": encoder.dimension, "photos": rows}
    (output / "trace.json").write_text(json.dumps(trace, indent=2) + "\n")


def export_grids(report_path: Path, output: Path):
    report = json.loads(report_path.read_text())
    verification = json.loads((WEB / "verification.json").read_text())
    if (report.get("dataset_kind") != "synthetic" or report.get("split") != "test"
            or any(report.get(key) != verification.get(key) for key in ("dataset", "config"))):
        raise ValueError("Use the held-out report matching the published synthetic verification run.")
    baseline = {row["model"]: row for row in verification["models"]}
    for row in report["models"]:
        name = row["model"]
        if name not in baseline:
            raise ValueError(f"Unexpected model in verification report: {name}")
        for metric, filename in (("generation", "samples.png"), ("reconstruction", "reconstructions.png")):
            if metric not in row:
                continue
            if row[metric].get("grid") != filename or row[metric].get("epoch") != baseline[name][metric].get("epoch"):
                raise ValueError(f"The {name} grid does not match the published report.")
            with Image.open(report_path.parent / name / filename) as image:
                image.convert("RGB").save(output / f"{name}-{metric}.webp", lossless=True, method=6)


def export_lfw_summary(report_path: Path, output: Path):
    from .app import open_benchmark

    report, _ = open_benchmark(report_path)
    if report["dataset_kind"] != "portraits" or report["split"] != "test":
        raise ValueError("Use a held-out real-portrait report for the LFW pilot summary.")
    for row in report["models"]:
        for metric in ("reconstruction", "generation"):
            if metric in row:
                row[metric].pop("image", None)
    (output / "lfw.json").write_text(json.dumps(report, indent=2) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("report", type=Path)
    parser.add_argument("--lfw-report", type=Path)
    args = parser.parse_args()
    OUTPUT.mkdir(exist_ok=True)
    export_trace(OUTPUT)
    export_grids(args.report, OUTPUT)
    if args.lfw_report:
        export_lfw_summary(args.lfw_report, OUTPUT)


if __name__ == "__main__":
    main()
