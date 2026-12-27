from io import BytesIO
from pathlib import Path
from shutil import copyfile
from tempfile import TemporaryDirectory
from unittest import TestCase

import numpy as np
from fastapi.testclient import TestClient
from PIL import Image

from src.celebmatch.app import create_app
from src.celebmatch.gallery import DEMO_PHOTOS, Gallery, Reference
from src.celebmatch.index import build_index
from src.celebmatch.vision import MAX_BYTES, Vision


def jpeg(image: Image.Image) -> bytes:
    data = BytesIO()
    image.save(data, format="JPEG")
    return data.getvalue()


def upload(client: TestClient, content: bytes):
    return client.post("/api/match", content=content, headers={"Content-Type": "application/octet-stream"})


class MatchTests(TestCase):
    def test_demo_match_and_portraits(self):
        with TestClient(create_app()) as client:
            self.assertEqual(client.get("/api/health").json(), {"ready": True, "people": 2, "demo": True})
            self.assertIn("How a machine", client.get("/").text)
            self.assertIn("Open upload studio", client.get("/").text)
            self.assertEqual(client.get("/static/portfolio/trace.json").status_code, 200)
            self.assertIn("Pixels and filters", client.get("/lessons/").text)
            self.assertEqual(client.get("/lessons/static/lessons.js").status_code, 200)
            self.assertIn("Choose photo", client.get("/match").text)
            self.assertEqual(client.get("/figures/baseline.svg").status_code, 200)
            self.assertEqual(client.get("/api/studio").json()["model"], "HOG")
            report = client.get("/api/benchmark").json()["report"]
            self.assertEqual(report["dataset_kind"], "synthetic")
            self.assertEqual(len(report["models"]), 7)
            self.assertNotIn("ranks", report["models"][0]["retrieval"])
            photo = client.get("/demo/collins").content
            response = upload(client, photo)
            self.assertEqual(response.status_code, 200)
            self.assertEqual(response.headers["Cache-Control"], "no-store")
            first, second = response.json()["matches"]
            self.assertEqual(first["name"], "Eileen Collins")
            self.assertGreater(first["score"], second["score"])
            self.assertEqual(client.get(first["portrait"]).headers["Content-Type"], "image/jpeg")
            self.assertEqual(client.get("/api/portraits/-1").status_code, 404)

    def test_bad_uploads(self):
        with TestClient(create_app()) as client:
            self.assertEqual(client.post("/api/match", content=b"a").status_code, 415)
            self.assertEqual(upload(client, b"x" * (MAX_BYTES + 1)).status_code, 413)
            self.assertEqual(upload(client, b"invalid").status_code, 422)
            blank = upload(client, jpeg(Image.new("RGB", (200, 200))))
            self.assertEqual(blank.status_code, 422)
            self.assertIn("No face", blank.json()["detail"])

            with Image.open(DEMO_PHOTOS["Grace Hopper"]) as source:
                group = Image.new("RGB", (source.width * 2, source.height))
                group.paste(source, (0, 0))
                group.paste(source, (source.width, 0))
            response = upload(client, jpeg(group))
            self.assertEqual(response.status_code, 422)
            self.assertIn("More than one face", response.json()["detail"])

    def test_local_gallery_and_atomic_rebuild(self):
        with TemporaryDirectory() as temp:
            root = Path(temp)
            source = root / "references"
            for name, path in DEMO_PHOTOS.items():
                folder = source / name
                folder.mkdir(parents=True)
                copyfile(path, folder / "01.jpg")
                copyfile(path, folder / "02.jpg")

            vision = Vision.from_environment()
            index = root / "gallery.sqlite"
            self.assertEqual(build_index(source, index, 1, vision), (2, 2, 0))
            with TestClient(create_app(index)) as client:
                gallery = client.get("/api/health").json()
                self.assertEqual(gallery, {"ready": True, "people": 2, "demo": False})
                result = upload(client, DEMO_PHOTOS["Grace Hopper"].read_bytes()).json()
                self.assertEqual(result["matches"][0]["name"], "Grace Hopper")

            empty = root / "empty"
            empty.mkdir()
            with self.assertRaisesRegex(ValueError, "No usable"):
                build_index(empty, index, 1, vision)
            self.assertEqual(Gallery.from_index(index, vision).people, 2)

    def test_ranking_keeps_the_best_photo_per_person(self):
        gallery = Gallery([
            Reference("A", np.array([1, 0]), b""),
            Reference("B", np.array([0.8, 0.6]), b""),
            Reference("A", np.array([0.9, 0.43589]), b""),
            Reference("C", np.array([0, 1]), b""),
            Reference("D", np.array([-1, 0]), b""),
        ])
        matches = gallery.match(np.array([1, 0]))
        self.assertEqual([match["name"] for match in matches], ["A", "B", "C"])
        self.assertEqual(matches[0]["portrait"], "/api/portraits/0")
