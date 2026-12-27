from importlib.util import find_spec
from pathlib import Path
from shutil import copyfile
from tempfile import TemporaryDirectory
from unittest import TestCase, skipUnless
from unittest.mock import patch

import numpy as np
from fastapi.testclient import TestClient

from src.celebmatch.app import create_app
from src.celebmatch.gallery import DEMO_PHOTOS, Gallery
from src.celebmatch.index import build_index
from src.celebmatch.vision import Vision


@skipUnless(find_spec("torch"), "Install requirements-ml.txt for model tests.")
class LabTests(TestCase):
    def test_preparation_keeps_people_and_crops_disjoint(self):
        from src.celebmatch.lab.data import prepare, read_manifest
        from src.celebmatch.lab.synthetic import fixtures

        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            source = root / "raw"
            fixtures(source, people=8, photos=4)
            person = source / "Fixture 01"
            copyfile(person / "01.png", person / "copy.png")
            first = prepare(source, root / "prepared", cropped=True, kind="synthetic")
            second = prepare(source, root / "repeated", cropped=True, kind="synthetic")
            self.assertEqual(first, second)
            self.assertEqual(first, read_manifest(root / "prepared", verify_images=True))
            people = {name: set() for name in ("train", "dev", "test")}
            for row in first["samples"]:
                people[row["split"]].add(row["person"])
            self.assertEqual(sum(map(len, people.values())), len(set.union(*people.values())))
            self.assertEqual(len({row["key"] for row in first["samples"]}), len(first["samples"]))
            self.assertTrue((person / "copy.png").exists())
            self.assertEqual(len(first["skipped"]), 1)

            copyfile(person / "01.png", source / "Fixture 02" / "copy.png")
            with self.assertRaisesRegex(ValueError, "different names"):
                prepare(source, root / "conflict", cropped=True, kind="synthetic")
            self.assertFalse((root / "conflict").exists())

    def test_all_models_produce_held_out_report_and_artifacts(self):
        from src.celebmatch.lab.data import prepare
        from src.celebmatch.lab.inference import CheckpointEncoder
        from src.celebmatch.lab.models import MODEL_NAMES
        from src.celebmatch.lab.synthetic import fixtures
        from src.celebmatch.lab.training import TrainingConfig, evaluate, fit

        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            source, data, run = (root / directory for directory in ("raw", "data", "run"))
            fixtures(source, people=8, photos=4)
            prepare(source, data, cropped=True, kind="synthetic")
            cfg = TrainingConfig(epochs=1, width=4, dimension=8, critic_steps=1, threads=2, batch_size=8)
            fit(data, run, list(MODEL_NAMES), cfg)
            report = evaluate(data, run)
            self.assertEqual(report["dataset_kind"], "synthetic")
            self.assertEqual(set(row["model"] for row in report["models"]), set(MODEL_NAMES))
            for row in report["models"]:
                retrieval = row["retrieval"]
                self.assertEqual(retrieval["people"], 2)
                self.assertEqual(retrieval["queries"], 6)
                self.assertTrue(0 <= retrieval["recall_at_1"] <= retrieval["recall_at_3"] <= 1)
                for kind in ("reconstruction", "generation"):
                    if kind in row:
                        self.assertTrue((run / row["model"] / row[kind]["grid"]).is_file())
                        self.assertTrue((run / row["model"] / f"{kind}.pt").is_file())
                        self.assertEqual(row[kind]["epoch"], 1)
            with self.assertRaisesRegex(ValueError, "portrait checkpoint"):
                CheckpointEncoder(run / "metric" / "best.pt", None)
            with TestClient(create_app(report_path=run / "report.json")) as client:
                self.assertEqual(client.get("/api/benchmark/wgan-gp/generation").status_code, 200)
                self.assertEqual(client.get("/api/benchmark/ae/generation").status_code, 404)

    def test_checkpoint_indexes_and_queries_with_identical_preprocessing(self):
        from src.celebmatch.lab.faces import FaceCropper
        from src.celebmatch.lab.models import FaceModel, ModelSpec
        from src.celebmatch.lab.training import save_checkpoint

        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            checkpoint = root / "learned.pt"
            model = FaceModel(ModelSpec("metric", dimension=8, width=4))
            dataset = {"fingerprint": "test", "kind": "portraits", "preprocessing": FaceCropper().signature}
            save_checkpoint(checkpoint, model, dataset, epoch=1, seed=42)
            index = root / "gallery.sqlite"
            references = root / "references"
            for name, photo in DEMO_PHOTOS.items():
                person = references / name
                person.mkdir(parents=True)
                copyfile(photo, person / photo.name)
            with patch.dict("os.environ", {"CELEBMATCH_CHECKPOINT": str(checkpoint)}):
                vision = Vision.from_environment()
                self.assertEqual(build_index(references, index, 1, vision), (2, 2, 0))
                with TestClient(create_app(index)) as client:
                    self.assertEqual(client.get("/api/studio").json()["model"], "Contrastive CNN")
                    response = client.post("/api/match", content=DEMO_PHOTOS["Grace Hopper"].read_bytes(),
                                           headers={"Content-Type": "application/octet-stream"})
                self.assertEqual(response.status_code, 200)
                self.assertEqual(response.json()["matches"][0]["name"], "Grace Hopper")
                self.assertEqual(response.json()["matches"][0]["score"], 1)
            with self.assertRaisesRegex(ValueError, "different face features"):
                Gallery.from_index(index, Vision.from_environment())

    def test_person_ranks_count_best_reference_and_query_failures(self):
        from src.celebmatch.lab.evaluation import score_ranks

        queries = np.array([[1., 0.], [0., 0.], [0., 1.]])
        gallery = np.array([[.8, .6], [1., 0.], [.9, .4], [0., 0.]])
        self.assertEqual(score_ranks(queries, gallery, ["A", "B", "C"], ["A", "B", "B", "C"]),
                         [2, 0, 0])

    def test_resume_restores_optimizer_rng_and_history(self):
        from src.celebmatch.lab.data import prepare
        from src.celebmatch.lab.synthetic import fixtures
        from src.celebmatch.lab.training import Trainer, TrainingConfig, fit

        uninterrupted_step = Trainer.step

        def interrupted_step(trainer, images, labels, epoch):
            if epoch == 2:
                raise RuntimeError("Simulated interruption")
            return uninterrupted_step(trainer, images, labels, epoch)

        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            source, data = root / "source", root / "data"
            fixtures(source, people=8, photos=4)
            prepare(source, data, cropped=True, kind="synthetic")
            cfg = TrainingConfig(epochs=2, width=4, dimension=8, threads=2, batch_size=8)
            fit(data, root / "full", ["metric"], cfg)
            with patch.object(Trainer, "step", interrupted_step):
                with self.assertRaisesRegex(RuntimeError, "Simulated interruption"):
                    fit(data, root / "resumed", ["metric"], cfg)
            finished = fit(data, root / "resumed", ["metric"], cfg, resume=True)
            self.assertTrue(finished["complete"])
            self.assertEqual((root / "full/metric/history.json").read_text(),
                             (root / "resumed/metric/history.json").read_text())
