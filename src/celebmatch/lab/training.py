"""Train on disjoint identities and select checkpoints solely on development retrieval."""

import json
import math
import random
from dataclasses import asdict, dataclass
from fcntl import LOCK_EX, LOCK_NB, flock
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader

from .data import Faces, read_manifest
from .evaluation import generation_metrics, interval, person_values, reconstruction_metrics, retrieval, sampled_features
from .inference import CHECKPOINT_VERSION, load_checkpoint
from .models import (
    GANS, RECONSTRUCTORS, SAMPLERS, FaceModel, ModelSpec, augment, contrastive_loss, gradient_penalty, image_tensor,
)

REPORT_VERSION = 1


@dataclass(frozen=True)
class TrainingConfig:
    seed: int = 42
    epochs: int = 20
    batch_size: int = 64
    learning_rate: float = .0003
    dimension: int = 128
    width: int = 32
    beta: float = .015
    critic_steps: int = 3
    threads: int = 4
    device: str = "auto"

    def __post_init__(self):
        if any(value < 1 for value in (self.epochs, self.batch_size, self.critic_steps, self.threads)):
            raise ValueError("Epochs, batch size, critic steps, and CPU threads must be positive.")
        if self.batch_size < 2:
            raise ValueError("Use a training batch size of at least two.")
        if not math.isfinite(self.learning_rate) or self.learning_rate <= 0 or not math.isfinite(self.beta) or self.beta < 0:
            raise ValueError("Use a positive learning rate and nonnegative VAE beta.")
        if not 0 <= self.seed < 2 ** 32:
            raise ValueError("Use a seed between 0 and 2^32 − 1.")


def device_for(requested: str) -> torch.device:
    if requested == "auto":
        requested = "cuda" if torch.cuda.is_available() else "cpu"
    if requested == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA is unavailable. Use --device cpu or run in a CUDA-enabled environment.")
    return torch.device(requested)


def atomic_json(path: Path, value: dict):
    with TemporaryDirectory(dir=path.parent) as work:
        pending = Path(work) / path.name
        pending.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n")
        pending.replace(path)


def atomic_checkpoint(path: Path, payload: dict):
    with TemporaryDirectory(dir=path.parent) as work:
        pending = Path(work) / path.name
        torch.save(payload, pending)
        pending.replace(path)


def save_checkpoint(path: Path, model: FaceModel, dataset: dict, epoch: int, seed: int):
    atomic_checkpoint(path, {
        "version": CHECKPOINT_VERSION,
        "spec": asdict(model.spec),
        "state": {key: value.detach().cpu() for key, value in model.state_dict().items()},
        "dataset": dataset["fingerprint"],
        "dataset_kind": dataset["kind"],
        "preprocessing": dataset["preprocessing"],
        "epoch": epoch,
        "seed": seed,
    })


def optimization_step(optimizer, loss):
    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    optimizer.step()


def adversarial_loss(logits, genuine: bool):
    targets = torch.ones_like(logits) if genuine else torch.zeros_like(logits)
    return F.binary_cross_entropy_with_logits(logits, targets)


class Trainer:
    def __init__(self, model: FaceModel, cfg: TrainingConfig):
        self.model = model
        self.cfg = cfg
        self.name = model.spec.name
        self.adversary = None
        if self.name in GANS:
            network = list(model.backbone.parameters()) + list(model.project.parameters()) + list(model.critic.parameters())
            betas = (0., .9) if self.name == "wgan-gp" else (.5, .999)
            self.optimizer = torch.optim.Adam(model.generator.parameters(), lr=cfg.learning_rate, betas=betas)
            self.adversary = torch.optim.Adam(network, lr=cfg.learning_rate, betas=betas)
        elif self.name == "aae":
            parameters = list(model.backbone.parameters()) + list(model.project.parameters()) + list(model.generator.parameters())
            self.optimizer = torch.optim.Adam(parameters, lr=cfg.learning_rate)
            self.adversary = torch.optim.Adam(model.critic.parameters(), lr=cfg.learning_rate)
        else:
            self.optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.learning_rate)

    def snapshot(self) -> dict:
        state = {"model": self.model.state_dict(), "optimizer": self.optimizer.state_dict()}
        if self.adversary is not None:
            state["adversary"] = self.adversary.state_dict()
        return state

    def restore(self, state: dict):
        self.model.load_state_dict(state["model"])
        self.optimizer.load_state_dict(state["optimizer"])
        if self.adversary is not None:
            self.adversary.load_state_dict(state["adversary"])

    def step(self, images, labels, epoch: int) -> dict[str, float]:
        if self.name in GANS:
            return self.gan_step(images)
        model = self.model
        if self.name == "metric":
            views = torch.cat([augment(images), augment(images)])
            loss = contrastive_loss(model.embedding(views), labels.repeat(2))
            optimization_step(self.optimizer, loss)
            return {"contrastive": loss.item()}

        if self.name == "vae":
            mean, log_var = model.posterior(augment(images))
            latent = mean + torch.exp(.5 * log_var) * torch.randn_like(mean)
            kl = -.5 * (1 + log_var - mean.square() - log_var.exp()).mean()
            reconstruction = F.l1_loss(model.generator(latent), images)
            warmup = min(1., epoch / max(1., self.cfg.epochs / 4))
            optimization_step(self.optimizer, reconstruction + self.cfg.beta * warmup * kl)
            return {"reconstruction": reconstruction.item(), "kl": kl.item()}

        latent = model.embedding(augment(images))
        reconstruction = F.l1_loss(model.generator(latent), images)
        if self.name == "aae":
            previous = adversarial_loss(model.critic(torch.randn_like(latent)), True)
            encoded = adversarial_loss(model.critic(latent.detach()), False)
            discriminator = (previous + encoded) / 2
            optimization_step(self.adversary, discriminator)
            model.critic.requires_grad_(False)
            prior = adversarial_loss(model.critic(latent), True)
            optimization_step(self.optimizer, reconstruction + .05 * prior)
            model.critic.requires_grad_(True)
            return {"reconstruction": reconstruction.item(), "prior": prior.item(), "discriminator": discriminator.item()}

        optimization_step(self.optimizer, reconstruction)
        return {"reconstruction": reconstruction.item()}

    def gan_step(self, images) -> dict[str, float]:
        model = self.model
        wasserstein = self.name == "wgan-gp"
        critic_steps = self.cfg.critic_steps if wasserstein else 1
        shape = (len(images), model.spec.dimension)
        critic_total = 0.
        for _ in range(critic_steps):
            with torch.no_grad():
                generated = model.generator(torch.randn(shape, device=images.device))
            real, fake = model.judge(torch.cat((images, generated))).chunk(2)
            if wasserstein:
                critic_loss = fake.mean() - real.mean() + 10 * gradient_penalty(model, images, generated)
            else:
                critic_loss = (adversarial_loss(real, True) + adversarial_loss(fake, False)) / 2
            optimization_step(self.adversary, critic_loss)
            critic_total += critic_loss.item()

        critics = (model.backbone, model.project, model.critic)
        for module in critics:
            module.requires_grad_(False)
            module.eval()
        generated = model.generator(torch.randn(shape, device=images.device))
        fake = model.judge(generated)
        generator_loss = -fake.mean() if wasserstein else adversarial_loss(fake, True)
        optimization_step(self.optimizer, generator_loss)
        for module in critics:
            module.requires_grad_(True)
            module.train()
        return {"generator": generator_loss.item(), "critic": critic_total / critic_steps}


def fit(dataset: Path, output: Path, models: list[str], cfg: TrainingConfig, *, resume: bool = False) -> dict:
    if not models or len(set(models)) != len(models):
        raise ValueError("Choose at least one model without duplicates.")
    specs = [ModelSpec(name, cfg.dimension, cfg.width) for name in models if name != "hog"]
    device = device_for(cfg.device)
    torch.set_num_threads(cfg.threads)
    torch.use_deterministic_algorithms(True, warn_only=True)
    manifest = read_manifest(dataset, verify_images=True)
    if output.resolve().is_relative_to(dataset.resolve()):
        raise ValueError("Choose a run directory outside the prepared dataset.")
    if not resume:
        output.mkdir(parents=True, exist_ok=False)
    with (output / ".training.lock").open("ab") as lock:
        try:
            flock(lock, LOCK_EX | LOCK_NB)
        except BlockingIOError as exc:
            raise ValueError(f"Training is already running in {output}.") from exc
        return _fit(dataset, output, models, cfg, specs, device, manifest, resume=resume)


def _fit(dataset, output, models, cfg, specs, device, manifest, *, resume):
    run = {
        "version": REPORT_VERSION, "dataset": manifest["fingerprint"], "models": models,
        "config": asdict(cfg), "hardware": str(device), "torch_version": str(torch.__version__), "complete": False,
        "task_checkpoints": True,
    }
    if resume:
        recorded = json.loads((output / "run.json").read_text())
        if (recorded | {"complete": False}) != run:
            raise ValueError("Resume with the original dataset, model order, training settings, device and PyTorch version.")
        if recorded["complete"]:
            return recorded
    else:
        atomic_json(output / "run.json", run)
    train = Faces(dataset, manifest, "train")
    dev_queries = Faces(dataset, manifest, "dev", "query")
    dev_gallery = Faces(dataset, manifest, "dev", "gallery")
    dev_faces = Faces(dataset, manifest, "dev")
    dev_hog = sampled_features(dev_faces, cfg.seed) if any(name in SAMPLERS for name in models) else None
    for spec in specs:
        random.seed(cfg.seed)
        np.random.seed(cfg.seed)
        torch.manual_seed(cfg.seed)
        model = FaceModel(spec).to(device)
        trainer = Trainer(model, cfg)
        path = output / spec.name
        path.mkdir(exist_ok=resume)
        loader_rng = torch.Generator().manual_seed(cfg.seed)
        batches = DataLoader(train, batch_size=cfg.batch_size, shuffle=True, generator=loader_rng)
        history = []
        best_retrieval = (-1., -1.)
        best_reconstruction = -math.inf
        best_generation = math.inf
        progress = path / "progress.pt"
        if resume and progress.is_file():
            state = torch.load(progress, map_location="cpu", weights_only=True)
            history = state["epochs"]
            best_retrieval, best_reconstruction, best_generation = state["selected"]
            if len(history) < cfg.epochs:
                trainer.restore(state["trainer"])
                loader_rng.set_state(state["loader_rng"])
                torch.set_rng_state(state["torch_rng"])
                if device.type == "cuda":
                    torch.cuda.set_rng_state_all(state["cuda_rng"])
            atomic_json(path / "history.json", {"epochs": history})
        for epoch in range(len(history) + 1, cfg.epochs + 1):
            model.train()
            totals: dict[str, float] = {}
            examples = 0
            for pixels, labels, _ in batches:
                losses = trainer.step(image_tensor(pixels, device), labels.to(device), epoch)
                for name, value in losses.items():
                    if not math.isfinite(value):
                        raise ValueError(f"{spec.name} became numerically unstable at epoch {epoch}.")
                    totals[name] = totals.get(name, 0.) + value * len(pixels)
                examples += len(pixels)
            dev = retrieval(dev_queries, dev_gallery, model.eval(), device, cfg.batch_size, cfg.seed)
            key = (dev["mrr"], dev["recall_at_1"])
            if key > best_retrieval:
                best_retrieval = key
                save_checkpoint(path / "best.pt", model, manifest, epoch, cfg.seed)
            record = {
                "epoch": epoch, "losses": {name: value / examples for name, value in totals.items()},
                "dev_mrr": key[0], "dev_recall_at_1": key[1],
            }
            if spec.name in RECONSTRUCTORS:
                psnr = reconstruction_metrics(model, dev_faces, device, cfg.batch_size)["psnr_db"]
                record["dev_psnr_db"] = psnr
                if psnr > best_reconstruction:
                    best_reconstruction = psnr
                    save_checkpoint(path / "reconstruction.pt", model, manifest, epoch, cfg.seed)
            if spec.name in SAMPLERS:
                mmd = generation_metrics(model, dev_hog, device, cfg.batch_size, cfg.seed)["hog_mmd_squared"]
                record["dev_hog_mmd_squared"] = mmd
                if mmd < best_generation:
                    best_generation = mmd
                    save_checkpoint(path / "generation.pt", model, manifest, epoch, cfg.seed)
            history.append(record)
            atomic_checkpoint(progress, {
                "epochs": history, "selected": (best_retrieval, best_reconstruction, best_generation),
                "trainer": trainer.snapshot(), "loader_rng": loader_rng.get_state(),
                "torch_rng": torch.get_rng_state(),
                "cuda_rng": torch.cuda.get_rng_state_all() if device.type == "cuda" else [],
            })
            atomic_json(path / "history.json", {"epochs": history})
            if epoch == 1 or epoch == cfg.epochs or epoch % 5 == 0:
                print(f"{spec.name:8} {epoch:3}/{cfg.epochs}  dev MRR {key[0]:.4f}  R@1 {key[1]:.4f}", flush=True)
    run["complete"] = True
    atomic_json(output / "run.json", run)
    return run


def evaluate(dataset: Path, run_path: Path, split: str = "test", device_name: str | None = None) -> dict:
    if split not in {"dev", "test"}:
        raise ValueError("Evaluate the dev or test split.")
    run = json.loads((run_path / "run.json").read_text())
    manifest = read_manifest(dataset, verify_images=True)
    if run.get("version") != REPORT_VERSION or not run.get("complete") or run["dataset"] != manifest["fingerprint"]:
        raise ValueError("Use a completed training run from this exact prepared dataset.")
    cfg = TrainingConfig(**run["config"])
    torch.set_num_threads(cfg.threads)
    device = device_for(device_name or cfg.device)
    queries = Faces(dataset, manifest, split, "query")
    gallery = Faces(dataset, manifest, split, "gallery")
    faces = Faces(dataset, manifest, split)
    sample_seed = cfg.seed + (split == "test")
    if any(name in SAMPLERS for name in run["models"]):
        sample_hog = sampled_features(faces, sample_seed)
        train_hog = sampled_features(Faces(dataset, manifest, "train"), sample_seed)

    def load_model(name: str, filename: str):
        model, checkpoint = load_checkpoint(run_path / name / filename, device)
        if checkpoint["dataset"] != manifest["fingerprint"] or model.spec.name != name or checkpoint["seed"] != cfg.seed:
            raise ValueError(f"The {name} checkpoint does not match this run.")
        return model, checkpoint["epoch"]

    comparison = []
    for name in run["models"]:
        model = None
        epoch = None
        if name != "hog":
            model, epoch = load_model(name, "best.pt")
        ranking = retrieval(queries, gallery, model, device, cfg.batch_size, cfg.seed, intervals=True)
        row = {"model": name, "epoch": epoch, "retrieval": ranking}
        if name in RECONSTRUCTORS:
            reconstruction, selected_epoch = load_model(name, "reconstruction.pt") if run.get("task_checkpoints") else (model, epoch)
            grid = run_path / name / f"reconstructions{'-dev' if split == 'dev' else ''}.png"
            row["reconstruction"] = reconstruction_metrics(reconstruction, faces, device, cfg.batch_size, grid) | {"epoch": selected_epoch}
        if name in SAMPLERS:
            generator, selected_epoch = load_model(name, "generation.pt") if run.get("task_checkpoints") else (model, epoch)
            grid = run_path / name / f"samples{'-dev' if split == 'dev' else ''}.png"
            row["generation"] = generation_metrics(generator, sample_hog, device, cfg.batch_size,
                                                    sample_seed, train_hog=train_hog, grid_path=grid) | {"epoch": selected_epoch}
        comparison.append(row)
        print(f"{name:8}  {split} R@1 {ranking['recall_at_1']:.4f}  R@3 {ranking['recall_at_3']:.4f}"
              f"  MRR {ranking['mrr']:.4f}", flush=True)
    baseline = next((row for row in comparison if row["model"] == "hog"), None)
    if baseline:
        reference = person_values(baseline["retrieval"]["ranks"])
        for row in comparison:
            if row is baseline:
                continue
            observed = person_values(row["retrieval"]["ranks"])
            differences = np.array([observed[person][0] - reference[person][0] for person in reference])
            row["retrieval"]["recall_at_1_delta_vs_hog"] = float(differences.mean())
            row["retrieval"]["recall_at_1_delta_vs_hog_ci95"] = interval(differences, cfg.seed)
    report = {
        "version": REPORT_VERSION, "split": split, "dataset": manifest["fingerprint"],
        "dataset_kind": manifest["kind"], "preprocessing": manifest["preprocessing"],
        "dataset_people": manifest["people"], "skipped_photos": len(manifest["skipped"]),
        "config": run["config"], "hardware": str(device), "torch_version": str(torch.__version__),
        "models": comparison, "task_checkpoints": run.get("task_checkpoints", False),
    }
    atomic_json(run_path / ("report.json" if split == "test" else "report-dev.json"), report)
    return report
