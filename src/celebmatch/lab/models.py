"""Face encoders and generators sharing the same 64-pixel RGB input."""

from dataclasses import dataclass

import torch
from torch import nn
from torch.nn import functional as F

MODEL_NAMES = {
    "hog": "HOG",
    "metric": "Contrastive CNN",
    "ae": "Denoising autoencoder",
    "vae": "Variational autoencoder",
    "aae": "Adversarial autoencoder",
    "dcgan": "DCGAN",
    "wgan-gp": "WGAN-GP",
}
LEARNED = tuple(name for name in MODEL_NAMES if name != "hog")
RECONSTRUCTORS = frozenset({"ae", "vae", "aae"})
GANS = frozenset({"dcgan", "wgan-gp"})
SAMPLERS = GANS | {"vae", "aae"}


@dataclass(frozen=True)
class ModelSpec:
    name: str
    dimension: int = 128
    width: int = 32

    def __post_init__(self):
        if self.name not in LEARNED or not 8 <= self.dimension <= 2048 or not 4 <= self.width <= 128:
            raise ValueError("Choose a learned model, embedding dimension 8–2048 and width 4–128.")


def image_tensor(pixels: torch.Tensor, device: torch.device) -> torch.Tensor:
    return pixels.to(device=device, dtype=torch.float32).permute(0, 3, 1, 2).div(127.5).sub(1)


def rgb_pixels(images: torch.Tensor):
    return images.detach().cpu().permute(0, 2, 3, 1).clamp(-1, 1).add(1).mul(127.5).round().byte().numpy()


class Downsample(nn.Sequential):
    def __init__(self, width: int, normalization: str):
        layers = []
        incoming = 3
        for index, outgoing in enumerate((width, width * 2, width * 4, width * 8)):
            layers.append(nn.Conv2d(incoming, outgoing, 4, 2, 1))
            if normalization == "group":
                layers.append(nn.GroupNorm(4, outgoing))
            elif normalization == "batch" and index:
                layers.append(nn.BatchNorm2d(outgoing))
            layers.append(nn.LeakyReLU(0.2))
            incoming = outgoing
        super().__init__(*layers, nn.Flatten())


class Generator(nn.Module):
    def __init__(self, spec: ModelSpec):
        super().__init__()
        width = spec.width
        self.input = nn.Linear(spec.dimension, width * 8 * 4 * 4)
        self.layers = nn.Sequential(
            nn.Unflatten(1, (width * 8, 4, 4)),
            nn.BatchNorm2d(width * 8),
            nn.ReLU(),
            nn.ConvTranspose2d(width * 8, width * 4, 4, 2, 1),
            nn.BatchNorm2d(width * 4),
            nn.ReLU(),
            nn.ConvTranspose2d(width * 4, width * 2, 4, 2, 1),
            nn.BatchNorm2d(width * 2),
            nn.ReLU(),
            nn.ConvTranspose2d(width * 2, width, 4, 2, 1),
            nn.BatchNorm2d(width),
            nn.ReLU(),
            nn.ConvTranspose2d(width, 3, 4, 2, 1),
            nn.Tanh(),
        )

    def forward(self, latent):
        return self.layers(self.input(latent))


class FaceModel(nn.Module):
    def __init__(self, spec: ModelSpec):
        super().__init__()
        self.spec = spec
        name = spec.name
        features = spec.width * 8 * 4 * 4
        normalization = {"dcgan": "batch", "wgan-gp": "none"}.get(name, "group")
        self.backbone = Downsample(spec.width, normalization)
        self.project = nn.Linear(features, spec.dimension)
        if name == "vae":
            self.log_variance = nn.Linear(features, spec.dimension)
        if name != "metric":
            self.generator = Generator(spec)
        if name in GANS:
            self.critic = nn.Linear(spec.dimension, 1)
        if name == "aae":
            self.critic = nn.Sequential(
                nn.Linear(spec.dimension, 128), nn.LeakyReLU(0.2),
                nn.Linear(128, 128), nn.LeakyReLU(0.2), nn.Linear(128, 1),
            )

    def embedding(self, images):
        latent = self.project(self.backbone(images))
        return F.leaky_relu(latent, 0.2) if self.spec.name in GANS else latent

    def reconstruct(self, images):
        return self.generator(self.embedding(images))

    def posterior(self, images):
        features = self.backbone(images)
        return self.project(features), self.log_variance(features).clamp(-12, 8)

    def judge(self, images):
        return self.critic(self.embedding(images))


def augment(images):
    """Photometric jitter, small translations, mirroring and sensor noise."""
    shape = (len(images), 1, 1, 1)
    device = images.device
    flip = torch.rand(shape, device=device) < .5
    images = torch.where(flip, images.flip((-1,)), images)
    offset = torch.rand((len(images), 2), device=device) * .14 - .07
    transform = torch.eye(2, 3, device=device).expand(len(images), -1, -1).clone()
    transform[:, :, 2] = offset
    grid = F.affine_grid(transform, images.shape, align_corners=False)
    images = F.grid_sample(images, grid, padding_mode="border", align_corners=False)
    return (images * (0.85 + 0.3 * torch.rand(shape, device=device))
            + 0.2 * torch.rand(shape, device=device) - 0.1 + .04 * torch.randn_like(images)).clamp(-1, 1)


def contrastive_loss(vectors, labels, temperature: float = .12):
    vectors = F.normalize(vectors, dim=1)
    logits = (vectors @ vectors.T) / temperature
    self_mask = torch.eye(len(labels), device=labels.device, dtype=torch.bool)
    positives = (labels[:, None] == labels[None, :]) & ~self_mask
    normalizer = torch.logsumexp(logits.masked_fill(self_mask, -torch.inf), dim=1)
    positive_mean = (logits * positives).sum(dim=1) / positives.sum(dim=1)
    return (normalizer - positive_mean).mean()


def gradient_penalty(model: FaceModel, real: torch.Tensor, generated: torch.Tensor):
    alpha = torch.rand(len(real), 1, 1, 1, device=real.device)
    mixed = (alpha * real + (1 - alpha) * generated).requires_grad_(True)
    scores = model.judge(mixed)
    gradients, = torch.autograd.grad(scores.sum(), mixed, create_graph=True)
    return ((gradients.flatten(1).norm(dim=1) - 1) ** 2).mean()


def trainable(module: nn.Module, enabled: bool):
    module.requires_grad_(enabled)
