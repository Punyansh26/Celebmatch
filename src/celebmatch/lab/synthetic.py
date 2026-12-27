"""Small procedurally drawn portraits for offline pipeline verification."""

import math
import random
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter


def fixtures(destination: Path, *, people: int = 12, photos: int = 8, seed: int = 17):
    if people < 6 or photos < 2:
        raise ValueError("The fixture needs at least six people and two images per person.")
    destination.mkdir(parents=True, exist_ok=False)
    geometry = random.Random(seed)
    for identity in range(people):
        directory = destination / f"Fixture {identity + 1:02}"
        directory.mkdir()
        width = geometry.randint(25, 43)
        height = geometry.randint(34, 49)
        eye_gap = geometry.randint(11, 23)
        eye_height = geometry.randint(27, 40)
        lip_width = geometry.randint(7, 15)
        nose_length = geometry.randint(5, 14)
        skin = (geometry.randint(139, 246), geometry.randint(99, 183), geometry.randint(76, 145))
        hair = (geometry.randint(22, 85), geometry.randint(16, 62), geometry.randint(15, 50))
        eyes = geometry.choice([(33, 59, 42), (28, 38, 79), (65, 49, 32)])
        for view in range(photos):
            rng = random.Random(f"{seed}:{identity}:{view}")
            background = tuple(rng.randint(47, 194) for _ in range(3))
            face = Image.new("RGB", (96, 96), background)
            draw = ImageDraw.Draw(face)
            dx, dy = rng.randint(-5, 5), rng.randint(-6, 6)
            cx, cy = 48 + dx, 47 + dy
            draw.ellipse((cx - width, cy - height, cx + width, cy + height), fill=hair)
            draw.ellipse((cx - width + 6, cy - height + 13, cx + width - 6, cy + height - 4), fill=skin)
            for eye in (cx - eye_gap // 2, cx + eye_gap // 2):
                y = eye_height + dy + rng.randint(-2, 2)
                draw.ellipse((eye - 6, y, eye + 6, y + 7), fill=(235, 218, 203))
                draw.ellipse((eye - 2, y, eye + 3, y + 7), fill=eyes)
                draw.line((eye - 6, y - 4, eye + 6, y - 5), fill=hair, width=2)
            nose_y = eye_height + dy + 10
            draw.line((cx, nose_y, cx - 3, nose_y + nose_length, cx + 2, nose_y + nose_length),
                      fill=tuple(max(0, c - 25) for c in skin), width=2)
            lip_y = nose_y + nose_length + 8
            draw.arc((cx - lip_width, lip_y - 7, cx + lip_width, lip_y + 5),
                     rng.randint(0, 80), rng.randint(105, 190), fill=(119, 52, 54), width=3)
            angle = rng.uniform(-12, 12)
            face = face.rotate(angle, Image.Resampling.BICUBIC, fillcolor=background)
            face = face.filter(ImageFilter.GaussianBlur(rng.uniform(0, 1.2)))
            pixels = np.array(face, dtype=np.float32)
            x = np.linspace(-1, 1, pixels.shape[1])[None, :, None]
            noise = np.random.default_rng(seed + identity * photos + view).normal(0, 2, pixels.shape)
            pixels = pixels * (rng.uniform(.85, 1.15) + .12 * math.sin(angle) * x) + noise
            Image.fromarray(pixels.clip(0, 255).astype(np.uint8)).save(directory / f"{view + 1:02}.png")
