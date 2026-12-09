"""A tiny synthetic image tree for the checks: coloured squares, no network, no real photos."""

from __future__ import annotations

import random
import shutil
from pathlib import Path

from PIL import Image

FOLDERS = {
    "ibean": ("angular_leaf_spot", "bean_rust", "healthy"),
    "plantdoc": ("Corn rust leaf", "Tomato leaf", "Tomato leaf late blight", "Unused leaf", "apple leaf"),
}
LABELS = {
    "angular_leaf_spot": ("bean__angular_leaf_spot", 1),
    "bean_rust": ("bean__rust", 1),
    "healthy": ("bean__healthy", 1),
    "Corn rust leaf": ("corn__rust", 1),
    "Tomato leaf": ("tomato__healthy", 1),
    "Tomato leaf late blight": ("tomato__late_blight", 1),
    "Unused leaf": ("tomato__unused", 0),
    "apple leaf": ("apple__healthy", 1),
}


def squares(seed: int, size: int = 96, grid: int = 6) -> Image.Image:
    """A grid of random coloured squares; different seeds give different perceptual hashes."""
    rng = random.Random(seed)
    img = Image.new("RGB", (grid, grid))
    img.putdata([(rng.randrange(256), rng.randrange(256), rng.randrange(256)) for _ in range(grid * grid)])
    return img.resize((size, size), Image.Resampling.NEAREST)


def make_tree(root: Path, per_class: int = 12) -> tuple[Path, Path]:
    """Write raw/<source>/train/<folder>/*.png and labels.csv under root.

    Each class gets `per_class` distinct images, one near-duplicate (its first image
    with one pixel changed) and one exact byte copy of its second image.
    """
    raw = root / "raw"
    seed = 0
    for source in sorted(FOLDERS):
        for folder in FOLDERS[source]:
            d = raw / source / "train" / folder
            d.mkdir(parents=True, exist_ok=True)
            for k in range(per_class):
                seed += 1
                squares(seed).save(d / f"img_{k:02d}.png")
            near = Image.open(d / "img_00.png").convert("RGB")
            near.putpixel((0, 0), (255 - near.getpixel((0, 0))[0], 0, 0))
            near.save(d / "img_00_near.png")
            shutil.copyfile(d / "img_01.png", d / "img_01_copy.png")
    labels = root / "labels.csv"
    lines = ["source,folder,label,use"]
    for source in sorted(FOLDERS):
        for folder in sorted(FOLDERS[source]):
            label, use = LABELS[folder]
            lines.append(f"{source},{folder},{label},{use}")
    labels.write_text("\n".join(lines) + "\n")
    return raw, labels
