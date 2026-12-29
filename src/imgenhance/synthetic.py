"""Make clean test scenes and degrade them, so enhancement can be scored against   a known reference."""

import cv2
import numpy as np


def make_scene(size: int, rng: np.random.Generator) -> np.ndarray:
    h = w = size
    yy, xx = np.mgrid[0:h, 0:w]
    base = np.stack(
        [xx / w * 180 + 30, yy / h * 140 + 40, np.full((h, w), 120.0)], axis=-1
    ).astype(np.uint8)
    img = base.copy()
    for _ in range(int(rng.integers(4, 8))):
        color = tuple(int(c) for c in rng.integers(0, 256, 3))
        if rng.random() < 0.5:
            x1, y1 = (int(v) for v in rng.integers(0, size - 20, 2))
            x2 = min(w - 1, x1 + int(rng.integers(20, size // 2)))
            y2 = min(h - 1, y1 + int(rng.integers(20, size // 2)))
            cv2.rectangle(img, (x1, y1), (x2, y2), color, -1)
        else:
            cx, cy = (int(v) for v in rng.integers(0, size, 2))
            cv2.circle(img, (cx, cy), int(rng.integers(10, size // 5)), color, -1)
    return img


def degrade(img: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Darken, flatten contrast, blur, add noise and add a colour cast."""
    out = img.astype(np.float32) * rng.uniform(0.4, 0.6) + rng.uniform(0, 20)
    out = cv2.GaussianBlur(out, (0, 0), rng.uniform(0.8, 1.5))
    out = out + rng.normal(0, rng.uniform(8, 15), out.shape)
    out = out * np.array([rng.uniform(0.85, 1.15) for _ in range(3)], dtype=np.float32)
    return np.clip(out, 0, 255).astype(np.uint8)
