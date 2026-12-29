"""The enhancement steps. Images are BGR uint8 arrays,   as OpenCV loads them."""

import cv2
import numpy as np

from .config import EnhanceConfig


def auto_white_balance(img: np.ndarray) -> np.ndarray:
    """Gray-world correction: scale each channel so their means match."""
    means = img.reshape(-1, 3).astype(np.float64).mean(axis=0)
    gains = means.mean() / np.maximum(means, 1e-6)
    return np.clip(img.astype(np.float64) * gains, 0, 255).astype(np.uint8)


def denoise(img: np.ndarray, strength: float) -> np.ndarray:
    return cv2.fastNlMeansDenoisingColored(img, None, strength, strength, 7, 21)


def clahe_luminance(img: np.ndarray, clip: float, grid: int) -> np.ndarray:
    """Local contrast enhancement on the lightness channel only, so colours stay stable."""
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
    clahe = cv2.createCLAHE(clipLimit=clip, tileGridSize=(grid, grid))
    lab[:, :, 0] = clahe.apply(lab[:, :, 0])
    return cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)


def auto_gamma(img: np.ndarray, target: float = 0.5) -> np.ndarray:
    """Pick a gamma so the mean brightness moves toward target (on a 0..1 scale)."""
    mean = img.mean() / 255.0
    if mean <= 0.0 or mean >= 1.0:
        return img
    gamma = float(np.clip(np.log(target) / np.log(mean), 0.5, 2.0))
    table = ((np.linspace(0, 1, 256) ** gamma) * 255).astype(np.uint8)
    return cv2.LUT(img, table)


def unsharp_mask(img: np.ndarray, amount: float, sigma: float = 1.5) -> np.ndarray:
    blurred = cv2.GaussianBlur(img, (0, 0), sigma)
    return cv2.addWeighted(img, 1 + amount, blurred, -amount, 0)


def enhance(img: np.ndarray, cfg: EnhanceConfig = EnhanceConfig()) -> np.ndarray:
    """Run the full pipeline in a fixed order: colour, noise, contrast, brightness, sharpness."""
    out = img
    if cfg.white_balance:
        out = auto_white_balance(out)
    if cfg.denoise_strength > 0:
        out = denoise(out, cfg.denoise_strength)
    if cfg.clahe_clip > 0:
        out = clahe_luminance(out, cfg.clahe_clip, cfg.clahe_grid)
    if cfg.auto_gamma:
        out = auto_gamma(out, cfg.gamma_target)
    if cfg.sharpen_amount > 0:
        out = unsharp_mask(out, cfg.sharpen_amount)
    return out
