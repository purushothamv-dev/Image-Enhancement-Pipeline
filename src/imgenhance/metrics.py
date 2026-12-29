"""Quality measures: no-reference image statistics and full-reference PSNR and   SSIM."""

import cv2
import numpy as np


def _gray(img: np.ndarray) -> np.ndarray:
    return cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if img.ndim == 3 else img


def image_stats(img: np.ndarray) -> dict:
    """No-reference statistics: brightness, contrast, sharpness and entropy."""
    gray = _gray(img)
    hist = np.bincount(gray.ravel(), minlength=256) / gray.size
    nonzero = hist[hist > 0]
    return {
        "brightness": round(float(gray.mean()), 2),
        "contrast": round(float(gray.std()), 2),
        "sharpness": round(float(cv2.Laplacian(gray, cv2.CV_64F).var()), 2),
        "entropy": round(float(-(nonzero * np.log2(nonzero)).sum()), 3),
    }


def psnr(a: np.ndarray, b: np.ndarray) -> float:
    """Peak signal-to-noise ratio in dB. Higher is closer to the reference."""
    mse = np.mean((a.astype(np.float64) - b.astype(np.float64)) ** 2)
    if mse == 0:
        return 100.0
    return round(float(10 * np.log10(255.0 ** 2 / mse)), 3)


def ssim(a: np.ndarray, b: np.ndarray) -> float:
    """Structural similarity on grayscale images (Wang et al., 2004). 1.0 means identical."""
    x = _gray(a).astype(np.float64)
    y = _gray(b).astype(np.float64)
    c1 = (0.01 * 255) ** 2
    c2 = (0.03 * 255) ** 2
    win = (11, 11)
    mu_x = cv2.GaussianBlur(x, win, 1.5)
    mu_y = cv2.GaussianBlur(y, win, 1.5)
    var_x = cv2.GaussianBlur(x * x, win, 1.5) - mu_x ** 2
    var_y = cv2.GaussianBlur(y * y, win, 1.5) - mu_y ** 2
    cov = cv2.GaussianBlur(x * y, win, 1.5) - mu_x * mu_y
    num = (2 * mu_x * mu_y + c1) * (2 * cov + c2)
    den = (mu_x ** 2 + mu_y ** 2 + c1) * (var_x + var_y + c2)
    return round(float((num / den).mean()), 4)
