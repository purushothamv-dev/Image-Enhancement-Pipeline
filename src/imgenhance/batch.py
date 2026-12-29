"""Batch enhancement, reports and the demo data generator."""

from pathlib import Path     

import cv2
import numpy as np
import pandas as pd

from .config import EnhanceConfig
from .metrics import image_stats, psnr, ssim
from .pipeline import enhance
from .synthetic import degrade, make_scene

IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}


def process_folder(in_dir, out_dir, cfg: EnhanceConfig = EnhanceConfig(), reference_dir=None) -> pd.DataFrame:
    """Enhance every image in in_dir. If reference_dir is given, also score against matching references."""
    in_dir, out_dir = Path(in_dir), Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    for path in sorted(in_dir.iterdir()):
        if path.suffix.lower() not in IMAGE_EXTS:
            continue
        img = cv2.imread(str(path), cv2.IMREAD_COLOR)
        if img is None:
            raise ValueError(f"Could not read image: {path}")
        enhanced = enhance(img, cfg)
        cv2.imwrite(str(out_dir / path.name), enhanced)

        row = {"file": path.name}
        row.update({f"before_{k}": v for k, v in image_stats(img).items()})
        row.update({f"after_{k}": v for k, v in image_stats(enhanced).items()})

        if reference_dir is not None:
            ref_path = Path(reference_dir) / path.name
            ref = cv2.imread(str(ref_path), cv2.IMREAD_COLOR) if ref_path.exists() else None
            if ref is not None and ref.shape == img.shape:
                row["before_psnr"], row["before_ssim"] = psnr(img, ref), ssim(img, ref)
                row["after_psnr"], row["after_ssim"] = psnr(enhanced, ref), ssim(enhanced, ref)
        rows.append(row)

    df = pd.DataFrame(rows)
    df.to_csv(out_dir / "report.csv", index=False)
    return df


def make_demo(out_dir, count: int = 8, size: int = 256, seed: int = 42) -> Path:
    """Write matching reference and degraded PNG sets for trying the pipeline."""
    out = Path(out_dir)
    (out / "reference").mkdir(parents=True, exist_ok=True)
    (out / "degraded").mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    for i in range(count):
        scene = make_scene(size, rng)
        name = f"scene_{i:02d}.png"
        cv2.imwrite(str(out / "reference" / name), scene)
        cv2.imwrite(str(out / "degraded" / name), degrade(scene, rng))
    return out
