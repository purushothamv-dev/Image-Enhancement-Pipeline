import cv2
import numpy as np
import pandas as pd
import pytest

from imgenhance.batch import make_demo, process_folder
from imgenhance.cli import main  
from imgenhance.config import EnhanceConfig
from imgenhance.metrics import image_stats,   psnr, ssim
from imgenhance.pipeline import auto_gamma, auto_white_balance, clahe_luminance, enhance
from imgenhance.synthetic import degrade, make_scene


@pytest.fixture
def scene():
    return make_scene(128, np.random.default_rng(1))


@pytest.fixture
def degraded(scene):
    return degrade(scene, np.random.default_rng(2))


def test_scene_and_degrade_shapes_and_dtype(scene, degraded):
    assert scene.shape == degraded.shape == (128, 128, 3)
    assert scene.dtype == degraded.dtype == np.uint8


def test_degrade_lowers_similarity_to_reference(scene, degraded):
    assert ssim(degraded, scene) < 0.99
    assert psnr(degraded, scene) < 100


def test_identical_images_score_perfectly(scene):
    assert psnr(scene, scene) == 100.0
    assert ssim(scene, scene) == pytest.approx(1.0, abs=1e-3)


def test_clahe_increases_contrast_of_flat_image(degraded):
    before = image_stats(degraded)["contrast"]
    after = image_stats(clahe_luminance(degraded, clip=2.0, grid=8))["contrast"]
    assert after > before


def test_auto_gamma_brightens_dark_image():
    dark = np.full((32, 32, 3), 40, dtype=np.uint8)
    assert image_stats(auto_gamma(dark, 0.5))["brightness"] > image_stats(dark)["brightness"]


def test_white_balance_reduces_colour_cast():
    cast = np.zeros((32, 32, 3), dtype=np.uint8)
    cast[..., 0], cast[..., 1], cast[..., 2] = 150, 100, 50  # strong blue-heavy cast in BGR
    balanced = auto_white_balance(cast).reshape(-1, 3).mean(axis=0)
    assert balanced.max() - balanced.min() < 5


def test_enhance_keeps_shape_and_dtype(degraded):
    out = enhance(degraded, EnhanceConfig(denoise_strength=5))
    assert out.shape == degraded.shape and out.dtype == np.uint8


def test_enhance_improves_structure_against_reference(scene, degraded):
    out = enhance(degraded, EnhanceConfig())
    assert ssim(out, scene) > ssim(degraded, scene)


def test_clahe_can_be_disabled(degraded):
    off = enhance(degraded, EnhanceConfig(clahe_clip=0.0, denoise_strength=0, auto_gamma=False))
    assert np.array_equal(off, degraded)


def test_batch_report_and_outputs(tmp_path):
    demo = make_demo(tmp_path / "demo", count=3, size=96, seed=5)
    df = process_folder(demo / "degraded", tmp_path / "out", EnhanceConfig(denoise_strength=5),
                        reference_dir=demo / "reference")
    assert len(df) == 3
    assert {"before_psnr", "after_psnr", "before_ssim", "after_ssim"} <= set(df.columns)
    assert (tmp_path / "out" / "report.csv").exists()
    assert len(list((tmp_path / "out").glob("*.png"))) == 3


def test_unreadable_file_raises(tmp_path):
    src = tmp_path / "in"
    src.mkdir()
    (src / "broken.png").write_bytes(b"not an image")
    with pytest.raises(ValueError, match="Could not read"):
        process_folder(src, tmp_path / "out")


def test_cli_demo_then_enhance(tmp_path):
    demo = tmp_path / "demo"
    assert main(["demo", "--out", str(demo), "--count", "2", "--size", "96"]) == 0
    assert main(["enhance", "--input", str(demo / "degraded"), "--output", str(tmp_path / "out"),
                 "--reference", str(demo / "reference"), "--denoise", "5"]) == 0
    assert pd.read_csv(tmp_path / "out" / "report.csv").shape[0] == 2
