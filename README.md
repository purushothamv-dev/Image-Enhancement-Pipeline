# Image-Enhancement-Pipeline

A classical image enhancement pipeline. It corrects colour, reduces noise, improves local contrast, adjusts brightness and sharpens. It measures the results with PSNR and SSIM against reference images, so you can check that a change actually improves quality rather than just looking different. A demo generates its own reference and degraded images, so the project runs without any external data.

## Pipeline

Steps run in this order. Each one can be changed or turned off in `EnhanceConfig`        .

1. **Gray-world white balance** removes colour casts. Off by default.
2. **Non-local means denoising** removes noise while keeping edges. On, strength 12.
3. **CLAHE** (contrast-limited adaptive histogram equalization) on the lightness channel only. Off by default.
4. **Auto-gamma** moves mean brightness toward a target. On.
5. **Unsharp mask** adds edge detail. Off by default.

## How the defaults were chosen

The defaults were chosen on a synthetic benchmark. Each scene is a clean reference image with a known degradation: darkened, low contrast, blurred, noisy and colour-shifted. The grid search tried every on/off combination of the optional steps across three denoising strengths. It picked the best by SSIM on 12 training scenes, then confirmed the result on 12 separate held-out scenes.

| Settings | Held-out SSIM | Held-out PSNR (dB) |
| --- | --- | --- |
| Degraded input (no enhancement) | 0.479 | — |
| Earlier default (white balance, CLAHE, sharpening on) | 0.757 | 18.43 |
| Current default (denoise 12, auto-gamma only) | 0.934 | 19.24 |

The earlier default looked more "enhanced" but scored lower against the reference. CLAHE and sharpening added texture that the reference did not have. The current defaults are tuned to this synthetic degradation, so on real photos you should check the report and adjust. Turn white balance on if your photos have colour casts, and try CLAHE if they look flat.

## Quality measures

- **PSNR** (dB): pixel-level error against a reference. Higher is better.
- **SSIM**: structural similarity against a reference, from 0 to 1. Higher is better.
- **Brightness, contrast, sharpness, entropy**: no-reference statistics computed before and after enhancement.

## Quick start

```bash
python -m venv .venv
source .venv/bin/activate            # Windows: .venv\Scripts\activate
pip install -e ".[dev]"

imgenhance demo --out demo --count 8
imgenhance enhance --input demo/degraded --output enhanced --reference demo/reference
pytest -q
```

`enhance` writes the enhanced images and a `report.csv` with per-image before and after values. It also prints the averages.

Options: `--denoise`, `--sharpen`, `--clip`. Use `--denoise 0` or `--sharpen 0` to turn those steps off.

## Using your own images

Put images in one folder (PNG, JPG, BMP or TIFF), then run:

```bash
imgenhance enhance --input my_photos --output my_photos_enhanced
```

Add `--reference clean_copies` only if you have clean versions with matching filenames. Without references, the report shows the no-reference statistics only.

## Project layout

```
src/imgenhance/
  config.py      # Enhancement settings
  pipeline.py    # White balance, denoise, CLAHE, gamma, sharpen
  metrics.py     # PSNR, SSIM and image statistics
  synthetic.py   # Scene generator and degradation for demos
  batch.py       # Folder processing, reports and demo data
  cli.py         # Command-line interface
tests/           # pytest suite
.github/workflows/ci.yml
Dockerfile
```

## Limits

- The methods are classical. They work well on mild to moderate degradation, but they cannot restore detail that is gone. For strong blur or very low resolution, use a learned super-resolution model.
- Denoising is slow on large images. Resize very large photos first, or run in batches.

## Docker

```bash
docker build -t imgenhance .
docker run --rm -v "$PWD/demo:/app/demo" imgenhance enhance --input /app/demo/degraded --output /app/demo/enhanced
```

## License

MIT. Add a `LICENSE` file before publishing.
