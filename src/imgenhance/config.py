"""Enhancement    settings."""

from dataclasses import dataclass


@dataclass(frozen=True)
class EnhanceConfig:
    # Defaults chosen by grid search on training scenes and confirmed on held-out scenes
    # (see README, "How the defaults were chosen"). Change them for your own photos.
    white_balance: bool = False     # gray-world colour correction; hurt on the benchmark
    denoise_strength: float = 12.0  # non-local means strength; 0 disables denoising
    clahe_clip: float = 0.0         # local contrast limit; 0 disables CLAHE
    clahe_grid: int = 8             # tiles per side for CLAHE
    auto_gamma: bool = True         # adjusts brightness toward a target mean
    gamma_target: float = 0.5       # target mean brightness on a 0..1 scale
    sharpen_amount: float = 0.0     # unsharp mask strength; 0 disables sharpening
