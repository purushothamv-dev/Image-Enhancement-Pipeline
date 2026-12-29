"""Command-line interface: imgenhance {demo,enhance}."""
  
import argparse
import json
import sys
from dataclasses import replace
from pathlib import Path

from .batch import make_demo, process_folder
from .config import EnhanceConfig


def _summarize(df) -> dict:
    summary = {"images": int(len(df))}
    for col in df.columns:
        if col.startswith(("before_", "after_")) and col != "before_" and df[col].dtype.kind in "fi":
            summary[col] = round(float(df[col].mean()), 3)
    return summary


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="imgenhance", description="Image enhancement with quality metrics.")
    sub = parser.add_subparsers(dest="command", required=True)

    demo = sub.add_parser("demo", help="Create reference and degraded test images.")
    demo.add_argument("--out", type=Path, default=Path("demo"))
    demo.add_argument("--count", type=int, default=8)
    demo.add_argument("--size", type=int, default=256)

    enh = sub.add_parser("enhance", help="Enhance a folder of images and write a report.")
    enh.add_argument("--input", type=Path, required=True)
    enh.add_argument("--output", type=Path, default=Path("enhanced"))
    enh.add_argument("--reference", type=Path, help="Optional folder of clean images with matching names.")
    enh.add_argument("--denoise", type=float, default=EnhanceConfig.denoise_strength)
    enh.add_argument("--sharpen", type=float, default=EnhanceConfig.sharpen_amount)
    enh.add_argument("--clip", type=float, default=EnhanceConfig.clahe_clip)

    return parser


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)

    if args.command == "demo":
        out = make_demo(args.out, count=args.count, size=args.size)
        print(f"Wrote demo images to {out} (reference/ and degraded/)")

    elif args.command == "enhance":
        cfg = replace(EnhanceConfig(), denoise_strength=args.denoise,
                      sharpen_amount=args.sharpen, clahe_clip=args.clip)
        df = process_folder(args.input, args.output, cfg, reference_dir=args.reference)
        print(json.dumps(_summarize(df), indent=2))
        print(f"Enhanced images and report.csv written to {args.output}")

    return 0


if __name__ == "__main__":
    sys.exit(main())
