#!/usr/bin/env python3
"""Test every models/*.pth on new data."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

TEST_ROOT = Path(__file__).resolve().parent
_LIB_DIR = TEST_ROOT / "lib"
for _p in (_LIB_DIR, TEST_ROOT):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from pipeline import run_testing  # noqa: E402


def parse_args():
    p = argparse.ArgumentParser(description="Backtest all models on new data.")
    p.add_argument(
        "--data",
        "-d",
        type=Path,
        default=TEST_ROOT / "data" / "machine_parameters_from_16Jun2026_MC9_golden.xlsx",
    )
    p.add_argument("--models-dir", type=Path, default=TEST_ROOT / "models")
    p.add_argument("--output-dir", type=Path, default=TEST_ROOT / "outputs")
    p.add_argument("--device", type=str, default=None)
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--test-window-stride", type=int, default=None)
    p.add_argument("--plot-artifact-limit", type=int, default=None)
    p.add_argument("--no-plots", action="store_true")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    models_dir = args.models_dir.expanduser().resolve()
    data_path = args.data.expanduser().resolve()
    out_root = args.output_dir.expanduser().resolve()

    checkpoints = sorted(models_dir.glob("*.pth"))
    if not checkpoints:
        raise SystemExit(f"No .pth in {models_dir}")

    print(f"Data: {data_path}")
    print(f"Models: {len(checkpoints)}")
    print(f"Output root: {out_root}\n")

    for model_path in checkpoints:
        target = model_path.stem
        print(f"=== {target} ===")
        try:
            payload = run_testing(
                model_path,
                data_path,
                output_dir=out_root / target,
                device=args.device,
                batch_size=args.batch_size,
                test_window_stride=args.test_window_stride,
                value_column=target,
                save_plots=not args.no_plots,
                plot_artifact_limit=args.plot_artifact_limit,
            )
            mm = payload["summary"]["metrics"]["macro_avg_per_window"]
            tc = payload["summary"]["metrics"]["training_aligned"]["test_composite_loss"]
            print(
                f"  windows={payload['summary']['n_windows']} "
                f"macro_rmse={mm.get('rmse')} composite={tc}\n"
            )
        except Exception as exc:
            print(f"  FAILED: {exc}\n")

    print(f"Finished. See {out_root}/<target>/")


if __name__ == "__main__":
    main()
