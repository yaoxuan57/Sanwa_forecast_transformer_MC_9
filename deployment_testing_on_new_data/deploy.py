#!/usr/bin/env python3
"""Backtest checkpoints on new data: qualified windows, JSON + plots."""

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
    p = argparse.ArgumentParser(
        description="Test models on new data with gap-qualified sliding windows, metrics, and plots."
    )
    p.add_argument("--model-dir", "-m", type=Path, required=True)
    p.add_argument("--data", "-d", type=Path, required=True)
    p.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Artifact root (default: outputs/<target>/).",
    )
    p.add_argument("--output-json", type=Path, default=None)
    p.add_argument("--checkpoint", type=str, default=None)
    p.add_argument("--value-column", type=str, default=None)
    p.add_argument("--target-smoothing-window", type=int, default=None)
    p.add_argument("--test-window-stride", type=int, default=None)
    p.add_argument("--device", type=str, default=None)
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--timestamp-column-excel", type=str, default="immac.create_time")
    p.add_argument("--no-plots", action="store_true", help="Skip PNG/CSV plot artifacts.")
    p.add_argument(
        "--plot-artifact-limit",
        type=int,
        default=None,
        help="Max per-window PNG+CSV (evenly spaced). Default: all windows.",
    )
    return p.parse_args()


def main() -> None:
    args = parse_args()
    model_path = args.model_dir.expanduser().resolve()
    target = args.value_column
    if target is None and model_path.suffix.lower() == ".pth":
        target = model_path.stem
    elif target is None:
        target = "model"

    out_dir = args.output_dir
    if out_dir is None:
        out_dir = TEST_ROOT / "outputs" / (target or "run")
    else:
        out_dir = out_dir.expanduser().resolve()

    payload = run_testing(
        model_path,
        args.data.expanduser().resolve(),
        output_dir=out_dir,
        output_json=args.output_json,
        checkpoint_name=args.checkpoint,
        device=args.device,
        batch_size=args.batch_size,
        test_window_stride=args.test_window_stride,
        timestamp_column_excel=args.timestamp_column_excel,
        value_column=args.value_column,
        target_smoothing_window=args.target_smoothing_window,
        save_plots=not args.no_plots,
        plot_artifact_limit=args.plot_artifact_limit,
    )
    print(f"Windows: {payload['summary']['n_windows']}")
    m = payload["summary"]["metrics"]
    print(f"Pooled RMSE: {m['pooled'].get('rmse')}")
    print(f"Macro-avg RMSE: {m['macro_avg_per_window'].get('rmse')}")
    print(f"Composite loss: {m['training_aligned'].get('test_composite_loss')}")


if __name__ == "__main__":
    main()
