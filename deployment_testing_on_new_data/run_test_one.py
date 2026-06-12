#!/usr/bin/env python3
"""Test one target on new data (default: injection_time)."""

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
    p = argparse.ArgumentParser(description="Backtest one model on new data with plots.")
    p.add_argument("--target", "-t", default="injection_time")
    p.add_argument(
        "--data",
        "-d",
        type=Path,
        default=TEST_ROOT / "data" / "deployment_testing_golden_format.xlsx",
    )
    p.add_argument("--output-dir", type=Path, default=None)
    p.add_argument("--device", type=str, default=None)
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--test-window-stride", type=int, default=None)
    p.add_argument("--plot-artifact-limit", type=int, default=None)
    p.add_argument("--no-plots", action="store_true")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    target = args.target.strip()
    model_path = TEST_ROOT / "models" / f"{target}.pth"
    if not model_path.is_file():
        raise SystemExit(f"Model not found: {model_path}")

    out_dir = args.output_dir or (TEST_ROOT / "outputs" / target)

    print(f"Target: {target}")
    print(f"Model:  {model_path}")
    print(f"Data:   {args.data}")
    print(f"Out:    {out_dir}")

    payload = run_testing(
        model_path,
        args.data.expanduser().resolve(),
        output_dir=out_dir,
        device=args.device,
        batch_size=args.batch_size,
        test_window_stride=args.test_window_stride,
        value_column=target,
        save_plots=not args.no_plots,
        plot_artifact_limit=args.plot_artifact_limit,
    )
    print(f"Done: {payload['summary']['n_windows']} windows")
    m = payload["summary"].get("metrics") or {}
    if m.get("macro_avg_per_window"):
        print("Macro-avg per window:", m["macro_avg_per_window"])
    if m.get("training_aligned"):
        ta = m["training_aligned"]
        print(f"Composite loss: {ta.get('test_composite_loss')} (×100={ta.get('test_composite_loss_pct')}%)")
    if payload["testing"].get("plot_paths"):
        print(f"Plots: {payload['testing']['plot_paths'].get('plots_dir')}")


if __name__ == "__main__":
    main()
