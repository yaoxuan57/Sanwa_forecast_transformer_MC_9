#!/usr/bin/env python3
"""Deploy inference for one target (default: injection_time)."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

DEPLOY_ROOT = Path(__file__).resolve().parent
_LIB_DIR = DEPLOY_ROOT / "lib"
for _p in (_LIB_DIR, DEPLOY_ROOT):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from pipeline import run_inference  # noqa: E402


def parse_args():
    p = argparse.ArgumentParser(description="Run deploy.py for a single model checkpoint.")
    p.add_argument(
        "--target",
        "-t",
        default="injection_time",
        help="Target name (uses models/<target>.pth).",
    )
    p.add_argument(
        "--data",
        "-d",
        type=Path,
        default=DEPLOY_ROOT / "data" / "deployment_inference_data.xlsx",
        help="Deploy input CSV or Excel.",
    )
    p.add_argument(
        "--output-json",
        "-o",
        type=Path,
        default=None,
        help="Output path (default: outputs/<target>_forecasts.json).",
    )
    p.add_argument("--device", type=str, default=None)
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--test-window-stride", type=int, default=None)
    p.add_argument("--target-smoothing-window", type=int, default=None)
    p.add_argument("--timestamp-column-excel", type=str, default="immac.create_time")
    p.add_argument(
        "--plots",
        dest="save_plots",
        action="store_true",
        help="Write interactive HTML plot (input raw/smoothed + forecast smoothed/fluctuated).",
    )
    p.add_argument(
        "--no-plots",
        dest="save_plots",
        action="store_false",
        help="Skip HTML plot (default).",
    )
    p.set_defaults(save_plots=False)
    p.add_argument(
        "--plot-path",
        type=Path,
        default=None,
        help="HTML path (default: alongside JSON as <stem>_plot.html).",
    )
    return p.parse_args()


def main() -> None:
    args = parse_args()
    target = args.target.strip()
    model_path = DEPLOY_ROOT / "models" / f"{target}.pth"
    if not model_path.is_file():
        raise SystemExit(f"Model not found: {model_path}")

    out = args.output_json
    if out is None:
        out = DEPLOY_ROOT / "outputs" / f"{target}_forecasts.json"
    else:
        out = out.expanduser().resolve()

    print(f"Target: {target}")
    print(f"Model:  {model_path}")
    print(f"Data:   {args.data}")
    print(f"Out:    {out}")
    print(f"Plots:  {'on' if args.save_plots else 'off'}")

    payload = run_inference(
        model_path,
        args.data.expanduser().resolve(),
        output_json=out,
        device=args.device,
        batch_size=args.batch_size,
        test_window_stride=args.test_window_stride,
        timestamp_column_excel=args.timestamp_column_excel,
        value_column=target,
        target_smoothing_window=args.target_smoothing_window,
        save_plots=args.save_plots,
        plot_path=args.plot_path,
    )
    print(f"Wrote {len(payload['forecasts'])} windows to {out}")
    if payload["summary"].get("accuracy_warning"):
        print(payload["summary"]["accuracy_warning"])
    if payload["summary"].get("metrics"):
        print("Metrics:", payload["summary"]["metrics"])
    for pth in payload["summary"].get("plot_paths") or []:
        print(f"Plot: {pth}")


if __name__ == "__main__":
    main()
