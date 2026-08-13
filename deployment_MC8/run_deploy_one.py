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

from pipeline import resolve_value_column_name, run_inference  # noqa: E402


def resolve_model_path(target: str) -> Path:
    """Accept injection_time or injection_time_v3 → models/*.pth."""
    models = DEPLOY_ROOT / "models"
    candidates = [
        models / f"{target}.pth",
        models / f"{target}_v3.pth",
    ]
    base = resolve_value_column_name(target) or target
    if base != target:
        candidates.append(models / f"{base}.pth")
        candidates.append(models / f"{base}_v3.pth")
    for p in candidates:
        if p.is_file():
            return p
    raise SystemExit(f"Model not found for target={target!r}. Tried: {candidates}")


def parse_args():
    p = argparse.ArgumentParser(description="Run deploy.py for a single model checkpoint.")
    p.add_argument(
        "--target",
        "-t",
        default="injection_time",
        help="Target name (uses models/<target>.pth or models/<target>_v3.pth).",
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
    p.add_argument(
        "--reference-train-csv",
        type=Path,
        default=None,
        help="History CSV for Ridge fit (optional; auto-detects repo history).",
    )
    p.add_argument("--device", type=str, default=None)
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--test-window-stride", type=int, default=None)
    p.add_argument("--target-smoothing-window", type=int, default=None)
    p.add_argument("--timestamp-column-excel", type=str, default="immac.create_time")
    p.add_argument("--no-ridge-variance-match", action="store_true")
    p.add_argument("--ridge-scale-max", type=float, default=2.0)
    p.add_argument(
        "--plots",
        dest="save_plots",
        action="store_true",
        help="Write interactive HTML plot (input + median + Ridge red line).",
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
    model_path = resolve_model_path(target)
    value_column = resolve_value_column_name(target) or target

    out = args.output_json
    if out is None:
        out = DEPLOY_ROOT / "outputs" / f"{value_column}_forecasts.json"
    else:
        out = out.expanduser().resolve()

    print(f"Target: {value_column}")
    print(f"Model:  {model_path}")
    print(f"Data:   {args.data}")
    print(f"Out:    {out}")
    print(f"Plots:  {'on' if args.save_plots else 'off'}")

    payload = run_inference(
        model_path,
        args.data.expanduser().resolve(),
        output_json=out,
        reference_train_csv=args.reference_train_csv,
        device=args.device,
        batch_size=args.batch_size,
        test_window_stride=args.test_window_stride,
        timestamp_column_excel=args.timestamp_column_excel,
        value_column=value_column,
        target_smoothing_window=args.target_smoothing_window,
        ridge_variance_match=not args.no_ridge_variance_match,
        ridge_scale_max=args.ridge_scale_max,
        save_plots=args.save_plots,
        plot_path=args.plot_path,
    )
    print(f"Wrote {len(payload['forecasts'])} windows to {out}")
    if payload["summary"].get("accuracy_warning"):
        print(payload["summary"]["accuracy_warning"])
    if payload["summary"].get("ridge_variance_match_enabled"):
        print("Ridge variance-match: on")
    if payload["summary"].get("metrics"):
        print("Metrics:", payload["summary"]["metrics"])
    for pth in payload["summary"].get("plot_paths") or []:
        print(f"Plot: {pth}")

if __name__ == "__main__":
    main()
