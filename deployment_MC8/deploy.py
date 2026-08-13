#!/usr/bin/env python3
"""Deploy a trained transformer or DLinear checkpoint on new data; write JSON forecasts."""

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
    p = argparse.ArgumentParser(
        description=(
            "Run deployment inference (standalone package). Preprocessing: sort timestamps, "
            "causal target smoothing, gap-filtered windows, train normalization."
        )
    )
    p.add_argument(
        "--model-dir",
        "-m",
        type=Path,
        required=True,
        help="Folder with *.pth (and optional best_config.json), or path to a single .pth file.",
    )
    p.add_argument(
        "--data",
        "-d",
        type=Path,
        required=True,
        help="Deploy input: .csv (TIMESTAMP column) or .xlsx (sorted by --timestamp-column-excel).",
    )
    p.add_argument(
        "--output-json",
        "-o",
        type=Path,
        default=None,
        help="Output JSON path (default: outputs/<data_stem>_forecasts.json).",
    )
    p.add_argument(
        "--reference-train-csv",
        type=Path,
        default=None,
        help="Train CSV for feature mean/std when using multivariate inputs (optional if in best_config).",
    )
    p.add_argument(
        "--checkpoint",
        type=str,
        default=None,
        help="Checkpoint filename inside --model-dir (if dir has multiple .pth files).",
    )
    p.add_argument(
        "--value-column",
        type=str,
        default=None,
        help="Forecast target column (default: infer from .pth filename, e.g. injection_time.pth).",
    )
    p.add_argument(
        "--target-smoothing-window",
        type=int,
        default=None,
        help="Causal MA window on target (default: 1 = raw, matches sbatch training).",
    )
    p.add_argument("--device", type=str, default=None, help="cpu or cuda (default: auto).")
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument(
        "--test-window-stride",
        type=int,
        default=None,
        help="Window stride (default 50, same as sbatch TEST_WINDOW_STRIDE).",
    )
    p.add_argument(
        "--timestamp-column-excel",
        type=str,
        default="immac.create_time",
        help="Timestamp column for .xlsx inputs (written as TIMESTAMP).",
    )
    p.add_argument(
        "--plots",
        dest="save_plots",
        action="store_true",
        help="Write interactive HTML plot (input + median + ridge/fluctuated).",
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
    p.add_argument(
        "--ridge-variance-match",
        dest="ridge_variance_match",
        action="store_true",
        help="Emit predicted_ridge_variance_match (default on).",
    )
    p.add_argument(
        "--no-ridge-variance-match",
        dest="ridge_variance_match",
        action="store_false",
        help="Disable Ridge variance-match overlay.",
    )
    p.set_defaults(ridge_variance_match=True)
    p.add_argument("--ridge-residual-lookback", type=int, default=50)
    p.add_argument("--ridge-level-window", type=int, default=21)
    p.add_argument("--ridge-alpha", type=float, default=1.0)
    p.add_argument(
        "--ridge-scale-max",
        type=float,
        default=2.0,
        help="Cap variance-match scale (default 2.0; <=0 disables cap).",
    )
    return p.parse_args()


def main() -> None:
    args = parse_args()
    data_path = args.data.expanduser().resolve()
    out = args.output_json
    if out is None:
        out = DEPLOY_ROOT / "outputs" / f"{data_path.stem}_forecasts.json"
    else:
        out = out.expanduser().resolve()

    payload = run_inference(
        args.model_dir,
        data_path,
        output_json=out,
        reference_train_csv=args.reference_train_csv,
        checkpoint_name=args.checkpoint,
        device=args.device,
        batch_size=args.batch_size,
        test_window_stride=args.test_window_stride,
        timestamp_column_excel=args.timestamp_column_excel,
        value_column=args.value_column,
        target_smoothing_window=args.target_smoothing_window,
        save_plots=args.save_plots,
        plot_path=args.plot_path,
        ridge_variance_match=args.ridge_variance_match,
        ridge_residual_lookback=args.ridge_residual_lookback,
        ridge_level_window=args.ridge_level_window,
        ridge_alpha=args.ridge_alpha,
        ridge_scale_max=args.ridge_scale_max,
    )
    print(f"Wrote {len(payload['forecasts'])} windows to {out}")
    if payload["summary"].get("ridge_variance_match_enabled"):
        print("Ridge variance-match: on (see steps[].predicted_ridge_variance_match)")
    if payload["summary"].get("metrics"):
        print("Metrics:", payload["summary"]["metrics"])
    for pth in payload["summary"].get("plot_paths") or []:
        print(f"Plot: {pth}")


if __name__ == "__main__":
    main()
