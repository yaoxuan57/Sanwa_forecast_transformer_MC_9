#!/usr/bin/env python3
"""Deploy inference for every models/*.pth checkpoint."""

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
    p = argparse.ArgumentParser(description="Run deploy.py for all models/*.pth files.")
    p.add_argument(
        "--data",
        "-d",
        type=Path,
        default=DEPLOY_ROOT / "data" / "deployment_inference_data.xlsx",
        help="Deploy input CSV or Excel (shared for all models).",
    )
    p.add_argument(
        "--models-dir",
        type=Path,
        default=DEPLOY_ROOT / "models",
        help="Directory containing .pth checkpoints.",
    )
    p.add_argument(
        "--output-dir",
        type=Path,
        default=DEPLOY_ROOT / "outputs",
        help="Directory for <target>_forecasts.json files.",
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
        help="Write interactive HTML plot per model (input raw/smoothed + forecast smoothed/fluctuated).",
    )
    p.add_argument(
        "--no-plots",
        dest="save_plots",
        action="store_false",
        help="Skip HTML plots (default).",
    )
    p.set_defaults(save_plots=False)
    return p.parse_args()


def main() -> None:
    args = parse_args()
    models_dir = args.models_dir.expanduser().resolve()
    out_dir = args.output_dir.expanduser().resolve()
    data_path = args.data.expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    checkpoints = sorted(models_dir.glob("*.pth"))
    if not checkpoints:
        raise SystemExit(f"No .pth files in {models_dir}")

    print(f"Data:   {data_path}")
    print(f"Models: {len(checkpoints)} under {models_dir}")
    print(f"Out:    {out_dir}")
    print(f"Plots:  {'on' if args.save_plots else 'off'}\n")

    for model_path in checkpoints:
        target = model_path.stem
        out_json = out_dir / f"{target}_forecasts.json"
        print(f"=== {target} ===")
        payload = run_inference(
            model_path,
            data_path,
            output_json=out_json,
            device=args.device,
            batch_size=args.batch_size,
            test_window_stride=args.test_window_stride,
            timestamp_column_excel=args.timestamp_column_excel,
            value_column=target,
            target_smoothing_window=args.target_smoothing_window,
            save_plots=args.save_plots,
            plot_path=(out_dir / f"{target}_forecasts_plot.html") if args.save_plots else None,
        )
        summary = payload.get("summary") or {}
        if summary.get("accuracy_warning"):
            for line in str(summary["accuracy_warning"]).splitlines():
                print(f"  {line}")
        elif summary.get("input_all_inside_training_range"):
            pct = summary.get("training_range_coverage_percent", 99)
            print(f"  Input within training {pct}% range.")
        print(f"  -> {len(payload['forecasts'])} windows -> {out_json}")
        for pth in summary.get("plot_paths") or []:
            print(f"  -> plot {pth}")
        print()

    print(f"Done. {len(checkpoints)} JSON files in {out_dir}")


if __name__ == "__main__":
    main()
