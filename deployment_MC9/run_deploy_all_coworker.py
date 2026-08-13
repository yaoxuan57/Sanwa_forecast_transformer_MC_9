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

from pipeline_coworker import resolve_value_column_name, run_inference  # noqa: E402


def parse_args(machineId):
    p = argparse.ArgumentParser(description="Run deploy for all models/*.pth (in-memory DataFrame API).")
    p.add_argument(
        "--models-dir",
        type=Path,
        default=DEPLOY_ROOT / "models" / machineId,
        help="Directory containing .pth checkpoints.",
    )
    p.add_argument(
        "--output-dir",
        type=Path,
        default=DEPLOY_ROOT / "outputs",
        help="Directory for <target>_forecasts.json files.",
    )
    p.add_argument(
        "--reference-train-csv",
        type=Path,
        default=None,
        help="History CSV for Ridge fit (optional). If omitted, uses full live df.",
    )
    p.add_argument("--device", type=str, default=None)
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--test-window-stride", type=int, default=None)
    p.add_argument("--target-smoothing-window", type=int, default=None)
    p.add_argument("--timestamp-column-excel", type=str, default="immac.create_time")
    p.add_argument("--no-ridge-variance-match", action="store_true")
    p.add_argument("--ridge-scale-max", type=float, default=2.0)
    return p.parse_args([])


def forecast(df, machineId):
    args = parse_args(machineId)
    models_dir = args.models_dir.expanduser().resolve()
    out_dir = args.output_dir.expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    checkpoints = sorted(models_dir.glob("*.pth"))
    if not checkpoints:
        raise SystemExit(f"No .pth files in {models_dir}")

    print(f"Models: {len(checkpoints)} under {models_dir}")

    all_forecast_result = []
    for model_path in checkpoints:
        value_column = resolve_value_column_name(model_path.stem) or model_path.stem
        out_json = out_dir / f"{value_column}_forecasts.json"
        print(f"=== {model_path.name} -> {value_column} ===")
        payload = run_inference(
            model_path,
            df,
            output_json=out_json,
            reference_train_csv=args.reference_train_csv,
            device=args.device,
            batch_size=args.batch_size,
            test_window_stride=args.test_window_stride,
            timestamp_column_excel=args.timestamp_column_excel,
            value_column=value_column,
            target_smoothing_window=args.target_smoothing_window,
            ridge_variance_match=not args.no_ridge_variance_match,
            ridge_scale_max=args.ridge_scale_max,
        )

        payload["forecasts"][0]["ParameterName"] = value_column
        ridge_on = bool((payload.get("summary") or {}).get("ridge_variance_match_enabled"))
        print(f"  Ridge: {'on' if ridge_on else 'off'} -> {out_json}")
        all_forecast_result.append(payload["forecasts"])

    return all_forecast_result
