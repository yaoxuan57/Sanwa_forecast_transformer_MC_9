"""Backtest on new data: gap-qualified sliding windows, JSON + plots with actual vs predicted."""

from __future__ import annotations

import json
import math
import os
import sys
from argparse import Namespace
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

# Windows: import torch before numpy/pandas to avoid c10.dll WinError 1114 (OpenMP/MKL clash).
import torch
from torch.utils.data import DataLoader

import numpy as np
import pandas as pd

TEST_ROOT = Path(__file__).resolve().parent
_LIB_DIR = TEST_ROOT / "lib"
if str(_LIB_DIR) not in sys.path:
    sys.path.insert(0, str(_LIB_DIR))

from forecast_sweep_common import (
    MultiStepDeltaDataset,
    _quantile_column_name,
    apply_stride_and_contiguous_chains,
    baseline_rmse,
    collect_predictions,
    compute_horizon_phase_composite_losses,
    compute_horizon_sliding_composite_losses,
    compute_timestep_window_start_indices,
    evaluate_metrics,
    horizon_phase_step_ranges,
    median_quantile_index,
    parse_timestamp_series,
    prediction_interval_band_label,
    rmse_np,
    save_rolling_window_forecasts,
    smooth_target_series_1d,
    trajectory_composite_loss_np,
)

DEFAULT_TARGET_SMOOTHING_WINDOW = 150
DEFAULT_MAX_GAP_SECONDS = 300.0
DEFAULT_TEST_WINDOW_STRIDE = 50
# Same as run_transformer_tuning.sbatch COMMON_LOSS defaults.
DEFAULT_LOSS_KWARGS = {
    "delta": 1.0,
    "point_weight": 0.7,
    "diff_weight": 0.9,
    "curvature_weight": 0.5,
    "variance_weight": 0.2,
    "laplacian_reg_weight": 0.3,
    "tail_weight": 1.0,
}


@dataclass
class TestSettings:
    value_column: str
    feature_columns: List[str]
    use_all_numeric_features: bool
    input_len: int
    pred_len: int
    target_smoothing_window: int
    require_uniform_timestep: bool
    uniform_step_seconds: float
    uniform_step_tolerance_seconds: float
    max_consecutive_timestamp_gap_seconds: Optional[float]
    test_window_stride: int
    pred_smoothing_window: int
    forecast_quantiles: Optional[List[float]]
    timestamp_column_excel: str = "immac.create_time"


def _mean_finite(values: Sequence[float]) -> Optional[float]:
    arr = np.asarray([v for v in values if v is not None and np.isfinite(v)], dtype=np.float64)
    if arr.size == 0:
        return None
    return float(np.mean(arr))


def compute_metrics_summary(
    preds_raw: np.ndarray,
    targets_raw: np.ndarray,
    train_mean: float,
    train_std: float,
    test_loader: DataLoader,
    pred_len: int,
    loss_kwargs: Optional[Dict[str, float]] = None,
) -> Tuple[Dict[str, Any], pd.DataFrame]:
    """Pooled + macro-averaged per-window metrics aligned with training sweep reporting."""
    lk = dict(DEFAULT_LOSS_KWARGS)
    if loss_kwargs:
        lk.update(loss_kwargs)

    preds = np.asarray(preds_raw, dtype=np.float64)
    targets = np.asarray(targets_raw, dtype=np.float64)
    n_windows = int(preds.shape[0])

    pooled = evaluate_metrics(targets, preds)
    preds_norm = (preds - train_mean) / train_std
    targets_norm = (targets - train_mean) / train_std

    test_composite = trajectory_composite_loss_np(preds_norm, targets_norm, **lk)
    baseline = float(baseline_rmse(test_loader, pred_len, train_std, train_mean))
    horizon_composite = compute_horizon_sliding_composite_losses(
        targets, preds, float(train_mean), float(train_std), lk
    )
    horizon_phase_composite = compute_horizon_phase_composite_losses(
        targets, preds, float(train_mean), float(train_std), lk
    )
    horizon_phase_h_ranges = horizon_phase_step_ranges(pred_len)

    per_window_rows: List[Dict[str, Any]] = []
    for wi in range(n_windows):
        pw = preds[wi : wi + 1]
        tw = targets[wi : wi + 1]
        pwn = preds_norm[wi : wi + 1]
        twn = targets_norm[wi : wi + 1]
        wm = evaluate_metrics(tw, pw)
        win_rmse = float(rmse_np(tw, pw))
        win_composite = trajectory_composite_loss_np(pwn, twn, **lk)
        per_window_rows.append(
            {
                "window_index": wi,
                "rmse": win_rmse,
                "mse": wm["mse"],
                "mae": wm["mae"],
                "mape": wm["mape"],
                "r2": wm["r2"],
                "composite_loss": win_composite,
                "composite_loss_pct": win_composite * 100.0,
            }
        )

    window_df = pd.DataFrame(per_window_rows)
    macro = {
        "rmse": _mean_finite(window_df["rmse"].tolist()),
        "mse": _mean_finite(window_df["mse"].tolist()),
        "mae": _mean_finite(window_df["mae"].tolist()),
        "mape": _mean_finite(window_df["mape"].tolist()),
        "r2": _mean_finite(window_df["r2"].tolist()),
        "composite_loss": _mean_finite(window_df["composite_loss"].tolist()),
        "composite_loss_pct": _mean_finite(window_df["composite_loss_pct"].tolist()),
        "window_rmse": _mean_finite(window_df["rmse"].tolist()),
    }

    training_aligned = {
        "test_composite_loss": float(test_composite),
        "test_composite_loss_pct": float(test_composite) * 100.0,
        "baseline_rmse": baseline,
        "mean_window_rmse": macro["window_rmse"],
        "horizon_composite_loss": [
            float(x) if np.isfinite(x) else None for x in horizon_composite
        ],
        "horizon_composite_loss_pct": [
            float(x) * 100.0 if np.isfinite(x) else None for x in horizon_composite
        ],
        "horizon_phase_composite_loss": [
            float(x) if np.isfinite(x) else None for x in horizon_phase_composite
        ],
        "horizon_phase_composite_loss_pct": [
            float(x) * 100.0 if np.isfinite(x) else None for x in horizon_phase_composite
        ],
        "horizon_phase_h_ranges": [
            {"h_start": a, "h_end": b}
            for a, b in horizon_phase_h_ranges
        ],
        "loss_weights": lk,
    }

    summary = {
        "pooled": {k: _json_float(v) for k, v in pooled.items()},
        "macro_avg_per_window": {k: _json_float(v) for k, v in macro.items()},
        "training_aligned": {k: _json_float(v) if isinstance(v, (int, float)) else v for k, v in training_aligned.items()},
    }
    # Re-attach nested lists/dicts without _json_float mangling
    summary["training_aligned"]["horizon_composite_loss"] = training_aligned["horizon_composite_loss"]
    summary["training_aligned"]["horizon_composite_loss_pct"] = training_aligned["horizon_composite_loss_pct"]
    summary["training_aligned"]["horizon_phase_composite_loss"] = training_aligned["horizon_phase_composite_loss"]
    summary["training_aligned"]["horizon_phase_composite_loss_pct"] = training_aligned["horizon_phase_composite_loss_pct"]
    summary["training_aligned"]["horizon_phase_h_ranges"] = training_aligned["horizon_phase_h_ranges"]
    summary["training_aligned"]["loss_weights"] = training_aligned["loss_weights"]

    return summary, window_df


def _json_float(x: Any) -> Any:
    if x is None:
        return None
    try:
        v = float(x)
    except (TypeError, ValueError):
        return x
    if not math.isfinite(v):
        return None
    return v


def find_checkpoint(model_dir: Path, checkpoint_name: Optional[str] = None) -> Path:
    if checkpoint_name:
        p = model_dir / checkpoint_name
        if not p.is_file():
            raise FileNotFoundError(f"Checkpoint not found: {p}")
        return p
    for name in (
        "transformer_delta_huber_date_split_best.pth",
        "dlinear_delta_huber_date_split_best.pth",
    ):
        p = model_dir / name
        if p.is_file():
            return p
    hits = sorted(model_dir.glob("*.pth"))
    if hits:
        return hits[0]
    raise FileNotFoundError(f"No .pth checkpoint under {model_dir}")


def resolve_model_paths(
    model_dir: Path, checkpoint_name: Optional[str] = None
) -> Tuple[Path, Path]:
    p = model_dir.expanduser().resolve()
    if p.is_file() and p.suffix.lower() == ".pth":
        return p.parent, p
    return p, find_checkpoint(p, checkpoint_name)


def infer_value_column_from_checkpoint(ckpt_path: Path) -> str:
    return ckpt_path.stem


def default_config_from_checkpoint(
    ckpt_path: Path, ckpt: Dict[str, Any], value_column: Optional[str] = None
) -> Dict[str, Any]:
    vc = value_column or infer_value_column_from_checkpoint(ckpt_path)
    mc = ckpt.get("model_config") or {}
    return {
        "value_column": vc,
        "feature_columns": [vc],
        "use_all_numeric_features": False,
        "target_smoothing_window": DEFAULT_TARGET_SMOOTHING_WINDOW,
        "require_uniform_timestep": False,
        "uniform_step_seconds": 300.0,
        "uniform_step_tolerance_seconds": 30.0,
        "max_consecutive_timestamp_gap_seconds": DEFAULT_MAX_GAP_SECONDS,
        "pred_smoothing_window": 1,
        "forecast_quantiles": mc.get("forecast_quantiles"),
        "best_input_len": ckpt.get("input_len"),
        "best_pred_len": ckpt.get("pred_len"),
        "model_config": mc,
    }


def load_best_config(
    model_dir: Path,
    ckpt_path: Path,
    ckpt: Dict[str, Any],
    value_column: Optional[str] = None,
) -> Dict[str, Any]:
    for candidate in (model_dir / "best_config.json", ckpt_path.with_suffix(".json")):
        if candidate.is_file():
            with open(candidate, encoding="utf-8") as fp:
                return json.load(fp)
    return default_config_from_checkpoint(ckpt_path, ckpt, value_column=value_column)


def settings_from_best_config(cfg: Dict[str, Any], ckpt: Dict[str, Any]) -> TestSettings:
    mc = ckpt.get("model_config") or cfg.get("model_config") or {}
    fq = mc.get("forecast_quantiles") or cfg.get("forecast_quantiles")
    if fq is not None:
        fq = [float(x) for x in fq]
    return TestSettings(
        value_column=str(cfg["value_column"]),
        feature_columns=list(cfg.get("feature_columns") or [cfg["value_column"]]),
        use_all_numeric_features=bool(cfg.get("use_all_numeric_features", False)),
        input_len=int(ckpt.get("input_len") or cfg.get("best_input_len") or mc.get("input_len")),
        pred_len=int(ckpt.get("pred_len") or cfg.get("best_pred_len") or mc.get("pred_len")),
        target_smoothing_window=DEFAULT_TARGET_SMOOTHING_WINDOW,
        require_uniform_timestep=bool(cfg.get("require_uniform_timestep", False)),
        uniform_step_seconds=float(cfg.get("uniform_step_seconds", 300.0)),
        uniform_step_tolerance_seconds=float(cfg.get("uniform_step_tolerance_seconds", 30.0)),
        max_consecutive_timestamp_gap_seconds=(
            float(cfg["max_consecutive_timestamp_gap_seconds"])
            if cfg.get("max_consecutive_timestamp_gap_seconds") is not None
            else DEFAULT_MAX_GAP_SECONDS
        ),
        test_window_stride=DEFAULT_TEST_WINDOW_STRIDE,
        pred_smoothing_window=int(cfg.get("pred_smoothing_window") or 1),
        forecast_quantiles=fq,
    )


def load_data_frame(
    data_path: Path,
    *,
    timestamp_column_excel: str = "immac.create_time",
) -> pd.DataFrame:
    data_path = data_path.expanduser().resolve()
    if not data_path.is_file():
        raise FileNotFoundError(data_path)

    if data_path.suffix.lower() in {".xlsx", ".xls"}:
        df = pd.read_excel(data_path, sheet_name=0, engine="openpyxl")
        if timestamp_column_excel not in df.columns:
            raise ValueError(
                f"Excel missing timestamp column {timestamp_column_excel!r}. "
                f"Columns: {list(df.columns)}"
            )
        df = df.copy()
        df[timestamp_column_excel] = parse_timestamp_series(
            df[timestamp_column_excel], str(data_path)
        )
        df = df.sort_values(timestamp_column_excel, kind="mergesort").reset_index(drop=True)
        if timestamp_column_excel != "TIMESTAMP":
            df = df.rename(columns={timestamp_column_excel: "TIMESTAMP"})
    else:
        df = pd.read_csv(data_path)
        if "TIMESTAMP" not in df.columns:
            raise ValueError(f"CSV must contain TIMESTAMP column. Got: {list(df.columns)}")
        df = df.copy()
        df["TIMESTAMP"] = parse_timestamp_series(df["TIMESTAMP"], str(data_path))
        df = df.sort_values("TIMESTAMP", kind="mergesort").reset_index(drop=True)
    return df


def analyze_timestamp_intervals(
    timestamps: pd.Series,
    settings: TestSettings,
) -> Dict[str, Any]:
    """Summarize row-to-row gaps and how many windows pass training-style filters."""
    ts = pd.Series(timestamps).reset_index(drop=True)
    n = len(ts)
    span = settings.input_len + settings.pred_len
    if n < 2:
        gaps_sec = np.array([], dtype=np.float64)
    else:
        ns = ts.astype("datetime64[ns]").astype(np.int64).to_numpy()
        gaps_sec = np.diff(ns).astype(np.float64) / 1e9

    wk = window_kwargs(settings, span)
    raw_starts = compute_timestep_window_start_indices(ts, **wk)
    stride = settings.test_window_stride if settings.test_window_stride > 0 else settings.pred_len
    mg = settings.max_consecutive_timestamp_gap_seconds
    final_starts = apply_stride_and_contiguous_chains(
        raw_starts,
        span,
        ts,
        stride,
        float(mg) if mg is not None else None,
        split_name="test",
    )

    max_gap = settings.max_consecutive_timestamp_gap_seconds
    report: Dict[str, Any] = {
        "n_rows": int(n),
        "window_span_rows": int(span),
        "input_len": settings.input_len,
        "pred_len": settings.pred_len,
        "max_consecutive_gap_seconds": max_gap,
        "test_window_stride": int(stride),
        "n_sliding_starts": int(max(0, n - span + 1)),
        "n_starts_after_gap_filter": int(len(raw_starts)),
        "n_windows_after_stride_and_chains": int(len(final_starts)),
    }
    if gaps_sec.size:
        report["gap_seconds"] = {
            "min": float(np.min(gaps_sec)),
            "median": float(np.median(gaps_sec)),
            "max": float(np.max(gaps_sec)),
            "mean": float(np.mean(gaps_sec)),
            "pct_over_max_gap": float(100.0 * np.mean(gaps_sec > float(max_gap))),
            "n_pairs_over_max_gap": int(np.sum(gaps_sec > float(max_gap))),
        }
    return report


def window_kwargs(settings: TestSettings, span: int) -> dict:
    mg = settings.max_consecutive_timestamp_gap_seconds
    return {
        "span_len": span,
        "nominal_seconds": float(settings.uniform_step_seconds)
        if settings.require_uniform_timestep
        else None,
        "tolerance_seconds": float(settings.uniform_step_tolerance_seconds),
        "max_consecutive_gap_seconds": float(mg) if mg is not None else None,
    }


def build_qualified_window_starts(
    timestamps: pd.Series,
    settings: TestSettings,
) -> np.ndarray:
    span = settings.input_len + settings.pred_len
    wk = window_kwargs(settings, span)
    starts = compute_timestep_window_start_indices(timestamps, **wk)
    stride = settings.test_window_stride if settings.test_window_stride > 0 else settings.pred_len
    mg = settings.max_consecutive_timestamp_gap_seconds
    return apply_stride_and_contiguous_chains(
        starts,
        span,
        timestamps,
        stride,
        float(mg) if mg is not None else None,
        split_name="test",
    )


def preprocess_series(
    df: pd.DataFrame,
    settings: TestSettings,
    train_mean: float,
    train_std: float,
    feat_mean: np.ndarray,
    feat_std: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, pd.Series, List[str]]:
    vc = settings.value_column
    if vc not in df.columns:
        raise ValueError(f"Target column {vc!r} not in data. Columns: {list(df.columns)}")

    if settings.use_all_numeric_features:
        ignore = {"TIMESTAMP", "Acceleration RMS (smoothed)"}
        feature_cols = [
            c
            for c in df.columns
            if c not in ignore and pd.api.types.is_numeric_dtype(df[c])
        ]
    else:
        feature_cols = list(settings.feature_columns)

    missing = [c for c in feature_cols if c not in df.columns]
    if missing:
        raise ValueError(f"Missing feature columns: {missing}")

    target = df[vc].to_numpy(dtype=np.float32)
    if settings.target_smoothing_window > 1:
        target = smooth_target_series_1d(target, settings.target_smoothing_window)

    features = df[feature_cols].to_numpy(dtype=np.float32)
    target_norm = (target - train_mean) / train_std
    feat_norm = (features - feat_mean) / feat_std
    return feat_norm, target_norm, target, df["TIMESTAMP"], feature_cols


def build_model(
    model_config: Dict[str, Any],
    settings: TestSettings,
    input_dim: int,
    device: torch.device,
):
    mtype = (model_config.get("model_type") or "transformer").lower()
    fq = settings.forecast_quantiles
    args = Namespace(
        forecast_quantiles=fq,
        input_dim=input_dim,
        value_column=settings.value_column,
        feature_columns_resolved=settings.feature_columns,
        dropout=float(model_config.get("dropout", 0.1)),
        d_model=int(model_config.get("d_model", 128)),
        nhead=int(model_config.get("nhead", 8)),
        num_layers=int(model_config.get("num_layers", 4)),
        dim_feedforward=int(model_config.get("dim_feedforward", 256)),
        kernel_size=int(model_config.get("kernel_size", 25)),
        individual=bool(model_config.get("individual", True)),
    )
    if mtype == "dlinear":
        from train_dlinear_sweep import make_model

        return make_model(settings.input_len, settings.pred_len, args, device)
    from train_transformer_sweep import make_model

    return make_model(settings.input_len, settings.pred_len, args, device)


def load_model_bundle(
    model_dir: Path,
    checkpoint_name: Optional[str],
    device: torch.device,
    value_column: Optional[str] = None,
):
    model_dir, ckpt_path = resolve_model_paths(model_dir, checkpoint_name)
    try:
        ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    except TypeError:
        ckpt = torch.load(ckpt_path, map_location=device)
    cfg = load_best_config(model_dir, ckpt_path, ckpt, value_column=value_column)
    settings = settings_from_best_config(cfg, ckpt)
    settings.feature_columns = list(cfg.get("feature_columns") or settings.feature_columns)
    model_config = ckpt.get("model_config") or cfg.get("model_config") or {}
    return cfg, ckpt, ckpt_path, settings, model_config


def run_testing(
    model_dir: Path,
    data_path: Path,
    *,
    output_dir: Path,
    output_json: Optional[Path] = None,
    checkpoint_name: Optional[str] = None,
    device: Optional[str] = None,
    batch_size: int = 16,
    test_window_stride: Optional[int] = None,
    timestamp_column_excel: str = "immac.create_time",
    value_column: Optional[str] = None,
    target_smoothing_window: Optional[int] = None,
    save_plots: bool = True,
    plot_artifact_limit: Optional[int] = None,
) -> Dict[str, Any]:
    dev = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    cfg, ckpt, ckpt_path, settings, model_config = load_model_bundle(
        model_dir, checkpoint_name, dev, value_column=value_column
    )
    if target_smoothing_window is not None:
        settings.target_smoothing_window = max(1, int(target_smoothing_window))
    else:
        settings.target_smoothing_window = DEFAULT_TARGET_SMOOTHING_WINDOW
    if test_window_stride is not None:
        settings.test_window_stride = int(test_window_stride)

    train_mean = float(ckpt["train_mean"])
    train_std = float(ckpt["train_std"])

    df = load_data_frame(data_path, timestamp_column_excel=timestamp_column_excel)
    interval_report = analyze_timestamp_intervals(df["TIMESTAMP"], settings)
    print("Interval / window report:", json.dumps(interval_report, indent=2))

    if len(feature_cols := settings.feature_columns) == 1 and feature_cols[0] == settings.value_column:
        feat_mean = np.array([train_mean], dtype=np.float64)
        feat_std = np.array([train_std], dtype=np.float64)
    else:
        feat_mean = np.array([train_mean], dtype=np.float64)
        feat_std = np.array([train_std], dtype=np.float64)

    feat_norm, target_norm, target_raw, timestamps, feature_cols_resolved = preprocess_series(
        df, settings, train_mean, train_std, feat_mean, feat_std
    )
    settings.feature_columns = list(feature_cols_resolved)
    input_dim = len(feature_cols_resolved)

    starts = build_qualified_window_starts(timestamps, settings)
    if starts.size == 0:
        span = settings.input_len + settings.pred_len
        raise ValueError(
            f"No qualified windows for {settings.value_column!r}. "
            f"Rows={len(df)}; need {span} rows per window "
            f"(input_len={settings.input_len}+pred_len={settings.pred_len}) with max gap "
            f"{settings.max_consecutive_timestamp_gap_seconds}s. "
            f"See interval_report: {interval_report}"
        )

    dataset = MultiStepDeltaDataset(
        feat_norm,
        target_norm,
        input_len=settings.input_len,
        pred_len=settings.pred_len,
        sample_starts=starts,
    )
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False)

    model = build_model(model_config, settings, input_dim, dev)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()

    fq = settings.forecast_quantiles
    preds_raw, targets_raw, preds_q = collect_predictions(
        model, loader, train_std, train_mean, dev, forecast_quantiles=fq
    )

    metrics_summary, window_metrics_df = compute_metrics_summary(
        preds_raw,
        targets_raw,
        train_mean,
        train_std,
        loader,
        settings.pred_len,
    )
    forecasts = _build_forecast_records(
        preds_raw, targets_raw, preds_q, timestamps, starts, settings, fq
    )

    output_dir = output_dir.expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    if output_json is None:
        output_json = output_dir / "forecasts.json"
    else:
        output_json = output_json.expanduser().resolve()

    plot_paths: Dict[str, str] = {}
    if save_plots:
        band_label = prediction_interval_band_label(fq) if fq else "Quantile band (low–high)"
        rolling_dir, combined_csv = save_rolling_window_forecasts(
            str(output_dir),
            preds_raw,
            targets_raw,
            timestamps,
            settings.input_len,
            settings.pred_len,
            save_plots=True,
            max_per_window_artifacts=plot_artifact_limit,
            y_axis_label=settings.value_column,
            history_series_raw=target_raw,
            window_input_row_starts=starts,
            input_context_label=settings.value_column,
            pred_smoothing_window=settings.pred_smoothing_window,
            preds_quantiles_raw=preds_q,
            forecast_quantiles=fq,
            prediction_interval_label=band_label,
        )
        plot_paths = {
            "rolling_window_forecasts_dir": rolling_dir,
            "all_windows_forecasts_csv": combined_csv,
            "plots_dir": os.path.join(rolling_dir, "plots"),
        }
        print(f"Plots/CSVs: {rolling_dir}")

    payload = {
        "testing": {
            "generated_at": datetime.now(timezone.utc).isoformat(),
            "mode": "multi_window_backtest_on_new_data",
            "model_dir": str(resolve_model_paths(model_dir, checkpoint_name)[0]),
            "checkpoint": str(ckpt_path.resolve()),
            "model_type": model_config.get("model_type", "transformer"),
            "data_source": str(data_path.resolve()),
            "output_dir": str(output_dir),
            "target_column": settings.value_column,
            "feature_columns": settings.feature_columns,
            "input_len": settings.input_len,
            "pred_len": settings.pred_len,
            "forecast_quantiles": settings.forecast_quantiles,
            "interval_report": interval_report,
            "preprocessing": {
                "target_smoothing_window": settings.target_smoothing_window,
                "target_smoothing_mode": "causal_trailing",
                "require_uniform_timestep": settings.require_uniform_timestep,
                "max_consecutive_timestamp_gap_seconds": settings.max_consecutive_timestamp_gap_seconds,
                "test_window_stride": settings.test_window_stride,
            },
            "plot_artifact_limit": plot_artifact_limit,
            "plot_paths": plot_paths,
        },
        "summary": {
            "n_rows": int(len(df)),
            "n_windows": int(len(starts)),
            "metrics": metrics_summary,
        },
        "forecasts": forecasts,
    }

    window_metrics_path = output_dir / "window_metrics.csv"
    window_metrics_df.to_csv(window_metrics_path, index=False)
    metrics_json_path = output_dir / "metrics_summary.json"
    with open(metrics_json_path, "w", encoding="utf-8") as fp:
        json.dump(metrics_summary, fp, indent=2)

    with open(output_json, "w", encoding="utf-8") as fp:
        json.dump(payload, fp, indent=2)
    print(f"Wrote JSON: {output_json}")
    print(f"Per-window metrics: {window_metrics_path}")
    macro = metrics_summary["macro_avg_per_window"]
    train_m = metrics_summary["training_aligned"]
    print(
        f"Macro-avg RMSE={macro.get('rmse')} | pooled RMSE={metrics_summary['pooled'].get('rmse')} | "
        f"composite={train_m.get('test_composite_loss')} (×100={train_m.get('test_composite_loss_pct')}%)"
    )
    return payload


def _build_forecast_records(
    preds_raw: np.ndarray,
    targets_raw: np.ndarray,
    preds_q: Optional[np.ndarray],
    timestamps: pd.Series,
    starts: np.ndarray,
    settings: TestSettings,
    forecast_quantiles: Optional[Sequence[float]],
) -> List[Dict[str, Any]]:
    records: List[Dict[str, Any]] = []
    input_len = settings.input_len
    pred_len = settings.pred_len
    n_windows = preds_raw.shape[0]

    for wi in range(n_windows):
        row0 = int(starts[wi])
        horizon_start = row0 + input_len
        ts_horizon = timestamps.iloc[horizon_start : horizon_start + pred_len]
        origin_ts = str(timestamps.iloc[row0 + input_len - 1])

        steps: List[Dict[str, Any]] = []
        for h in range(pred_len):
            step: Dict[str, Any] = {
                "step_ahead": h + 1,
                "timestamp": str(ts_horizon.iloc[h]),
                "predicted": _json_float(preds_raw[wi, h]),
                "actual": _json_float(targets_raw[wi, h]),
            }
            if preds_q is not None and forecast_quantiles is not None:
                for qi, qv in enumerate(forecast_quantiles):
                    step[_quantile_column_name(float(qv))] = _json_float(preds_q[wi, qi, h])
            steps.append(step)

        rec: Dict[str, Any] = {
            "window_index": wi,
            "input_start_row": row0,
            "forecast_origin_timestamp": origin_ts,
            "horizon_start_timestamp": str(ts_horizon.iloc[0]) if len(ts_horizon) else None,
            "steps": steps,
        }
        if forecast_quantiles and preds_q is not None:
            mi = median_quantile_index(forecast_quantiles)
            rec["predicted_median_quantile"] = float(forecast_quantiles[mi])
        records.append(rec)
    return records
