"""Load trained sweep checkpoints, preprocess deploy data like sbatch, run inference, emit JSON."""

from __future__ import annotations

import json
import math
import sys
from argparse import Namespace
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

# Windows: import torch before numpy/pandas to avoid c10.dll WinError 1114 (OpenMP/MKL clash).
import torch

import numpy as np
import pandas as pd

DEPLOY_ROOT = Path(__file__).resolve().parent
_LIB_DIR = DEPLOY_ROOT / "lib"
if str(_LIB_DIR) not in sys.path:
    sys.path.insert(0, str(_LIB_DIR))

from forecast_sweep_common import (
    _quantile_column_name,
    evaluate_metrics,
    median_quantile_index,
    parse_timestamp_series,
    smooth_target_series_1d,
)
from ridge_variance_match import forecast_ridge_variance_match

# Matches raw-input transformer training (run_transformer_tuning.sbatch TARGET_SMOOTHING_WINDOW=1).
DEFAULT_TARGET_SMOOTHING_WINDOW = 1
DEFAULT_MAX_GAP_SECONDS = 300.0
# Central training band: mean ± z·std ≈ 99% of data if roughly normal (P0.5–P99.5 → z≈2.576).
TRAINING_RANGE_COVERAGE_PCT = 99
TRAINING_RANGE_Z = 2.576
# Fallback clamp when the model has no quantile outputs (~training P5–P95 if normal).
FLUCTUATION_CLAMP_P05_P95_Z = 1.645
FLUCTUATION_CLAMP_LOW_PCT = 5
FLUCTUATION_CLAMP_HIGH_PCT = 95
# Ridge overlay defaults (match sbatch stitched red-line series).
DEFAULT_RIDGE_RESIDUAL_LOOKBACK = 50
DEFAULT_RIDGE_LEVEL_WINDOW = 21
DEFAULT_RIDGE_ALPHA = 1.0
DEFAULT_RIDGE_SCALE_MAX = 2.0


def quantile_band_indices(forecast_quantiles: Sequence[float]) -> Tuple[int, int]:
    """Return (low, high) indices for the prediction-interval band (e.g. q0.05, q0.95)."""
    fq = [float(q) for q in forecast_quantiles]
    if len(fq) < 2:
        raise ValueError("forecast_quantiles must include at least two levels for a band.")
    low_i = int(np.argmin([abs(q - 0.05) for q in fq]))
    high_i = int(np.argmin([abs(q - 0.95) for q in fq]))
    if low_i == high_i:
        low_i, high_i = 0, len(fq) - 1
    return low_i, high_i


def _smooth_horizon_1d(values: np.ndarray, window: int) -> np.ndarray:
    """Edge-padded moving average along the forecast horizon."""
    w = window if window % 2 == 1 else window + 1
    if w <= 1:
        return np.asarray(values, dtype=np.float32)
    kernel = np.ones(w, dtype=np.float64) / w
    pad = w // 2
    y = np.asarray(values, dtype=np.float64).reshape(-1)
    y_pad = np.pad(y, (pad, pad), mode="edge")
    return np.convolve(y_pad, kernel, mode="valid").astype(np.float32)


@dataclass
class DeploySettings:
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
    if len(hits) == 1:
        return hits[0]
    if hits:
        return hits[0]
    raise FileNotFoundError(f"No .pth checkpoint under {model_dir}")


def resolve_model_paths(
    model_dir: Path, checkpoint_name: Optional[str] = None
) -> Tuple[Path, Path]:
    """Return (directory, checkpoint path). Accepts a directory or a direct .pth file."""
    p = model_dir.expanduser().resolve()
    if p.is_file() and p.suffix.lower() == ".pth":
        return p.parent, p
    return p, find_checkpoint(p, checkpoint_name)


def infer_value_column_from_checkpoint(ckpt_path: Path) -> str:
    """Map checkpoint filename stem to CSV column (strip trailing _vN version suffix)."""
    stem = ckpt_path.stem
    if "_v" in stem:
        base, maybe_ver = stem.rsplit("_v", 1)
        if maybe_ver.isdigit() and base:
            return base
    return stem


def resolve_value_column_name(name: Optional[str]) -> Optional[str]:
    if name is None:
        return None
    s = str(name).strip()
    if "_v" in s:
        base, maybe_ver = s.rsplit("_v", 1)
        if maybe_ver.isdigit() and base:
            return base
    return s


def load_ridge_train_series(
    value_column: str,
    *,
    reference_train_csv: Optional[Path],
    best_config: Dict[str, Any],
    deploy_full_target: np.ndarray,
    input_len: int,
) -> Tuple[Optional[np.ndarray], str]:
    """History used to fit Ridge residuals.

    Preference:
      1) --reference-train-csv / best_config / auto repo history (long)
      2) full deploy series (allows Ridge with only ~100–150 live rows)
      3) prefix before context (legacy)
    Fitting on the live series (incl. the input window) does not leak future
    labels — residual windows end at or before the latest observed timestamp.
    """
    candidates: List[Tuple[str, Optional[Path]]] = [
        ("reference_train_csv", Path(reference_train_csv) if reference_train_csv else None),
    ]
    tc = best_config.get("train_csv")
    if tc:
        candidates.append(("best_config.train_csv", Path(str(tc))))
    repo_root = DEPLOY_ROOT.parent
    for rel in (
        Path("data") / "100T-9_History_Data_YX.csv",
        Path("data") / "machine_parameters_from_16Jun2026_MC8_golden.csv",
        Path("data") / "machine_parameters_from_16Jun2026_MC9_golden.csv",
    ):
        candidates.append((f"auto:{rel.as_posix()}", repo_root / rel))

    for label, path in candidates:
        if path is None:
            continue
        path = path.expanduser().resolve()
        if not path.is_file():
            continue
        try:
            df = pd.read_csv(path)
        except Exception:
            continue
        if value_column not in df.columns:
            continue
        series = df[value_column].to_numpy(dtype=np.float64)
        series = series[np.isfinite(series)]
        if series.size >= 200:
            return series, f"{label}:{path}"

    full = np.asarray(deploy_full_target, dtype=np.float64).reshape(-1)
    full = full[np.isfinite(full)]
    # Enough for lookback~50 + pred_len~50 with auto-shrink, or exact 100-point window.
    if full.size >= 100:
        return full, "deploy_file_full"
    if full.size > input_len:
        return full[:-input_len], "deploy_file_prefix_before_context"
    if full.size >= 52:
        return full, "deploy_file_full_short"
    return None, "unavailable"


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
    for candidate in (
        model_dir / "best_config.json",
        ckpt_path.with_suffix(".json"),
    ):
        if candidate.is_file():
            with open(candidate, encoding="utf-8") as fp:
                return json.load(fp)
    return default_config_from_checkpoint(ckpt_path, ckpt, value_column=value_column)


def settings_from_best_config(cfg: Dict[str, Any], ckpt: Dict[str, Any]) -> DeploySettings:
    mc = ckpt.get("model_config") or cfg.get("model_config") or {}
    fq = mc.get("forecast_quantiles") or cfg.get("forecast_quantiles")
    if fq is not None:
        fq = [float(x) for x in fq]
    return DeploySettings(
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
            else 300.0
        ),
        test_window_stride=50,
        pred_smoothing_window=int(cfg.get("pred_smoothing_window") or 1),
        forecast_quantiles=fq,
    )


def resolve_feature_columns(df: pd.DataFrame, settings: DeploySettings) -> List[str]:
    if settings.use_all_numeric_features:
        ignore = {"TIMESTAMP", "Acceleration RMS (smoothed)"}
        return [
            c
            for c in df.columns
            if c not in ignore and pd.api.types.is_numeric_dtype(df[c])
        ]
    return list(settings.feature_columns)


def load_deploy_frame(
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


def compute_feature_norm(
    feature_columns: List[str],
    value_column: str,
    train_mean: float,
    train_std: float,
    reference_train_csv: Optional[Path],
    best_config: Dict[str, Any],
) -> Tuple[np.ndarray, np.ndarray]:
    ref = reference_train_csv
    if ref is None:
        tc = best_config.get("train_csv")
        if tc:
            p = Path(tc)
            if not p.is_file():
                p = DEPLOY_ROOT / tc
            if p.is_file():
                ref = p

    if len(feature_columns) == 1 and feature_columns[0] == value_column:
        return np.array([train_mean], dtype=np.float64), np.array([train_std], dtype=np.float64)

    if ref is None:
        raise ValueError(
            "Multivariate deploy requires feature normalization from training data. "
            "Pass --reference-train-csv or ensure best_config.json train_csv exists."
        )

    df = pd.read_csv(ref)
    missing = [c for c in feature_columns if c not in df.columns]
    if missing:
        raise ValueError(f"Reference train CSV missing feature columns: {missing}")
    feats = df[feature_columns].to_numpy(dtype=np.float64)
    return feats.mean(axis=0), feats.std(axis=0) + 1e-8


def preprocess_series(
    df: pd.DataFrame,
    settings: DeploySettings,
    train_mean: float,
    train_std: float,
    feat_mean: np.ndarray,
    feat_std: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, pd.Series, np.ndarray]:
    """Return feat_norm, target_norm, target_raw, target_smoothed, timestamps, feature_cols."""
    vc = settings.value_column
    if vc not in df.columns:
        raise ValueError(f"Target column {vc!r} not in data. Columns: {list(df.columns)}")

    feature_cols = resolve_feature_columns(df, settings)
    missing = [c for c in feature_cols if c not in df.columns]
    if missing:
        raise ValueError(f"Missing feature columns: {missing}")

    target_raw = df[vc].to_numpy(dtype=np.float32)
    if settings.target_smoothing_window > 1:
        target_smoothed = smooth_target_series_1d(target_raw, settings.target_smoothing_window)
    else:
        target_smoothed = target_raw.copy()

    # Match training: when the value column is also an input feature, feed smoothed values.
    work = df.copy()
    work[vc] = target_smoothed
    features = work[feature_cols].to_numpy(dtype=np.float32)
    target_norm = (target_smoothed - train_mean) / train_std
    feat_norm = (features - feat_mean) / feat_std
    return (
        feat_norm,
        target_norm,
        target_raw,
        target_smoothed,
        df["TIMESTAMP"],
        np.asarray(feature_cols),
    )


def extract_input_fluctuation_template(
    target_raw: np.ndarray,
    target_smoothed: np.ndarray,
    pred_len: int,
) -> Dict[str, Any]:
    """Memorize recent raw−smoothed residuals from the input window (length = pred_len)."""
    raw = np.asarray(target_raw, dtype=np.float64).reshape(-1)
    sm = np.asarray(target_smoothed, dtype=np.float64).reshape(-1)
    if raw.shape != sm.shape:
        raise ValueError(f"raw/smoothed shape mismatch: {raw.shape} vs {sm.shape}")
    residuals = raw - sm
    n = int(residuals.size)
    if n == 0:
        template = np.zeros(int(pred_len), dtype=np.float64)
    elif n >= int(pred_len):
        template = residuals[-int(pred_len) :].copy()
    else:
        reps = int(np.ceil(int(pred_len) / n))
        template = np.tile(residuals, reps)[: int(pred_len)].copy()

    return {
        "residual_template": template.astype(np.float32),
        "residual_mean": float(np.mean(residuals)) if n else 0.0,
        "residual_std": float(np.std(residuals)) if n else 0.0,
        "residual_min": float(np.min(residuals)) if n else 0.0,
        "residual_max": float(np.max(residuals)) if n else 0.0,
        "n_input_points": n,
        "template_len": int(pred_len),
        "source": "last_pred_len_raw_minus_smoothed",
    }


def apply_input_fluctuations_to_forecast(
    smoothed_pred: np.ndarray,
    residual_template: np.ndarray,
    *,
    clamp_low: Optional[np.ndarray] = None,
    clamp_high: Optional[np.ndarray] = None,
    train_mean: Optional[float] = None,
    train_std: Optional[float] = None,
    clamp_z: float = FLUCTUATION_CLAMP_P05_P95_Z,
) -> Tuple[np.ndarray, Dict[str, Any]]:
    """Add memorized input residuals onto smoothed forecast, then clamp per horizon step."""
    sm = np.asarray(smoothed_pred, dtype=np.float64).reshape(-1)
    res = np.asarray(residual_template, dtype=np.float64).reshape(-1)
    if res.size != sm.size:
        if res.size == 0:
            res = np.zeros_like(sm)
        else:
            reps = int(np.ceil(sm.size / res.size))
            res = np.tile(res, reps)[: sm.size]

    before_clamp = sm + res
    if clamp_low is not None and clamp_high is not None:
        lo_arr = np.asarray(clamp_low, dtype=np.float64).reshape(-1)
        hi_arr = np.asarray(clamp_high, dtype=np.float64).reshape(-1)
        if lo_arr.size != sm.size or hi_arr.size != sm.size:
            raise ValueError(
                f"clamp bounds length must match forecast ({sm.size}); "
                f"got low={lo_arr.size}, high={hi_arr.size}"
            )
        lo_arr, hi_arr = np.minimum(lo_arr, hi_arr), np.maximum(lo_arr, hi_arr)
        after_clamp = np.clip(before_clamp, lo_arr, hi_arr)
        n_clamped = int(np.sum((before_clamp < lo_arr) | (before_clamp > hi_arr)))
        meta = {
            "enabled": True,
            "clamp_source": "output_quantiles",
            "clamp_low_percentile": FLUCTUATION_CLAMP_LOW_PCT,
            "clamp_high_percentile": FLUCTUATION_CLAMP_HIGH_PCT,
            "clamp_low_min": _json_float(float(lo_arr.min())),
            "clamp_low_max": _json_float(float(lo_arr.max())),
            "clamp_high_min": _json_float(float(hi_arr.min())),
            "clamp_high_max": _json_float(float(hi_arr.max())),
            "n_points_clamped": n_clamped,
            "n_points": int(sm.size),
            "residual_applied_min": _json_float(float(res.min())) if res.size else None,
            "residual_applied_max": _json_float(float(res.max())) if res.size else None,
        }
    else:
        if train_mean is None or train_std is None:
            raise ValueError(
                "train_mean and train_std are required when output quantile bounds are unavailable."
            )
        lo = float(train_mean - clamp_z * train_std)
        hi = float(train_mean + clamp_z * train_std)
        after_clamp = np.clip(before_clamp, lo, hi)
        n_clamped = int(np.sum((before_clamp < lo) | (before_clamp > hi)))
        meta = {
            "enabled": True,
            "clamp_source": "training_p05_p95",
            "clamp_low_percentile": FLUCTUATION_CLAMP_LOW_PCT,
            "clamp_high_percentile": FLUCTUATION_CLAMP_HIGH_PCT,
            "clamp_z": float(clamp_z),
            "clamp_low": _json_float(lo),
            "clamp_high": _json_float(hi),
            "n_points_clamped": n_clamped,
            "n_points": int(sm.size),
            "residual_applied_min": _json_float(float(res.min())) if res.size else None,
            "residual_applied_max": _json_float(float(res.max())) if res.size else None,
        }
    return after_clamp.astype(np.float32), meta


def save_deploy_forecast_plot(
    *,
    path: Path,
    target_column: str,
    input_raw: np.ndarray,
    pred_median: np.ndarray,
    pred_ridge: Optional[np.ndarray] = None,
    input_smoothed: Optional[np.ndarray] = None,
    pred_fluctuated: Optional[np.ndarray] = None,
    residual_template: Optional[np.ndarray] = None,
    output_q05: Optional[np.ndarray] = None,
    output_q95: Optional[np.ndarray] = None,
    train_mean: Optional[float] = None,
    train_std: Optional[float] = None,
    clamp_z: float = FLUCTUATION_CLAMP_P05_P95_Z,
) -> Path:
    """Interactive HTML: input + median + quantile band + Ridge (red line)."""
    try:
        import plotly.graph_objects as go
        from plotly.subplots import make_subplots
    except ImportError as exc:
        raise ImportError(
            "HTML plots require plotly. Install with: pip install plotly"
        ) from exc

    path = Path(path)
    if path.suffix.lower() != ".html":
        path = path.with_suffix(".html")
    path.parent.mkdir(parents=True, exist_ok=True)

    in_raw = np.asarray(input_raw, dtype=np.float64).reshape(-1)
    p_med = np.asarray(pred_median, dtype=np.float64).reshape(-1)
    p_ridge = (
        np.asarray(pred_ridge, dtype=np.float64).reshape(-1) if pred_ridge is not None else None
    )
    in_sm = (
        np.asarray(input_smoothed, dtype=np.float64).reshape(-1)
        if input_smoothed is not None
        else None
    )
    p_fl = (
        np.asarray(pred_fluctuated, dtype=np.float64).reshape(-1)
        if pred_fluctuated is not None
        else None
    )
    res = (
        np.asarray(residual_template, dtype=np.float64).reshape(-1)
        if residual_template is not None
        else None
    )

    n_in = int(in_raw.size)
    n_pred = int(p_med.size)
    x_in = np.arange(n_in, dtype=np.float64)
    x_fore = np.arange(n_in, n_in + n_pred, dtype=np.float64)
    boundary = float(n_in - 0.5)

    show_smoothed_input = (
        in_sm is not None
        and in_sm.size == in_raw.size
        and float(np.max(np.abs(in_sm - in_raw))) > 1e-9
    )
    show_residual_panel = (
        res is not None and res.size > 0 and float(np.std(res)) > 1e-12
    )
    show_legacy_fluctuated = (
        p_fl is not None
        and p_ridge is not None
        and float(np.max(np.abs(p_fl - p_ridge))) > 1e-9
    ) or (p_fl is not None and p_ridge is None)

    n_rows = 2 if show_residual_panel else 1
    fig = make_subplots(
        rows=n_rows,
        cols=1,
        shared_xaxes=False,
        row_heights=[0.72, 0.28] if n_rows == 2 else [1.0],
        vertical_spacing=0.12 if n_rows == 2 else 0.0,
        subplot_titles=(
            (
                f"{target_column} — deploy input + forecast "
                f"(median + Ridge variance-match)",
                "Legacy residual template (raw − smoothed)",
            )
            if n_rows == 2
            else (
                f"{target_column} — deploy input + forecast "
                f"(median + Ridge variance-match)",
            )
        ),
    )

    if output_q05 is not None and output_q95 is not None and n_pred:
        q05 = np.asarray(output_q05, dtype=np.float64).reshape(-1)[:n_pred]
        q95 = np.asarray(output_q95, dtype=np.float64).reshape(-1)[:n_pred]
        band_label = (
            f"~90% nominal band (q0.05–q0.95) "
            f"[{float(q05.min()):.4g}, {float(q95.max()):.4g}]"
        )
        fig.add_trace(
            go.Scatter(
                x=np.concatenate([x_fore, x_fore[::-1]]),
                y=np.concatenate([q95, q05[::-1]]),
                fill="toself",
                fillcolor="rgba(255, 165, 0, 0.22)",
                line=dict(width=0),
                name=band_label,
                hoverinfo="skip",
                showlegend=True,
            ),
            row=1,
            col=1,
        )
    elif train_mean is not None and train_std is not None:
        lo = float(train_mean - clamp_z * train_std)
        hi = float(train_mean + clamp_z * train_std)
        x_all = np.concatenate([x_in, x_fore]) if n_pred else x_in
        fig.add_trace(
            go.Scatter(
                x=np.concatenate([x_all, x_all[::-1]]),
                y=np.concatenate([np.full_like(x_all, hi), np.full_like(x_all, lo)[::-1]]),
                fill="toself",
                fillcolor="rgba(180,180,180,0.25)",
                line=dict(width=0),
                name=f"Training P5–P95 [{lo:.4g}, {hi:.4g}]",
                hoverinfo="skip",
                showlegend=True,
            ),
            row=1,
            col=1,
        )

    fig.add_vline(x=boundary, line_dash="dash", line_color="gray", row=1, col=1)
    fig.add_trace(
        go.Scatter(
            x=x_in,
            y=in_raw,
            mode="lines",
            name=f"{target_column} — input",
            line=dict(color="rgba(90, 90, 90, 0.95)", width=1.2),
        ),
        row=1,
        col=1,
    )
    if show_smoothed_input:
        fig.add_trace(
            go.Scatter(
                x=x_in,
                y=in_sm,
                mode="lines",
                name="Input smoothed",
                line=dict(color="#1f77b4", width=1.5),
            ),
            row=1,
            col=1,
        )
    fig.add_trace(
        go.Scatter(
            x=x_fore,
            y=p_med,
            mode="lines",
            name="Predicted (median)",
            line=dict(color="#ff7f0e", width=2.0, dash="dash"),
        ),
        row=1,
        col=1,
    )
    if p_ridge is not None:
        fig.add_trace(
            go.Scatter(
                x=x_fore,
                y=p_ridge,
                mode="lines",
                name="Ridge variance-match (scale capped)",
                line=dict(color="#d62728", width=2.2),
            ),
            row=1,
            col=1,
        )
    if show_legacy_fluctuated:
        fig.add_trace(
            go.Scatter(
                x=x_fore,
                y=p_fl,
                mode="lines",
                name="Forecast fluctuated (legacy)",
                line=dict(color="#9467bd", width=1.4, dash="dot"),
            ),
            row=1,
            col=1,
        )

    if show_residual_panel and res is not None:
        fig.add_hline(y=0.0, line_color="gray", line_width=1, row=2, col=1)
        fig.add_trace(
            go.Scatter(
                x=x_fore[: len(res)],
                y=res[:n_pred],
                mode="lines+markers",
                name="Memorized residual (raw − smoothed)",
                line=dict(color="#2ca02c", width=1.6),
                marker=dict(size=4),
            ),
            row=2,
            col=1,
        )
        fig.update_yaxes(title_text="residual", row=2, col=1)
        fig.update_xaxes(
            title_text="Step index (0 … input_len-1 = input | input_len … = forecast)",
            row=2,
            col=1,
        )
    else:
        fig.update_xaxes(
            title_text="Step index (0 … input_len-1 = input | input_len … = forecast)",
            row=1,
            col=1,
        )

    fig.update_yaxes(title_text=target_column, row=1, col=1)
    fig.update_layout(
        template="plotly_white",
        height=720 if n_rows == 2 else 560,
        width=max(900, min(1400, int(520 + 3.2 * (n_in + n_pred)))),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0),
        margin=dict(l=60, r=30, t=90, b=50),
        hovermode="x unified",
    )
    fig.write_html(str(path), include_plotlyjs=True, full_html=True)
    return path


def assess_training_range_column(
    values: np.ndarray,
    train_mean: float,
    train_std: float,
    *,
    z: float = TRAINING_RANGE_Z,
    coverage_percent: int = TRAINING_RANGE_COVERAGE_PCT,
) -> Dict[str, Any]:
    """Check whether input values fall within the central training band (mean ± z·std)."""
    vals = np.asarray(values, dtype=np.float64)
    lo = float(train_mean - z * train_std)
    hi = float(train_mean + z * train_std)
    in_range = (vals >= lo) & (vals <= hi)
    outside_idx = np.flatnonzero(~in_range).astype(int).tolist()
    return {
        "range_low": _json_float(lo),
        "range_high": _json_float(hi),
        "train_mean": _json_float(train_mean),
        "train_std": _json_float(train_std),
        "z_score": float(z),
        "coverage_percent": int(coverage_percent),
        "coverage_note": f"~{coverage_percent}% of training data if approximately normal",
        "n_points": int(vals.size),
        "n_outside_range": int((~in_range).sum()),
        "pct_inside_range": _json_float(100.0 * float(in_range.mean()) if vals.size else 100.0),
        "all_inside_range": bool(in_range.all()) if vals.size else True,
        "input_min": _json_float(vals.min()) if vals.size else None,
        "input_max": _json_float(vals.max()) if vals.size else None,
        "outside_row_indices": outside_idx[:20],
    }


def build_input_range_check(
    physical_input: np.ndarray,
    feature_columns: Sequence[str],
    feat_mean: np.ndarray,
    feat_std: np.ndarray,
    *,
    value_column: str,
) -> Dict[str, Any]:
    """Per-feature and overall central training-range check on the deploy input window."""
    per_feature: Dict[str, Any] = {}
    for j, col in enumerate(feature_columns):
        per_feature[col] = assess_training_range_column(
            physical_input[:, j],
            float(feat_mean[j]),
            float(feat_std[j]),
        )

    target_check = per_feature.get(value_column) or next(iter(per_feature.values()))
    all_inside = all(v["all_inside_range"] for v in per_feature.values())
    any_outside = not all_inside

    lines: List[str] = []
    if any_outside:
        lines.append(
            "Prediction might not be accurate: input value(s) outside training "
            f"{TRAINING_RANGE_COVERAGE_PCT}% range "
            f"(mean ± {TRAINING_RANGE_Z}σ)."
        )
        for col, chk in per_feature.items():
            if chk["all_inside_range"]:
                continue
            lines.append(
                f"  {col}: input [{chk['input_min']}, {chk['input_max']}] "
                f"vs training range [{chk['range_low']}, {chk['range_high']}] "
                f"({chk['n_outside_range']}/{chk['n_points']} points outside)"
            )

    return {
        "coverage_percent": TRAINING_RANGE_COVERAGE_PCT,
        "all_inside_range": all_inside,
        "accuracy_warning": "\n".join(lines) if lines else None,
        "primary_target_column": value_column,
        "target_column_check": target_check,
        "per_feature": per_feature,
    }


def print_input_range_warnings(range_check: Dict[str, Any], target_column: str) -> None:
    if range_check.get("all_inside_range"):
        chk = range_check["target_column_check"]
        pct = range_check.get("coverage_percent", TRAINING_RANGE_COVERAGE_PCT)
        print(
            f"Input range OK [{target_column}]: all {chk['n_points']} points within "
            f"training {pct}% range [{chk['range_low']}, {chk['range_high']}]"
        )
        return
    print(f"WARNING [{target_column}]:")
    print(range_check["accuracy_warning"])


def trim_deploy_to_input_rows(df: pd.DataFrame, input_len: int) -> pd.DataFrame:
    """Live deploy: use at most the last ``input_len`` rows (exactly 150 for default model)."""
    n = len(df)
    if n < input_len:
        raise ValueError(
            f"Deploy data has {n} rows; need at least {input_len} (model input_len). "
            f"Provide {input_len} recent rows per inference."
        )
    if n > input_len:
        df = df.iloc[-input_len:].copy()
    return df.reset_index(drop=True)


def predict_single_window(
    model: torch.nn.Module,
    feat_norm: np.ndarray,
    target_norm: np.ndarray,
    input_len: int,
    pred_len: int,
    device: torch.device,
    train_mean: float,
    train_std: float,
    forecast_quantiles: Optional[Sequence[float]],
) -> Tuple[np.ndarray, Optional[np.ndarray], float, int]:
    """One forward pass: last ``input_len`` rows in -> ``pred_len`` horizon out (deltas)."""
    row0 = 0
    x = feat_norm[row0 : row0 + input_len, :].astype(np.float32)
    x_t = torch.tensor(x.T[np.newaxis, ...], dtype=torch.float32, device=device)
    last_val = float(target_norm[row0 + input_len - 1])

    model.eval()
    with torch.no_grad():
        pred_delta = model(x_t).cpu().numpy()

    fq = forecast_quantiles
    if pred_delta.ndim == 3:
        if fq is None:
            raise ValueError("Model returned quantile output but forecast_quantiles is missing.")
        pred_abs = pred_delta + last_val
        pred_abs = pred_abs * train_std + train_mean
        mi = median_quantile_index(fq)
        return pred_abs[0, mi, :].astype(np.float32), pred_abs, last_val, row0

    pred_abs = np.asarray(pred_delta, dtype=np.float64).reshape(-1) + last_val
    pred_abs = (pred_abs * train_std + train_mean).astype(np.float32)
    return pred_abs, None, last_val, row0


def build_model(
    model_config: Dict[str, Any],
    settings: DeploySettings,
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


def run_inference(
    model_dir: Path,
    data_path: Path,
    *,
    output_json: Path,
    reference_train_csv: Optional[Path] = None,
    checkpoint_name: Optional[str] = None,
    device: Optional[str] = None,
    batch_size: int = 16,
    test_window_stride: Optional[int] = None,
    timestamp_column_excel: str = "immac.create_time",
    value_column: Optional[str] = None,
    target_smoothing_window: Optional[int] = None,
    save_plots: bool = False,
    plot_path: Optional[Path] = None,
    ridge_variance_match: bool = True,
    ridge_residual_lookback: int = DEFAULT_RIDGE_RESIDUAL_LOOKBACK,
    ridge_level_window: int = DEFAULT_RIDGE_LEVEL_WINDOW,
    ridge_alpha: float = DEFAULT_RIDGE_ALPHA,
    ridge_scale_max: float = DEFAULT_RIDGE_SCALE_MAX,
) -> Dict[str, Any]:
    dev = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    value_column = resolve_value_column_name(value_column)
    cfg, ckpt, ckpt_path, settings, model_config = load_model_bundle(
        model_dir, checkpoint_name, dev, value_column=value_column
    )
    settings.value_column = resolve_value_column_name(settings.value_column) or settings.value_column
    if target_smoothing_window is not None:
        settings.target_smoothing_window = max(1, int(target_smoothing_window))
    else:
        settings.target_smoothing_window = DEFAULT_TARGET_SMOOTHING_WINDOW
    if test_window_stride is not None:
        settings.test_window_stride = int(test_window_stride)

    train_mean = float(ckpt["train_mean"])
    train_std = float(ckpt["train_std"])

    df_full = load_deploy_frame(
        data_path,
        timestamp_column_excel=timestamp_column_excel,
    )
    n_rows_raw = len(df_full)
    deploy_full_target = (
        df_full[settings.value_column].to_numpy(dtype=np.float64)
        if settings.value_column in df_full.columns
        else np.asarray([])
    )
    df = trim_deploy_to_input_rows(df_full, settings.input_len)

    feat_mean, feat_std = compute_feature_norm(
        settings.feature_columns,
        settings.value_column,
        train_mean,
        train_std,
        reference_train_csv,
        cfg,
    )

    feat_norm, target_norm, target_raw, target_smoothed, timestamps, feature_cols_resolved = (
        preprocess_series(df, settings, train_mean, train_std, feat_mean, feat_std)
    )
    settings.feature_columns = list(feature_cols_resolved)
    input_dim = len(feature_cols_resolved)

    # Physical input as seen by the model (smoothed target when it is a feature column).
    physical_input = feat_norm.astype(np.float64) * feat_std + feat_mean

    input_range_check = build_input_range_check(
        physical_input,
        settings.feature_columns,
        feat_mean,
        feat_std,
        value_column=settings.value_column,
    )
    print_input_range_warnings(input_range_check, settings.value_column)

    fluctuation = extract_input_fluctuation_template(
        target_raw, target_smoothed, settings.pred_len
    )
    residual_template = fluctuation["residual_template"]
    print(
        f"Input fluctuation memorized [{settings.value_column}]: "
        f"residual mean={fluctuation['residual_mean']:.6g} "
        f"std={fluctuation['residual_std']:.6g} "
        f"(template last {fluctuation['template_len']} steps)"
    )

    # Live deploy: use last input_len rows as-is (no sliding windows / no gap filter).
    starts = np.array([0], dtype=np.int64)

    model = build_model(model_config, settings, input_dim, dev)
    model.load_state_dict(ckpt["model_state_dict"])

    fq = settings.forecast_quantiles
    pred_row, preds_q_row, _last_val, _row0 = predict_single_window(
        model,
        feat_norm,
        target_norm,
        settings.input_len,
        settings.pred_len,
        dev,
        train_mean,
        train_std,
        fq,
    )
    preds_median = pred_row.reshape(1, -1).astype(np.float32)
    targets_raw = None
    preds_q = (
        preds_q_row.reshape(1, len(fq), -1) if preds_q_row is not None and fq else None
    )

    if settings.pred_smoothing_window > 1:
        w = settings.pred_smoothing_window
        preds_median[0] = _smooth_horizon_1d(preds_median[0], w)
        if preds_q is not None:
            for qi in range(preds_q.shape[1]):
                preds_q[0, qi, :] = _smooth_horizon_1d(preds_q[0, qi, :], w)

    clamp_low: Optional[np.ndarray] = None
    clamp_high: Optional[np.ndarray] = None
    output_q05: Optional[np.ndarray] = None
    output_q95: Optional[np.ndarray] = None
    if preds_q is not None and fq is not None and len(fq) >= 2:
        low_i, high_i = quantile_band_indices(fq)
        clamp_low = preds_q[0, low_i, :].astype(np.float64)
        clamp_high = preds_q[0, high_i, :].astype(np.float64)
        output_q05 = clamp_low.copy()
        output_q95 = clamp_high.copy()

    # Legacy residual-replay path (kept for plots / optional field); JSON "predicted" is median.
    preds_fluctuated, fluctuation_meta = apply_input_fluctuations_to_forecast(
        preds_median[0],
        residual_template,
        clamp_low=clamp_low,
        clamp_high=clamp_high,
        train_mean=train_mean if clamp_low is None else None,
        train_std=train_std if clamp_low is None else None,
    )
    preds_fluctuated = preds_fluctuated.reshape(1, -1)

    fluctuation_report = {
        **{k: v for k, v in fluctuation.items() if k != "residual_template"},
        "residual_template": residual_template.astype(float).tolist(),
        "apply": fluctuation_meta,
        "predicted_median_min": _json_float(float(preds_median.min())),
        "predicted_median_max": _json_float(float(preds_median.max())),
        "predicted_fluctuated_min": _json_float(float(preds_fluctuated.min())),
        "predicted_fluctuated_max": _json_float(float(preds_fluctuated.max())),
    }

    ridge_preds = None
    ridge_report: Optional[Dict[str, Any]] = None
    if ridge_variance_match:
        ridge_train, ridge_src = load_ridge_train_series(
            settings.value_column,
            reference_train_csv=reference_train_csv,
            best_config=cfg,
            deploy_full_target=deploy_full_target,
            input_len=settings.input_len,
        )
        scale_max = None if float(ridge_scale_max) <= 0 else float(ridge_scale_max)
        if ridge_train is None:
            ridge_report = {
                "enabled": False,
                "error": (
                    "No long enough history to fit Ridge. Pass --reference-train-csv "
                    "with the target column (e.g. training history CSV)."
                ),
                "source": ridge_src,
            }
            print(f"WARNING: Ridge variance-match skipped: {ridge_report['error']}")
        else:
            ridge_hat, ridge_meta = forecast_ridge_variance_match(
                ridge_train,
                target_raw,
                pred_len=settings.pred_len,
                residual_lookback=int(ridge_residual_lookback),
                level_window=int(ridge_level_window),
                ridge_alpha=float(ridge_alpha),
                scale_max=scale_max,
            )
            ridge_report = {**ridge_meta, "source": ridge_src}
            if ridge_hat is None:
                print(f"WARNING: Ridge variance-match skipped: {ridge_meta.get('error')}")
            else:
                ridge_preds = ridge_hat.reshape(1, -1)
                vm = ridge_meta.get("variance_match") or {}
                print(
                    f"Ridge variance-match OK [{settings.value_column}]: "
                    f"source={ridge_src} windows={ridge_meta.get('n_train_windows')} "
                    f"scale={vm.get('scale')} capped={vm.get('scale_capped')}"
                )

    # predicted = transformer median (matches training orange line).
    preds_raw = preds_median

    forecasts = _build_forecast_records(
        preds_raw,
        targets_raw,
        preds_q,
        timestamps,
        starts,
        settings,
        fq,
        input_range_check=input_range_check,
        preds_smoothed=preds_median,
        preds_fluctuated=preds_fluctuated,
        fluctuation_report=fluctuation_report,
        ridge_preds=ridge_preds,
        ridge_report=ridge_report,
    )

    plot_paths: List[str] = []
    if save_plots:
        out_plot = plot_path
        if out_plot is None:
            out_plot = output_json.with_name(f"{output_json.stem}_plot.html")
        else:
            out_plot = Path(out_plot).expanduser().resolve()
            if out_plot.suffix.lower() != ".html":
                out_plot = out_plot.with_suffix(".html")
        # Prefer Ridge red-line in the plot when available.
        saved = save_deploy_forecast_plot(
            path=out_plot,
            target_column=settings.value_column,
            input_raw=target_raw,
            pred_median=preds_median[0],
            pred_ridge=(ridge_preds[0] if ridge_preds is not None else None),
            input_smoothed=target_smoothed,
            pred_fluctuated=preds_fluctuated[0],
            residual_template=residual_template,
            output_q05=output_q05,
            output_q95=output_q95,
            train_mean=train_mean if output_q05 is None else None,
            train_std=train_std if output_q05 is None else None,
        )
        plot_paths.append(str(saved))
        print(f"Plot saved: {saved}")

    metrics = None
    if targets_raw is not None and np.isfinite(targets_raw).any():
        metrics = {k: _json_float(v) for k, v in evaluate_metrics(targets_raw, preds_raw).items()}

    payload = {
        "deployment": {
            "generated_at": datetime.now(timezone.utc).isoformat(),
            "model_dir": str(model_dir.resolve()),
            "checkpoint": str(ckpt_path.resolve()),
            "model_type": model_config.get("model_type", "transformer"),
            "data_source": str(data_path.resolve()),
            "target_column": settings.value_column,
            "feature_columns": settings.feature_columns,
            "input_len": settings.input_len,
            "pred_len": settings.pred_len,
            "forecast_quantiles": settings.forecast_quantiles,
            "inference_mode": "single_window_last_input_len_rows",
            "rows_used": int(len(df)),
            "rows_in_file_before_trim": int(n_rows_raw),
            "preprocessing": {
                "target_smoothing_window": settings.target_smoothing_window,
                "target_smoothing_mode": "causal_trailing",
                "require_uniform_timestep": settings.require_uniform_timestep,
                "uniform_step_seconds": settings.uniform_step_seconds,
                "uniform_step_tolerance_seconds": settings.uniform_step_tolerance_seconds,
                "max_consecutive_timestamp_gap_seconds": settings.max_consecutive_timestamp_gap_seconds,
                "gap_filter_on_input": False,
                "pred_smoothing_window": settings.pred_smoothing_window,
            },
            "normalization": {
                "train_mean": train_mean,
                "train_std": train_std,
                "feature_mean": feat_mean.tolist(),
                "feature_std": feat_std.tolist(),
            },
            "input_range_check": input_range_check,
            "ridge_variance_match": ridge_report,
            "fluctuation_transfer": fluctuation_report,
            "plot_paths": plot_paths,
        },
        "summary": {
            "n_rows": int(len(df)),
            "n_rows_in_file_before_trim": int(n_rows_raw),
            "n_windows": 1,
            "metrics": metrics,
            "ridge_variance_match_enabled": bool(ridge_preds is not None),
            "input_all_inside_training_range": input_range_check["all_inside_range"],
            "training_range_coverage_percent": TRAINING_RANGE_COVERAGE_PCT,
            "accuracy_warning": input_range_check.get("accuracy_warning"),
            "fluctuation_points_clamped": fluctuation_meta["n_points_clamped"],
            "plot_paths": plot_paths,
        },
        "forecasts": forecasts,
    }

    output_json = output_json.expanduser().resolve()
    output_json.parent.mkdir(parents=True, exist_ok=True)
    with open(output_json, "w", encoding="utf-8") as fp:
        json.dump(payload, fp, indent=2)
    return payload


def _build_forecast_records(
    preds_raw: np.ndarray,
    targets_raw: np.ndarray,
    preds_q: Optional[np.ndarray],
    timestamps: pd.Series,
    starts: np.ndarray,
    settings: DeploySettings,
    forecast_quantiles: Optional[Sequence[float]],
    input_range_check: Optional[Dict[str, Any]] = None,
    preds_smoothed: Optional[np.ndarray] = None,
    preds_fluctuated: Optional[np.ndarray] = None,
    fluctuation_report: Optional[Dict[str, Any]] = None,
    ridge_preds: Optional[np.ndarray] = None,
    ridge_report: Optional[Dict[str, Any]] = None,
) -> List[Dict[str, Any]]:
    records: List[Dict[str, Any]] = []
    input_len = settings.input_len
    pred_len = settings.pred_len
    n_windows = preds_raw.shape[0]

    for wi in range(n_windows):
        row0 = int(starts[wi])
        context_end_row = row0 + input_len - 1
        origin_ts = str(timestamps.iloc[context_end_row])

        steps: List[Dict[str, Any]] = []
        for h in range(pred_len):
            step: Dict[str, Any] = {
                "step_ahead": h + 1,
                "predicted": _json_float(preds_raw[wi, h]),
            }
            if ridge_preds is not None:
                step["predicted_ridge_variance_match"] = _json_float(ridge_preds[wi, h])
            if preds_smoothed is not None:
                step["predicted_smoothed"] = _json_float(preds_smoothed[wi, h])
            if preds_fluctuated is not None:
                step["predicted_fluctuated"] = _json_float(preds_fluctuated[wi, h])
            if targets_raw is not None:
                step["actual"] = _json_float(targets_raw[wi, h])
            if preds_q is not None and forecast_quantiles is not None:
                for qi, qv in enumerate(forecast_quantiles):
                    step[_quantile_column_name(float(qv))] = _json_float(preds_q[wi, qi, h])
            steps.append(step)

        rec: Dict[str, Any] = {
            "window_index": wi,
            "input_start_row": row0,
            "forecast_origin_timestamp": origin_ts,
            "steps": steps,
        }
        if input_range_check is not None:
            rec["input_range_check"] = input_range_check
        if ridge_report is not None:
            rec["ridge_variance_match"] = ridge_report
        if fluctuation_report is not None:
            rec["fluctuation_transfer"] = fluctuation_report
        if forecast_quantiles and preds_q is not None:
            mi = median_quantile_index(forecast_quantiles)
            rec["predicted_median_quantile"] = float(forecast_quantiles[mi])
        records.append(rec)
    return records
