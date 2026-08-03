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

# Matches run_transformer_tuning.sbatch defaults when best_config.json is not bundled.
DEFAULT_TARGET_SMOOTHING_WINDOW = 150
DEFAULT_MAX_GAP_SECONDS = 300.0
# Central training band: mean ± z·std ≈ 99% of data if roughly normal (P0.5–P99.5 → z≈2.576).
TRAINING_RANGE_COVERAGE_PCT = 99
TRAINING_RANGE_Z = 2.576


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
) -> Tuple[np.ndarray, np.ndarray, pd.Series, np.ndarray]:
    vc = settings.value_column
    if vc not in df.columns:
        raise ValueError(f"Target column {vc!r} not in data. Columns: {list(df.columns)}")

    feature_cols = resolve_feature_columns(df, settings)
    missing = [c for c in feature_cols if c not in df.columns]
    if missing:
        raise ValueError(f"Missing feature columns: {missing}")

    target = df[vc].to_numpy(dtype=np.float32)
    if settings.target_smoothing_window > 1:
        target = smooth_target_series_1d(target, settings.target_smoothing_window)

    features = df[feature_cols].to_numpy(dtype=np.float32)
    target_norm = (target - train_mean) / train_std
    feat_norm = (features - feat_mean) / feat_std
    return feat_norm, target_norm, df["TIMESTAMP"], np.asarray(feature_cols)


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

    df = load_deploy_frame(
        data_path,
        timestamp_column_excel=timestamp_column_excel,
    )
    n_rows_raw = len(df)
    df = trim_deploy_to_input_rows(df, settings.input_len)

    feat_mean, feat_std = compute_feature_norm(
        settings.feature_columns,
        settings.value_column,
        train_mean,
        train_std,
        reference_train_csv,
        cfg,
    )

    feat_norm, target_norm, timestamps, feature_cols_resolved = preprocess_series(
        df, settings, train_mean, train_std, feat_mean, feat_std
    )
    settings.feature_columns = list(feature_cols_resolved)
    input_dim = len(feature_cols_resolved)

    physical_input = feat_norm.astype(np.float64) * feat_std + feat_mean
    input_range_check = build_input_range_check(
        physical_input,
        settings.feature_columns,
        feat_mean,
        feat_std,
        value_column=settings.value_column,
    )
    print_input_range_warnings(input_range_check, settings.value_column)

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
    preds_raw = pred_row.reshape(1, -1)
    targets_raw = None
    preds_q = preds_q_row.reshape(1, len(fq), -1) if preds_q_row is not None and fq else None

    if settings.pred_smoothing_window > 1:
        w = settings.pred_smoothing_window
        w = w if w % 2 == 1 else w + 1
        kernel = np.ones(w, dtype=np.float64) / w
        pad = w // 2
        y = np.asarray(preds_raw[0], dtype=np.float64)
        y_pad = np.pad(y, (pad, pad), mode="edge")
        preds_raw[0] = np.convolve(y_pad, kernel, mode="valid").astype(np.float32)

    forecasts = _build_forecast_records(
        preds_raw,
        targets_raw,
        preds_q,
        timestamps,
        starts,
        settings,
        fq,
        input_range_check=input_range_check,
    )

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
        },
        "summary": {
            "n_rows": int(len(df)),
            "n_rows_in_file_before_trim": int(n_rows_raw),
            "n_windows": 1,
            "metrics": metrics,
            "input_all_inside_training_range": input_range_check["all_inside_range"],
            "training_range_coverage_percent": TRAINING_RANGE_COVERAGE_PCT,
            "accuracy_warning": input_range_check.get("accuracy_warning"),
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
        if forecast_quantiles and preds_q is not None:
            mi = median_quantile_index(forecast_quantiles)
            rec["predicted_median_quantile"] = float(forecast_quantiles[mi])
        records.append(rec)
    return records
