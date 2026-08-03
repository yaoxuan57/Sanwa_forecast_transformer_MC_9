#!/usr/bin/env python3
"""Prophet baseline forecast on golden-format history CSV.

Uses raw values only (no input / output smoothing).
Default: last 500 rows as history, forecast 50 steps ahead.

Residual post-process (not native Prophet):
  residual = input − Prophet in-sample fit
  --residual-mode arima_sim (recommended for jagged demos, default):
      fit ARIMA on residuals, then **simulate** a future residual path
      (keeps variance/jitter; not a copy of the last 50 steps)
  --residual-mode bootstrap:
      block-bootstrap historical residuals (random blocks, not last-50 copy)
  --residual-mode arima:
      ARIMA **mean** residual forecast (mild; decays toward 0)
  --residual-mode replay:
      paste last pred_len residuals onto yhat (exact copy — avoid for demos)
  --residual-mode none:
      native Prophet yhat only
"""

from __future__ import annotations

import argparse
import json
import math
import warnings
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parent
DEFAULT_CSV = REPO_ROOT / "data" / "100T-9_History_Data_YX.csv"
DEFAULT_OUT_DIR = REPO_ROOT / "outputs" / "prophet"

FEATURE_COLUMNS = [
    "injection_time",
    "switchover_position",
    "max_injection_pressure",
    "switchover_pressure",
    "end_of_packing_stroke",
    "plastification_time",
    "nozzle_temperature",
    "barrel_front_temperature",
    "barrel_center_temperature",
    "barrel_rear_temperature",
    "feeder_temperature",
]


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


def mmss_to_seconds(series: pd.Series) -> np.ndarray:
    """Parse golden ``create_time`` strings like ``41:52.0`` → seconds within the hour."""
    out = np.empty(len(series), dtype=np.float64)
    for i, val in enumerate(series.astype(str).str.strip()):
        m, s = val.split(":", 1)
        out[i] = float(m) * 60.0 + float(s)
    return out


def reconstruct_datetimes(
    create_time: pd.Series,
    *,
    start: Optional[pd.Timestamp] = None,
) -> pd.DatetimeIndex:
    """Rebuild monotonic timestamps from wrapping MM:SS.f create_time (hour rollover)."""
    clock = mmss_to_seconds(create_time)
    if clock.size == 0:
        return pd.DatetimeIndex([])
    elapsed = np.zeros_like(clock)
    for i in range(1, clock.size):
        gap = clock[i] - clock[i - 1]
        if gap < 0:
            gap += 3600.0
        elapsed[i] = elapsed[i - 1] + gap
    origin = pd.Timestamp(start or "2000-01-01 00:00:00")
    return origin + pd.to_timedelta(elapsed, unit="s")


def load_history(csv_path: Path) -> pd.DataFrame:
    df = pd.read_csv(csv_path)
    if "create_time" not in df.columns:
        raise SystemExit(f"Missing create_time in {csv_path}. Columns: {list(df.columns)}")
    missing = [c for c in FEATURE_COLUMNS if c not in df.columns]
    if missing:
        raise SystemExit(f"Missing feature columns: {missing}")
    df = df.copy()
    df["TIMESTAMP"] = reconstruct_datetimes(df["create_time"])
    # Keep file order (shot order); do not re-sort by wrapped clock alone.
    return df.reset_index(drop=True)


def median_step_seconds(timestamps: Sequence[pd.Timestamp]) -> float:
    ts = pd.DatetimeIndex(timestamps)
    if len(ts) < 2:
        return 60.0
    diffs = np.diff(ts.asi8) / 1e9
    diffs = diffs[np.isfinite(diffs) & (diffs > 0)]
    if diffs.size == 0:
        return 60.0
    return float(np.median(diffs))


def residual_template_from_history(
    y_raw: np.ndarray,
    y_fitted: np.ndarray,
    pred_len: int,
) -> Dict[str, Any]:
    """Memorize last ``pred_len`` residuals: raw − Prophet in-sample fit."""
    raw = np.asarray(y_raw, dtype=np.float64).reshape(-1)
    fitted = np.asarray(y_fitted, dtype=np.float64).reshape(-1)
    if raw.size != fitted.size:
        raise ValueError(f"raw/fitted length mismatch: {raw.size} vs {fitted.size}")
    residuals = raw - fitted
    n = int(residuals.size)
    pl = int(pred_len)
    if n == 0:
        template = np.zeros(pl, dtype=np.float64)
    elif n >= pl:
        template = residuals[-pl:].copy()
    else:
        reps = int(np.ceil(pl / max(n, 1)))
        template = np.tile(residuals, reps)[:pl].copy()
    return {
        "residual_template": template.astype(np.float64),
        "residual_mean": float(np.mean(residuals)) if n else 0.0,
        "residual_std": float(np.std(residuals)) if n else 0.0,
        "residual_min": float(np.min(residuals)) if n else 0.0,
        "residual_max": float(np.max(residuals)) if n else 0.0,
        "n_history_residuals": n,
        "template_len": pl,
        "source": "last_pred_len_raw_minus_prophet_insample_yhat",
    }


def apply_residual_overlay(
    yhat: np.ndarray,
    residual_template: np.ndarray,
) -> np.ndarray:
    """Add residual series onto Prophet yhat (post-process, not native Prophet)."""
    yh = np.asarray(yhat, dtype=np.float64).reshape(-1)
    res = np.asarray(residual_template, dtype=np.float64).reshape(-1)
    if res.size != yh.size:
        if res.size == 0:
            res = np.zeros_like(yh)
        else:
            reps = int(np.ceil(yh.size / res.size))
            res = np.tile(res, reps)[: yh.size]
    return (yh + res).astype(np.float64)


def forecast_residuals_arima(
    residuals: np.ndarray,
    pred_len: int,
    *,
    ar_order: int = 5,
    ma_order: int = 1,
    simulate: bool = False,
    random_seed: Optional[int] = 42,
) -> Dict[str, Any]:
    """Fit ARIMA(p,0,q) on Prophet residuals; mean-forecast or simulate a path."""
    from statsmodels.tsa.arima.model import ARIMA

    res = np.asarray(residuals, dtype=np.float64).reshape(-1)
    n = int(res.size)
    p = int(max(0, ar_order))
    q = int(max(0, ma_order))
    # Keep order feasible for short windows.
    max_pq = max(0, n // 5)
    p = min(p, max_pq)
    q = min(q, max_pq)
    if p == 0 and q == 0:
        if simulate and n > 0:
            rng = np.random.default_rng(random_seed)
            # White-noise path with historical residual scale (no ARMA dynamics).
            pred = rng.normal(0.0, float(np.std(res)), size=int(pred_len))
            method = "white_noise_simulate"
        else:
            pred = np.zeros(int(pred_len), dtype=np.float64)
            method = "arima_degenerate_zero"
        return {
            "residual_forecast": np.asarray(pred, dtype=np.float64),
            "order": (0, 0, 0),
            "aic": None,
            "bic": None,
            "sigma2": float(np.var(res)) if n else 0.0,
            "method": method,
            "params": {},
        }

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        fit = ARIMA(res, order=(p, 0, q), trend="n").fit()
        if simulate:
            # Stochastic path anchored at end of sample: keeps ARMA dynamics + noise.
            pred = np.asarray(
                fit.simulate(
                    nsimulations=int(pred_len),
                    anchor="end",
                    random_state=random_seed,
                ),
                dtype=np.float64,
            ).reshape(-1)
            method = f"arima_{p}_0_{q}_simulate"
        else:
            pred = np.asarray(fit.forecast(steps=int(pred_len)), dtype=np.float64).reshape(-1)
            method = f"arima_{p}_0_{q}_mean"

    params_dict: Dict[str, Any] = {}
    try:
        params_dict = {str(k): _json_float(float(v)) for k, v in dict(fit.params).items()}
    except Exception:
        try:
            names = list(getattr(fit, "param_names", []) or [])
            vals = np.asarray(fit.params, dtype=np.float64).reshape(-1)
            params_dict = {
                str(names[i] if i < len(names) else f"p{i}"): _json_float(float(vals[i]))
                for i in range(vals.size)
            }
        except Exception:
            params_dict = {}

    sigma2 = None
    if "sigma2" in params_dict:
        sigma2 = params_dict["sigma2"]
    elif hasattr(fit, "scale"):
        sigma2 = _json_float(float(fit.scale))
    else:
        sigma2 = _json_float(float(np.var(res))) if n else 0.0

    return {
        "residual_forecast": pred,
        "order": (p, 0, q),
        "aic": _json_float(float(fit.aic)) if hasattr(fit, "aic") else None,
        "bic": _json_float(float(fit.bic)) if hasattr(fit, "bic") else None,
        "sigma2": sigma2,
        "method": method,
        "params": params_dict,
        "simulate": bool(simulate),
        "random_seed": random_seed,
    }


def bootstrap_residual_path(
    residuals: np.ndarray,
    pred_len: int,
    *,
    block_size: int = 10,
    random_seed: Optional[int] = 42,
) -> Dict[str, Any]:
    """Block-bootstrap a residual path from history (not a copy of the last window)."""
    res = np.asarray(residuals, dtype=np.float64).reshape(-1)
    n = int(res.size)
    pl = int(pred_len)
    if n == 0:
        return {
            "residual_forecast": np.zeros(pl, dtype=np.float64),
            "block_size": int(block_size),
            "method": "bootstrap_empty",
            "random_seed": random_seed,
        }
    bs = int(max(1, min(block_size, n)))
    rng = np.random.default_rng(random_seed)
    chunks: List[float] = []
    # Prefer starts that are not exactly the final pred_len window when possible.
    max_start = n - bs
    while len(chunks) < pl:
        start = int(rng.integers(0, max_start + 1))
        chunks.extend(res[start : start + bs].tolist())
    pred = np.asarray(chunks[:pl], dtype=np.float64)
    return {
        "residual_forecast": pred,
        "block_size": bs,
        "method": f"block_bootstrap_bs{bs}",
        "random_seed": random_seed,
    }


def build_residual_postprocess(
    y_raw: np.ndarray,
    y_fitted: np.ndarray,
    yhat: np.ndarray,
    pred_len: int,
    *,
    residual_mode: str,
    ar_order: int,
    ma_order: int,
    bootstrap_block_size: int = 10,
    random_seed: Optional[int] = 42,
) -> Dict[str, Any]:
    """Build residual series to add onto Prophet yhat."""
    raw = np.asarray(y_raw, dtype=np.float64).reshape(-1)
    fitted = np.asarray(y_fitted, dtype=np.float64).reshape(-1)
    residuals = raw - fitted
    mode = (residual_mode or "none").lower().strip()

    base_stats = {
        "residual_mean": _json_float(float(np.mean(residuals))) if residuals.size else 0.0,
        "residual_std": _json_float(float(np.std(residuals))) if residuals.size else 0.0,
        "residual_min": _json_float(float(np.min(residuals))) if residuals.size else 0.0,
        "residual_max": _json_float(float(np.max(residuals))) if residuals.size else 0.0,
        "n_history_residuals": int(residuals.size),
        "history_residuals_tail": [
            _json_float(v) for v in residuals[-min(pred_len, residuals.size) :].tolist()
        ],
    }

    if mode in ("none", "off", "false", "0"):
        return {
            "enabled": False,
            "method": "none",
            "note": "Native Prophet yhat only; no residual post-process.",
            **base_stats,
        }

    if mode in ("replay", "overlay", "option1"):
        info = residual_template_from_history(raw, fitted, pred_len)
        residual_applied = np.asarray(info["residual_template"], dtype=np.float64)
        yhat_fluctuated = apply_residual_overlay(yhat, residual_applied)
        return {
            "enabled": True,
            "method": "replay_last_pred_len_residuals_onto_yhat",
            "note": (
                "Option 1 post-process: yhat_fluctuated = Prophet yhat + "
                "last pred_len (raw − in-sample Prophet yhat). Exact residual copy — "
                "easy for demos to spot as pasted history."
            ),
            **base_stats,
            "template_len": info["template_len"],
            "source": info["source"],
            "residual_applied": [_json_float(v) for v in residual_applied.tolist()],
            "yhat_fluctuated": yhat_fluctuated,
        }

    if mode in ("bootstrap", "block_bootstrap"):
        boot = bootstrap_residual_path(
            residuals,
            pred_len,
            block_size=bootstrap_block_size,
            random_seed=random_seed,
        )
        residual_applied = np.asarray(boot["residual_forecast"], dtype=np.float64)
        yhat_fluctuated = apply_residual_overlay(yhat, residual_applied)
        return {
            "enabled": True,
            "method": "prophet_plus_block_bootstrap_residuals",
            "note": (
                "Block-bootstrap residual path from historical residuals "
                "(random blocks; not a copy of the last pred_len window). "
                "yhat_fluctuated = Prophet yhat + bootstrapped residuals."
            ),
            **base_stats,
            "bootstrap_block_size": boot["block_size"],
            "bootstrap_method": boot["method"],
            "random_seed": boot["random_seed"],
            "residual_applied": [_json_float(v) for v in residual_applied.tolist()],
            "yhat_fluctuated": yhat_fluctuated,
        }

    if mode in ("arima_sim", "arima_simulate", "simulate"):
        arima = forecast_residuals_arima(
            residuals,
            pred_len,
            ar_order=ar_order,
            ma_order=ma_order,
            simulate=True,
            random_seed=random_seed,
        )
        residual_applied = np.asarray(arima["residual_forecast"], dtype=np.float64)
        yhat_fluctuated = apply_residual_overlay(yhat, residual_applied)
        return {
            "enabled": True,
            "method": "prophet_plus_arima_simulated_residuals",
            "note": (
                "Recommended for jagged demos: fit ARIMA(p,0,q) on residuals, then "
                "simulate a future residual path (ARMA dynamics + sampled noise). "
                "Keeps input-like variance without pasting the last 50 residual steps. "
                "Not native Prophet."
            ),
            **base_stats,
            "arima_order": list(arima["order"]),
            "arima_aic": arima["aic"],
            "arima_bic": arima["bic"],
            "arima_sigma2": arima["sigma2"],
            "arima_method": arima["method"],
            "arima_params": arima.get("params"),
            "random_seed": arima.get("random_seed"),
            "residual_applied": [_json_float(v) for v in residual_applied.tolist()],
            "yhat_fluctuated": yhat_fluctuated,
        }

    if mode in ("arima", "ar", "option2"):
        arima = forecast_residuals_arima(
            residuals,
            pred_len,
            ar_order=ar_order,
            ma_order=ma_order,
            simulate=False,
            random_seed=random_seed,
        )
        residual_applied = np.asarray(arima["residual_forecast"], dtype=np.float64)
        yhat_fluctuated = apply_residual_overlay(yhat, residual_applied)
        return {
            "enabled": True,
            "method": "prophet_plus_arima_residuals",
            "note": (
                "Option 2 post-process: ARIMA **mean** residual forecast "
                "(often mild / decays toward 0). Prefer arima_sim for jagged look."
            ),
            **base_stats,
            "arima_order": list(arima["order"]),
            "arima_aic": arima["aic"],
            "arima_bic": arima["bic"],
            "arima_sigma2": arima["sigma2"],
            "arima_method": arima["method"],
            "arima_params": arima.get("params"),
            "residual_applied": [_json_float(v) for v in residual_applied.tolist()],
            "yhat_fluctuated": yhat_fluctuated,
        }

    raise ValueError(
        f"Unknown residual_mode={residual_mode!r}. "
        "Use: none | replay | arima | arima_sim | bootstrap"
    )


def fit_prophet_forecast(
    history: pd.DataFrame,
    value_column: str,
    pred_len: int,
    step_seconds: float,
    *,
    residual_mode: str = "arima_sim",
    ar_order: int = 5,
    ma_order: int = 1,
    bootstrap_block_size: int = 10,
    random_seed: Optional[int] = 42,
) -> Dict[str, Any]:
    from prophet import Prophet

    train = history[["TIMESTAMP", value_column]].rename(
        columns={"TIMESTAMP": "ds", value_column: "y"}
    )
    train = train.dropna(subset=["y"]).reset_index(drop=True)
    if len(train) < 10:
        raise ValueError(f"{value_column}: need >=10 finite history points, got {len(train)}")

    # Prophet default: smooth trend (+ optional seasonality). No MA / no quantile loss.
    model = Prophet(
        daily_seasonality=False,
        weekly_seasonality=False,
        yearly_seasonality=False,
        seasonality_mode="additive",
        interval_width=0.80,
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model.fit(train)

    last_ds = pd.Timestamp(train["ds"].iloc[-1])
    future_ds = [last_ds + pd.Timedelta(seconds=step_seconds * (h + 1)) for h in range(pred_len)]
    future = pd.DataFrame({"ds": future_ds})
    future_all = pd.concat([train[["ds"]], future], ignore_index=True)
    forecast = model.predict(future_all)

    hist_fc = forecast.iloc[: len(train)].reset_index(drop=True)
    fut = forecast.iloc[-pred_len:].reset_index(drop=True)

    y_raw = train["y"].to_numpy(dtype=np.float64)
    y_fitted = hist_fc["yhat"].to_numpy(dtype=np.float64)
    yhat = fut["yhat"].to_numpy(dtype=np.float64)
    yhat_lower = fut["yhat_lower"].to_numpy(dtype=np.float64)
    yhat_upper = fut["yhat_upper"].to_numpy(dtype=np.float64)

    residual_info = build_residual_postprocess(
        y_raw,
        y_fitted,
        yhat,
        pred_len,
        residual_mode=residual_mode,
        ar_order=ar_order,
        ma_order=ma_order,
        bootstrap_block_size=bootstrap_block_size,
        random_seed=random_seed,
    )
    yhat_fluctuated = residual_info.get("yhat_fluctuated")
    residual_applied = residual_info.get("residual_applied")

    steps = []
    for h in range(pred_len):
        step: Dict[str, Any] = {
            "step_ahead": h + 1,
            "timestamp": str(fut.loc[h, "ds"]),
            "yhat": _json_float(yhat[h]),
            "yhat_lower": _json_float(yhat_lower[h]),
            "yhat_upper": _json_float(yhat_upper[h]),
        }
        if yhat_fluctuated is not None and residual_applied is not None:
            step["yhat_fluctuated"] = _json_float(float(yhat_fluctuated[h]))
            step["residual_applied"] = _json_float(float(residual_applied[h]))
        steps.append(step)

    # Drop ndarray before JSON packaging helpers use residual_info.
    residual_transfer = {
        k: v for k, v in residual_info.items() if k != "yhat_fluctuated"
    }

    out: Dict[str, Any] = {
        "model": "prophet",
        "n_history": int(len(train)),
        "step_seconds": float(step_seconds),
        "forecast_origin_timestamp": str(last_ds),
        "steps": steps,
        "history_ds": train["ds"].astype(str).tolist(),
        "history_y": [_json_float(v) for v in y_raw.tolist()],
        "history_yhat_fitted": [_json_float(v) for v in y_fitted.tolist()],
        "pred_ds": [str(x) for x in fut["ds"].tolist()],
        "pred_yhat": [_json_float(v) for v in yhat.tolist()],
        "pred_lower": [_json_float(v) for v in yhat_lower.tolist()],
        "pred_upper": [_json_float(v) for v in yhat_upper.tolist()],
        "residual_mode": residual_mode,
        "residual_transfer": residual_transfer,
    }
    if yhat_fluctuated is not None:
        out["pred_yhat_fluctuated"] = [_json_float(float(v)) for v in yhat_fluctuated.tolist()]
    return out


def save_plot(
    path: Path,
    value_column: str,
    history_y: Sequence[float],
    pred_yhat: Sequence[float],
    pred_lower: Sequence[float],
    pred_upper: Sequence[float],
    pred_yhat_fluctuated: Optional[Sequence[float]] = None,
    residual_applied: Optional[Sequence[float]] = None,
    residual_mode: str = "none",
) -> Path:
    import plotly.graph_objects as go
    from plotly.subplots import make_subplots

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    n_in = len(history_y)
    n_pred = len(pred_yhat)
    x_in = list(range(n_in))
    x_fore = list(range(n_in, n_in + n_pred))
    has_fluct = pred_yhat_fluctuated is not None
    mode = (residual_mode or "none").lower()
    if mode in ("arima_sim", "arima_simulate", "simulate"):
        residual_title = "Simulated ARIMA residual path (not last-50 copy)"
        fluct_name = "yhat + ARIMA simulate (jagged)"
        residual_name = "Simulated residual"
        main_title = f"{value_column} — Prophet + ARIMA residual simulation"
    elif mode in ("bootstrap", "block_bootstrap"):
        residual_title = "Block-bootstrap residual path"
        fluct_name = "yhat + bootstrap residuals"
        residual_name = "Bootstrapped residual"
        main_title = f"{value_column} — Prophet + residual bootstrap"
    elif mode in ("arima", "ar", "option2"):
        residual_title = "ARIMA mean residual forecast (mild)"
        fluct_name = "yhat + ARIMA mean residual"
        residual_name = "ARIMA mean residual"
        main_title = f"{value_column} — Prophet + ARIMA residuals"
    elif mode in ("replay", "overlay", "option1"):
        residual_title = "Replayed residual template (raw − Prophet fit)"
        fluct_name = "yhat + residual replay (option 1)"
        residual_name = "Replayed residual"
        main_title = f"{value_column} — Prophet + residual replay"
    else:
        residual_title = "Residuals"
        fluct_name = "yhat + residual"
        residual_name = "Residual"
        main_title = f"{value_column} — Prophet (input={n_in}, horizon={n_pred})"

    fig = make_subplots(
        rows=2 if has_fluct else 1,
        cols=1,
        shared_xaxes=False,
        row_heights=[0.72, 0.28] if has_fluct else [1.0],
        vertical_spacing=0.12 if has_fluct else 0.0,
        subplot_titles=(
            (main_title, residual_title)
            if has_fluct
            else (main_title,)
        ),
    )

    fig.add_trace(
        go.Scatter(
            x=x_fore + x_fore[::-1],
            y=list(pred_upper) + list(pred_lower)[::-1],
            fill="toself",
            fillcolor="rgba(180,180,180,0.25)",
            line=dict(width=0),
            name="Prophet uncertainty (yhat_lower–yhat_upper)",
            hoverinfo="skip",
        ),
        row=1,
        col=1,
    )
    fig.add_vline(x=n_in - 0.5, line_dash="dash", line_color="gray", row=1, col=1)
    fig.add_trace(
        go.Scatter(
            x=x_in,
            y=list(history_y),
            mode="lines",
            name="Input raw",
            line=dict(color="#1f77b4", width=1.4),
        ),
        row=1,
        col=1,
    )
    fig.add_trace(
        go.Scatter(
            x=x_fore,
            y=list(pred_yhat),
            mode="lines",
            name="Prophet yhat (trend)",
            line=dict(color="#ff7f0e", width=2, dash="dash"),
        ),
        row=1,
        col=1,
    )
    if has_fluct:
        fig.add_trace(
            go.Scatter(
                x=x_fore,
                y=list(pred_yhat_fluctuated),
                mode="lines",
                name=fluct_name,
                line=dict(color="#d62728", width=2.2),
            ),
            row=1,
            col=1,
        )
        res = list(residual_applied or [])
        fig.add_hline(y=0.0, line_color="gray", line_width=1, row=2, col=1)
        fig.add_trace(
            go.Scatter(
                x=x_fore[: len(res)],
                y=res[:n_pred],
                mode="lines+markers",
                name=residual_name,
                line=dict(color="#2ca02c", width=1.6),
                marker=dict(size=4),
            ),
            row=2,
            col=1,
        )
        fig.update_yaxes(title_text="residual", row=2, col=1)
        fig.update_xaxes(
            title_text="Step index (0…input-1 = history | input… = forecast)",
            row=2,
            col=1,
        )

    fig.update_yaxes(title_text=value_column, row=1, col=1)
    if not has_fluct:
        fig.update_xaxes(
            title_text="Step index (0…input-1 = history | input… = forecast)",
            row=1,
            col=1,
        )
    fig.update_layout(
        template="plotly_white",
        height=720 if has_fluct else 520,
        width=max(900, min(1400, int(520 + 2.2 * (n_in + n_pred)))),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0),
        margin=dict(l=60, r=30, t=80, b=50),
        hovermode="x unified",
    )
    fig.write_html(str(path), include_plotlyjs=True, full_html=True)
    return path


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Prophet forecast on golden history CSV (optional residual model)."
    )
    p.add_argument("--data", "-d", type=Path, default=DEFAULT_CSV)
    p.add_argument("--out-dir", "-o", type=Path, default=DEFAULT_OUT_DIR)
    p.add_argument("--input-len", type=int, default=500, help="History window size (raw points).")
    p.add_argument("--pred-len", type=int, default=50, help="Forecast horizon (points).")
    p.add_argument(
        "--targets",
        "-t",
        nargs="+",
        default=None,
        help="Target columns (default: all 11 golden features).",
    )
    p.add_argument("--plots", action="store_true", help="Write Plotly HTML per target.")
    p.add_argument("--no-plots", action="store_true", help="Skip plots (default).")
    p.add_argument(
        "--residual-mode",
        choices=["none", "replay", "arima", "arima_sim", "bootstrap"],
        default="arima_sim",
        help=(
            "Residual post-process: none | replay | arima (mild mean) | "
            "arima_sim (jagged simulate, default) | bootstrap."
        ),
    )
    p.add_argument(
        "--no-residual-overlay",
        action="store_true",
        help="Alias for --residual-mode none.",
    )
    p.add_argument("--ar-order", type=int, default=5, help="ARIMA AR order p (default 5).")
    p.add_argument("--ma-order", type=int, default=1, help="ARIMA MA order q (default 1).")
    p.add_argument(
        "--bootstrap-block-size",
        type=int,
        default=10,
        help="Block length for --residual-mode bootstrap (default 10).",
    )
    p.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for arima_sim / bootstrap (default 42).",
    )
    return p.parse_args()


def main() -> None:
    args = parse_args()
    data_path = args.data.expanduser().resolve()
    out_dir = args.out_dir.expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    save_plots = bool(args.plots) and not bool(args.no_plots)
    residual_mode = "none" if args.no_residual_overlay else str(args.residual_mode)

    targets = list(args.targets) if args.targets else list(FEATURE_COLUMNS)
    unknown = [t for t in targets if t not in FEATURE_COLUMNS]
    if unknown:
        raise SystemExit(f"Unknown targets: {unknown}. Choose from: {FEATURE_COLUMNS}")

    print(f"Data:  {data_path}")
    print(f"Out:   {out_dir}")
    print(
        f"Window: input_len={args.input_len}, pred_len={args.pred_len}, "
        f"smoothing=off, residual_mode={residual_mode}"
        + (
            f", ARIMA({args.ar_order},0,{args.ma_order}), seed={args.seed}"
            if residual_mode in ("arima", "arima_sim")
            else (
                f", block={args.bootstrap_block_size}, seed={args.seed}"
                if residual_mode == "bootstrap"
                else ""
            )
        )
    )
    print(f"Targets ({len(targets)}): {', '.join(targets)}")

    df = load_history(data_path)
    if len(df) < args.input_len:
        raise SystemExit(f"Need >= {args.input_len} rows, got {len(df)}")

    history = df.iloc[-args.input_len :].copy().reset_index(drop=True)
    step_s = median_step_seconds(history["TIMESTAMP"])
    print(f"Using last {len(history)} rows; median step ≈ {step_s:.3f}s")

    summaries: List[Dict[str, Any]] = []
    for target in targets:
        print(f"\n=== {target} ===")
        result = fit_prophet_forecast(
            history,
            target,
            args.pred_len,
            step_s,
            residual_mode=residual_mode,
            ar_order=args.ar_order,
            ma_order=args.ma_order,
            bootstrap_block_size=args.bootstrap_block_size,
            random_seed=args.seed,
        )
        rt = result.get("residual_transfer") or {}
        if rt.get("enabled"):
            if residual_mode in ("arima", "arima_sim"):
                print(
                    f"Residual model: {rt.get('arima_method')} order={rt.get('arima_order')} "
                    f"aic={rt.get('arima_aic')} hist_std={rt.get('residual_std')}"
                )
            elif residual_mode == "bootstrap":
                print(
                    f"Bootstrap residuals: {rt.get('bootstrap_method')} "
                    f"block={rt.get('bootstrap_block_size')} hist_std={rt.get('residual_std')}"
                )
            else:
                print(
                    f"Residual replay: mean={rt.get('residual_mean')} "
                    f"std={rt.get('residual_std')} "
                    f"(template last {rt.get('template_len')} steps)"
                )

        plot_path = None
        if save_plots:
            plot_path = save_plot(
                out_dir / f"{target}_prophet_plot.html",
                target,
                result["history_y"],
                result["pred_yhat"],
                result["pred_lower"],
                result["pred_upper"],
                pred_yhat_fluctuated=result.get("pred_yhat_fluctuated"),
                residual_applied=rt.get("residual_applied"),
                residual_mode=residual_mode,
            )
            print(f"Plot: {plot_path}")

        payload = {
            "generated_at": datetime.now(timezone.utc).isoformat(),
            "model": "prophet",
            "data_source": str(data_path),
            "target_column": target,
            "input_len": int(args.input_len),
            "pred_len": int(args.pred_len),
            "smoothing": {"input": False, "output": False},
            "residual_mode": residual_mode,
            "residual_transfer": rt,
            "step_seconds": result["step_seconds"],
            "forecast_origin_timestamp": result["forecast_origin_timestamp"],
            "n_history": result["n_history"],
            "plot_path": str(plot_path) if plot_path else None,
            "forecasts": [
                {
                    "window_index": 0,
                    "forecast_origin_timestamp": result["forecast_origin_timestamp"],
                    "steps": result["steps"],
                }
            ],
        }
        out_json = out_dir / f"{target}_prophet_forecasts.json"
        with open(out_json, "w", encoding="utf-8") as fp:
            json.dump(payload, fp, indent=2)
        print(f"Wrote {out_json}")

        series_for_range = result.get("pred_yhat_fluctuated") or result["pred_yhat"]
        summaries.append(
            {
                "target": target,
                "json": str(out_json),
                "plot": str(plot_path) if plot_path else None,
                "yhat_min": min(result["pred_yhat"]),
                "yhat_max": max(result["pred_yhat"]),
                "fluctuated_min": min(series_for_range),
                "fluctuated_max": max(series_for_range),
            }
        )

    manifest = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "data_source": str(data_path),
        "input_len": int(args.input_len),
        "pred_len": int(args.pred_len),
        "smoothing": {"input": False, "output": False},
        "residual_mode": residual_mode,
        "arima_order": (
            [args.ar_order, 0, args.ma_order]
            if residual_mode in ("arima", "arima_sim")
            else None
        ),
        "bootstrap_block_size": (
            args.bootstrap_block_size if residual_mode == "bootstrap" else None
        ),
        "seed": args.seed if residual_mode in ("arima_sim", "bootstrap") else None,
        "targets": summaries,
    }
    manifest_path = out_dir / "prophet_manifest.json"
    with open(manifest_path, "w", encoding="utf-8") as fp:
        json.dump(manifest, fp, indent=2)
    print(f"\nManifest: {manifest_path}")


if __name__ == "__main__":
    main()