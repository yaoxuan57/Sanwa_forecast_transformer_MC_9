#!/usr/bin/env python3
"""Jitter / residual forecaster (level + predicted residuals).

Unlike Prophet (level-only) or residual *simulation*, this trains a model to
**predict** the residual path:

  residual_t = raw_t - local_level_t
  residual_forecast = f(last residual_lookback residuals)
  y_forecast = level_forecast + residual_forecast

Optional ``--residual-style scale`` (default): variance-match the residual
forecast so its std equals recent residual std (keeps jagged amplitude).

Honest limit: only the *autocorrelated* part of jitter is predictable.
White-noise jitter cannot be point-predicted; variance matching restores
amplitude but does not create true long-horizon skill.
"""

from __future__ import annotations

import argparse
import json
import math
import warnings
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.multioutput import MultiOutputRegressor

REPO_ROOT = Path(__file__).resolve().parent
DEFAULT_CSV = REPO_ROOT / "data" / "100T-9_History_Data_YX.csv"
DEFAULT_OUT_DIR = REPO_ROOT / "outputs" / "jitter"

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
    out = np.empty(len(series), dtype=np.float64)
    for i, val in enumerate(series.astype(str).str.strip()):
        m, s = val.split(":", 1)
        out[i] = float(m) * 60.0 + float(s)
    return out


def reconstruct_datetimes(create_time: pd.Series) -> pd.DatetimeIndex:
    clock = mmss_to_seconds(create_time)
    if clock.size == 0:
        return pd.DatetimeIndex([])
    elapsed = np.zeros_like(clock)
    for i in range(1, clock.size):
        gap = clock[i] - clock[i - 1]
        if gap < 0:
            gap += 3600.0
        elapsed[i] = elapsed[i - 1] + gap
    return pd.Timestamp("2000-01-01") + pd.to_timedelta(elapsed, unit="s")


def causal_trailing_mean(x: np.ndarray, window: int) -> np.ndarray:
    """Causal local level (no future leakage)."""
    x = np.asarray(x, dtype=np.float64).reshape(-1)
    w = max(1, int(window))
    out = np.empty_like(x)
    csum = np.cumsum(x, dtype=np.float64)
    for i in range(x.size):
        a = max(0, i - w + 1)
        total = csum[i] - (csum[a - 1] if a > 0 else 0.0)
        out[i] = total / float(i - a + 1)
    return out


def build_residual_xy(
    residuals: np.ndarray,
    lookback: int,
    horizon: int,
) -> Tuple[np.ndarray, np.ndarray]:
    """Sliding windows: last ``lookback`` residuals → next ``horizon`` residuals."""
    r = np.asarray(residuals, dtype=np.float64).reshape(-1)
    lb, h = int(lookback), int(horizon)
    n = r.size
    if n < lb + h:
        return np.zeros((0, lb)), np.zeros((0, h))
    xs, ys = [], []
    for i in range(lb, n - h + 1):
        xs.append(r[i - lb : i])
        ys.append(r[i : i + h])
    return np.asarray(xs, dtype=np.float64), np.asarray(ys, dtype=np.float64)


def residual_acf1(residuals: np.ndarray) -> float:
    r = np.asarray(residuals, dtype=np.float64).reshape(-1)
    if r.size < 3:
        return 0.0
    a = r[:-1]
    b = r[1:]
    if np.std(a) < 1e-12 or np.std(b) < 1e-12:
        return 0.0
    return float(np.corrcoef(a, b)[0, 1])


def fit_residual_model(
    residuals_train: np.ndarray,
    lookback: int,
    horizon: int,
    *,
    alpha: float = 1.0,
) -> Tuple[MultiOutputRegressor, Dict[str, Any]]:
    X, Y = build_residual_xy(residuals_train, lookback, horizon)
    if X.shape[0] < 20:
        raise ValueError(
            f"Need more residual history to train jitter model "
            f"(got {X.shape[0]} windows; need lookback+horizon+samples)."
        )
    model = MultiOutputRegressor(Ridge(alpha=float(alpha), random_state=0))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model.fit(X, Y)

    # In-sample 1-step style diagnostic on training windows.
    pred = model.predict(X)
    err = Y - pred
    meta = {
        "model_type": "ridge_multioutput_direct_residual",
        "n_train_windows": int(X.shape[0]),
        "lookback": int(lookback),
        "horizon": int(horizon),
        "ridge_alpha": float(alpha),
        "train_residual_mse": _json_float(float(np.mean(err**2))),
        "train_residual_mae": _json_float(float(np.mean(np.abs(err)))),
        "train_y_std": _json_float(float(np.std(Y))),
        "train_pred_std": _json_float(float(np.std(pred))),
    }
    return model, meta


def forecast_level(level_hist: np.ndarray, pred_len: int) -> np.ndarray:
    """Hold last local level constant over the horizon (level is slow)."""
    last = float(level_hist[-1]) if level_hist.size else 0.0
    return np.full(int(pred_len), last, dtype=np.float64)


def apply_residual_variance_match(
    resid_hat: np.ndarray,
    resid_ctx: np.ndarray,
    *,
    match_window: Optional[int] = None,
    scale_max: Optional[float] = 2.0,
    eps: float = 1e-12,
) -> Tuple[np.ndarray, Dict[str, Any]]:
    """Rescale Ridge residual forecast so its std matches recent residual std.

    Keeps the shape/sign pattern from Ridge, but prevents long-horizon damping
    from collapsing residual amplitude toward 0.

    ``scale_max`` caps the inflation factor (option 1) to avoid first-step spikes
    when Ridge residuals are too quiet vs history.
    """
    pred = np.asarray(resid_hat, dtype=np.float64).reshape(-1)
    ctx = np.asarray(resid_ctx, dtype=np.float64).reshape(-1)
    if match_window is None or match_window <= 0:
        match_window = int(pred.size)
    match_window = min(int(match_window), int(ctx.size)) if ctx.size else 0
    target_std = float(np.std(ctx[-match_window:])) if match_window else 0.0
    pred_std = float(np.std(pred)) if pred.size else 0.0
    scale_uncapped = 1.0
    scale_capped = False

    if pred.size == 0:
        scaled = pred.copy()
        scale = 1.0
        method = "variance_match_empty"
    elif pred_std < eps:
        if match_window == 0 or target_std < eps:
            scaled = np.zeros_like(pred)
            scale = 0.0
            method = "variance_match_degenerate_zero"
        else:
            template = ctx[-match_window:]
            reps = int(np.ceil(pred.size / template.size))
            tiled = np.tile(template, reps)[: pred.size]
            t_std = float(np.std(tiled))
            scale_uncapped = (target_std / t_std) if t_std >= eps else 1.0
            scale = float(scale_uncapped)
            if scale_max is not None and scale_max > 0 and scale > float(scale_max):
                scale = float(scale_max)
                scale_capped = True
            scaled = tiled * scale
            method = "variance_match_fallback_tile_recent"
    else:
        scale_uncapped = target_std / pred_std
        scale = float(scale_uncapped)
        if scale_max is not None and scale_max > 0 and scale > float(scale_max):
            scale = float(scale_max)
            scale_capped = True
        scaled = pred * scale
        method = "variance_match_scale_ridge"

    return scaled.astype(np.float64), {
        "enabled": True,
        "method": method,
        "target_std": _json_float(target_std),
        "pred_std_before": _json_float(pred_std),
        "pred_std_after": _json_float(float(np.std(scaled))) if scaled.size else None,
        "scale_uncapped": _json_float(float(scale_uncapped)),
        "scale": _json_float(float(scale)),
        "scale_max": _json_float(float(scale_max)) if scale_max is not None else None,
        "scale_capped": bool(scale_capped),
        "match_window": int(match_window),
    }


def run_one_target(
    series: np.ndarray,
    *,
    input_len: int,
    pred_len: int,
    residual_lookback: int,
    level_window: int,
    train_history: int,
    ridge_alpha: float,
    residual_style: str = "scale",
    variance_match_window: Optional[int] = None,
    scale_max: Optional[float] = 2.0,
) -> Dict[str, Any]:
    y = np.asarray(series, dtype=np.float64).reshape(-1)
    n = int(y.size)
    need = input_len + pred_len
    if n < need:
        raise ValueError(f"Need >= {need} points, got {n}")

    # Hold out last pred_len as optional actuals; inference context is prior input_len.
    ctx_end = n - pred_len
    ctx_start = ctx_end - input_len
    if ctx_start < residual_lookback + 50:
        raise ValueError("Not enough history before inference window for training.")

    y_ctx = y[ctx_start:ctx_end]
    y_future = y[ctx_end : ctx_end + pred_len]  # held-out actuals for metrics

    # Train residual model on history *before* inference context (no leakage).
    train_end = ctx_start
    train_start = max(0, train_end - int(train_history))
    y_train = y[train_start:train_end]
    level_train = causal_trailing_mean(y_train, level_window)
    resid_train = y_train - level_train

    model, model_meta = fit_residual_model(
        resid_train,
        residual_lookback,
        pred_len,
        alpha=ridge_alpha,
    )

    level_ctx = causal_trailing_mean(y_ctx, level_window)
    resid_ctx = y_ctx - level_ctx
    acf1 = residual_acf1(resid_ctx)

    x_inf = resid_ctx[-residual_lookback:].reshape(1, -1)
    resid_hat_raw = np.asarray(model.predict(x_inf), dtype=np.float64).reshape(-1)
    style = (residual_style or "mean").lower().strip()
    variance_match_meta: Dict[str, Any] = {"enabled": False, "method": "none"}
    if style in ("scale", "variance_match", "var_match"):
        resid_hat, variance_match_meta = apply_residual_variance_match(
            resid_hat_raw,
            resid_ctx,
            match_window=variance_match_window or pred_len,
            scale_max=scale_max,
        )
    else:
        resid_hat = resid_hat_raw

    level_hat = forecast_level(level_ctx, pred_len)
    y_hat = level_hat + resid_hat

    # Naive baselines for comparison on held-out window.
    persist = np.full(pred_len, float(y_ctx[-1]))
    level_only = level_hat.copy()
    metrics = {
        "held_out_points": int(pred_len),
        "acf1_context_residuals": _json_float(acf1),
        "residual_style": style,
        "variance_match": variance_match_meta,
        "predictability_note": (
            "acf1 near 0 ⇒ jitter mostly unpredictable; "
            "acf1 ≫ 0 ⇒ short-horizon residual structure exists. "
            "residual_style=scale rescales Ridge residuals to match recent residual std "
            "(keeps jagged amplitude; not MSE-optimal)."
        ),
        "mae_jitter_model": _json_float(float(np.mean(np.abs(y_future - y_hat)))),
        "mae_level_only": _json_float(float(np.mean(np.abs(y_future - level_only)))),
        "mae_persistence": _json_float(float(np.mean(np.abs(y_future - persist)))),
        "rmse_jitter_model": _json_float(float(np.sqrt(np.mean((y_future - y_hat) ** 2)))),
        "rmse_level_only": _json_float(float(np.sqrt(np.mean((y_future - level_only) ** 2)))),
        "residual_pred_std_before_scale": _json_float(float(np.std(resid_hat_raw))),
        "residual_pred_std": _json_float(float(np.std(resid_hat))),
        "residual_actual_std": _json_float(float(np.std(y_future - level_hat))),
        "context_residual_std": _json_float(float(np.std(resid_ctx))),
    }

    return {
        "model_meta": model_meta,
        "metrics": metrics,
        "residual_style": style,
        "history_raw": y_ctx.astype(float).tolist(),
        "history_level": level_ctx.astype(float).tolist(),
        "history_residual": resid_ctx.astype(float).tolist(),
        "level_forecast": level_hat.astype(float).tolist(),
        "residual_forecast_raw": resid_hat_raw.astype(float).tolist(),
        "residual_forecast": resid_hat.astype(float).tolist(),
        "y_forecast": y_hat.astype(float).tolist(),
        "y_actual_heldout": y_future.astype(float).tolist(),
        "train_rows": [int(train_start), int(train_end)],
        "context_rows": [int(ctx_start), int(ctx_end)],
        "heldout_rows": [int(ctx_end), int(ctx_end + pred_len)],
    }


def save_plot(
    path: Path,
    target: str,
    history_raw: Sequence[float],
    history_level: Sequence[float],
    level_forecast: Sequence[float],
    y_forecast: Sequence[float],
    residual_forecast: Sequence[float],
    y_actual: Optional[Sequence[float]] = None,
    metrics: Optional[Dict[str, Any]] = None,
) -> Path:
    import plotly.graph_objects as go
    from plotly.subplots import make_subplots

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    n_in = len(history_raw)
    n_pred = len(y_forecast)
    x_in = list(range(n_in))
    x_fore = list(range(n_in, n_in + n_pred))

    acf1 = (metrics or {}).get("acf1_context_residuals")
    style = (metrics or {}).get("residual_style", "mean")
    title = f"{target} — level + predicted residuals (jitter model)"
    if style in ("scale", "variance_match", "var_match"):
        title += " [variance match]"
    if acf1 is not None:
        title += f"  |  residual ACF1={acf1:.3f}"

    fig = make_subplots(
        rows=2,
        cols=1,
        row_heights=[0.7, 0.3],
        vertical_spacing=0.12,
        subplot_titles=(title, "Predicted residual (jitter) path"),
    )
    fig.add_vline(x=n_in - 0.5, line_dash="dash", line_color="gray", row=1, col=1)
    fig.add_trace(
        go.Scatter(x=x_in, y=list(history_raw), name="Input raw", line=dict(color="#1f77b4", width=1.3)),
        row=1,
        col=1,
    )
    fig.add_trace(
        go.Scatter(
            x=x_in,
            y=list(history_level),
            name="Local level (trailing mean)",
            line=dict(color="#17becf", width=1.6, dash="dot"),
        ),
        row=1,
        col=1,
    )
    fig.add_trace(
        go.Scatter(
            x=x_fore,
            y=list(level_forecast),
            name="Level forecast (flat)",
            line=dict(color="#ff7f0e", width=2, dash="dash"),
        ),
        row=1,
        col=1,
    )
    fig.add_trace(
        go.Scatter(
            x=x_fore,
            y=list(y_forecast),
            name="Level + predicted residual",
            line=dict(color="#d62728", width=2.2),
        ),
        row=1,
        col=1,
    )
    if y_actual is not None:
        fig.add_trace(
            go.Scatter(
                x=x_fore,
                y=list(y_actual),
                name="Actual (held-out)",
                line=dict(color="#2ca02c", width=1.6),
            ),
            row=1,
            col=1,
        )

    fig.add_hline(y=0.0, line_color="gray", line_width=1, row=2, col=1)
    resid_name = (
        "Predicted residual (variance-matched)"
        if style in ("scale", "variance_match", "var_match")
        else "Predicted residual"
    )
    fig.add_trace(
        go.Scatter(
            x=x_fore,
            y=list(residual_forecast),
            name=resid_name,
            mode="lines+markers",
            line=dict(color="#9467bd", width=1.6),
            marker=dict(size=4),
        ),
        row=2,
        col=1,
    )
    fig.update_yaxes(title_text=target, row=1, col=1)
    fig.update_yaxes(title_text="residual", row=2, col=1)
    fig.update_xaxes(title_text="Step index", row=2, col=1)
    fig.update_layout(
        template="plotly_white",
        height=720,
        width=max(900, min(1400, int(520 + 2.2 * (n_in + n_pred)))),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0),
        margin=dict(l=60, r=30, t=80, b=50),
        hovermode="x unified",
    )
    fig.write_html(str(path), include_plotlyjs=True, full_html=True)
    return path


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Forecast local level + predictable residual jitter.")
    p.add_argument("--data", "-d", type=Path, default=DEFAULT_CSV)
    p.add_argument("--out-dir", "-o", type=Path, default=DEFAULT_OUT_DIR)
    p.add_argument("--input-len", type=int, default=500)
    p.add_argument("--pred-len", type=int, default=50)
    p.add_argument("--residual-lookback", type=int, default=50, help="Residual history used as model input.")
    p.add_argument("--level-window", type=int, default=21, help="Causal trailing-mean window for level.")
    p.add_argument(
        "--train-history",
        type=int,
        default=20000,
        help="Max rows before inference window used to train residual model.",
    )
    p.add_argument("--ridge-alpha", type=float, default=1.0)
    p.add_argument(
        "--residual-style",
        choices=["mean", "scale"],
        default="scale",
        help=(
            "mean = raw Ridge residual forecast (damps); "
            "scale = variance-match to recent residual std (default)."
        ),
    )
    p.add_argument(
        "--variance-match-window",
        type=int,
        default=None,
        help="History window for target residual std (default: pred_len).",
    )
    p.add_argument(
        "--ridge-scale-max",
        type=float,
        default=2.0,
        help="Cap variance-match scale factor (default 2.0; <=0 disables cap).",
    )
    p.add_argument("--targets", "-t", nargs="+", default=None)
    p.add_argument("--plots", action="store_true")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    data_path = args.data.expanduser().resolve()
    out_dir = args.out_dir.expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    targets = list(args.targets) if args.targets else list(FEATURE_COLUMNS)
    unknown = [t for t in targets if t not in FEATURE_COLUMNS]
    if unknown:
        raise SystemExit(f"Unknown targets: {unknown}")

    print(f"Data: {data_path}")
    print(
        f"Jitter model: Ridge multi-output on residuals | "
        f"input={args.input_len}, horizon={args.pred_len}, "
        f"resid_lookback={args.residual_lookback}, level_window={args.level_window}, "
        f"residual_style={args.residual_style}"
    )

    df = pd.read_csv(data_path)
    if "create_time" not in df.columns:
        raise SystemExit("Missing create_time")
    df = df.copy()
    df["TIMESTAMP"] = reconstruct_datetimes(df["create_time"])

    summaries: List[Dict[str, Any]] = []
    for target in targets:
        print(f"\n=== {target} ===")
        result = run_one_target(
            df[target].to_numpy(dtype=np.float64),
            input_len=args.input_len,
            pred_len=args.pred_len,
            residual_lookback=args.residual_lookback,
            level_window=args.level_window,
            train_history=args.train_history,
            ridge_alpha=args.ridge_alpha,
            residual_style=args.residual_style,
            variance_match_window=args.variance_match_window,
            scale_max=(None if args.ridge_scale_max is not None and args.ridge_scale_max <= 0 else args.ridge_scale_max),
        )
        m = result["metrics"]
        vm = m.get("variance_match") or {}
        print(
            f"residual ACF1={m['acf1_context_residuals']:.3f} | "
            f"MAE jitter={m['mae_jitter_model']:.5g} "
            f"level-only={m['mae_level_only']:.5g} "
            f"persist={m['mae_persistence']:.5g}"
        )
        print(
            f"pred residual std before={m.get('residual_pred_std_before_scale')} "
            f"after={m['residual_pred_std']:.5g} "
            f"(context resid std={m['context_residual_std']:.5g}"
            + (f", scale={vm.get('scale')}" if vm.get("enabled") else "")
            + ")"
        )

        plot_path = None
        if args.plots:
            plot_path = save_plot(
                out_dir / f"{target}_jitter_plot.html",
                target,
                result["history_raw"],
                result["history_level"],
                result["level_forecast"],
                result["y_forecast"],
                result["residual_forecast"],
                y_actual=result["y_actual_heldout"],
                metrics=m,
            )
            print(f"Plot: {plot_path}")

        steps = []
        for h in range(args.pred_len):
            steps.append(
                {
                    "step_ahead": h + 1,
                    "level": _json_float(result["level_forecast"][h]),
                    "residual_predicted_raw": _json_float(result["residual_forecast_raw"][h]),
                    "residual_predicted": _json_float(result["residual_forecast"][h]),
                    "predicted": _json_float(result["y_forecast"][h]),
                    "actual": _json_float(result["y_actual_heldout"][h]),
                }
            )

        payload = {
            "generated_at": datetime.now(timezone.utc).isoformat(),
            "model": "level_plus_ridge_residual_jitter",
            "data_source": str(data_path),
            "target_column": target,
            "input_len": args.input_len,
            "pred_len": args.pred_len,
            "residual_lookback": args.residual_lookback,
            "level_window": args.level_window,
            "train_history": args.train_history,
            "residual_style": result.get("residual_style"),
            "model_meta": result["model_meta"],
            "metrics": m,
            "train_rows": result["train_rows"],
            "context_rows": result["context_rows"],
            "heldout_rows": result["heldout_rows"],
            "plot_path": str(plot_path) if plot_path else None,
            "forecasts": [{"window_index": 0, "steps": steps}],
            "note": (
                "Ridge predicts residual path; residual_style=scale rescales that path "
                "so std matches recent residual std (keeps amplitude; not MSE-optimal). "
                "If residual ACF1 is near 0, shape may be weak even after scaling."
            ),
        }
        out_json = out_dir / f"{target}_jitter_forecasts.json"
        with open(out_json, "w", encoding="utf-8") as fp:
            json.dump(payload, fp, indent=2)
        print(f"Wrote {out_json}")
        summaries.append(
            {
                "target": target,
                "acf1": m["acf1_context_residuals"],
                "residual_style": result.get("residual_style"),
                "mae_jitter": m["mae_jitter_model"],
                "mae_level_only": m["mae_level_only"],
                "residual_pred_std": m["residual_pred_std"],
                "scale": (m.get("variance_match") or {}).get("scale"),
                "json": str(out_json),
                "plot": str(plot_path) if plot_path else None,
            }
        )

    manifest = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "model": "level_plus_ridge_residual_jitter",
        "residual_style": args.residual_style,
        "data_source": str(data_path),
        "targets": summaries,
    }
    with open(out_dir / "jitter_manifest.json", "w", encoding="utf-8") as fp:
        json.dump(manifest, fp, indent=2)
    print(f"\nManifest: {out_dir / 'jitter_manifest.json'}")


if __name__ == "__main__":
    main()