"""Ridge residual forecast with variance matching (stitched red-line series)."""

from __future__ import annotations

import warnings
from typing import Any, Dict, Optional, Tuple

import numpy as np


def causal_trailing_mean_1d(x: np.ndarray, window: int) -> np.ndarray:
    x = np.asarray(x, dtype=np.float64).reshape(-1)
    w = max(1, int(window))
    out = np.empty_like(x)
    csum = np.cumsum(x, dtype=np.float64)
    for i in range(x.size):
        a = max(0, i - w + 1)
        total = csum[i] - (csum[a - 1] if a > 0 else 0.0)
        out[i] = total / float(i - a + 1)
    return out


def ridge_variance_match_scale(
    resid_hat: np.ndarray,
    resid_ctx: np.ndarray,
    *,
    match_window: int,
    scale_max: Optional[float] = 2.0,
    eps: float = 1e-12,
) -> Tuple[np.ndarray, Dict[str, Any]]:
    """Scale Ridge residuals so std matches last ``match_window`` residual std."""
    pred = np.asarray(resid_hat, dtype=np.float64).reshape(-1)
    ctx = np.asarray(resid_ctx, dtype=np.float64).reshape(-1)
    mw = min(int(match_window), int(ctx.size)) if ctx.size else 0
    target_std = float(np.std(ctx[-mw:])) if mw else 0.0
    pred_std = float(np.std(pred)) if pred.size else 0.0
    scale_uncapped = 1.0
    scale_capped = False

    if pred.size == 0:
        return pred, {
            "target_std": target_std,
            "pred_std_before": pred_std,
            "scale": 1.0,
            "scale_uncapped": 1.0,
            "scale_capped": False,
            "match_window": int(mw),
        }
    if pred_std < eps:
        if mw == 0 or target_std < eps:
            scaled = np.zeros_like(pred)
            scale = 0.0
            scale_uncapped = 0.0
        else:
            template = ctx[-mw:]
            reps = int(np.ceil(pred.size / template.size))
            tiled = np.tile(template, reps)[: pred.size]
            t_std = float(np.std(tiled))
            scale_uncapped = (target_std / t_std) if t_std >= eps else 1.0
            scale = float(scale_uncapped)
            if scale_max is not None and scale_max > 0 and scale > float(scale_max):
                scale = float(scale_max)
                scale_capped = True
            scaled = tiled * scale
    else:
        scale_uncapped = target_std / pred_std
        scale = float(scale_uncapped)
        if scale_max is not None and scale_max > 0 and scale > float(scale_max):
            scale = float(scale_max)
            scale_capped = True
        scaled = pred * scale

    return scaled, {
        "target_std": float(target_std),
        "pred_std_before": float(pred_std),
        "pred_std_after": float(np.std(scaled)) if scaled.size else None,
        "scale": float(scale),
        "scale_uncapped": float(scale_uncapped),
        "scale_capped": bool(scale_capped),
        "scale_max": float(scale_max) if scale_max is not None else None,
        "match_window": int(mw),
    }


def forecast_ridge_variance_match(
    train_series: np.ndarray,
    context_series: np.ndarray,
    *,
    pred_len: int,
    residual_lookback: int = 50,
    level_window: int = 21,
    ridge_alpha: float = 1.0,
    scale_max: Optional[float] = 2.0,
    max_train_windows: int = 8000,
    min_train_windows: int = 5,
) -> Tuple[Optional[np.ndarray], Dict[str, Any]]:
    """Fit Ridge on train residuals; forecast ``pred_len`` with variance matching.

    Works with short live histories: auto-shrinks lookback so the available
    train series (e.g. the 100-point input window, or a ~150-row deploy file)
    can still produce enough residual windows.

    Returns (y_hat shape (pred_len,), meta). y_hat is None if Ridge cannot be fit.
    """
    try:
        from sklearn.linear_model import Ridge
        from sklearn.multioutput import MultiOutputRegressor
    except ImportError as exc:
        return None, {
            "enabled": False,
            "error": f"scikit-learn required for Ridge variance-match ({exc})",
        }

    y_tr = np.asarray(train_series, dtype=np.float64).reshape(-1)
    ctx = np.asarray(context_series, dtype=np.float64).reshape(-1)
    pl = int(pred_len)
    lw = int(max(1, level_window))
    requested_lb = int(max(1, residual_lookback))
    min_w = int(max(1, min_train_windows))

    n = int(y_tr.size)
    # Need at least 1 window: n >= lookback + pred_len with lookback>=1 => n >= pred_len + 1.
    if n < pl + 1:
        return None, {
            "enabled": False,
            "error": (
                f"Ridge train series too short ({n}); need >= {pl + 1} "
                f"(pred_len={pl}). Pass --reference-train-csv or more live rows."
            ),
        }

    # Prefer requested lookback, but shrink so we can build >= min_w windows when possible.
    # n_windows = n - pl - lb + 1  =>  lb <= n - pl - min_w + 1
    max_lb_for_min_w = n - pl - min_w + 1
    max_lb_for_one = n - pl  # at least 1 window
    if max_lb_for_one < 1:
        return None, {
            "enabled": False,
            "error": (
                f"Ridge train series too short ({n}); need >= {pl + 1} "
                f"(lookback>=1, pred_len={pl})."
            ),
        }
    if max_lb_for_min_w >= 1:
        lb = min(requested_lb, max_lb_for_min_w, ctx.size)
    else:
        lb = min(requested_lb, max_lb_for_one, ctx.size)
    lb = int(max(1, lb))

    level_tr = causal_trailing_mean_1d(y_tr, lw)
    resid_tr = y_tr - level_tr

    xs, ys = [], []
    for i in range(lb, n - pl + 1):
        xs.append(resid_tr[i - lb : i])
        ys.append(resid_tr[i : i + pl])
    X = np.asarray(xs, dtype=np.float64)
    Y = np.asarray(ys, dtype=np.float64)
    if X.shape[0] > max_train_windows:
        idx = np.linspace(0, X.shape[0] - 1, max_train_windows).astype(int)
        X, Y = X[idx], Y[idx]
    if X.shape[0] < 1:
        return None, {
            "enabled": False,
            "error": f"Not enough residual windows to fit Ridge ({X.shape[0]}).",
        }

    model = MultiOutputRegressor(Ridge(alpha=float(ridge_alpha), random_state=0))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model.fit(X, Y)

    level_ctx = causal_trailing_mean_1d(ctx, lw)
    resid_ctx = ctx - level_ctx
    if resid_ctx.size < lb:
        # Shrink inference lookback to available context if needed.
        lb_inf = int(resid_ctx.size)
        if lb_inf < 1:
            return None, {"enabled": False, "error": "Empty residual context."}
        # Re-fit is avoided; pad by repeating earliest residual features if lookback mismatch.
        # Safer: truncate feature vector by refitting is expensive — instead re-fit with lb_inf
        # only when ctx shorter than training lb (shouldn't happen for normal deploy).
        return None, {
            "enabled": False,
            "error": f"Context ({resid_ctx.size}) shorter than residual lookback ({lb}).",
        }

    x_inf = resid_ctx[-lb:].reshape(1, -1)
    resid_hat = np.asarray(model.predict(x_inf), dtype=np.float64).reshape(-1)
    resid_scaled, vm = ridge_variance_match_scale(
        resid_hat, resid_ctx, match_window=pl, scale_max=scale_max
    )
    level_hat = np.full(pl, float(level_ctx[-1]), dtype=np.float64)
    y_hat = (level_hat + resid_scaled).astype(np.float64)

    meta = {
        "enabled": True,
        "n_train_windows": int(X.shape[0]),
        "residual_lookback": lb,
        "residual_lookback_requested": requested_lb,
        "lookback_auto_shrunk": bool(lb < requested_lb),
        "level_window": lw,
        "ridge_alpha": float(ridge_alpha),
        "variance_match": vm,
        "train_points": int(n),
        "context_points": int(ctx.size),
    }
    return y_hat, meta
