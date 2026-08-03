#!/usr/bin/env python3
"""Compare transformer forecast vs actual vs Ridge variance-matched residuals.

Matches the updated tuning defaults:
  - raw signals (no pre-smoothing)
  - input_len=100, pred_len=50

Usage (local quick demo):
  python compare_transformer_vs_ridge_variance.py --plots --epochs 30 \\
    -t barrel_center_temperature

After HPC training, point at a checkpoint:
  python compare_transformer_vs_ridge_variance.py --plots \\
    --checkpoint path/to/best.pth -t barrel_center_temperature
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import warnings
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

REPO_ROOT = Path(__file__).resolve().parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from forecast_sweep_common import (  # noqa: E402
    MultiStepDeltaDataset,
    median_quantile_index,
)
from run_jitter_forecast import (  # noqa: E402
    FEATURE_COLUMNS,
    apply_residual_variance_match,
    causal_trailing_mean,
    fit_residual_model,
    forecast_level,
)
from train_transformer_sweep import TransformerForecastDelta  # noqa: E402

DEFAULT_CSV = REPO_ROOT / "data" / "100T-9_History_Data_YX.csv"
DEFAULT_OUT_DIR = REPO_ROOT / "outputs" / "transformer_vs_ridge"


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


def load_raw_series(csv_path: Path, value_column: str) -> np.ndarray:
    df = pd.read_csv(csv_path, usecols=["create_time", value_column])
    if value_column not in df.columns:
        raise SystemExit(f"Missing {value_column}.")
    # Keep file order (shot order). create_time is MM:SS wrap; chronology ≈ row order.
    return df[value_column].to_numpy(dtype=np.float64)


def chrono_split_indices(n: int, train_r: float, val_r: float) -> Tuple[slice, slice, slice]:
    n_train = int(np.floor(n * train_r))
    n_val = int(np.floor(n * val_r))
    n_test = n - n_train - n_val
    if min(n_train, n_val, n_test) < 1:
        raise SystemExit(f"Split empty: n={n}, train={n_train}, val={n_val}, test={n_test}")
    return (
        slice(0, n_train),
        slice(n_train, n_train + n_val),
        slice(n_train + n_val, n),
    )


def build_transformer(
    input_len: int,
    pred_len: int,
    *,
    d_model: int = 64,
    nhead: int = 4,
    num_layers: int = 2,
    dim_feedforward: int = 128,
    dropout: float = 0.1,
    n_quantiles: int = 1,
    device: torch.device,
) -> TransformerForecastDelta:
    return TransformerForecastDelta(
        seq_len=input_len,
        input_dim=1,
        pred_len=pred_len,
        d_model=d_model,
        nhead=nhead,
        num_layers=num_layers,
        dim_feedforward=dim_feedforward,
        dropout=dropout,
        n_quantiles=n_quantiles,
    ).to(device)


def train_transformer_quick(
    y_train: np.ndarray,
    y_val: np.ndarray,
    *,
    input_len: int,
    pred_len: int,
    epochs: int,
    device: torch.device,
    forecast_quantiles: Optional[Sequence[float]] = None,
    lr: float = 5e-4,
    train_stride: int = 10,
    max_train_windows: int = 4000,
) -> Tuple[torch.nn.Module, float, float, Dict[str, Any]]:
    """Train a small transformer on raw univariate series (no smoothing)."""
    train_mean = float(np.mean(y_train))
    train_std = float(np.std(y_train))
    if train_std < 1e-12:
        train_std = 1.0
    tr_norm = (y_train - train_mean) / train_std
    va_norm = (y_val - train_mean) / train_std

    feat_tr = tr_norm.reshape(-1, 1).astype(np.float32)
    feat_va = va_norm.reshape(-1, 1).astype(np.float32)

    n_tr = max(0, len(tr_norm) - input_len - pred_len + 1)
    n_va = max(0, len(va_norm) - input_len - pred_len + 1)
    starts_tr = np.arange(0, n_tr, max(1, int(train_stride)), dtype=np.int64)
    if starts_tr.size > max_train_windows:
        idx = np.linspace(0, starts_tr.size - 1, max_train_windows).astype(int)
        starts_tr = starts_tr[idx]
    starts_va = np.arange(0, n_va, max(1, int(train_stride) * 2), dtype=np.int64)
    if starts_va.size > 800:
        idx = np.linspace(0, starts_va.size - 1, 800).astype(int)
        starts_va = starts_va[idx]
    if starts_tr.size < 10 or starts_va.size < 2:
        raise SystemExit("Not enough windows to train/validate transformer.")
    print(f"  train windows={starts_tr.size} val windows={starts_va.size}", flush=True)

    train_ds = MultiStepDeltaDataset(feat_tr, tr_norm.astype(np.float32), input_len, pred_len, starts_tr)
    val_ds = MultiStepDeltaDataset(feat_va, va_norm.astype(np.float32), input_len, pred_len, starts_va)
    train_loader = DataLoader(train_ds, batch_size=64, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=128, shuffle=False)

    fq = list(forecast_quantiles) if forecast_quantiles else None
    n_q = len(fq) if fq else 1
    model = build_transformer(
        input_len,
        pred_len,
        n_quantiles=n_q,
        device=device,
    )
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    best_state = None
    best_val = float("inf")
    patience, bad = 8, 0

    for ep in range(1, epochs + 1):
        model.train()
        for xb, yb, _last in train_loader:
            xb = xb.to(device)
            yb = yb.to(device)
            opt.zero_grad(set_to_none=True)
            pred = model(xb)
            if pred.ndim == 3:
                # pinball on quantiles vs target repeated
                losses = []
                for qi, q in enumerate(fq):
                    err = yb - pred[:, qi, :]
                    losses.append(torch.maximum(q * err, (q - 1.0) * err).mean())
                loss = sum(losses) / len(losses)
            else:
                loss = torch.nn.functional.huber_loss(pred, yb, delta=1.0)
            loss.backward()
            opt.step()

        model.eval()
        vals = []
        with torch.no_grad():
            for xb, yb, _last in val_loader:
                xb = xb.to(device)
                yb = yb.to(device)
                pred = model(xb)
                if pred.ndim == 3:
                    mi = median_quantile_index(fq)
                    pred_m = pred[:, mi, :]
                else:
                    pred_m = pred
                vals.append(torch.nn.functional.mse_loss(pred_m, yb).item())
        v = float(np.mean(vals)) if vals else float("inf")
        if v + 1e-6 < best_val:
            best_val = v
            best_state = {k: t.detach().cpu().clone() for k, t in model.state_dict().items()}
            bad = 0
        else:
            bad += 1
        if ep == 1 or ep % 5 == 0 or ep == epochs:
            print(f"  epoch {ep}/{epochs} val_mse_norm={v:.6g} best={best_val:.6g}", flush=True)
        if bad >= patience:
            print(f"  early stop at epoch {ep}", flush=True)
            break

    if best_state is not None:
        model.load_state_dict(best_state)
    meta = {
        "trained_locally": True,
        "epochs_ran": int(ep),
        "best_val_mse_norm": _json_float(best_val),
        "forecast_quantiles": fq,
        "note": "Quick local train for comparison only; use HPC sbatch for full tuning.",
    }
    return model, train_mean, train_std, meta


def load_transformer_checkpoint(
    ckpt_path: Path,
    device: torch.device,
) -> Tuple[torch.nn.Module, float, float, int, int, Optional[List[float]], Dict[str, Any]]:
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    mc = ckpt.get("model_config") or {}
    input_len = int(ckpt.get("input_len") or mc.get("input_len"))
    pred_len = int(ckpt.get("pred_len") or mc.get("pred_len"))
    fq = mc.get("forecast_quantiles")
    if fq is not None:
        fq = [float(x) for x in fq]
    n_q = len(fq) if fq else int(mc.get("n_quantiles") or 1)
    model = build_transformer(
        input_len,
        pred_len,
        d_model=int(mc.get("d_model", 64)),
        nhead=int(mc.get("nhead", 4)),
        num_layers=int(mc.get("num_layers", 2)),
        dim_feedforward=int(mc.get("dim_feedforward", 128)),
        dropout=float(mc.get("dropout", 0.1)),
        n_quantiles=n_q,
        device=device,
    )
    model.load_state_dict(ckpt["model_state_dict"])
    train_mean = float(ckpt["train_mean"])
    train_std = float(ckpt["train_std"])
    meta = {
        "trained_locally": False,
        "checkpoint": str(ckpt_path),
        "forecast_quantiles": fq,
    }
    return model, train_mean, train_std, input_len, pred_len, fq, meta


@torch.no_grad()
def predict_one_window(
    model: torch.nn.Module,
    y_ctx: np.ndarray,
    *,
    train_mean: float,
    train_std: float,
    input_len: int,
    pred_len: int,
    device: torch.device,
    forecast_quantiles: Optional[Sequence[float]],
) -> np.ndarray:
    y_norm = (np.asarray(y_ctx, dtype=np.float64) - train_mean) / train_std
    x = y_norm[-input_len:].astype(np.float32).reshape(1, 1, input_len)  # (B, C, T)
    x_t = torch.tensor(x, device=device)
    last_val = float(y_norm[-1])
    pred = model(x_t).cpu().numpy()
    if pred.ndim == 3:
        fq = list(forecast_quantiles or [0.5])
        mi = median_quantile_index(fq)
        delta = pred[0, mi, :]
    else:
        delta = pred.reshape(-1)
    abs_norm = delta + last_val
    return (abs_norm * train_std + train_mean).astype(np.float64)


def ridge_variance_match_forecast(
    y_train: np.ndarray,
    y_ctx: np.ndarray,
    *,
    pred_len: int,
    residual_lookback: int,
    level_window: int,
    ridge_alpha: float,
    scale_max: Optional[float] = 2.0,
) -> Tuple[np.ndarray, np.ndarray, Dict[str, Any]]:
    level_train = causal_trailing_mean(y_train, level_window)
    resid_train = y_train - level_train
    model, model_meta = fit_residual_model(
        resid_train, residual_lookback, pred_len, alpha=ridge_alpha
    )
    level_ctx = causal_trailing_mean(y_ctx, level_window)
    resid_ctx = y_ctx - level_ctx
    x = resid_ctx[-residual_lookback:].reshape(1, -1)
    resid_raw = np.asarray(model.predict(x), dtype=np.float64).reshape(-1)
    resid_scaled, vm = apply_residual_variance_match(
        resid_raw,
        resid_ctx,
        match_window=pred_len,
        scale_max=scale_max,
    )
    level_hat = forecast_level(level_ctx, pred_len)
    y_hat = level_hat + resid_scaled
    meta = {
        **model_meta,
        "variance_match": vm,
        "residual_pred_std_before": _json_float(float(np.std(resid_raw))),
        "residual_pred_std_after": _json_float(float(np.std(resid_scaled))),
    }
    return y_hat, resid_scaled, meta


def save_compare_plot(
    path: Path,
    target: str,
    history_raw: Sequence[float],
    transformer_pred: Sequence[float],
    ridge_pred: Sequence[float],
    actual: Sequence[float],
    *,
    input_len: int,
    pred_len: int,
    scale_max: Optional[float] = 2.0,
) -> Path:
    import plotly.graph_objects as go

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    n_in = len(history_raw)
    x_in = list(range(n_in))
    x_fore = list(range(n_in, n_in + pred_len))

    fig = go.Figure()
    fig.add_vline(x=n_in - 0.5, line_dash="dash", line_color="gray")
    fig.add_trace(
        go.Scatter(
            x=x_in,
            y=list(history_raw),
            name="Input raw",
            line=dict(color="#1f77b4", width=1.4),
        )
    )
    fig.add_trace(
        go.Scatter(
            x=x_fore,
            y=list(actual),
            name="Actual",
            line=dict(color="#2ca02c", width=2.0),
        )
    )
    fig.add_trace(
        go.Scatter(
            x=x_fore,
            y=list(transformer_pred),
            name="Transformer (original / median)",
            line=dict(color="#ff7f0e", width=2.2, dash="dash"),
        )
    )
    fig.add_trace(
        go.Scatter(
            x=x_fore,
            y=list(ridge_pred),
            name="Ridge variance-match (scale capped)",
            line=dict(color="#d62728", width=2.2),
        )
    )
    cap_txt = f", scale_max={scale_max:g}" if scale_max is not None and scale_max > 0 else ", scale uncapped"
    fig.update_layout(
        title=(
            f"{target} — transformer vs actual vs Ridge variance-match "
            f"(raw, input={input_len}, pred={pred_len}{cap_txt})"
        ),
        template="plotly_white",
        height=560,
        width=max(900, min(1400, int(520 + 3.0 * (n_in + pred_len)))),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0),
        xaxis_title="Step index (0…input-1 = history | input… = forecast)",
        yaxis_title=target,
        hovermode="x unified",
    )
    fig.write_html(str(path), include_plotlyjs=True, full_html=True)
    return path


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Compare transformer vs actual vs Ridge variance-matched residuals."
    )
    p.add_argument("--data", "-d", type=Path, default=DEFAULT_CSV)
    p.add_argument("--out-dir", "-o", type=Path, default=DEFAULT_OUT_DIR)
    p.add_argument("--targets", "-t", nargs="+", default=["barrel_center_temperature"])
    p.add_argument("--input-len", type=int, default=100)
    p.add_argument("--pred-len", type=int, default=50)
    p.add_argument("--train-ratio", type=float, default=0.6)
    p.add_argument("--val-ratio", type=float, default=0.2)
    p.add_argument("--checkpoint", type=Path, default=None, help="Optional trained .pth")
    p.add_argument(
        "--epochs",
        type=int,
        default=30,
        help="Local quick-train epochs when --checkpoint is not set.",
    )
    p.add_argument("--device", default="cpu")
    p.add_argument("--residual-lookback", type=int, default=50)
    p.add_argument("--level-window", type=int, default=21)
    p.add_argument("--ridge-alpha", type=float, default=1.0)
    p.add_argument(
        "--ridge-scale-max",
        type=float,
        default=2.0,
        help="Cap variance-match scale (default 2.0; <=0 disables cap).",
    )
    p.add_argument(
        "--forecast-quantiles",
        nargs="+",
        type=float,
        default=[0.05, 0.5, 0.95],
        help="Used for local train / display median (default same as sbatch).",
    )
    p.add_argument("--plots", action="store_true")
    p.add_argument(
        "--no-quantiles",
        action="store_true",
        help="Train/predict point-only (no quantile heads).",
    )
    return p.parse_args()


def main() -> None:
    args = parse_args()
    out_dir = args.out_dir.expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device(args.device if torch.cuda.is_available() or args.device == "cpu" else "cpu")
    if args.device.startswith("cuda") and not torch.cuda.is_available():
        print("CUDA not available; using CPU.")
        device = torch.device("cpu")

    fq = None if args.no_quantiles else list(args.forecast_quantiles)
    print(
        f"Compare setup: raw signals | input={args.input_len} pred={args.pred_len} | "
        f"device={device} | residual_style=scale | ridge_scale_max={args.ridge_scale_max}",
        flush=True,
    )

    summaries: List[Dict[str, Any]] = []
    for target in args.targets:
        if target not in FEATURE_COLUMNS:
            raise SystemExit(f"Unknown target {target}. Choose from {FEATURE_COLUMNS}")
        print(f"\n=== {target} ===")
        y = load_raw_series(args.data.expanduser().resolve(), target)
        sl_tr, sl_va, sl_te = chrono_split_indices(len(y), args.train_ratio, args.val_ratio)
        y_tr, y_va, y_te = y[sl_tr], y[sl_va], y[sl_te]
        print(f"Split sizes: train={len(y_tr)} val={len(y_va)} test={len(y_te)}", flush=True)

        input_len, pred_len = args.input_len, args.pred_len
        if args.checkpoint is not None:
            model, train_mean, train_std, ck_il, ck_pl, fq_ck, tmeta = load_transformer_checkpoint(
                args.checkpoint.expanduser().resolve(), device
            )
            if ck_il != input_len or ck_pl != pred_len:
                print(
                    f"WARNING: checkpoint lens ({ck_il},{ck_pl}) != requested "
                    f"({input_len},{pred_len}); using checkpoint lens."
                )
                input_len, pred_len = ck_il, ck_pl
            if fq_ck is not None:
                fq = fq_ck
            print(f"Loaded checkpoint: {args.checkpoint}")
        else:
            print(f"Quick-training transformer locally ({args.epochs} epochs, no smoothing)...", flush=True)
            model, train_mean, train_std, tmeta = train_transformer_quick(
                y_tr,
                y_va,
                input_len=input_len,
                pred_len=pred_len,
                epochs=args.epochs,
                device=device,
                forecast_quantiles=fq,
            )
            ckpt_out = out_dir / f"{target}_quick_transformer.pth"
            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "train_mean": train_mean,
                    "train_std": train_std,
                    "input_len": input_len,
                    "pred_len": pred_len,
                    "model_config": {
                        "model_type": "transformer",
                        "input_len": input_len,
                        "pred_len": pred_len,
                        "d_model": 64,
                        "nhead": 4,
                        "num_layers": 2,
                        "dim_feedforward": 128,
                        "dropout": 0.1,
                        "forecast_quantiles": fq,
                        "n_quantiles": len(fq) if fq else 1,
                    },
                    "value_column": target,
                    "target_smoothing_window": 1,
                },
                ckpt_out,
            )
            print(f"Saved quick checkpoint: {ckpt_out}")
            tmeta["checkpoint"] = str(ckpt_out)

        need = input_len + pred_len
        if len(y_te) < need:
            raise SystemExit(f"Test split too short ({len(y_te)} < {need})")
        # Last test window (same idea as live deploy: most recent held-out window).
        ctx = y_te[-(need):-pred_len]
        actual = y_te[-pred_len:]
        assert len(ctx) == input_len

        model.eval()
        tf_pred = predict_one_window(
            model,
            ctx,
            train_mean=train_mean,
            train_std=train_std,
            input_len=input_len,
            pred_len=pred_len,
            device=device,
            forecast_quantiles=fq,
        )

        # Ridge trained on train split only (no leakage from test).
        ridge_pred, ridge_resid, ridge_meta = ridge_variance_match_forecast(
            y_tr,
            ctx,
            pred_len=pred_len,
            residual_lookback=min(args.residual_lookback, input_len),
            level_window=args.level_window,
            ridge_alpha=args.ridge_alpha,
            scale_max=(None if args.ridge_scale_max is not None and args.ridge_scale_max <= 0 else args.ridge_scale_max),
        )

        mae_tf = float(np.mean(np.abs(actual - tf_pred)))
        mae_ridge = float(np.mean(np.abs(actual - ridge_pred)))
        print(f"MAE transformer={mae_tf:.5g} | MAE ridge-variance={mae_ridge:.5g}", flush=True)
        vm = ridge_meta.get("variance_match") or {}
        print(
            f"Ridge residual std before={ridge_meta['residual_pred_std_before']} "
            f"after={ridge_meta['residual_pred_std_after']} "
            f"scale={vm.get('scale')} uncapped={vm.get('scale_uncapped')} "
            f"capped={vm.get('scale_capped')}",
            flush=True,
        )

        plot_path = None
        if args.plots:
            plot_path = save_compare_plot(
                out_dir / f"{target}_transformer_vs_ridge_plot.html",
                target,
                ctx.tolist(),
                tf_pred.tolist(),
                ridge_pred.tolist(),
                actual.tolist(),
                input_len=input_len,
                pred_len=pred_len,
                scale_max=(None if args.ridge_scale_max is not None and args.ridge_scale_max <= 0 else args.ridge_scale_max),
            )
            print(f"Plot: {plot_path}")

        steps = []
        for h in range(pred_len):
            steps.append(
                {
                    "step_ahead": h + 1,
                    "actual": _json_float(actual[h]),
                    "transformer": _json_float(tf_pred[h]),
                    "ridge_variance_match": _json_float(ridge_pred[h]),
                    "ridge_residual": _json_float(ridge_resid[h]),
                }
            )
        payload = {
            "generated_at": datetime.now(timezone.utc).isoformat(),
            "data_source": str(args.data.expanduser().resolve()),
            "target_column": target,
            "preprocessing": {"target_smoothing_window": 1, "raw_signals": True},
            "input_len": input_len,
            "pred_len": pred_len,
            "transformer": tmeta,
            "ridge": ridge_meta,
            "metrics": {
                "mae_transformer": _json_float(mae_tf),
                "mae_ridge_variance_match": _json_float(mae_ridge),
            },
            "plot_path": str(plot_path) if plot_path else None,
            "forecasts": [{"window_index": 0, "steps": steps}],
        }
        out_json = out_dir / f"{target}_transformer_vs_ridge.json"
        with open(out_json, "w", encoding="utf-8") as fp:
            json.dump(payload, fp, indent=2)
        print(f"Wrote {out_json}")
        summaries.append(
            {
                "target": target,
                "mae_transformer": mae_tf,
                "mae_ridge": mae_ridge,
                "plot": str(plot_path) if plot_path else None,
                "json": str(out_json),
            }
        )

    with open(out_dir / "compare_manifest.json", "w", encoding="utf-8") as fp:
        json.dump(
            {
                "generated_at": datetime.now(timezone.utc).isoformat(),
                "input_len": args.input_len,
                "pred_len": args.pred_len,
                "smoothing": False,
                "targets": summaries,
            },
            fp,
            indent=2,
        )


if __name__ == "__main__":
    main()
