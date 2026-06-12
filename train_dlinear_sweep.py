import argparse

import torch
import torch.nn as nn
import torch.nn.functional as F

from forecast_sweep_common import add_common_args, run_sweep


class _MovingAvg(nn.Module):
    def __init__(self, kernel_size: int, stride: int = 1):
        super().__init__()
        self.kernel_size = kernel_size
        self.avg = nn.AvgPool1d(kernel_size=kernel_size, stride=stride, padding=0)

    def forward(self, x):
        # x: (batch, seq_len, channels)
        front = x[:, :1, :].repeat(1, (self.kernel_size - 1) // 2, 1)
        end = x[:, -1:, :].repeat(1, (self.kernel_size - 1) // 2, 1)
        x = torch.cat([front, x, end], dim=1)
        x = self.avg(x.permute(0, 2, 1))
        return x.permute(0, 2, 1)


class _SeriesDecomp(nn.Module):
    def __init__(self, kernel_size: int):
        super().__init__()
        self.moving_avg = _MovingAvg(kernel_size, stride=1)

    def forward(self, x):
        moving_mean = self.moving_avg(x)
        return x - moving_mean, moving_mean


class _DLinearCore(nn.Module):
    """Decomposition-linear on (batch, seq_len, channels) -> (batch, pred_len, channels)."""

    def __init__(self, seq_len: int, pred_len: int, channels: int, kernel_size: int, individual: bool):
        super().__init__()
        self.seq_len = seq_len
        self.pred_len = pred_len
        self.channels = channels
        self.decomposition = _SeriesDecomp(kernel_size)
        self.individual = individual
        if individual:
            self.linear_seasonal = nn.ModuleList(
                [nn.Linear(seq_len, pred_len) for _ in range(channels)]
            )
            self.linear_trend = nn.ModuleList(
                [nn.Linear(seq_len, pred_len) for _ in range(channels)]
            )
        else:
            self.linear_seasonal = nn.Linear(seq_len, pred_len)
            self.linear_trend = nn.Linear(seq_len, pred_len)

    def forward(self, x):
        seasonal_init, trend_init = self.decomposition(x)
        seasonal_init = seasonal_init.permute(0, 2, 1)
        trend_init = trend_init.permute(0, 2, 1)
        if self.individual:
            seasonal_output = torch.zeros(
                seasonal_init.size(0),
                seasonal_init.size(1),
                self.pred_len,
                device=seasonal_init.device,
                dtype=seasonal_init.dtype,
            )
            trend_output = torch.zeros_like(seasonal_output)
            for i in range(self.channels):
                seasonal_output[:, i, :] = self.linear_seasonal[i](seasonal_init[:, i, :])
                trend_output[:, i, :] = self.linear_trend[i](trend_init[:, i, :])
        else:
            seasonal_output = self.linear_seasonal(seasonal_init)
            trend_output = self.linear_trend(trend_init)
        return (seasonal_output + trend_output).permute(0, 2, 1)


class DLinearForecastDelta(nn.Module):
    """DLinear with delta (univariate) forecast; optional quantile head."""

    def __init__(
        self,
        seq_len: int,
        input_dim: int = 1,
        pred_len: int = 12,
        kernel_size: int = 25,
        individual: bool = True,
        target_channel: int = 0,
        n_quantiles: int = 1,
        dropout: float = 0.0,
    ):
        super().__init__()
        self.pred_len = pred_len
        self.n_quantiles = int(n_quantiles)
        self.target_channel = int(target_channel)
        self.input_dim = int(input_dim)
        self.core = _DLinearCore(seq_len, pred_len, input_dim, kernel_size, individual)
        self.dropout = nn.Dropout(dropout) if dropout > 0 else nn.Identity()
        if self.n_quantiles > 1:
            hidden = max(32, input_dim * seq_len // 4)
            self.quantile_head = nn.Sequential(
                nn.Linear(input_dim * seq_len, hidden),
                nn.ReLU(),
                nn.Dropout(dropout),
                nn.Linear(hidden, pred_len * self.n_quantiles),
            )
        else:
            self.quantile_head = None

    def _last_target_value(self, x):
        # x: (batch, channels, seq_len)
        return x[:, self.target_channel, -1]

    def _point_delta(self, x):
        # x: (batch, channels, seq_len)
        x_seq = x.permute(0, 2, 1)
        pred_abs = self.core(x_seq)
        last = self._last_target_value(x)
        return pred_abs[:, :, self.target_channel] - last.unsqueeze(1)

    def forward(self, x):
        if self.n_quantiles <= 1:
            return self._point_delta(x)
        b = x.size(0)
        flat = x.reshape(b, -1)
        raw = self.quantile_head(self.dropout(flat))
        z = raw.view(b, self.n_quantiles, self.pred_len)
        z0 = z[:, 0, :]
        inc = F.softplus(z[:, 1:, :] - z[:, :-1, :])
        return torch.cat([z0.unsqueeze(1), z0.unsqueeze(1) + torch.cumsum(inc, dim=1)], dim=1)


def _target_channel_index(args) -> int:
    vc = args.value_column
    cols = getattr(args, "feature_columns_resolved", None) or []
    if vc in cols:
        return int(cols.index(vc))
    return 0


def make_model(input_len, pred_len, args, device):
    n_q = len(args.forecast_quantiles) if getattr(args, "forecast_quantiles", None) else 1
    individual = getattr(args, "individual", True)
    if getattr(args, "input_dim", 1) <= 1:
        individual = False
    return DLinearForecastDelta(
        seq_len=input_len,
        input_dim=getattr(args, "input_dim", 1),
        pred_len=pred_len,
        kernel_size=args.kernel_size,
        individual=individual,
        target_channel=_target_channel_index(args),
        n_quantiles=n_q,
        dropout=args.dropout,
    ).to(device)


def make_model_config(args, input_len, pred_len):
    fq = getattr(args, "forecast_quantiles", None)
    n_q = len(fq) if fq else 1
    individual = getattr(args, "individual", True)
    if getattr(args, "input_dim", 1) <= 1:
        individual = False
    return {
        "model_type": "dlinear",
        "input_len": input_len,
        "pred_len": pred_len,
        "input_dim": getattr(args, "input_dim", 1),
        "kernel_size": args.kernel_size,
        "individual": individual,
        "target_channel": _target_channel_index(args),
        "dropout": args.dropout,
        "n_quantiles": n_q,
        "forecast_quantiles": list(fq) if fq else None,
    }


def parse_args():
    parser = argparse.ArgumentParser(description="DLinear sweep for delta forecasting")
    add_common_args(
        parser,
        default_output_dir="outputs_dlinear_sweep",
        default_checkpoint_name="dlinear_delta_huber_date_split_best.pth",
    )
    parser.add_argument(
        "--kernel-size",
        type=int,
        default=25,
        help="Moving-average kernel for trend/seasonal decomposition (odd recommended).",
    )
    parser.add_argument(
        "--individual",
        dest="individual",
        action="store_true",
        help="Per-channel linear layers (default when input_dim>1).",
    )
    parser.add_argument(
        "--no-individual",
        dest="individual",
        action="store_false",
        help="Shared linear layers across channels.",
    )
    parser.set_defaults(individual=True)
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    if args.kernel_size % 2 == 0:
        args.kernel_size += 1
    run_sweep(args, model_factory=make_model, model_config_factory=make_model_config)
