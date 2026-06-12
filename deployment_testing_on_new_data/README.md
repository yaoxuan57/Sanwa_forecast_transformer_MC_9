# Deployment testing on new data

Standalone package (like `deployment/`) for **backtesting** on a full historical file — not live 150-row inference.

## vs `deployment/` (live)

| | `deployment/` | `deployment_testing_on_new_data/` |
|--|----------------|-----------------------------------|
| Rows used | Last **150** only | **Full** file |
| Windows | **1** forward pass | **Many** gap-qualified windows |
| Ground truth | Optional | **Always** (actual vs predicted) |
| Timestamps on horizon | No | **Yes** (from data, for evaluation) |
| Plots | No | **Yes** (PNG per window + combined CSV) |

## What it does

1. Sort by `immac.create_time` → `TIMESTAMP`.
2. **Interval report**: gap stats + how many windows pass filters.
3. Build windows like training **test** eval:
   - Span = `input_len` (150) + `pred_len` (50) = **200 rows** per window.
   - Drop windows with any step gap **> 300 s**.
   - Stride **50** + contiguous chain filter.
4. Causal target smoothing window **150**.
5. Run model on **all** qualified windows.
6. Write **JSON** (`actual` + `predicted` + quantiles) and **plots**.

## Setup

```bash
cd deployment_testing_on_new_data
pip install -r requirements.txt
```

Copy `models/*.pth` and your test Excel into `data/` if not already present.

## Run

**One target:**

```bash
python run_test_one.py
python run_test_one.py --target switchover_position
```

**All targets:**

```bash
python run_test_all.py
```

**Full CLI:**

```bash
python deploy.py \
  --model-dir models/injection_time.pth \
  --data data/deployment_testing_golden_format.xlsx \
  --output-dir outputs/injection_time
```

## Outputs per target

```text
outputs/injection_time/
  forecasts.json
  metrics_summary.json         # pooled + macro-avg + training-aligned metrics
  window_metrics.csv           # one row per window (RMSE, MAE, composite, …)
  rolling_window_forecasts/
    all_windows_forecasts.csv
    plots/window_000000.png
    csv/window_000000.csv
```

Use `--plot-artifact-limit 30` to cap PNG count (full data still in `all_windows_forecasts.csv`).

Use `--no-plots` for JSON/metrics only.

## Metrics (aligned with training)

| Block | Meaning |
|-------|--------|
| `pooled` | All windows × horizon steps flattened |
| `macro_avg_per_window` | **Average** of per-window RMSE, MAE, MSE, MAPE, R², composite loss |
| `training_aligned` | `test_composite_loss`, `baseline_rmse`, horizon + phase composite losses |

Loss weights: point 0.7, diff 0.9, curvature 0.5, variance 0.2, tail 1.0 (same as sbatch).

## JSON highlights

- `testing.interval_report` — gap distribution, window counts at each filter stage.
- `summary.metrics` — see table above.
- `forecasts[].steps[]` — `timestamp`, `actual`, `predicted`, quantile columns.
