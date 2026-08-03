# Forecast deployment (standalone package)

Self-contained folder: send **only this `deployment/` directory** to run inference. No other repo files required.

## Folder layout

```text
deployment/
  deploy.py              # CLI entry point
  pipeline.py            # preprocess + infer + JSON
  requirements.txt       # pip install -r requirements.txt
  lib/                   # bundled model + preprocessing code
    forecast_sweep_common.py
    train_transformer_sweep.py
    train_dlinear_sweep.py
  models/*.pth           # trained checkpoints
  data/                  # your deploy Excel/CSV
  outputs/               # JSON written here
  run_deploy_one.py      # one target (default injection_time)
  run_deploy_all.py      # all models/*.pth
```

## Setup (colleague machine)

```bash
cd deployment
pip install -r requirements.txt
```

Needs Python 3.10+ and (optional) CUDA for GPU.

## Quick start

**One target** (default `injection_time`):

```bash
python run_deploy_one.py
```

Another channel:

```bash
python run_deploy_one.py --target switchover_position
```

**All targets** (every `models/*.pth`):

```bash
python run_deploy_all.py
```

Full CLI (`deploy.py`) if you need every flag:

```bash
python deploy.py --model-dir models/injection_time.pth -d data/deployment_inference_data.xlsx -o outputs/out.json
```

## Model files

Point `--model-dir` at:

- A single `.pth` (e.g. `models/injection_time.pth`), or  
- A folder containing one `.pth` (+ optional `best_config.json`)

Target column defaults to the checkpoint filename stem (`injection_time.pth` → `injection_time`).

## What it does

1. Loads checkpoint (`.pth` includes `model_config`, `train_mean`, `train_std`).
2. Loads deploy `.csv` or `.xlsx`.
3. Preprocesses for **live inference**:
   - Sort by timestamp (`immac.create_time` in Excel → `TIMESTAMP`).
   - Keep only the **last 150 rows** (model `input_len`; extra older rows are dropped).
   - Causal trailing MA on target with window **150** (default).
   - Memorize input **fluctuations** = raw − smoothed over those 150 rows (last 50 residuals kept as template).
4. **One** forward pass on **smoothed** input → **50** smoothed future steps (`pred_len`).
5. Re-apply the memorized residuals onto the **smoothed median** forecast, then **clamp per step** to the
   model’s own **q05–q95** prediction band (when the checkpoint uses quantile outputs). If the model has
   no quantiles, falls back to training **P5–P95** (`train_mean ± 1.645 × train_std`).
6. Writes JSON forecasts (`predicted` = fluctuated+clamped median; `predicted_smoothed` = model median).

## Data

| Input | Notes |
|--------|--------|
| `.csv` | Must have `TIMESTAMP`. |
| `.xlsx` | Sorted by `immac.create_time` (override with `--timestamp-column-excel`). |

## Output JSON

Each window has:

- `forecast_origin_timestamp` — last known time (end of input context)
- `steps[].step_ahead` — 1 … `pred_len` (no future calendar timestamps)
- `steps[].predicted` — fluctuated median (clamped to output q05–q95 per step)
- `steps[].predicted_smoothed` — model median before fluctuation
- `steps[].predicted_q_0p05` / `predicted_q_0p95` — model quantile envelope (bounds used for clamping)
- `fluctuation_transfer` — residual template + clamp stats

## Overrides

| Flag | Purpose |
|------|---------|
| `--value-column` | Override inferred target name |
| `--target-smoothing-window` | Default **150** (causal); `1` = off |
| `--plots` / `--no-plots` | Write / skip interactive HTML (default: off) |
| `--plot-path` | Custom HTML path (`run_deploy_one` / `deploy.py`) |
| `--device cpu` | Force CPU |

With `--plots`, each run writes `<target>_forecasts_plot.html` (Plotly) showing:
- input **raw** vs **smoothed**
- forecast **smoothed median** vs **fluctuated (clamped)** with grey **output q05–q95** band
- residual template (raw − smoothed) applied to the horizon

Requires `plotly` (`pip install plotly`).

`config.example.json` is a reference only (not read automatically).
