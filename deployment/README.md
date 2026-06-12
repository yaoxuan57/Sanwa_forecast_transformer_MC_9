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
   - Max gap check on those 150 input rows (default 300 s).
4. **One** forward pass → **50** future steps (`pred_len`); no sliding windows.
5. Writes JSON forecasts.

## Data

| Input | Notes |
|--------|--------|
| `.csv` | Must have `TIMESTAMP`. |
| `.xlsx` | Sorted by `immac.create_time` (override with `--timestamp-column-excel`). |

## Output JSON

Each window has:

- `forecast_origin_timestamp` — last known time (end of input context)
- `steps[].step_ahead` — 1 … `pred_len` (no future calendar timestamps)
- `predicted`, quantile columns; `actual` only if present in file (backtest)

## Overrides

| Flag | Purpose |
|------|---------|
| `--value-column` | Override inferred target name |
| `--target-smoothing-window` | Default 150; use `1` to disable |
| `--target-smoothing-window` | Default **150** (causal); `1` = off |
| `--device cpu` | Force CPU |

`config.example.json` is a reference only (not read automatically).
