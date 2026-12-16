# Lab 10 – Deployment and MLOps: how to run

All commands run from the `lab10` folder (PowerShell on Windows).

## 0. Setup (once)

```powershell
pip install -r requirements.txt
```

1. Copy your final model from Lab 8 into `models/` and name it `final_model.onnx` or `final_model.pt`.
   - TorchScript `.pt`, a full pickled model, and ONNX files all load as they are.
   - If your file is only a `state_dict`, paste your model class into `src/model_def.py` and have `build_model()` return it.
2. Open `src/config.py`:
   - Set `LAB8_ACCURACY` to your Lab 8 accuracy, for example `"0.9134"`. The regression threshold is that number minus 0.02.
   - If your Lab 6 training used only `ToTensor()` with no `Normalize((0.2860,), (0.3530,))`, change `NORMALIZE` to `"0"`.
3. Make the fixed 1000-image test set and the drift reference by running `python scripts/make_fixtures.py`. It downloads Fashion-MNIST and saves `tests/fixtures/test_1000.npz` and `reference/reference_mean_pixel.npy`. **Commit both files**, because CI needs them.

## 1. Tests

```powershell
python -m pytest
```

## 2. Run the service

```powershell
uvicorn app:app --app-dir src --port 8000
```

Then open http://127.0.0.1:8000/docs to try `/health` and `/predict`.

## 3. Load test (keep the server running, use a second terminal)

```powershell
python scripts/run_loadtest.py
```

The table is saved to `results/loadtest.md` and `results/loadtest.csv`.

## 4. Drift demo

```powershell
python scripts/simulate_drift.py --fresh
python src/monitoring.py
```

The evidence is in `logs/monitor.log` (the `DRIFT ALERT` line), `logs/alerts.jsonl` and `logs/requests.jsonl`.

## 5. CI

The workflow file is `.github/workflows/lab10-ci.yml`, at the repo root. GitHub only reads workflows from there.

- **Passing run:** push and check the Actions tab.
- **Failing run:** set `LAB8_ACCURACY` to `"1.05"` in `config.py`, then commit and push. The regression test turns red. Change it back, then commit and push again, and the run is green. Take a screenshot of both runs.
