# Turbofan RUL Predictor

Predict the remaining useful life of turbofan engines from NASA's C-MAPSS sensor data. This project trains an XGBoost baseline on the FD001 subset: 100 engines, one sea-level operating condition, and one fault mode (HPC degradation).

Each training engine is run until failure. Each test engine stops some time before failure. The model estimates how many cycles that test engine has left. Predictions are scored with RMSE and the asymmetric NASA PHM 2008 score, where predicting failure too late costs more than predicting it too early.

## Setup

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

## Data

```powershell
python -m turbofan.download
```

If `CMAPSSData.zip` is already in the project folder, the script extracts `train_FD001.txt`, `test_FD001.txt`, and `RUL_FD001.txt` into `data/`. Otherwise it downloads the legacy NASA archive, and uses the Zenodo copy if that link fails. A flat zip and a zip nested inside another zip both work. Data files and the zip stay out of git.

## Preprocessing

The training pipeline in `turbofan/preprocess.py`:

1. Drops sensors whose training values never change. On FD001 those are sensors 1, 5, 10, 16, 18, and 19.
2. Standardizes the remaining sensors with the training-set mean and standard deviation.
3. Labels every training cycle with cycles left until that engine's last cycle, capped at 125.
4. Builds sliding windows of 30 cycles. A window never crosses from one engine into the next.

## Baseline

```powershell
python -m turbofan.baseline
```

Each window is summarized as the last value, mean, and standard deviation of every kept sensor. XGBoost learns remaining life from those summaries. The printed RMSE uses one prediction per test engine: the final 30-cycle window, compared with `RUL_FD001.txt`. Predictions are clipped to the range 0–125.

## LSTM

```powershell
python -m turbofan.lstm --epochs 50
```

The LSTM reads each 30-cycle window as a sequence. It uses the same dropped sensors, training-set scaler, remaining-life cap of 125, and final-window test score as the baseline. Twenty percent of the training engines are held out for early stopping. The command prints test RMSE and the NASA score, and writes them to `results/lstm_metrics.json`. PyTorch is pinned to 2.15.0. The run uses a CUDA GPU when that build can see one, and the CPU otherwise.

## Results

| Model | Test RMSE (cycles) | NASA score | Where it ran |
| --- | ---: | ---: | --- |
| XGBoost baseline | 16.76 | 538.65 | Local CPU |
| LSTM | 15.48 | 548.01 | Colab T4 GPU (early stop at epoch 38, best epoch 28, validation RMSE 14.16) |

The LSTM has lower average error because it reads the 30-cycle sensor history in order. Its NASA score is slightly higher, which means a little more late prediction. GPU runs can vary slightly from run to run.

## Tests

```powershell
pytest
```

The preprocessing tests use small synthetic engines. The LSTM test trains for one epoch on six FD001 engines on the CPU.
