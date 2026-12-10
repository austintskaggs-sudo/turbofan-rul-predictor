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

## Transformer

```powershell
python -m turbofan.transformer --epochs 50
```

The Transformer encoder uses the LSTM's data steps: the same dropped sensors, a scaler fit on the training file only, a remaining-life cap of 125, 30-cycle windows, and the last window of each test engine. It holds out 20% of the training engines by engine id (seed 42) and stops early when validation RMSE does not improve for 10 epochs, then scores the test set once. Each cycle is projected to 64 numbers, added to a learned position embedding, and passed through 2 encoder layers with 4 attention heads and a feedforward width of 128. Dropout is 0.1. The 30 position vectors are averaged and mapped to one remaining-life estimate. The command prints test RMSE and the NASA score, and writes them to `results/transformer_metrics.json`. It uses a CUDA GPU when PyTorch can see one. Add `--save-model models/transformer.pt` to keep the best checkpoint for the advisor.

## Advisor

```powershell
python -m turbofan.advisor
```

The advisor loads `models/transformer.pt`. If that file is missing, it trains the Transformer for up to 50 epochs, saves the best checkpoint there, and then predicts the remaining life of every FD001 test engine. For each engine it records the predicted remaining life, the true remaining life, the error (predicted minus true), and an adjusted remaining life. Adjusted life subtracts the model's validation RMSE as a safety margin.

An adjusted life of 20 cycles or less is "remove now", 50 cycles or less is "schedule removal", and anything above 50 is "monitor". These thresholds are example values, not real maintenance limits.

For each engine it also lists the three sensors in the last 30 cycles that sit farthest from a healthy baseline. That baseline is the mean of the first 30 cycles of each training engine, after the training-set scaler, and the drift is reported in standard deviations. The command writes `results/advisor_report.json` and `results/engine_predictions.csv`, then prints how many engines fall into each action and the five largest late predictions.

## LLM explainer

The recommended path does not call an API. Export a prompt, let a coding agent write the reply, then import it.

```powershell
python -m turbofan.explainer --mode export
```

Open `results/llm_prompt.md` in Antigravity, Grok Build, Claude Code, or a chat app. Ask it to write `results/llm_reply.json` using only the values in that file.

```powershell
python -m turbofan.explainer --mode import
```

That writes `results/advisor_explanations.md` and `results/advisor_explanations.json`. By default the notes cover engines marked "remove now" or "schedule removal", plus a short fleet summary. Add `--all` to include every engine. `--mode none` skips the language model and fills the same files from a template.

The model does not type remaining-life numbers or sensor names. Its explanation uses placeholders such as `{engine_id}`, `{action}`, `{predicted_rul}`, `{adjusted_rul}`, `{margin}`, `{driver_1}`, and `{driver_1_drift}` through `{driver_3_drift}`. The program fills those in and rounds them to one decimal, then adds the line that the thresholds are example values. The prompt leaves out true remaining life and the raw error, since a planner at decision time would not have them.

`--mode api` is optional. It calls Gemini through the `google-genai` package, reads the key from `GEMINI_API_KEY`, and uses `gemini-4-neon` unless you pass `--model`. A run costs a small amount. The key stays in the environment and is not written to disk or into the log. The API prompt does not tell the model to write a file; it returns the JSON directly.

Every note goes through a validator before it is saved. The validator rejects an action that differs from the advisor, an unknown placeholder, any digit in the raw explanation, a sensor name typed in any spelling or spacing, and more than three sentences. One bad note is replaced by the template and the reason is logged, and the other notes are kept. If the whole reply cannot be parsed, or the API response is empty, every note falls back to the template and the output files are still written. Each saved note says whether the wording came from the language model or the template.

## Results

| Model | Test RMSE (cycles) | NASA score | Where it ran |
| --- | ---: | ---: | --- |
| XGBoost baseline | 16.76 | 538.65 | Local CPU |
| LSTM | 15.48 | 548.01 | Colab T4 GPU (early stop at epoch 38, best epoch 28, validation RMSE 14.16) |
| Transformer | 14.00 | 290.74 | Colab T4 GPU (early stop at epoch 23, best epoch 13, validation RMSE 13.16) |

The LSTM has lower average error because it reads the 30-cycle sensor history in order. Its NASA score is slightly higher, which means a little more late prediction. GPU runs can vary slightly from run to run. The Transformer had the lowest error and about half the NASA score of the other models, which means fewer large late predictions in this run.

## Tests

```powershell
pytest
```

The preprocessing tests use small synthetic engines. The LSTM test trains for one epoch on six FD001 engines on the CPU. The Transformer test checks the output shape and trains for one epoch on tiny data. The advisor tests check the action thresholds, the safety margin, the sensor-driver ranking, and the report fields. The explainer tests use a template and a mocked Gemini client, and they never call the network.
