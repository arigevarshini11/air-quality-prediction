# Air Quality Prediction — PM2.5 Regression

B.Tech major-project code for estimating PM2.5 from historical pollutant-feature observations in the India Air Quality dataset (Ahmedabad, 2015–2016).

## Current implementation

- `AirQuality.py`: chronological data preparation, common lookback windows, SVR / ELM / BiLSTM comparison, metrics, and plots.
- `air_quality_utils.py`: chronological splitting, training-only imputation and scaling, lookback-window construction, and standard regression metrics.
- `elm_model.py`: random-feature Extreme Learning Machine baseline with regularised least-squares output weights.
- `GAKELM.py`: compatibility note for the former module name.
- `tests/`: offline tests for preprocessing, sequence construction, metrics, and ELM behaviour.

**Algorithm clarification:** the earlier `GeneticELMRegressor` implementation did not implement a genetic-algorithm population, selection, crossover, or mutation loop. The current script uses a clearly named random-feature ELM baseline. It does not claim that a genetic algorithm is implemented. A genuine GA-optimised ELM would require a separate implementation and evaluation.

## Dataset

The dataset is not included in this repository. Obtain the India Air Quality dataset from its original publisher/source, verify the applicable licence/terms, and place the training CSV here:

```text
Dataset/Dataset.csv
```

The CSV must include a numeric `PM2.5` target column. If a `Date` column is present, records are sorted chronologically. Candidate numeric predictors are used, excluding the target, metadata columns (`City`, `Date`, `AQI_Bucket`), and `AQI` because AQI may be derived from PM2.5 and could leak target information.

Rows with a missing target are removed. Missing feature values are imputed using medians calculated from the training partition only. Feature and target scalers are also fitted only on the training partition. The held-out rows are transformed using those fitted training statistics.

## Environment setup

Python 3.11 is the intended environment. Runtime dependencies are pinned in `requirements.txt`.

Clone the repository and create a virtual environment:

```bash
git clone https://github.com/arigevarshini11/air-quality-prediction.git
cd air-quality-prediction
python -m venv .venv
```

Windows PowerShell:

```powershell
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

Linux/macOS:

```bash
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```

## Run the comparison

Run from the repository root after placing `Dataset/Dataset.csv`:

```bash
python AirQuality.py
```

To run the SVR and ELM baselines without TensorFlow:

```bash
python AirQuality.py --skip-bilstm
```

Optional arguments:

- `--lookback 7`: number of previous observations included in each model input window.
- `--epochs 100`: maximum BiLSTM training epochs.

All three models use the same historical feature windows to predict the PM2.5 target at the next observation. The SVR and ELM models receive flattened windows; the BiLSTM receives the same windows in sequence form. Training uses earlier observations and evaluation uses a later chronological holdout. The BiLSTM validation split is taken from training-period windows only.

Generated files are saved to `outputs/`:

- `model_metrics.csv`: MSE, RMSE, and MAE for each model.
- `holdout_predictions.csv`: actual and predicted PM2.5 values.
- `bilstm_holdout_comparison.png`: measured-versus-predicted plot when BiLSTM runs.
- `pm25_bilstm.keras`: saved BiLSTM model when trained.

The dataset and generated outputs are excluded from Git.

## Evaluation metrics

Metrics are calculated after inverse-transforming predictions to the original PM2.5 units:

- **MSE:** mean squared error (squared PM2.5 units).
- **RMSE:** square root of MSE (PM2.5 units).
- **MAE:** mean absolute error (PM2.5 units).

The former code divided MSE by 100 before calculating RMSE and labelled PM2.5 plots as PM10. The current utility calculates standard MSE, RMSE, and MAE without arbitrary scaling, and the updated plots label PM2.5 consistently.

No performance values are claimed in this README. The source dataset is not committed, and this revised pipeline has not yet been executed against the original dataset in the user's environment. Do not reuse old model scores as though they came from this corrected evaluation.

## Tests

Install the lightweight utility/test dependencies and run:

```bash
python -m pip install -r requirements-dev.txt
python -m pytest -q
```

The tests use synthetic data to check chronological splitting, train-only scaling/imputation, lookback construction, standard metric calculations, and deterministic ELM fitting. They do not assess predictive model quality or replace a full run with the original dataset.

GitHub Actions runs these offline tests on pushes to the improvement branch and pull requests to the main branch.

## Limitations and next steps

- Add the exact dataset download/source URL, version, licence, and a data dictionary after verifying the source used in the original project.
- Execute the revised pipeline with the original dataset in a clean Python 3.11 environment and review the generated diagnostics.
- Add rolling-origin or multiple chronological holdout evaluation.
- Implement and separately evaluate a real genetic search only if GA-optimised ELM remains part of the intended project contribution.
- Preserve random seeds, dependency versions, and dataset provenance when publishing any results.
- State the task as retrospective PM2.5 estimation from historical pollutant features; this repository does not demonstrate a deployed real-time forecasting service.

## Project context

B.Tech Major Project (Stage II), CSE (AI & ML), CMR Institute of Technology, 2025–26.
