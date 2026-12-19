# Air Quality Prediction — PM2.5 Regression

B.Tech major-project code for exploring regression approaches to estimate PM2.5 from pollutant measurements in the India Air Quality dataset (Ahmedabad, 2015–2016).

## Current repository scope

The repository contains:
- `AirQuality.py`: data preparation, chronological train/test split, model fitting, and metric/plot generation.
- `elm_model.py`: a small random-feature Extreme Learning Machine (ELM) regressor with regularised least-squares output weights.
- `GAKELM.py`: a compatibility note/module explaining why the former `GeneticELMRegressor` label was not supported by the actual implementation.
- `air_quality_utils.py`: reusable chronological splitting, train-only imputation/scaling, sequence construction, and regression metrics.
- `tests/`: offline unit tests for preprocessing, metrics, and the ELM estimator.

**Important algorithm note:** the earlier class called `GeneticELMRegressor` did not contain a genetic-algorithm population, selection, crossover, or mutation loop. The current comparison script therefore uses a clearly named random-feature ELM baseline (`RandomFeatureELMRegressor`) and does not claim that a GA optimiser has been implemented. A genuine GA-based optimisation method would need to be implemented and evaluated separately before describing this project as GA-optimised ELM.

## Dataset

The source dataset is not included in this repository. Obtain the India Air Quality dataset from its original publisher/source and check its licence and terms before use. Place the CSV at:

```text
Dataset/Dataset.csv
```

The training CSV is expected to contain a `PM2.5` target column. If a `Date` column exists, rows are sorted chronologically before splitting. Numeric predictor columns are used except the target, `AQI` (excluded because it may be derived from PM2.5 and can leak target information), and non-feature metadata columns such as `City` and `AQI_Bucket`.

The script drops rows with a missing target, imputes missing predictor values using medians computed from the training partition only, and fits feature/target scalers using the training partition only. Test data is transformed using those fitted training-only statistics.

## Environment and setup

Use Python 3.11. The primary runtime dependencies are pinned in `requirements.txt`. The offline utility tests do not require TensorFlow and use the lighter test dependencies in `requirements-dev.txt`.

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

Run from the repository root:

```bash
python AirQuality.py
```

The script prints metrics for SVR, the random-feature ELM baseline, and (unless `--skip-bilstm` is supplied) a BiLSTM. Generated metrics, predictions, plots, and the saved BiLSTM model are written under `outputs/`. The original dataset and generated outputs are not committed.

## Preprocessing and evaluation protocol

1. Read the CSV and sort by `Date` where available.
2. Remove rows without a usable PM2.5 target.
3. Exclude target-derived AQI and non-numeric metadata from predictors.
4. Split chronologically (earlier observations for training; latest observations for testing).
5. Fit missing-value medians and MinMax scalers on training data only.
6. Transform the held-out test data with the already-fitted training transformations.
7. Report MSE, RMSE, and MAE in the original PM2.5 units.

All three models use the same rolling lookback windows of historical feature rows so the holdout comparison uses the same input information. The BiLSTM validation split is taken only from training-period windows; the final chronological test period is not used for training or model selection. This setup estimates PM2.5 from past pollutant-feature observations; it is not a demonstrated real-time deployment or a guarantee of future forecast performance.

## Metrics

- **MSE:** mean squared error in squared PM2.5 units.
- **RMSE:** square root of MSE, in PM2.5 units.
- **MAE:** mean absolute error, in PM2.5 units.

No model performance values are published in this README because the original dataset files are not committed here and the updated pipeline has not yet been executed against the source dataset in a clean environment. Do not copy old scores as if they were produced by the corrected evaluation protocol.

## Tests

The preprocessing, sequence-window, metric, and ELM utilities have offline unit tests:

```bash
python -m pip install -r requirements-dev.txt
python -m pytest -q
```

These tests validate the split/scaling/metric calculations with small synthetic data. They do not validate model quality or substitute for a run with the original dataset.

## Limitations and next steps

- Add the dataset source citation, licence, exact version, and a column/data dictionary.
- Validate the pinned dependency set in a clean Python 3.11 environment with the original dataset.
- Implement and separately evaluate a genuine genetic search if GA-optimised ELM is part of the intended contribution.
- Add repeated temporal holdout or rolling-origin evaluation.
- Record results only after executing the corrected pipeline and preserve the random seeds / environment.
- Consider a model card describing intended use, data limitations, and forecast horizon.

## Project context

B.Tech Major Project (Stage II), CSE (AI & ML), CMR Institute of Technology, 2025–26.
