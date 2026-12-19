# Air Quality Prediction — PM2.5 Regression

B.Tech major-project code for exploring regression approaches to estimate PM2.5 from pollutant measurements in the India Air Quality dataset (Ahmedabad, 2015–2016).

## Current repository scope

The repository contains:
- `AirQuality.py`: data preparation, chronological train/test split, model fitting, and metric/plot generation.
- `GAKELM.py`: a custom ELM-style regressor built on the `sklearn-extensions` random hidden-layer implementation.
- `air_quality_utils.py`: reusable preprocessing and regression-metric functions with tests.

**Important algorithm note:** although the class in `GAKELM.py` is named `GeneticELMRegressor`, the committed implementation does not contain a genetic-algorithm population, fitness-selection, crossover, or mutation loop. It currently fits a random hidden layer and solves the output weights using a pseudoinverse (or an optional supplied regressor). Until a real GA optimisation loop is implemented and evaluated, describe this repository as an ELM-style regression implementation rather than claiming that the code demonstrates GA optimisation.

## Dataset

The source dataset is not included in this repository. Obtain the India Air Quality dataset from its original publisher/source and check its licence and terms before use. Place the CSV at:

```text
Dataset/Dataset.csv
```

The training CSV is expected to contain a `PM2.5` target column. If a `Date` column exists, rows are sorted chronologically before splitting. Numeric predictor columns are used except the target, `AQI` (excluded because it may be derived from PM2.5 and can leak target information), and non-feature metadata columns such as `City` and `AQI_Bucket`.

The script drops rows with a missing target, imputes missing predictor values using medians computed from the training partition only, and fits feature/target scalers using the training partition only. Test data is transformed using those fitted training-only statistics.

## Environment and setup

Use a Python environment compatible with the legacy `sklearn-extensions` dependency. The exact supported Python / scikit-learn combination has not yet been validated in a clean environment; check package installation before relying on reproducibility.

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

The script prints model metrics and generates diagnostic plots. Model output files are written under `model/`.

## Preprocessing and evaluation protocol

1. Read the CSV and sort by `Date` where available.
2. Remove rows without a usable PM2.5 target.
3. Exclude target-derived AQI and non-numeric metadata from predictors.
4. Split chronologically (earlier observations for training; latest observations for testing).
5. Fit missing-value medians and MinMax scalers on training data only.
6. Transform the held-out test data with the already-fitted training transformations.
7. Report MSE, RMSE, and MAE in the original PM2.5 units.

The BiLSTM uses rolling lookback windows of historical feature rows. Its validation data is taken from the training period; the final chronological test period is not used as validation data.

## Metrics

- **MSE:** mean squared error in squared PM2.5 units.
- **RMSE:** square root of MSE, in PM2.5 units.
- **MAE:** mean absolute error, in PM2.5 units.

No model performance values are published in this README because the original dataset files are not committed here and the updated pipeline has not yet been executed against the source dataset in a clean environment. Do not copy old scores as if they were produced by the corrected evaluation protocol.

## Tests

The preprocessing and metric utilities have offline unit tests:

```bash
python -m pip install pytest pandas numpy scikit-learn
python -m pytest -q
```

These tests validate the split/scaling/metric calculations with small synthetic data. They do not validate model quality or substitute for a run with the original dataset.

## Limitations and next steps

- Add the dataset source citation, licence, exact version, and a column/data dictionary.
- Validate a supported Python and dependency matrix; `sklearn-extensions` is an older dependency.
- Implement a genuine genetic search if GA-optimised ELM is part of the intended contribution.
- Add repeated temporal holdout or rolling-origin evaluation.
- Record results only after executing the corrected pipeline and preserve the random seeds / environment.
- Consider a model card describing intended use, data limitations, and forecast horizon.

## Project context

B.Tech Major Project (Stage II), CSE (AI & ML), CMR Institute of Technology, 2025–26.
