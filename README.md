# Advancing Air Quality Prediction: GA-Optimized ELM with BiLSTM

B.Tech Major Project (Stage II), CSE (AI & ML), CMR Institute of Technology, 2025-26.

Compares three models for predicting air quality on the India Air Quality dataset (Ahmedabad, 2015-2016):

1. SVR (baseline)
2. GA-KELM (`GAKELM.py`)
3. Extension BiLSTM (Keras)

Metrics: MSE and RMSE.

## Setup
```bash
pip install -r requirements.txt
```
Place `Dataset.csv` and `testData.csv` inside the `Dataset/` folder.

## Run
```bash
python AirQuality.py
```
The trained BiLSTM weights are saved to `model/extension_weights.hdf5`.
