# Data Drift Detection & Monitoring

An end-to-end stock price forecasting and data drift monitoring system built using Python and MLOps technologies. The project analyzes historical stock market data from NSE and BSE, generates future price predictions, detects changes in data distributions, and monitors machine learning model reliability.

## Overview

Machine learning models can become less reliable when incoming data differs from the historical data used during training. This project addresses this challenge by combining time-series forecasting with statistical data drift detection.

Historical stock market data is collected using the Yahoo Finance API and processed using Python libraries. Facebook Prophet is used for stock price forecasting, while Evidently AI monitors changes in data distributions by comparing historical and recent datasets.

## Key Features

- **Data Collection:** Fetches historical stock market data for multiple NSE and BSE companies using Yahoo Finance API.
- **Data Preprocessing:** Handles missing values, date formatting, and time-series data preparation using Pandas and NumPy.
- **Stock Price Forecasting:** Uses Facebook Prophet to identify trends and seasonality and generate future stock price predictions.
- **Data Drift Detection:** Identifies changes in data distributions by comparing historical and recent datasets using Evidently AI.
- **Statistical Analysis:** Applies the Kolmogorov–Smirnov (KS) test to evaluate distribution changes.
- **Automated Reporting:** Generates HTML reports containing drift metrics and distribution comparisons.
- **Experiment Tracking:** Uses MLflow and DagsHub to track experiments, evaluation metrics, and model versions.
- **Prediction API:** Integrates FastAPI to serve stock price predictions.

## Technology Stack

- **Programming:** Python
- **Data Analysis:** Pandas, NumPy
- **Data Visualization:** Matplotlib, Seaborn
- **Forecasting:** Facebook Prophet
- **Drift Detection:** Evidently AI
- **Statistical Testing:** Kolmogorov–Smirnov Test
- **Experiment Tracking:** MLflow, DagsHub
- **Backend:** FastAPI
- **Data Source:** Yahoo Finance (yFinance)
- **Automation:** GitHub Actions
- **Model Hosting:** Hugging Face Hub

## System Workflow

Data Collection → Data Preprocessing → Model Training → Model Evaluation → Data Drift Detection → Experiment Tracking → Model Deployment → Prediction API

## Data Drift Detection

Data drift occurs when the statistical properties of incoming data change compared to the data used during model training.

This project uses the Kolmogorov–Smirnov (KS) test through Evidently AI to compare reference and current datasets.

The monitoring process evaluates:
- Drift p-values.
- Drifted column share.
- Changes in feature distributions.

When significant drift is detected, the system generates an HTML report highlighting the affected features.

## Model Evaluation

The forecasting model is evaluated using:

- **MAE (Mean Absolute Error):** Measures the average absolute difference between actual and predicted values.
- **RMSE (Root Mean Squared Error):** Measures prediction errors while penalizing larger errors.
- **MAPE (Mean Absolute Percentage Error):** Measures prediction error as a percentage of actual values.

## Conclusion

This project demonstrates the integration of data analytics, statistical testing, time-series forecasting, and MLOps practices into a unified system. It highlights the importance of continuous data monitoring in maintaining the reliability of machine learning models.

## References

- [Evidently AI](https://docs.evidentlyai.com/)
- [Facebook Prophet](https://facebook.github.io/prophet/)
- [MLflow](https://mlflow.org/docs/latest/index.html)
- [FastAPI](https://fastapi.tiangolo.com/)
- [Yahoo Finance API](https://pypi.org/project/yfinance/)
- [Hugging Face](https://huggingface.co/docs)
