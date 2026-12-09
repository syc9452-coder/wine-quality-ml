# Wine Quality Prediction & Explainable AI

An interactive, multipage machine learning application for predicting wine quality, evaluating predictive models, interpreting feature contributions, and exploring hyperparameter optimization.

## Features

- Exploratory data analysis and interactive visualizations of physicochemical wine properties.
- Classification and regression model comparison.
- Interactive quality predictions with probability estimates.
- Automated preprocessing pipelines, including missing-value imputation and feature scaling.
- Explainable AI using SHAP summary and dependence plots.
- Random Forest feature importance analysis.
- Configurable hyperparameter sweeps with optional Weights & Biases experiment tracking.

## Machine Learning Models

- Logistic Regression
- K-Nearest Neighbors (KNN)
- Decision Tree Classifier
- Random Forest Classifier
- Linear Regression
- Random Forest Regressor

## Model Evaluation

Classification metrics include accuracy, precision, recall, and F1 score. Regression metrics include MAE, RMSE, and R².

## Technologies

Python, Streamlit, scikit-learn, pandas, NumPy, Matplotlib, SHAP, and Weights & Biases.

## Installation

Install the required dependencies:

`pip install -r requirements.txt`

Launch the application:

`streamlit run streamlit_app.py`

Weights & Biases authentication is optional. Hyperparameter experiments can also run locally.

## Limitations

The application is an educational prototype. Predictions depend on the available dataset, and hyperparameter selection would benefit from cross-validation and an independent final test set.

## Academic Context

Developed as part of a Data Science course at New York University.
