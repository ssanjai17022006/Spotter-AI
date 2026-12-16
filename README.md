
# Spotter AI – Machine Learning Engineer Assessment

## Project Overview

This project develops a machine learning regression system to predict freight load rates using historical shipment data.

The solution uses CatBoost Regression to estimate load rates based on shipment characteristics, route information, distance, equipment type, weight, and date-related features.

## Objectives

- Perform exploratory data analysis.
- Identify and handle data-quality issues.
- Engineer useful features for regression.
- Train and evaluate CatBoost regression models.
- Generate predictions for 12,000 validation records.
- Generate daily predictions for December 2025.
- Validate prediction files using the provided scoring script.

## Dataset

The project uses the following input files:

- `train_test.csv` – labelled historical shipment data.
- `validation.csv` – records requiring predictions.
- `validation_predictions_template.csv` – required prediction format.
- `december_chart_inputs.csv` – fixed December prediction inputs.

Dataset files are not included in this repository.

## Technologies Used

- Python
- Pandas
- NumPy
- Matplotlib
- Scikit-learn
- CatBoost

## Project Structure

```text
Spotter_AI_Assessment/
│
├── src/
│   ├── eda.py
│   ├── data_quality.py
│   ├── investigate_data.py
│   ├── train_model.py
│   ├── train_december_model.py
│   └── generate_predictions.py
│
├── data/
├── outputs/
├── reports/
├── scorer_results/
│
├── requirements.txt
├── README.md
├── .gitignore
└── score.py
```

## Installation

Clone the repository:

```bash
git clone YOUR_GITHUB_REPOSITORY_URL
cd Spotter_AI_Assessment
```

Create a virtual environment:

```bash
python -m venv .venv
```

Activate it on Windows:

```powershell
.venv\Scripts\Activate.ps1
```

Install dependencies:

```bash
python -m pip install -r requirements.txt
```

Place the assessment-provided CSV files inside the `data/` folder.

## Model Development

Run exploratory data analysis:

```bash
python src/eda.py
```

Run data-quality checks:

```bash
python src/data_quality.py
```

Train the full-feature model:

```bash
python src/train_model.py
```

Train the December-compatible model:

```bash
python src/train_december_model.py
```

## Generate Predictions

```bash
python src/generate_predictions.py
```

Generated files:

- `validation_predictions.csv`
- `outputs/december_chart_predictions.csv`

## Validate Predictions

```bash
python score.py --predictions validation_predictions.csv --december-predictions outputs/december_chart_predictions.csv
```

The scorer validates prediction structure and generates the December chart.

## Validation Results

| Metric | Full-feature model | December-compatible model |
|---|---:|---:|
| MAE | 118.06 | 125.44 |
| RMSE | 635.00 | 637.05 |
| R² | 0.8269 | 0.8257 |
| Median Absolute Error | 43.60 | 51.60 |

Validation used a chronological split:

- Training: January–August 2025
- Validation: September–October 2025

## Technical Report

The technical report is available in the `reports/` directory.

## Disclaimer

The reported metrics represent chronological holdout validation results. Final hidden-test performance is determined by the assessment evaluator.
