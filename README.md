# Reusable Automated Data Preprocessing Pipeline

## Project Overview

This project provides preprocessing automation through a reusable, config-driven pipeline that adapts to multiple datasets. The pipeline is modular, scalable, and designed to work with diverse data shapes without hardcoded logic.

## Features

- Missing Value Handling
- Outlier Detection and Treatment
- Smart Categorical Encoding
- Memory Optimization
- Visualization System
- Automated Reporting
- Save and Load Pipeline
- Multi-Dataset Support

## Architecture Workflow

Raw Dataset
	-> Analysis
	-> Missing Value Handling
	-> Outlier Treatment
	-> Encoding
	-> Memory Optimization
	-> Visualization and Reports
	-> Processed Dataset

## Supported Techniques

| Category | Techniques |
| --- | --- |
| Imputation | Mean, Median, KNN |
| Outliers | IQR, Z-score |
| Encoding | OneHot, Target |
| Optimization | Downcasting, Category conversion |

## Datasets Tested

1. Titanic Dataset
2. House Prices Dataset
3. Credit Card Fraud Dataset

## Installation

1. git clone <repo-url>
2. cd preprocessing-pipeline-project
3. pip install -r requirements.txt

## Usage

1. Add a CSV file to data/raw (example: data/raw/creditcard.csv).
2. Update config/config.json with the dataset path and target column.
3. Run the pipeline:
	 - Windows: d:\preprocessing-pipeline-project\.venv\Scripts\python.exe main.py

Outputs:

- Processed data saved to data/processed/processed_<dataset>.csv
- Pipeline saved to models/preprocessing_pipeline.pkl
- Visualizations saved to reports/
- Summary report saved to reports/preprocessing_summary.txt

## Switching to a new dataset

Update config/config.json:

- data_file: path to the new CSV in data/raw
- target_column: target label column (set to "" if not applicable)
- outlier_treatment: use "cap" for sensitive datasets
- encoding_strategy: keep "auto" for dynamic categorical handling

Example for a new dataset:

{
	"data_file": "data/raw/new_dataset.csv",
	"target_column": "Label",
	"outlier_treatment": "cap",
	"encoding_strategy": "auto"
}

## Notes for different dataset types

- Mostly numerical datasets: encoder skips safely if no categorical columns are detected.
- High-cardinality categorical columns: target encoding is used when target_column is provided; otherwise it falls back to one-hot.
- Large datasets: memory optimizer reduces numeric precision and can convert low-cardinality object columns to category.

## Example Outputs

reports/ folder output and plot previews:

![Missing Values Before](reports/missing_values_before.png)
![Missing Values After](reports/missing_values_after.png)
![Outliers Before](reports/outliers_before.png)
![Outliers After](reports/outliers_after.png)
![Memory Comparison](reports/memory_comparison.png)
![Column Distribution](reports/column_distribution.png)
![Cardinality Report](reports/cardinality_report.png)

Terminal output log:

- reports/pipeline_output.txt

## Future Improvements

- Feature scaling
- Automated feature engineering
- Streamlit dashboard
- Cloud deployment

## Project structure

- config: configuration files for pipeline behavior.
- data: raw and processed datasets.
- models: serialized pipelines and model artifacts.
- reports: generated analysis outputs.
- src: source code for data loading, preprocessing, and pipeline building.
- tests: automated tests.
