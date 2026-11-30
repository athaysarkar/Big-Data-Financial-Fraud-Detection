# Big Data Financial Fraud Detection

## 1. Project Overview

This project develops a scalable financial fraud
detection system using the PaySim synthetic financial
transaction dataset.

The system combines large-scale data processing,
historical feature engineering, machine learning,
cost-sensitive optimization and interactive business
intelligence visualization.

## 2. Project Objectives

- Process over 6 million financial transactions.
- Develop temporally consistent historical features.
- Detect fraudulent financial transactions.
- Address class imbalance using a weighted model.
- Minimize expected classification costs.
- Present results through an interactive Power BI dashboard.
- Demonstrate predictions without model retraining.

## 3. Technology Stack

| Technology | Purpose |
|---|---|
| Python | Programming and automation |
| DuckDB | Data cleaning and feature engineering |
| Apache Spark | Large-scale machine learning |
| PySpark MLlib | Weighted Random Forest |
| Pandas | Reporting and benchmarking |
| NumPy | Portable model inference |
| Parquet | Columnar data storage |
| Power BI | Executive dashboard |
| VS Code | Development environment |
| GitHub | Version control and documentation |

## 4. Dataset Summary

| Metric | Value |
|---|---:|
| Total Transactions | 6,362,620 |
| Fraud Transactions | 8,213 |
| Legitimate Transactions | 6,354,407 |
| Overall Fraud Rate | 0.129% |
| Simulation Steps | 743 |

## 5. System Architecture

![System Architecture](docs/system_architecture.svg)

## 6. Data Cleaning and Scalability

The data processing stage includes:

- Schema enforcement
- Missing value validation
- Transaction consistency checking
- Parquet storage
- DuckDB and Pandas performance benchmarking

### Initial Performance Benchmark

| Engine | Execution Time (s) | Peak Memory (MB) |
|---|---:|---:|
| DuckDB | 1.1061 | 173.57 |
| Pandas | 0.7232 | 162.99 |

Both engines produced consistent aggregation results.

Pandas performed better in this initial benchmark.
The result should not be generalized to all workloads.

## 7. Scaled Feature Engineering

The final model uses 19 pre-transaction input features.

Feature engineering includes:

- Previous 1-hour transaction velocity
- Previous 6-hour transaction velocity
- Previous 24-hour transaction velocity
- Receiver transaction velocity
- Historical average transaction amounts
- Historical amount deviation ratios
- Amount-to-origin-balance ratio
- Historical activity indicators

Current-step and future transactions are excluded
from historical feature calculations.

Temporal integrity was verified through dataset-wide
consistency checks and independent verification of
40 sender and 40 receiver history samples.

## 8. Temporal Dataset Splitting

| Dataset | Time Steps | Transactions | Fraud |
|---|---|---:|---:|
| Training | 1-480 | 6,039,443 | 5,349 |
| Validation | 481-594 | 199,597 | 1,210 |
| Testing | 595-743 | 123,580 | 1,654 |

The training dataset is used for model fitting.

The validation dataset is used for threshold selection.

The testing dataset is used for final evaluation.

## 9. Fraud Predictive Modeling

### Weighted Random Forest Configuration

| Parameter | Value |
|---|---|
| Framework | PySpark MLlib |
| Input Features | 19 |
| Decision Trees | 20 |
| Maximum Depth | 8 |
| Fraud Class Weight | 20 |
| Legitimate Class Weight | 1 |
| Random Seed | 42 |
| Training Time | 131.7 seconds |

## 10. Cost-Sensitive Threshold Optimization

The illustrative cost assumptions are:

- False Negative Cost: 1000
- False Positive Cost: 10
- True Positive Cost: 0
- True Negative Cost: 0

Expected Cost = (FN x 1000) + (FP x 10)

| Metric | Value |
|---|---:|
| Default Threshold | 0.50 |
| Optimized Threshold | 0.24 |
| Default Validation Cost | 124,080 |
| Optimized Validation Cost | 21,370 |
| Validation Cost Reduction | 82.78% |

Threshold selection was performed using the
validation dataset, not the testing dataset.

## 11. Final Model Performance

| Evaluation Metric | Result |
|---|---:|
| Accuracy | 99.00% |
| Precision | 57.20% |
| Recall | 99.40% |
| F1 Score | 72.61% |
| PR-AUC | 93.71% |
| ROC-AUC | 99.62% |
| Expected Testing Cost | 22,300 |

### Confusion Matrix

| Actual / Predicted | Legitimate | Fraud |
|---|---:|---:|
| Legitimate | 120,696 | 1,230 |
| Fraud | 10 | 1,644 |

The final model detected 1,644 out of 1,654
fraudulent testing transactions.

## 12. Power BI Executive Dashboard

The dashboard contains four interactive report pages:

1. Executive Overview
2. Transaction Analytics
3. Model Performance
4. Cost and Scalability

The dashboard includes executive risk KPIs,
dynamic DAX measures, interactive slicers,
model comparison charts and threshold analysis.

## 13. Portable Model Export

The trained model is stored in:

`models/final_weighted_random_forest.json`

The portable model contains all 20 decision trees,
feature definitions, transaction type encoding and
the optimized classification threshold.

The exported model was verified against the original
Spark model using 200 samples.

- Prediction mismatches: 0
- Maximum probability difference: 0.0
- Model size: approximately 366.42 KB

The JSON model is a portable inference representation,
not a native PySpark PipelineModel artifact.

## 14. Live Fraud Prediction Demo

Install the inference dependencies:

```bash
pip install duckdb numpy pandas
```

Ensure that the saved JSON model and final feature
Parquet dataset are available in their expected
project directories.

Run from the project root:

```bash
python scripts/live_fraud_demo.py
```

Available demonstration modes:

1. Legitimate transaction prediction
2. Fraudulent transaction prediction
3. Mixed transaction batch
4. Exit

The mixed demonstration batch produced 10 correct
predictions out of 10 class-selected samples.

This demonstrates inference functionality, not
independent model accuracy.

## 15. Key Project Files

```text
Big_Data_Fraud_Detection/
    data/
        raw/
        cleaned/
        features/
    docs/
        system_architecture.svg
    models/
        final_weighted_random_forest.json
    notebooks/
        01_data_cleaning.ipynb
    reports/
    scripts/
        live_fraud_demo.py
    README.md
```

The complete dataset and generated large files may
be excluded from the GitHub repository.

The live demo currently requires the prepared
feature dataset to be available locally.

## 16. Limitations

- PaySim is a synthetic financial dataset.
- Sender transaction history is limited.
- Fraud class distribution changes across time.
- The test period was examined in earlier experiments.
- Classification costs are illustrative assumptions.
- The final model produces false-positive alerts.
- Historical model comparisons use different training
  and threshold selection conditions.
- Fraud scores are not calibrated probabilities.
- The live demo uses prepared historical features,
  rather than a production banking stream.
- The development notebook contains local Windows
  paths and exploratory experiment cells.
- Native Spark model export encountered a Windows
  Hadoop configuration issue.

## 17. Conclusion

The project demonstrates an end-to-end financial
fraud detection workflow integrating scalable data
processing, historical feature engineering, weighted
machine learning, cost-sensitive evaluation and
interactive business intelligence.

The final model achieved a PR-AUC of 93.71% and
a recall of 99.40% on the temporal testing dataset.


## Lightweight GitHub Demonstration

This submission includes a small demonstration
dataset containing 100 historical test transactions:

- 50 legitimate transactions
- 50 fraudulent transactions

The full PaySim dataset is not required for
running the portable inference demonstration.

Install the demo dependencies:

    pip install -r requirements.txt

Run the demonstration:

    python scripts/live_fraud_demo.py

The demo dataset is class-balanced for demonstration
purposes and must not be used to estimate real-world
fraud prevalence or independent model performance.

Full-scale model training requires the original
PaySim dataset, PySpark, Java and the complete
feature engineering workflow.

Power BI refresh may require updating the original
local CSV source paths.

