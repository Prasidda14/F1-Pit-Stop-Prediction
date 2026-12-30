# Predicting Formula 1 pit stops

Given a lap’s tyre and race context, how well can a classifier distinguish a pit lap from a lap on track? This project compares two classifiers and follows the model from a [notebook](Second.ipynb) to a prediction API.

The target is an observed pit stop. A correct classification does not establish that pitting on that lap was the optimal strategy.

## Results

The saved notebook reports these scores on **20,275 test examples**. Precision, recall and F1 refer to the pit class.

| Model | Accuracy | Precision | Recall | F1 | ROC AUC |
| --- | ---: | ---: | ---: | ---: | ---: |
| XGBoost | 90.91% | 76.37% | 92.51% | 0.8367 | 0.9710 |
| Logistic regression | 77.63% | 53.80% | 78.49% | 0.6384 | 0.8593 |

Of every 100 predicted pit laps, about 76 were actual pit laps for XGBoost versus 54 for logistic regression. See the [confusion matrices](f1_mlops/plots/confusion_matrices.png) and [ROC curves](f1_mlops/plots/roc_curves.png).

## Architecture

```mermaid
flowchart LR
  A[Race CSV] --> B[(MariaDB)]
  B --> C[Validation and preprocessing]
  C --> D[(Redis)]
  D --> E[Train two classifiers]
  E --> F[MLflow tracking and registry]
  E --> G[Evaluation]
  F --> H[FastAPI]
  G --> H
  H --> I[Prediction monitoring]
```

[Seven Airflow DAGs](f1_mlops/dags) coordinate ingestion through monitoring. The [API](f1_mlops/fastapi_app/main.py) exposes `POST /predict`, `GET /metrics` and `GET /health`.

## Drift dashboard

![Evidently report showing zero drifted columns out of 14](docs/drift.png)

In this [saved Evidently report](f1_mlops/reports/evidently_drift_report.html), none of the 14 columns crossed the drift threshold. This snapshot describes the two samples in the report. It does not measure prediction accuracy over time.

## Explore locally

Open `Second.ipynb` on GitHub to inspect the saved outputs without setting up services. The input is [f1_strategy_dataset_v4.csv](f1_strategy_dataset_v4.csv).

For the pipeline, review [environment.yml](f1_mlops/environment.yml) and adapt machine-specific paths and Docker container names in the DAGs. The API Dockerfile builds only the API. Provision MariaDB, Redis, MLflow and Airflow separately.

1. Set `MARIADB_HOST`, `MARIADB_PORT`, `MARIADB_USER`, `MARIADB_DATABASE` and a new `MARIADB_PASSWORD` in the runtime environment. The API and database helpers require the password.
2. Configure `MLFLOW_TRACKING_URI` and `ARTIFACTS_DIR` for your installation.
3. Initialize fresh metadata databases and configure a unique Airflow webserver secret. Keep local configuration, databases and process files outside version control.

Use only trusted model artifacts. Historical commits contain development configuration that should never be reused.
