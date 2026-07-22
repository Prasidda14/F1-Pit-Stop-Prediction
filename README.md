| Stage | Description |
|---|---|
| Ingestion | Raw F1 race data loaded into MySQL using a Star Schema design |
| Pre-processing | Data cleaning and feature engineering with Apache Arrow |
| Model Development | XGBoost pit stop prediction model; experiments tracked with MLflow |
| Deployment | Prediction API served via FastAPI, containerised with Docker |
| Monitoring | Model drift detection using Evidently; scheduled with Apache Airflow |

## Tech Stack

- **Database:** MySQL (Star Schema)
- **Processing:** Python, Apache Arrow, Pandas
- **ML:** XGBoost, Scikit-Learn, MLflow
- **Deployment:** FastAPI, Docker
- **Orchestration:** Apache Airflow
- **Monitoring:** Evidently

## Features

- Predicts optimal pit stop laps based on tyre degradation, gap to competitors, 
  and race position
- Full experiment tracking with MLflow for model versioning and comparison
- Dockerised pipeline for reproducible environments
- Automated pipeline scheduling with Apache Airflow DAGs
- Real-time model performance monitoring with Evidently drift reports

## Setup

```bash
git clone https://github.com/Prasidda14/F1-Pit-Stop-Prediction
cd F1-Pit-Stop-Prediction
docker-compose up --build
```

## Dataset

Historical F1 race data including lap times, tyre compounds, pit stop 
timings, and race positions.

## Author

Prasidda Khadka — [LinkedIn](https://www.linkedin.com/in/prasidda-khadka/) 
| [GitHub](https://github.com/Prasidda14)
