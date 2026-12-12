# Customer Churn MLOps Project

Simple MLOps project for predicting bank customer churn with scikit-learn, a FastAPI inference service, and a Prefect-orchestrated training pipeline.

## Automation Highlight

This project highlights automation across the ML lifecycle:
- **Training automation:** data preprocessing and model training run as scripted steps (`main.py`) or as Prefect tasks (`pipeline_perfect.py`).
- **Evaluation automation:** each training run computes accuracy, confusion matrix, and a classification report.
- **Deployment automation (local serving):** the pipeline saves the trained model artifact and launches the FastAPI inference service; the API also supports on-demand retraining via `/retrain`.

## Project Structure

- `Churn_Modelling.csv` — source dataset
- `data_loading.py` — loads and preprocesses data (encodes `Gender`, drops unused columns)
- `training.py` — trains a `RandomForestClassifier` and provides prediction utilities
- `evaluation.py` — computes accuracy, confusion matrix, and classification report
- `main.py` — runs training and evaluation locally
- `pipeline_perfect.py` — Prefect flow: load data -> train -> evaluate -> save model -> launch API
- `app.py` — FastAPI app for prediction and retraining
- `Churn_classifier.pkl` / `classifier.joblib` — saved model artifacts
- `requirement.txt` — Python dependencies

## Setup

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirement.txt
pip install fastapi uvicorn prefect
```

> Note: `requirement.txt` appears to be an environment export and may need cleanup (for example, it lists `perfect` instead of `prefect`, and does not include FastAPI/Uvicorn).

## Run Training (Local Script)

```bash
python main.py
```

Runs the basic script flow (load -> train -> evaluate) without Prefect.

## Run the Prefect Pipeline

```bash
python pipeline_perfect.py
```

This runs the Prefect flow defined in `pipeline_perfect.py`:

1. `Data Loading and Preprocessing` task (`data_loading.load_preprocessed_data`)
2. `Model Training and Prediction` task (`training.train_predict_model`)
3. `Model Evaluation` task (`evaluation.evaluate_model`)
4. `Model Saving` task (saves `Churn_classifier.pkl` with `joblib`)
5. `api` task (launches FastAPI via `uvicorn app:app`)

When it finishes, the API is started on `http://0.0.0.0:8000`.

### Why Prefect here?

Prefect is used as a lightweight orchestrator for the ML workflow:
- Makes each step an explicit `@task`/`@flow` unit (clear execution order and logs)
- Gives observability/retries/task structure without changing the core ML code much
- Makes it easy to evolve this script into a scheduled or monitored pipeline later

> Note: this repo uses a local Prefect flow script (no server/deployment config included).

## Run the API Only

```bash
uvicorn app:app --reload --host 0.0.0.0 --port 8000
```

## API Endpoints (FastAPI)

- `GET /` — health check
- `POST /predict` — predict churn for a single customer (loads `Churn_classifier.pkl`)
- `POST /retrain` — retrain a model from `Churn_Modelling.csv` and save it as `new_model.pkl`

### Predict Request

```bash
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{"features":[600,1,40,3,60000,2,1,1,50000]}'
```

`features` order:

`[CreditScore, Gender, Age, Tenure, Balance, NumOfProducts, HasCrCard, IsActiveMember, EstimatedSalary]`

Example response:

```json
{
  "prediction": 0,
  "status": "Not Exited"
}
```

### Retrain Request (FastAPI)

`POST /retrain` accepts training hyperparameters and triggers a retrain using the dataset on disk.

```bash
curl -X POST http://localhost:8000/retrain \
  -H "Content-Type: application/json" \
  -d '{"n_estimators":200,"random_state":42}'
```

What happens on retrain:
- Loads and preprocesses `./Churn_Modelling.csv`
- Trains a new `RandomForestClassifier` with the provided hyperparameters
- Evaluates the model (metrics printed in the API server logs)
- Saves the new model to `new_model.pkl`

> Important: `/predict` currently loads `Churn_classifier.pkl` (not `new_model.pkl`). To serve a retrained model, either overwrite `Churn_classifier.pkl` during retraining or update the prediction code to point to the new artifact. Also, the current retrain implementation in `app.py`/`training.py` may need small code fixes to match the function signature and return a response.

## Notes

- Inference expects a saved model file named `Churn_classifier.pkl` in the project root.
- The Prefect pipeline (`pipeline_perfect.py`) retrains/saves `Churn_classifier.pkl` and then launches the API; the FastAPI `/retrain` endpoint saves `new_model.pkl` (separate retrain path).
- This is a lightweight prototype (no automated tests/lint/typecheck config included).
