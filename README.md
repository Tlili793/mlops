# Customer Churn MLOps Project

Simple MLOps project for predicting bank customer churn with scikit-learn, a FastAPI inference service, and a Prefect pipeline.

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

## Run Training

```bash
python main.py
```

## Run the Prefect Pipeline

```bash
python pipeline_perfect.py
```

This executes the pipeline and starts the API server on `http://0.0.0.0:8000`.

## Run the API Only

```bash
uvicorn app:app --reload --host 0.0.0.0 --port 8000
```

## API Endpoints

- `GET /` — health check
- `POST /predict` — predict churn for a single customer
- `POST /retrain` — retrain and save a new model (`new_model.pkl`)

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

## Notes

- Inference expects a saved model file named `Churn_classifier.pkl` in the project root.
- The current codebase is a lightweight prototype (no automated test/lint configuration included).
# mlops
