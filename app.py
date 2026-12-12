from fastapi import FastAPI
from pydantic import BaseModel
from training import predict , train_predict_model
from data_loading import load_preprocessed_data
from evaluation import evaluate_model
import joblib
app = FastAPI(title="Customer Churn Prediction API")

class Customer(BaseModel):
    features: list[float]

class Hyperparams(BaseModel):
    n_estimators : int
    random_state : int

@app.get("/")
def home():
    return {"message": "Churn Prediction API is running"}

@app.post("/predict")
def predict_churn(customer: Customer):
    try:
        pred = predict(customer.features)
    except Exception as e:
        print(f"Exception {e}")

    return {
        "prediction": pred,
        "status": "Exited" if pred == 1 else "Not Exited"
    }

@app.post("/retrain")
def retrain(hyperparams: Hyperparams):
    path= "./Churn_Modelling.csv"
    x , y = load_preprocessed_data(path)
    model , y_test , y_pred = train_predict_model(x,y,hyperparams.n_estimators,hyperparams.random_state)
    joblib.dump(model,"new_model.pkl")
    results = evaluate_model(model,y_test, y_pred)
    print(results)
     