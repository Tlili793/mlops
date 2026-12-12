from prefect import flow, task

from training import train_predict_model
from evaluation import evaluate_model
from data_loading import load_preprocessed_data
import joblib
import sys , subprocess

@task(name="Data Loading and Preprocessing")
def data_preparation(path):
    return load_preprocessed_data(path)


@task(name="Model Training and Prediction")
def training(x, y):
    return train_predict_model(x, y)


@task(name="Model Evaluation")
def evaluation(model, y_test, y_pred):
    return evaluate_model(model, y_test, y_pred)

@task(name="Model Saving")
def save(model,filename):
    joblib.dump(model,filename)
    pass

@task(name="api")
def launch_api():
    process = subprocess.Popen([
    sys.executable,
    "-m",
    "uvicorn",
    "app:app",
    "--host", "0.0.0.0",
    "--port", "8000"
    ])

    print(f"FastAPI launched with PID: {process.pid}")

    return process.pid

@flow(name="Churn Prediction Pipeline")
def churn_pipeline():

    path = "./Churn_Modelling.csv"

    # Task 1
    x, y = data_preparation(path)

    # Task 2
    model, y_test, y_pred = training(x, y)

    # Task 3
    results = evaluation(model, y_test, y_pred)

    # Task 4
    save(model,"Churn_classifier.pkl")

    # Task 5


    print("Accuracy:", results["accuracy"])
    print("Confusion Matrix:\n", results["confusion_matrix"])
    print("Classification Report:\n", results["classification_report"])

    launch_api()

if __name__ == "__main__":
    churn_pipeline()
