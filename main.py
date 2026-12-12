from training import (train_predict_model)
from evaluation import evaluate_model
from data_loading import load_preprocessed_data

path = "./Churn_Modelling.csv"
x , y = load_preprocessed_data(path) 
model , y_test , y_pred = train_predict_model(x , y)

results = evaluate_model(model,y_test, y_pred)

print("Accuracy:", results["accuracy"])
print("Confusion Matrix:\n", results["confusion_matrix"])
print("Classification Report:\n", results["classification_report"])
