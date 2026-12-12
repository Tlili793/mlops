from data_loading import load_preprocessed_data
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
import joblib
import numpy as np
import pandas as pd
def train_predict_model(x , y):
    x_train , x_test , y_train , y_test = train_test_split(x,y,test_size =0.2,random_state=1)
    rf = RandomForestClassifier(n_estimators=100,random_state=42)
    rf.fit(x_train,y_train)
    y_pred = rf.predict(x_test)

    return rf, y_test , y_pred 



model = joblib.load("Churn_classifier.pkl")

def predict(features):
    # Convert input into a 2D array
    columns = [
        "CreditScore",
        "Gender",
        "Age",
        "Tenure",
        "Balance",
        "NumOfProducts",
        "HasCrCard",
        "IsActiveMember",
        "EstimatedSalary"
    ]

    x = pd.DataFrame([features], columns=columns)
    # load model
    model =joblib.load("Churn_classifier.pkl")

    # Make prediction
    pred = model.predict(x)

    return int(pred[0]) 
