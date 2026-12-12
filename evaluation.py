from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)
def evaluate_model(model , y_test , y_pred):
    accuracy = accuracy_score(y_test, y_pred)  
    matrix = confusion_matrix(y_test, y_pred)
    report = classification_report(y_test,y_pred)
    return {
        "accuracy": accuracy,
        "confusion_matrix": matrix,
        "classification_report": report
    }