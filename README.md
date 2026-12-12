<div align="center">
 
# 🔮 ChurnGuard: Predict Customer Churn Before It Happens
 
**An end-to-end MLOps project that turns raw bank data into a live, retrainable churn prediction API.**
 
![Python](https://img.shields.io/badge/Python-3.10+-3776AB?logo=python&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-Random%20Forest-F7931E?logo=scikitlearn&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-Inference%20API-009688?logo=fastapi&logoColor=white)
![Prefect](https://img.shields.io/badge/Prefect-Orchestrated-024DFD?logo=prefect&logoColor=white)
 
[Quick Start](#-quick-start) · [How It Works](#-how-it-works) · [API](#-api-reference) · [Roadmap](#-roadmap)
 
</div>
 
---
 
## 💡 Why ChurnGuard?
 
Winning a new customer costs far more than keeping an existing one. Yet most teams only find out a customer is leaving **after** they've gone.
 
ChurnGuard closes that gap. Feed it a customer's profile and it tells you, in milliseconds, whether that customer is likely to leave, so your team can act while there's still time to keep them.
 
And because a model that lives in a notebook helps nobody, ChurnGuard ships the **whole lifecycle**: data prep, training, evaluation, packaging, and serving, all automated.
 
## ✨ Highlights
 
| | |
|---|---|
| ⚡ **One-command pipeline** | Load, train, evaluate, save, and serve with a single `python pipeline_perfect.py` |
| 🌐 **Production-style API** | A FastAPI service with interactive Swagger docs at `/docs` |
| 🔁 **Retrain on demand** | Hit `/retrain` with new hyperparameters. No code changes, no redeploy of your scripts |
| 📊 **Built-in evaluation** | Every run reports accuracy, a confusion matrix, and a full classification report |
| 🧩 **Orchestrated with Prefect** | Each step is an explicit task with clear order, logging, and room to add retries and schedules |
| 🪶 **Lightweight by design** | Plain scikit-learn and a handful of files. Easy to read, easy to extend |
 
## 🚀 Quick Start
 
```bash
# 1. Clone and enter the project
git clone https://github.com/Tlili793/mlops.git
cd mlops
 
# 2. Create an environment and install dependencies
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirement.txt
pip install fastapi uvicorn prefect
 
# 3. Train the model, evaluate it, and launch the API
python pipeline_perfect.py
```
 
That's it. Your prediction service is now live at **http://localhost:8000**, and interactive docs are at **http://localhost:8000/docs**.
 
### Try your first prediction
 
```bash
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{"features":[600,1,40,3,60000,2,1,1,50000]}'
```
 
```json
{
  "prediction": 0,
  "status": "Not Exited"
}
```
 
## 🧠 How It Works
 
```
 Churn_Modelling.csv
         │
         ▼
 ┌───────────────┐   ┌───────────────┐   ┌───────────────┐   ┌───────────────┐   ┌───────────────┐
 │ Load & Prep   │ → │ Train Random  │ → │ Evaluate      │ → │ Save Model    │ → │ Serve via     │
 │               │   │ Forest        │   │               │   │               │   │ FastAPI       │
 └───────────────┘   └───────────────┘   └───────────────┘   └───────────────┘   └───────────────┘
        └──────────────────────  orchestrated by Prefect  ──────────────────────┘
```
 
1. **Load & preprocess**: encodes `Gender` and drops columns that don't help prediction.
2. **Train**: fits a `RandomForestClassifier` on the prepared data.
3. **Evaluate**: computes accuracy, a confusion matrix, and a classification report.
4. **Save**: stores the trained model as a reusable artifact.
5. **Serve**: launches the FastAPI inference service via Uvicorn.
 
Prefer to skip orchestration? Run the plain script version:
 
```bash
python main.py
```
 
## 🔌 API Reference
 
| Endpoint | Method | What it does |
|---|---|---|
| `/` | `GET` | Health check |
| `/predict` | `POST` | Predicts churn for one customer |
| `/retrain` | `POST` | Retrains the model with your chosen hyperparameters |
 
### `POST /predict`
 
Send the customer's features in this order:
 
```
[CreditScore, Gender, Age, Tenure, Balance, NumOfProducts, HasCrCard, IsActiveMember, EstimatedSalary]
```
 
### `POST /retrain`
 
Experiment with new settings without touching the code:
 
```bash
curl -X POST http://localhost:8000/retrain \
  -H "Content-Type: application/json" \
  -d '{"n_estimators":200,"random_state":42}'
```
 
The service reloads `Churn_Modelling.csv`, trains a fresh model with your parameters, evaluates it (metrics appear in the server logs), and saves it as `new_model.pkl`.
 
> [!NOTE]
> `/predict` currently serves `Churn_classifier.pkl`. To serve a retrained model, copy `new_model.pkl` over it or point the prediction code at the new file. Unifying the two paths is on the roadmap.
 
## 📈 Results
 
> Replace these placeholders with the numbers from your latest run (`python main.py`).
 
| Metric | Score |
|---|---|
| Accuracy | _xx.x%_ |
| Precision (churn class) | _xx.x%_ |
| Recall (churn class) | _xx.x%_ |
| F1-score (churn class) | _xx.x%_ |
 
## 🗂️ Project Structure
 
```
mlops/
├── Churn_Modelling.csv       # Source dataset
├── data_loading.py           # Data loading & preprocessing
├── training.py               # Model training & prediction utilities
├── evaluation.py             # Accuracy, confusion matrix, classification report
├── main.py                   # Simple local train + evaluate script
├── pipeline_perfect.py       # Prefect flow: load → train → evaluate → save → serve
├── app.py                    # FastAPI app (/predict, /retrain)
├── customer_churn.ipynb      # Exploration notebook
└── requirement.txt           # Python dependencies
```
 
## 🛣️ Roadmap
 
ChurnGuard is a focused prototype with plenty of room to grow:
 
- [ ] Named-field request schema (Pydantic) instead of a positional feature list
- [ ] Single model path, so `/retrain` updates what `/predict` serves
- [ ] Automated tests and a CI workflow (GitHub Actions)
- [ ] Docker image for one-command deployment
- [ ] Experiment tracking with MLflow
- [ ] Scheduled retraining with Prefect deployments
 
## 🤝 Contributing
 
Ideas, issues, and pull requests are welcome. If you'd like to tackle something from the roadmap, open an issue and say hello.
 
## 📄 License
 
Add a `LICENSE` file (MIT is a popular choice for projects like this) and mention it here.
 
---
 
<div align="center">
 
**If ChurnGuard helps you, a ⭐ goes a long way.**
 
</div>
 