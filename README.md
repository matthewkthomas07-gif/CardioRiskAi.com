# CardioRisk AI 🫀

CardioRisk AI is a FastAPI-based machine learning application that predicts cardiovascular disease risk using patient health data. It also includes a chatbot interface and a web frontend.

---

## 🚀 Features

* Heart disease risk prediction using a trained ML model
* REST API built with FastAPI
* Chatbot interface for guided input
* Web frontend served directly from backend
* Medical glossary + model metrics endpoints

---

## 📦 Tech Stack

* Python 3.10+
* FastAPI
* Uvicorn
* scikit-learn
* Pandas
* Joblib
* HTML/CSS/JavaScript (frontend build)

---

## 🧠 Model Info

The ML model (`cardio_rf_model.pkl`) was trained using scikit-learn and requires:

* `scikit-learn==1.8.0`
* Matching scaler (`cardio_scaler.pkl`)

⚠️ Important: Version mismatch may break the model.

---

## 🛠️ Installation (Local Setup)

### 1. Clone the repository

```bash
git clone https://github.com/matthewkthomas07-gif/CardioRiskAi.com.git
cd CardioRiskAi.com/Heart_AI_Project
```

---

### 2. Install dependencies

```bash
python3 -m pip install -r requirements.txt
```

If needed, install required versions manually:

```bash
python3 -m pip install scikit-learn==1.8.0 uvicorn fastapi pandas joblib
```

---

### 3. Run the backend server

```bash
python3 -m uvicorn app:app --reload
```

---

### 4. Open the app

Once running, open:

```
http://127.0.0.1:8000
```

---

## 🔌 API Endpoints

### Health Check

```
GET /api/health
```

### Predict Risk

```
POST /api/predict
```

### Chat Interface

```
POST /api/chat
```

### Model Metrics

```
GET /api/metrics
```

### Medical Glossary

```
GET /api/glossary
```

---

## 🌐 Deployment (Render)

This project is deployed on Render. The service auto-deploys when changes are pushed to the main branch.

---

## ⚠️ Common Issues

### ❌ Model fails to load

Fix by ensuring correct sklearn version:

```bash
python3 -m pip install scikit-learn==1.8.0
```

### ❌ Port already in use

Kill existing process or restart terminal.

---

## 👨‍💻 Running Notes

* Always run using `uvicorn app:app --reload`
* Do NOT run `python app.py` (it will not start the server)
* Ensure model files exist:

  * `cardio_rf_model.pkl`
  * `cardio_scaler.pkl`

---

## 📁 Project Structure

```
Heart_AI_Project/
│
├── app.py
├── chat_bot.py
├── data_pipeline.py
├── cardio_rf_model.pkl
├── cardio_scaler.pkl
├── requirements.txt
│
├── website/
│   └── dist/
│
└── data/
```

---

## 💡 Author

Built as a cardio risk prediction system with ML + full-stack integration.
