# 🚴 Swiggy Delivery Time Prediction — End-to-End MLOps System

<p align="center">
  <img src="https://img.shields.io/badge/Swiggy-Delivery_Time_Prediction-orange?style=for-the-badge&logo=swiggy&logoColor=white" alt="Swiggy Delivery Time Prediction" width="500">
</p>

<p align="center">
  <img src="https://img.shields.io/badge/FastAPI-Live-green?style=for-the-badge&logo=fastapi&logoColor=white" alt="FastAPI">
  <img src="https://img.shields.io/badge/Machine_Learning-Regression-blue?style=for-the-badge&logo=scikit-learn&logoColor=white" alt="Machine Learning">
  <img src="https://img.shields.io/badge/MLOps-DVC%20%7C%20MLflow-purple?style=for-the-badge" alt="MLOps">
  <img src="https://img.shields.io/badge/Docker-Containerized-2496ED?style=for-the-badge&logo=docker&logoColor=white" alt="Docker">
  <img src="https://img.shields.io/badge/HuggingFace-Spaces-yellow?style=for-the-badge&logo=huggingface&logoColor=black" alt="Hugging Face">
</p>



An end-to-end **production-grade machine learning system** that predicts food delivery time (in minutes) using real-world logistics data.  
The project follows modern **MLOps best practices** with automated pipelines, experiment tracking, containerized inference, CI/CD, and live deployment.

---

## 🚀 Live Demo (Production API)

- **Swagger UI:**  
  👉 https://dystopiareloaded7-swiggy-delivery-time-pred-api.hf.space/docs
- **Health Check:**  
  👉 https://dystopiareloaded7-swiggy-delivery-time-pred-api.hf.space/health

---

## 🧠 Problem Statement

Food delivery platforms need accurate delivery time estimates to:
- Improve customer experience
- Optimize logistics
- Reduce cancellations and SLA breaches

This project predicts **delivery time (in minutes)** using:
- Rider attributes
- Traffic & weather conditions
- Distance & delivery context
- Temporal features

---

## 🏗️ System Architecture (High Level)

- Raw Data  
  ↓
- Data Cleaning & Feature Engineering (DVC)  
  ↓
- Model Training (RF + LightGBM Stacking)  
  ↓
- Experiment Tracking (MLflow)  
  ↓
- FastAPI Inference Service  
  ↓
- Docker Image  
  ↓
- GitHub Actions CI/CD  
  ↓
- Hugging Face Space (Live API)


---

## 🧪 Model Details

- **Algorithms**
  - Random Forest Regressor
  - LightGBM Regressor
  - Stacking Regressor (meta-learner)
- **Target Transformation**
  - PowerTransformer for stable regression
- **Evaluation Metrics**
  - MAE
  - R² Score
  - Cross-validated MAE

---

## ⚙️ MLOps Features

✔ Modular pipeline using **Cookiecutter Data Science**  
✔ **DVC** for data versioning & reproducibility  
✔ **MLflow** for experiment tracking & model artifacts  
✔ **FastAPI** for production inference  
✔ **Docker** for environment consistency  
✔ **GitHub Actions** for CI/CD automation  
✔ **Hugging Face Spaces** for live deployment  

---

## 🔄 CI/CD Workflow

On every push to `main`:

1. Docker image is built
2. Image is pushed to Docker Hub
3. Hugging Face Space is updated automatically
4. Space rebuilds and serves the latest model

No manual deployment steps required.

---

## 📡 API Usage

### `POST /predict`

**Request Example**
```json
{
  "age": 29,
  "ratings": 4.4,
  "pickup_time_minutes": 11,
  "distance": 6.8,
  "vehicle_condition": 3,
  "multiple_deliveries": 0,
  "is_weekend": 0,
  "weather": "sunny",
  "traffic": "medium",
  "type_of_order": "meal",
  "type_of_vehicle": "motorcycle",
  "festival": "no",
  "city_type": "urban",
  "order_time_of_day": "evening",
  "distance_type": "medium"
}
```

**Response**
```json
{
  "delivery_time_minutes": 34.54
}

```
## 📂 Project Structure
```markdown

├── data
│   ├── raw              # Original dataset
│   ├── cleaned          # Cleaned data
│   ├── interim          # Train / test splits
│   └── processed        # Model-ready data
│
├── models               # Saved models & preprocessors
│
├── src
│   ├── data             # Data cleaning & preparation
│   ├── features         # Feature engineering & preprocessing
│   ├── models           # Training & evaluation scripts
│
├── app                  # FastAPI application
│
├── .github/workflows    # CI/CD pipelines
├── Dockerfile           # Docker image for inference
├── dvc.yaml             # DVC pipeline definition
├── params.yaml          # Model & pipeline parameters
└── README.md

```
## 🛠️ Tech Stack

- **Language:** Python  
- **ML:** Scikit-learn, LightGBM  
- **Data:** Pandas, NumPy  
- **MLOps:** DVC, MLflow  
- **API:** FastAPI  
- **Deployment:** Docker, Hugging Face Spaces  
- **CI/CD:** GitHub Actions  
- **Version Control:** Git, GitHub  

---

## 📈 Why This Project Matters

Unlike typical ML notebooks, this project:

- Ships a **live production API**
- Uses **real MLOps tooling**
- Implements **automated deployment**
- Demonstrates **industry-ready practices**

This reflects how ML systems are built and deployed in real companies.

---

## 👤 Author

**Kaustav Roy Chowdhury**  
Machine Learning / MLOps Enthusiast  
[Github](https://github.com/KaustavWayne)
[Hugging Face](https://huggingface.co/dystopiareloaded7)
---

## ⭐ Acknowledgements

Project structure inspired by  
[Cookiecutter Data Science](https://drivendata.github.io/cookiecutter-data-science/)
