# Machine Learning Assignment - 2: Wine Quality Classification

## a. Problem Statement
The goal of this project is to build, evaluate, and compare multiple machine learning classification models to predict wine quality based on physicochemical properties. The task is framed as a binary classification problem to determine whether a given wine sample is of **High Quality** (target = 1) or **Low Quality** (target = 0). An interactive Streamlit web application is developed and deployed to showcase real-time model evaluation, predictions, and diagnostic visualizations.

---

## b. Dataset Description
- **Source:** UCI Machine Learning Repository (Wine Quality Dataset - Red Wine)
- **Target Variable:** `target` (Binary: 1 for `quality >= 6`, 0 for `quality < 6`)
- **Instances Count:** 1,599 samples
- **Feature Count:** 12 features (11 continuous chemical measurements + 1 engineered ratio feature)
- **Features Included:**
  1. `fixed acidity`
  2. `volatile acidity`
  3. `citric acid`
  4. `residual sugar`
  5. `chlorides`
  6. `free sulfur dioxide`
  7. `total sulfur dioxide`
  8. `density`
  9. `pH`
  10. `sulphates`
  11. `alcohol`
  12. `total_acidity` (Engineered feature: `fixed acidity + volatile acidity`)

---

## c. GitHub Repository Link
- **GitHub Repository:** [https://github.com/2025ac05431/ML_Assignment]
- **Live Streamlit App:** [https://mlassignment-pprabqnyf6krgagn9kszav.streamlit.app]

---

## d. Models Used & Performance Evaluation

### 1. Model Comparison Table

| ML Model Name | Accuracy | AUC | Precision | Recall | F1 | MCC |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Logistic Regression** | 0.7406 | 0.8240 | 0.7683 | 0.7368 | 0.7522 | 0.4808 |
| **Decision Tree** | 0.7469 | 0.7450 | 0.7586 | 0.7719 | 0.7652 | 0.4908 |
| **kNN** | 0.7250 | 0.8071 | 0.7456 | 0.7368 | 0.7412 | 0.4479 |
| **Gaussian Naive Bayes** | 0.7125 | 0.7852 | 0.7762 | 0.6491 | 0.7070 | 0.4358 |
| **Multinomial Naive Bayes** | 0.6719 | 0.8035 | 0.6299 | 0.9357 | 0.7529 | 0.3758 |
| **Random Forest (Ensemble)** | **0.7937** | **0.8951** | **0.8035** | **0.8129** | **0.8081** | **0.5852** |

---

### 2. Observations on Model Performance

| ML Model Name | Observation about model performance |
| :--- | :--- |
| **Logistic Regression** | Showed strong baseline linear performance with balanced Precision (0.7683) and Recall (0.7368). High AUC (0.8240) indicates good class separability after standard scaling. |
| **Decision Tree** | Achieved moderate accuracy (0.7469) and strong recall (0.7719), but lower AUC (0.7450) compared to probabilistic models due to step-wise decision boundaries susceptible to variance. |
| **kNN** | Delivered respectable performance (Accuracy: 0.7250, AUC: 0.8071) after feature scaling, effectively capturing local feature proximity for wine chemical clusters. |
| **Gaussian Naive Bayes** | Provided high Precision (0.7762) but lower Recall (0.6491) and Accuracy (0.7125), likely constrained by the strong assumption of feature independence across chemical properties. |
| **Multinomial Naive Bayes** | Exhibited the highest Recall overall (0.9357) after Min-Max scaling, but lowest overall Precision (0.6299) and Accuracy (0.6719), tending to over-predict the positive class. |
| **Random Forest (Ensemble)** | **Top Performing Model.** Captured non-linear interactions across chemical features effectively, leading across all key metrics (Accuracy: 0.7937, AUC: 0.8951, F1: 0.8081, MCC: 0.5852). |
| **Overall Winner for your dataset?** | **Random Forest (Ensemble)** is the clear overall winner. It outperforms all individual models across Accuracy, AUC, Precision, F1-Score, and MCC due to its robust ensemble tree architecture. |

---

## Project Structure
```text
.
├── app.py                   # Streamlit web application
├── requirements.txt         # Project dependencies
├── README.md                # Project documentation and summary
├── test_data.csv            # Sample test dataset for Streamlit uploader
└── model/                   # Serialized model artifacts
    ├── scaler.pkl
    ├── minmax_scaler.pkl
    ├── logistic_regression.pkl
    ├── decision_tree.pkl
    ├── knn.pkl
    ├── gaussian_naive_bayes.pkl
    ├── multinomial_naive_bayes.pkl
    └── random_forest.pkl
