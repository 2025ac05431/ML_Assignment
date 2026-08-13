import numpy as np
import os
import pandas as pd
import joblib
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, MinMaxScaler
# Import the 6 algorithms
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.naive_bayes import GaussianNB, MultinomialNB
from sklearn.ensemble import RandomForestClassifier
import streamlit as st
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (
    accuracy_score, roc_auc_score, precision_score,
    recall_score, f1_score, matthews_corrcoef,
    confusion_matrix, classification_report
)
# Page configuration
st.set_page_config(
    page_title="ML Classification Dashboard",
    page_icon="🍷",
    layout="wide"
)

st.title("🍷 Wine Quality Classification Dashboard")
st.markdown("Upload test dataset, select a model, and evaluate performance metrics in real-time.")

# Sidebar Controls
st.sidebar.header("1. Model Options")

# Mapping of displayed model names to their saved file names
MODEL_FILES = {
    "Logistic Regression": "model/logistic_regression.pkl",
    "Decision Tree": "model/decision_tree.pkl",
    "kNN": "model/knn.pkl",
    "Gaussian Naive Bayes": "model/gaussian_naive_bayes.pkl",
    "Multinomial Naive Bayes": "model/multinomial_naive_bayes.pkl",
    "Random Forest (Ensemble)": "model/random_forest.pkl"
}

selected_model_name = st.sidebar.selectbox(
    "Select ML Model",
    list(MODEL_FILES.keys())
)

st.sidebar.header("2. Upload Test Data")
uploaded_file = st.sidebar.file_uploader("Upload `test_data.csv`", type=["csv"])

# Helper function to load model and scalers safely
@st.cache_resource
def load_artifacts():
    scaler = joblib.load('model/scaler.pkl')
    minmax_scaler = joblib.load('model/minmax_scaler.pkl')
    models = {name: joblib.load(path) for name, path in MODEL_FILES.items()}
    return scaler, minmax_scaler, models

try:
    scaler, minmax_scaler, models = load_artifacts()
    model_loaded = True
except Exception as e:
    st.error(f"Error loading model files: {e}. Make sure model artifacts exist in `model/` folder.")
    model_loaded = False

if model_loaded:
    if uploaded_file is not None:
        # Read test data
        test_df = pd.read_csv(uploaded_file)

        st.subheader("📋 Raw Test Data Preview")
        st.dataframe(test_df.head(10), use_container_width=True)

        if 'target' in test_df.columns:
            X_test = test_df.drop(columns=['target'])
            y_test = test_df['target']

            # Select appropriate preprocessing
            if selected_model_name in ["Logistic Regression", "kNN"]:
                X_proc = scaler.transform(X_test)
            elif selected_model_name == "Multinomial Naive Bayes":
                X_proc = minmax_scaler.transform(X_test)
            else:
                X_proc = X_test.values

            # Model prediction
            current_model = models[selected_model_name]
            y_pred = current_model.predict(X_proc)
            y_prob = current_model.predict_proba(X_proc)[:, 1] if hasattr(current_model, "predict_proba") else None

            # Calculate metrics
            acc = accuracy_score(y_test, y_pred)
            prec = precision_score(y_test, y_pred)
            rec = recall_score(y_test, y_pred)
            f1 = f1_score(y_test, y_pred)
            mcc = matthews_corrcoef(y_test, y_pred)
            auc = roc_auc_score(y_test, y_prob) if y_prob is not None else 0.0

            # Display Metrics
            st.markdown("---")
            st.subheader(f"📊 Evaluation Metrics — {selected_model_name}")

            col1, col2, col3, col4, col5, col6 = st.columns(6)
            col1.metric("Accuracy", f"{acc:.4f}")
            col2.metric("AUC", f"{auc:.4f}")
            col3.metric("Precision", f"{prec:.4f}")
            col4.metric("Recall", f"{rec:.4f}")
            col5.metric("F1 Score", f"{f1:.4f}")
            col6.metric("MCC", f"{mcc:.4f}")

            st.markdown("---")

            # Confusion Matrix and Classification Report Side-by-Side
            col_left, col_right = st.columns(2)

            with col_left:
                st.subheader("🧩 Confusion Matrix")
                cm = confusion_matrix(y_test, y_pred)
                fig, ax = plt.subplots(figsize=(5, 4))
                sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=ax,
                            xticklabels=['Low Quality', 'High Quality'],
                            yticklabels=['Low Quality', 'High Quality'])
                ax.set_xlabel('Predicted')
                ax.set_ylabel('Actual')
                st.pyplot(fig)

            with col_right:
                st.subheader("📑 Classification Report")
                report_dict = classification_report(y_test, y_pred, output_dict=True)
                report_df = pd.DataFrame(report_dict).transpose()
                st.dataframe(report_df.style.highlight_max(axis=0), use_container_width=True)

        else:
            st.error("Uploaded CSV must contain a `'target'` column for evaluation.")
    else:
        st.info("👈 Please upload `test_data.csv` using the sidebar to run model predictions.")
