from pathlib import Path

import joblib
import pandas as pd
import streamlit as st
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score
from sklearn.model_selection import train_test_split

BASE = Path(__file__).parent

st.set_page_config(page_title="Employee Attrition Predictor", layout="wide")


@st.cache_resource
def load_everything():
    df = pd.read_csv(BASE / "HR.csv")
    preprocessor = joblib.load(BASE / "preprocessor_tree.pkl")
    features = list(preprocessor.feature_names_in_)

    X, y = df[features], (df["Attrition"] == "Yes").astype(int)
    # Same split as the notebook
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )
    model = RandomForestClassifier(
        n_estimators=300, min_samples_leaf=5,
        class_weight="balanced", random_state=42,
    )
    model.fit(preprocessor.transform(X_train), y_train)

    pred = model.predict(preprocessor.transform(X_test))
    scores = {
        "Accuracy": accuracy_score(y_test, pred),
        "Precision (leavers)": precision_score(y_test, pred, zero_division=0),
        "Recall (leavers)": recall_score(y_test, pred),
    }
    return df[features], preprocessor, model, scores


data, preprocessor, model, scores = load_everything()

st.title("Employee Attrition Predictor")
st.write("Enter the employee details and click **Predict**.")

with st.sidebar:
    st.header("Model performance (test data)")
    for name, value in scores.items():
        st.metric(name, f"{value:.1%}")

with st.form("employee"):
    columns = st.columns(3)
    values = {}
    for i, col in enumerate(data.columns):
        series = data[col]
        with columns[i % 3]:
            if pd.api.types.is_numeric_dtype(series):
                values[col] = st.number_input(
                    col,
                    min_value=int(series.min()),
                    max_value=int(series.max()),
                    value=int(series.median()),
                )
            else:
                values[col] = st.selectbox(col, sorted(series.unique()))
    submitted = st.form_submit_button("Predict")

if submitted:
    row = pd.DataFrame([values])
    probability = model.predict_proba(preprocessor.transform(row))[0, 1]
    if probability >= 0.5:
        st.error("This employee is likely to leave.")
    else:
        st.success("This employee is likely to stay.")
    st.metric("Attrition risk score", f"{probability:.1%}")
    st.progress(float(probability))
