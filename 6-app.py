"""Streamlit app for the Smart Recruitment Assistant.

Rebuilds the same preprocessing and the two models used in the notebook
(Logistic Regression and Random Forest) on aug_train.csv, then predicts whether
a candidate is looking for a job change and ranks candidates from a CSV.
"""

from pathlib import Path

import pandas as pd
import streamlit as st
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

DATA_PATH = Path(__file__).resolve().parent / "aug_train.csv"

NUMERIC_FEATURES = ["city_development_index", "training_hours", "experience"]
CATEGORICAL_FEATURES = [
    "city",
    "gender",
    "relevent_experience",
    "enrolled_university",
    "education_level",
    "major_discipline",
    "company_size",
    "company_type",
    "last_new_job",
]
FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES

st.set_page_config(page_title="Smart Recruitment Assistant", page_icon="🧑‍💼", layout="wide")


def clean(df: pd.DataFrame) -> pd.DataFrame:
    """Same experience conversion as the notebook: '<1' -> 0, '>20' -> 21."""
    df = df.copy()
    df["experience"] = pd.to_numeric(
        df["experience"].replace({"<1": 0, ">20": 21}), errors="coerce"
    )
    return df


def build_pipeline(model) -> Pipeline:
    numeric = Pipeline([("imputer", SimpleImputer(strategy="median")), ("scaler", StandardScaler())])
    categorical = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("encoder", OneHotEncoder(handle_unknown="ignore")),
        ]
    )
    pre = ColumnTransformer(
        [("num", numeric, NUMERIC_FEATURES), ("cat", categorical, CATEGORICAL_FEATURES)]
    )
    return Pipeline([("preprocessing", pre), ("model", model)])


@st.cache_data
def load_data() -> pd.DataFrame:
    if not DATA_PATH.exists():
        raise FileNotFoundError(
            "aug_train.csv not found. Download the HR Analytics: Job Change of Data "
            "Scientists dataset and place aug_train.csv next to app.py."
        )
    df = pd.read_csv(DATA_PATH)
    df = df.drop(columns=["enrollee_id"], errors="ignore")
    return clean(df)


@st.cache_resource
def train_models():
    df = load_data()
    x = df[FEATURES]
    y = df["target"]
    x_train, x_test, y_train, y_test = train_test_split(
        x, y, test_size=0.2, random_state=42, stratify=y
    )
    models = {
        "Logistic Regression": build_pipeline(
            LogisticRegression(max_iter=1000, class_weight="balanced")
        ),
        "Random Forest": build_pipeline(
            RandomForestClassifier(n_estimators=100, random_state=42, class_weight="balanced")
        ),
    }
    rows = []
    for name, pipe in models.items():
        pipe.fit(x_train, y_train)
        pred = pipe.predict(x_test)
        rows.append(
            {
                "Model": name,
                "Accuracy": accuracy_score(y_test, pred),
                "Precision": precision_score(y_test, pred),
                "Recall": recall_score(y_test, pred),
                "F1 Score": f1_score(y_test, pred),
            }
        )
    return models, pd.DataFrame(rows).set_index("Model")


def options(df: pd.DataFrame, col: str) -> list:
    return sorted(df[col].dropna().astype(str).unique().tolist())


st.title("Smart Recruitment Assistant")
st.caption("Predict whether a candidate is looking for a job change (HR Analytics dataset).")

try:
    data = load_data()
except FileNotFoundError as exc:
    st.error(str(exc))
    st.stop()

with st.spinner("Training models on the dataset (first run only)..."):
    models, metrics = train_models()

model_name = st.sidebar.radio("Model", list(models.keys()))
st.sidebar.markdown("**Test-set metrics (20% stratified split, random_state=42)**")
st.sidebar.dataframe(metrics.style.format("{:.3f}"))

tab_single, tab_rank, tab_data = st.tabs(["Single candidate", "Rank candidates (CSV)", "Dataset overview"])

with tab_single:
    st.subheader("Candidate profile")
    c1, c2, c3 = st.columns(3)
    with c1:
        city = st.selectbox("City", options(data, "city"))
        cdi = st.slider(
            "City development index",
            float(data["city_development_index"].min()),
            float(data["city_development_index"].max()),
            float(data["city_development_index"].median()),
            0.001,
        )
        gender = st.selectbox("Gender", options(data, "gender"))
        experience = st.slider("Years of experience (21 = more than 20)", 0, 21, 5)
    with c2:
        relevant = st.selectbox("Relevant experience", options(data, "relevent_experience"))
        enrolled = st.selectbox("Enrolled university", options(data, "enrolled_university"))
        education = st.selectbox("Education level", options(data, "education_level"))
        major = st.selectbox("Major discipline", options(data, "major_discipline"))
    with c3:
        size = st.selectbox("Company size", options(data, "company_size"))
        ctype = st.selectbox("Company type", options(data, "company_type"))
        last_job = st.selectbox("Years since last new job", options(data, "last_new_job"))
        hours = st.slider("Training hours", 1, int(data["training_hours"].max()), 47)

    if st.button("Predict", type="primary"):
        row = pd.DataFrame(
            [
                {
                    "city": city,
                    "city_development_index": cdi,
                    "gender": gender,
                    "relevent_experience": relevant,
                    "enrolled_university": enrolled,
                    "education_level": education,
                    "major_discipline": major,
                    "experience": experience,
                    "company_size": size,
                    "company_type": ctype,
                    "last_new_job": last_job,
                    "training_hours": hours,
                }
            ]
        )[FEATURES]
        pipe = models[model_name]
        prob = float(pipe.predict_proba(row)[0, 1])
        label = int(pipe.predict(row)[0])
        st.metric("Probability of looking for a job change", f"{prob:.1%}")
        if label == 1:
            st.warning("Predicted: looking for a job change.")
        else:
            st.success("Predicted: not looking for a job change.")
        st.caption(
            "Model output from a classifier trained on a public dataset. "
            "It is not a decision about a person."
        )

with tab_rank:
    st.subheader("Rank candidates by probability of job change")
    st.write("Upload a CSV with the same columns as `aug_train.csv` (`enrollee_id` and `target` are optional).")
    uploaded = st.file_uploader("Candidates CSV", type="csv")
    top_n = st.number_input("Show top N", min_value=1, max_value=500, value=10)
    if uploaded is not None:
        cand = pd.read_csv(uploaded)
        missing = [c for c in FEATURES if c not in cand.columns]
        if missing:
            st.error(f"Missing columns: {', '.join(missing)}")
        else:
            cand = clean(cand)
            cand["Probability"] = models[model_name].predict_proba(cand[FEATURES])[:, 1]
            ranked = cand.sort_values("Probability", ascending=False)
            st.dataframe(ranked.head(int(top_n)))
            st.download_button(
                "Download full ranking (CSV)",
                ranked.to_csv(index=False).encode("utf-8"),
                "candidate_ranking.csv",
                "text/csv",
            )

with tab_data:
    st.subheader("Dataset overview")
    total = len(data)
    looking = int((data["target"] == 1).sum())
    m1, m2, m3 = st.columns(3)
    m1.metric("Total candidates", f"{total:,}")
    m2.metric("Looking for job change", f"{looking:,}")
    m3.metric("Not looking", f"{total - looking:,}")
    st.write("Average training hours:", round(data["training_hours"].mean(), 2))
    st.write("Average city development index:", round(data["city_development_index"].mean(), 2))
    st.bar_chart(data["target"].value_counts().rename({0.0: "Not looking", 1.0: "Looking"}))
    st.dataframe(data.head(20))
