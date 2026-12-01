import sqlite3
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from ucimlrepo import fetch_ucirepo
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, confusion_matrix, classification_report
)
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_validate
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

st.set_page_config(
    page_title="CreditGuard | Portfolio Analytics",
    page_icon="📊",
    layout="wide"
)

DB_PATH = Path("creditguard.db")
RANDOM_STATE = 42

st.markdown("""
<style>
    .block-container {padding-top: 1.4rem; padding-bottom: 2rem;}
    [data-testid="stMetric"] {
        background: #f4f7fb; padding: 14px 16px;
        border-radius: 10px; border: 1px solid #e3e9f2;
    }
    .small-note {font-size: 0.82rem; color: #667085;}
</style>
""", unsafe_allow_html=True)


@st.cache_data(show_spinner="Downloading the public UCI credit-default dataset...")
def load_uci_data():
    """Fetch the UCI Default of Credit Card Clients dataset."""
    dataset = fetch_ucirepo(id=350)
    X = dataset.data.features.copy()
    y = dataset.data.targets.copy()
    if isinstance(y, pd.DataFrame):
        y = y.iloc[:, 0]
    df = X.copy()
    df["DEFAULT_NEXT_MONTH"] = pd.to_numeric(y, errors="coerce").values
    df = df.dropna(subset=["DEFAULT_NEXT_MONTH"])
    df["DEFAULT_NEXT_MONTH"] = df["DEFAULT_NEXT_MONTH"].astype(int)
    return df


def normalize_columns(df):
    """Normalize UCI feature names and remove an identifier column."""
    df = df.copy()
    df.columns = [str(c).strip().upper().replace(" ", "_") for c in df.columns]
    # Some versions expose generic X1...X23 names. Map them to documented names.
    generic = {f"X{i}": name for i, name in enumerate([
        "LIMIT_BAL", "SEX", "EDUCATION", "MARRIAGE", "AGE",
        "PAY_0", "PAY_2", "PAY_3", "PAY_4", "PAY_5", "PAY_6",
        "BILL_AMT1", "BILL_AMT2", "BILL_AMT3", "BILL_AMT4",
        "BILL_AMT5", "BILL_AMT6", "PAY_AMT1", "PAY_AMT2",
        "PAY_AMT3", "PAY_AMT4", "PAY_AMT5", "PAY_AMT6"
    ], start=1)}
    df = df.rename(columns=generic)
    target_candidates = [
        c for c in df.columns
        if "DEFAULT" in c and ("NEXT" in c or "PAYMENT" in c)
    ]
    if "DEFAULT_NEXT_MONTH" not in df.columns and target_candidates:
        df = df.rename(columns={target_candidates[0]: "DEFAULT_NEXT_MONTH"})
    if "ID" in df.columns:
        df = df.drop(columns=["ID"])
    return df


@st.cache_resource(show_spinner="Preparing data, training models and calculating evaluation metrics...")
def prepare_project():
    raw = normalize_columns(load_uci_data())

    if "DEFAULT_NEXT_MONTH" not in raw.columns:
        raise ValueError(
            "Could not identify the target column. Check the downloaded UCI dataset schema."
        )

    # Capture pre-cleaning quality metrics before removing duplicate records.
    original_rows = int(len(raw))
    raw = raw.replace([np.inf, -np.inf], np.nan)
    missing_cells_before = int(raw.isna().sum().sum())
    duplicate_rows_removed = int(raw.duplicated().sum())
    raw = raw.drop_duplicates().reset_index(drop=True)
    final_rows = int(len(raw))
    data_quality = {
        "Original rows": original_rows,
        "Duplicate rows removed": duplicate_rows_removed,
        "Final rows after deduplication": final_rows,
        "Columns including target": int(raw.shape[1]),
        "Missing cells before model imputation": missing_cells_before,
    }

    y = raw["DEFAULT_NEXT_MONTH"].astype(int)
    X = raw.drop(columns=["DEFAULT_NEXT_MONTH"])

    # Exclude direct demographic attributes from the demonstration model.
    # This is a simple fairness-conscious feature policy, not proof of fairness.
    excluded = ["SEX", "EDUCATION", "MARRIAGE", "AGE", "ID"]
    X = X.drop(columns=[c for c in excluded if c in X.columns], errors="ignore")

    # Retain numeric fields and impute any missing values inside each training pipeline.
    X = X.select_dtypes(include=[np.number])
    numeric_features = list(X.columns)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=RANDOM_STATE, stratify=y
    )

    logistic = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
        ("model", LogisticRegression(max_iter=1500, class_weight="balanced"))
    ])

    forest = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="median")),
        ("model", RandomForestClassifier(
            n_estimators=160, max_depth=10, min_samples_leaf=5,
            class_weight="balanced", random_state=RANDOM_STATE, n_jobs=-1
        ))
    ])

    models = {"Logistic Regression": logistic, "Random Forest": forest}
    results = []
    fitted = {}

    for name, model in models.items():
        model.fit(X_train, y_train)
        pred = model.predict(X_test)
        prob = model.predict_proba(X_test)[:, 1]
        fitted[name] = model
        results.append({
            "Model": name,
            "Accuracy": accuracy_score(y_test, pred),
            "Precision": precision_score(y_test, pred, zero_division=0),
            "Recall": recall_score(y_test, pred, zero_division=0),
            "F1": f1_score(y_test, pred, zero_division=0),
            "ROC-AUC": roc_auc_score(y_test, prob)
        })

    metrics = pd.DataFrame(results).sort_values("ROC-AUC", ascending=False)

    # Five-fold stratified cross-validation on the training partition only.
    # The final holdout test set remains untouched for the headline test metrics.
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    cv_rows = []
    scoring = {
        "roc_auc": "roc_auc",
        "precision": "precision",
        "recall": "recall",
        "f1": "f1",
    }
    for name, model in models.items():
        cv_result = cross_validate(
            model, X_train, y_train, cv=cv, scoring=scoring,
            n_jobs=1, return_train_score=False
        )
        cv_rows.append({
            "Model": name,
            "ROC-AUC mean": cv_result["test_roc_auc"].mean(),
            "ROC-AUC std": cv_result["test_roc_auc"].std(),
            "Precision mean": cv_result["test_precision"].mean(),
            "Recall mean": cv_result["test_recall"].mean(),
            "F1 mean": cv_result["test_f1"].mean(),
        })
    cv_metrics = pd.DataFrame(cv_rows)

    best_name = metrics.iloc[0]["Model"]
    best_model = fitted[best_name]
    best_prob = best_model.predict_proba(X_test)[:, 1]
    best_pred = (best_prob >= 0.50).astype(int)

    scored = X_test.copy()
    scored["ACTUAL_DEFAULT"] = y_test.values
    scored["PREDICTED_DEFAULT_PROBABILITY"] = best_prob
    scored["PREDICTED_DEFAULT"] = best_pred
    scored["RISK_SEGMENT"] = pd.cut(
        best_prob,
        bins=[-0.001, 0.20, 0.50, 1.001],
        labels=["Lower predicted risk", "Moderate predicted risk", "Higher predicted risk"]
    ).astype(str)

    # Save a reproducible processed-data snapshot and evaluation results in SQLite.
    with sqlite3.connect(DB_PATH) as conn:
        raw.to_sql("credit_customers", conn, if_exists="replace", index=False)
        scored.to_sql("test_set_predictions", conn, if_exists="replace", index=False)
        metrics.to_sql("model_metrics", conn, if_exists="replace", index=False)
        cv_metrics.to_sql("cross_validation_metrics", conn, if_exists="replace", index=False)

    # Feature importance for the Random Forest model.
    rf = fitted["Random Forest"].named_steps["model"]
    importances = pd.DataFrame({
        "Feature": numeric_features,
        "Importance": rf.feature_importances_
    }).sort_values("Importance", ascending=False).head(12)

    return (raw, y, metrics, cv_metrics, best_name, best_model, scored,
            importances, X_test.columns.tolist(), data_quality)


try:
    (df, target, metrics, cv_metrics, best_name, best_model, scored,
     importances, feature_cols, data_quality) = prepare_project()
except Exception as exc:
    st.error(f"Project initialization failed: {exc}")
    st.info(
        "Check your internet connection. The first run downloads the UCI dataset. "
        "You can also install dependencies again with: pip install -r requirements.txt"
    )
    st.stop()

st.title("📊 CreditGuard")
st.caption("Credit Card Default Risk & Portfolio Analytics | Educational portfolio project")

st.warning(
    "Research/education only. This uses a historical Taiwan credit-card dataset (2005), "
    "not Bank of America data. Predictions and risk bands are illustrative and must not "
    "be used for real lending, underwriting or customer decisions."
)

# Sidebar controls
st.sidebar.header("Portfolio filters")
min_limit, max_limit = int(df["LIMIT_BAL"].min()), int(df["LIMIT_BAL"].max())
limit_range = st.sidebar.slider(
    "Credit limit range (NT dollars)",
    min_value=min_limit, max_value=max_limit,
    value=(min_limit, max_limit)
)
filtered = df[df["LIMIT_BAL"].between(*limit_range)]
if filtered.empty:
    filtered = df.copy()

# Portfolio KPIs
total = len(filtered)
defaults = int(filtered["DEFAULT_NEXT_MONTH"].sum())
default_rate = defaults / total if total else 0
avg_limit = filtered["LIMIT_BAL"].mean()

c1, c2, c3, c4 = st.columns(4)
c1.metric("Customers in view", f"{total:,}")
c2.metric("Observed defaults", f"{defaults:,}")
c3.metric("Observed default rate", f"{default_rate:.1%}")
c4.metric("Average credit limit", f"NT$ {avg_limit:,.0f}")

st.caption("Portfolio KPIs are calculated on the selected historical dataset records.")

tab1, tab2, tab3, tab4 = st.tabs([
    "Portfolio Overview", "Risk Modelling", "Customer Risk Segments", "Data & SQL"
])

with tab1:
    left, right = st.columns(2)
    with left:
        counts = filtered["DEFAULT_NEXT_MONTH"].value_counts().reindex([0, 1], fill_value=0)
        fig = px.pie(
            names=["No observed default", "Observed default"],
            values=[int(counts.get(0, 0)), int(counts.get(1, 0))],
            hole=0.55, title="Observed next-month default distribution"
        )
        st.plotly_chart(fig, use_container_width=True)
    with right:
        if "PAY_0" in filtered.columns:
            pay = filtered.groupby("PAY_0", as_index=False)["DEFAULT_NEXT_MONTH"].mean()
            pay["Observed default rate"] = pay["DEFAULT_NEXT_MONTH"] * 100
            fig = px.bar(
                pay, x="PAY_0", y="Observed default rate",
                title="Observed default rate by most recent repayment status",
                labels={"PAY_0": "PAY_0 repayment status", "Observed default rate": "Default rate (%)"}
            )
            st.plotly_chart(fig, use_container_width=True)

    if all(c in filtered.columns for c in ["BILL_AMT1", "PAY_AMT1"]):
        chart = filtered[["BILL_AMT1", "PAY_AMT1", "DEFAULT_NEXT_MONTH"]].copy()
        chart = chart.rename(columns={
            "BILL_AMT1": "Latest bill amount",
            "PAY_AMT1": "Latest payment amount",
            "DEFAULT_NEXT_MONTH": "Observed default"
        })
        fig = px.scatter(
            chart.sample(min(2500, len(chart)), random_state=42),
            x="Latest bill amount", y="Latest payment amount",
            color="Observed default", opacity=0.55,
            title="Bill amount vs payment amount (sample of records)"
        )
        st.plotly_chart(fig, use_container_width=True)

with tab2:
    st.subheader("Model comparison")
    st.dataframe(
        metrics.style.format({
            "Accuracy": "{:.3f}", "Precision": "{:.3f}",
            "Recall": "{:.3f}", "F1": "{:.3f}", "ROC-AUC": "{:.3f}"
        }),
        use_container_width=True, hide_index=True
    )
    st.success(f"Highest ROC-AUC in this test run: {best_name}")

    cm = confusion_matrix(
        scored["ACTUAL_DEFAULT"], scored["PREDICTED_DEFAULT"], labels=[0, 1]
    )
    fig = go.Figure(data=go.Heatmap(
        z=cm, x=["Predicted: No", "Predicted: Yes"],
        y=["Actual: No", "Actual: Yes"], text=cm,
        texttemplate="%{text}", colorscale="Blues"
    ))
    fig.update_layout(title="Confusion matrix – selected model", xaxis_title="", yaxis_title="")
    st.plotly_chart(fig, use_container_width=True)

    fig = px.bar(
        importances, x="Importance", y="Feature", orientation="h",
        title="Random Forest: top feature importances"
    )
    fig.update_layout(yaxis={"categoryorder": "total ascending"})
    st.plotly_chart(fig, use_container_width=True)
    st.markdown("### Five-fold stratified cross-validation")
    st.dataframe(
        cv_metrics.style.format({
            "ROC-AUC mean": "{:.3f}", "ROC-AUC std": "{:.3f}",
            "Precision mean": "{:.3f}", "Recall mean": "{:.3f}",
            "F1 mean": "{:.3f}"
        }),
        use_container_width=True, hide_index=True
    )
    st.caption(
        "Cross-validation is performed on the training partition only. The held-out test "
        "partition is reserved for the model-comparison metrics above."
    )

    st.markdown("### Classification threshold analysis")
    threshold_rows = []
    for threshold in [0.30, 0.40, 0.50, 0.60, 0.70]:
        threshold_pred = (scored["PREDICTED_DEFAULT_PROBABILITY"] >= threshold).astype(int)
        threshold_rows.append({
            "Threshold": threshold,
            "Precision": precision_score(scored["ACTUAL_DEFAULT"], threshold_pred, zero_division=0),
            "Recall": recall_score(scored["ACTUAL_DEFAULT"], threshold_pred, zero_division=0),
            "F1": f1_score(scored["ACTUAL_DEFAULT"], threshold_pred, zero_division=0),
            "Predicted defaults": int(threshold_pred.sum())
        })
    threshold_df = pd.DataFrame(threshold_rows)
    st.dataframe(
        threshold_df.style.format({
            "Threshold": "{:.2f}", "Precision": "{:.3f}",
            "Recall": "{:.3f}", "F1": "{:.3f}"
        }),
        use_container_width=True, hide_index=True
    )
    fig = px.line(
        threshold_df, x="Threshold", y=["Precision", "Recall", "F1"],
        markers=True, title="Precision, recall and F1 across classification thresholds"
    )
    st.plotly_chart(fig, use_container_width=True)
    st.caption(
        "Lower thresholds generally flag more accounts and may increase recall while "
        "reducing precision. Threshold choice requires business-cost analysis; no threshold "
        "here is presented as a validated lending policy."
    )

    st.caption(
        "Feature importance is model-specific and does not establish causality. "
        "Headline test metrics use a 0.50 classification threshold."
    )

with tab3:
    st.subheader("Predicted risk segments on the held-out test set")
    segment_counts = scored["RISK_SEGMENT"].value_counts().rename_axis("Risk segment").reset_index(name="Customers")
    fig = px.bar(
        segment_counts, x="Risk segment", y="Customers", color="Risk segment",
        title="Distribution of illustrative predicted-risk bands"
    )
    st.plotly_chart(fig, use_container_width=True)

    st.markdown("**View sample scored records**")
    show_cols = [c for c in [
        "LIMIT_BAL", "PAY_0", "PAY_2", "BILL_AMT1", "PAY_AMT1",
        "PREDICTED_DEFAULT_PROBABILITY", "RISK_SEGMENT", "ACTUAL_DEFAULT"
    ] if c in scored.columns]
    st.dataframe(
        scored[show_cols].head(30).style.format({
            "PREDICTED_DEFAULT_PROBABILITY": "{:.1%}"
        }),
        use_container_width=True
    )
    st.download_button(
        "Download scored test records (CSV)",
        data=scored.to_csv(index=False).encode("utf-8"),
        file_name="creditguard_scored_test_records.csv",
        mime="text/csv"
    )
    st.caption(
        "Risk bands are illustrative thresholds on model scores, not approved credit-risk grades."
    )

with tab4:
    st.subheader("Data quality and database")
    quality = pd.DataFrame({
        "Check": list(data_quality.keys()) + ["Target values", "Model input features"],
        "Result": list(data_quality.values()) + [
            str(sorted(df["DEFAULT_NEXT_MONTH"].unique().tolist())),
            str(len(feature_cols))
        ]
    })
    st.dataframe(quality, use_container_width=True, hide_index=True)

    st.markdown("**SQLite tables created by the application**")
    st.code(
        "credit_customers\n"
        "test_set_predictions\n"
        "model_metrics\n"
        "cross_validation_metrics",
        language="text"
    )
    st.markdown("**Example SQL: observed default rate by repayment status**")
    st.code("""
SELECT PAY_0,
       COUNT(*) AS customer_count,
       AVG(DEFAULT_NEXT_MONTH) AS observed_default_rate
FROM credit_customers
GROUP BY PAY_0
ORDER BY PAY_0;
""", language="sql")

    with sqlite3.connect(DB_PATH) as conn:
        sql_result = pd.read_sql_query("""
            SELECT PAY_0,
                   COUNT(*) AS customer_count,
                   ROUND(AVG(DEFAULT_NEXT_MONTH), 4) AS observed_default_rate
            FROM credit_customers
            GROUP BY PAY_0
            ORDER BY PAY_0
        """, conn)
    st.dataframe(sql_result, use_container_width=True, hide_index=True)

    st.markdown("**Cross-validation results are also persisted in SQLite**")
    with sqlite3.connect(DB_PATH) as conn:
        cv_sql_result = pd.read_sql_query("SELECT * FROM cross_validation_metrics", conn)
    st.dataframe(cv_sql_result, use_container_width=True, hide_index=True)

st.divider()
st.caption(
    "Dataset: Yeh, I. (2009), Default of Credit Card Clients, UCI Machine Learning Repository, "
    "DOI: 10.24432/C55S3H. Dataset license: CC BY 4.0. "
    "This project is an independent educational analysis and is not affiliated with UCI or any bank."
)
