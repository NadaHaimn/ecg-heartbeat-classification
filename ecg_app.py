"""Streamlit demo for MIT-BIH ECG Heartbeat Classification."""

import numpy as np
import pandas as pd
import streamlit as st
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report
from sklearn.model_selection import train_test_split

CLASS_LABELS = {
    0: "Normal (N)",
    1: "Supraventricular (S)",
    2: "Ventricular (V)",
    3: "Fusion (F)",
    4: "Unknown / Paced (Q)",
}

st.set_page_config(page_title="ECG Heartbeat Classifier", page_icon="❤️", layout="wide")
st.title("❤️ MIT-BIH ECG Heartbeat Arrhythmia Classifier")
st.write(
    "Upload a MIT-BIH ECG CSV (187 signal samples + class label) to explore heartbeat waveforms and train/evaluate a fast Random Forest classifier."
)

uploaded = st.file_uploader("Upload MIT-BIH CSV (e.g. mitbih_test.csv)", type=["csv"])

if uploaded is not None:
    df = pd.read_csv(uploaded, header=None)
    st.success(f"Loaded {len(df):,} heartbeat samples with {df.shape[1] - 1} signal points each.")

    target_col = df.columns[-1]
    X = df.iloc[:, :-1].values
    y = df[target_col].astype(int).values

    c1, c2 = st.columns([1.2, 1])
    with c1:
        idx = st.slider("Inspect ECG Waveform Index", 0, len(df) - 1, 0)
        label_name = CLASS_LABELS.get(int(y[idx]), str(y[idx]))
        st.caption(f"Sample #{idx} — Class: **{label_name}**")
        st.line_chart(X[idx])
    with c2:
        st.caption("Class Distribution")
        counts = pd.Series([CLASS_LABELS.get(int(v), str(v)) for v in y]).value_counts()
        st.bar_chart(counts)

    if st.button("Train & Evaluate Random Forest", type="primary"):
        sample_n = min(len(df), 10000)
        X_sub, y_sub = X[:sample_n], y[:sample_n]
        X_tr, X_te, y_tr, y_te = train_test_split(X_sub, y_sub, test_size=0.2, random_state=42, stratify=y_sub)
        with st.spinner("Training RandomForestClassifier..."):
            clf = RandomForestClassifier(n_estimators=100, max_depth=20, n_jobs=-1, random_state=42)
            clf.fit(X_tr, y_tr)
            preds = clf.predict(X_te)
        acc = accuracy_score(y_te, preds)
        st.metric("Test Accuracy", f"{acc * 100:.2f}%")
        st.code(classification_report(y_te, preds), language="text")
else:
    st.info("Upload `mitbih_test.csv` or `mitbih_train.csv` to visualize ECG waveforms and run classification.")
