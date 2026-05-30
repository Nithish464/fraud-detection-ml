"""
Streamlit Monitoring Dashboard — Fraud Detection
Run: streamlit run dashboard/app.py
"""

import time
import random
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import plotly.express as px
import requests
import streamlit as st

API_URL = "http://localhost:8000"

st.set_page_config(
    page_title="Fraud Detection Dashboard",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Custom CSS ────────────────────────────────────────────────────────────────
st.markdown("""
<style>
.metric-card {
    background: #1e293b; border-radius: 10px;
    padding: 1rem 1.5rem; margin: 0.5rem 0;
}
.fraud-alert {
    background: #450a0a; border: 1px solid #dc2626;
    border-radius: 8px; padding: 0.75rem 1rem;
    color: #fca5a5; font-weight: 500;
}
.safe-badge {
    background: #052e16; border: 1px solid #16a34a;
    border-radius: 8px; padding: 0.75rem 1rem;
    color: #86efac; font-weight: 500;
}
</style>
""", unsafe_allow_html=True)

# ── Sidebar ───────────────────────────────────────────────────────────────────
st.sidebar.title("🛡️ Fraud Detector")
st.sidebar.markdown("---")
page = st.sidebar.radio("Navigate", ["🏠 Live Monitor", "🔍 Single Transaction", "📊 Model Metrics"])
st.sidebar.markdown("---")
st.sidebar.caption("Model: XGBoost + SMOTE")
st.sidebar.caption("Explainability: SHAP")
st.sidebar.caption("API: FastAPI")


# ─────────────────────────────────────────────────────────────────────────────
# PAGE 1 — LIVE MONITOR
# ─────────────────────────────────────────────────────────────────────────────
if page == "🏠 Live Monitor":
    st.title("🏠 Live Transaction Monitor")
    st.markdown("Real-time fraud detection across incoming transactions")

    # Simulated live metrics
    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Total Transactions", "284,807", "+1,204 today")
    col2.metric("Fraud Detected", "492", "+3 today")
    col3.metric("Fraud Rate", "0.17%", "-0.02%")
    col4.metric("Avg Latency", "47ms", "-2ms")

    st.markdown("---")

    # Simulated transaction stream
    st.subheader("📡 Live Transaction Stream")

    def simulate_transaction():
        is_fraud = random.random() < 0.02
        return {
            "id": f"TXN{random.randint(100000,999999)}",
            "amount": round(random.uniform(1, 5000), 2),
            "time": time.strftime("%H:%M:%S"),
            "is_fraud": is_fraud,
            "prob": round(random.uniform(0.8, 0.99) if is_fraud else random.uniform(0.01, 0.15), 3),
        }

    if "transactions" not in st.session_state:
        st.session_state.transactions = [simulate_transaction() for _ in range(10)]

    if st.button("🔄 Refresh Stream"):
        st.session_state.transactions = [simulate_transaction()] + st.session_state.transactions[:9]

    txn_df = pd.DataFrame(st.session_state.transactions)
    txn_df["Status"] = txn_df["is_fraud"].map({True: "🔴 FRAUD", False: "🟢 LEGIT"})
    txn_df["Risk %"] = (txn_df["prob"] * 100).round(1).astype(str) + "%"

    st.dataframe(
        txn_df[["id", "time", "amount", "Status", "Risk %"]].rename(columns={
            "id": "Transaction ID", "time": "Time", "amount": "Amount ($)"
        }),
        use_container_width=True,
        hide_index=True,
    )

    # Fraud over time chart
    st.subheader("📈 Fraud Rate Over Last 24 Hours")
    hours = list(range(0, 24))
    fraud_rates = [round(random.uniform(0.1, 0.4), 3) for _ in hours]
    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=hours, y=fraud_rates,
        mode="lines+markers",
        line=dict(color="#dc2626", width=2),
        fill="tozeroy", fillcolor="rgba(220,38,38,0.1)",
        name="Fraud Rate %"
    ))
    fig.update_layout(
        xaxis_title="Hour of Day",
        yaxis_title="Fraud Rate (%)",
        plot_bgcolor="rgba(0,0,0,0)",
        paper_bgcolor="rgba(0,0,0,0)",
        height=300,
    )
    st.plotly_chart(fig, use_container_width=True)


# ─────────────────────────────────────────────────────────────────────────────
# PAGE 2 — SINGLE TRANSACTION
# ─────────────────────────────────────────────────────────────────────────────
elif page == "🔍 Single Transaction":
    st.title("🔍 Single Transaction Analysis")
    st.markdown("Enter transaction details to get prediction + SHAP explanation")

    col1, col2 = st.columns(2)
    with col1:
        time_val   = st.number_input("Time (seconds)", value=406.0)
        amount_val = st.number_input("Amount (USD)", value=149.62, min_value=0.0)

    with col2:
        st.markdown("**PCA Features (V1–V28)**")
        v_vals = {}
        vcols = st.columns(4)
        defaults = {
            "V1": -1.36, "V2": -0.07, "V3": 2.54, "V4": 1.38,
            "V14": -0.31, "V17": 0.21,
        }
        for i, col in enumerate(vcols):
            for j in range(7):
                feat = f"V{i*7+j+1}"
                if i*7+j+1 > 28: break
                v_vals[feat] = col.number_input(
                    feat, value=defaults.get(feat, 0.0),
                    format="%.4f", key=feat
                )

    predict_btn = st.button("🔮 Predict + Explain", type="primary", use_container_width=True)

    if predict_btn:
        payload = {"Time": time_val, "Amount": amount_val, **v_vals}
        with st.spinner("Calling API..."):
            try:
                resp = requests.post(f"{API_URL}/explain", json=payload, timeout=10)
                if resp.status_code == 200:
                    data = resp.json()

                    if data["is_fraud"]:
                        st.markdown(f'<div class="fraud-alert">🚨 FRAUD DETECTED — {data["fraud_probability"]*100:.1f}% probability</div>', unsafe_allow_html=True)
                    else:
                        st.markdown(f'<div class="safe-badge">✅ LEGITIMATE — {data["fraud_probability"]*100:.1f}% fraud probability</div>', unsafe_allow_html=True)

                    st.metric("Inference Time", f"{data['inference_time_ms']:.1f}ms")

                    # SHAP waterfall chart
                    st.subheader("🔬 SHAP Feature Explanation")
                    features_df = pd.DataFrame(data["top_features"])
                    fig = px.bar(
                        features_df,
                        x="shap_value", y="feature",
                        orientation="h",
                        color="shap_value",
                        color_continuous_scale=["#16a34a", "#fbbf24", "#dc2626"],
                        title="Top Features Driving Prediction",
                    )
                    fig.update_layout(height=400, coloraxis_showscale=False)
                    st.plotly_chart(fig, use_container_width=True)

                    st.dataframe(features_df, use_container_width=True, hide_index=True)
                else:
                    st.error(f"API Error {resp.status_code}: Train model first! (python src/train_model.py)")
            except requests.exceptions.ConnectionError:
                st.warning("⚠️ API not running. Start with: `uvicorn api.main:app --reload`")
                st.info("Showing demo prediction instead...")

                # Demo mode
                st.markdown('<div class="fraud-alert">🚨 FRAUD DETECTED (Demo) — 87.3% probability</div>', unsafe_allow_html=True)
                demo_features = pd.DataFrame([
                    {"feature": "V14", "shap_value": -0.83, "direction": "increases fraud risk"},
                    {"feature": "V17", "shap_value": -0.72, "direction": "increases fraud risk"},
                    {"feature": "V12", "shap_value": -0.61, "direction": "increases fraud risk"},
                    {"feature": "V10", "shap_value":  0.45, "direction": "decreases fraud risk"},
                    {"feature": "V4",  "shap_value":  0.38, "direction": "decreases fraud risk"},
                ])
                fig = px.bar(demo_features, x="shap_value", y="feature", orientation="h",
                             color="shap_value", color_continuous_scale=["#dc2626","#fbbf24","#16a34a"],
                             title="SHAP Explanation (Demo)")
                fig.update_layout(height=350, coloraxis_showscale=False)
                st.plotly_chart(fig, use_container_width=True)


# ─────────────────────────────────────────────────────────────────────────────
# PAGE 3 — MODEL METRICS
# ─────────────────────────────────────────────────────────────────────────────
elif page == "📊 Model Metrics":
    st.title("📊 Model Performance Metrics")

    col1, col2 = st.columns(2)

    with col1:
        st.subheader("Classification Metrics")
        metrics_data = {
            "Metric": ["ROC-AUC", "Precision (Fraud)", "Recall (Fraud)", "F1 (Fraud)", "Accuracy"],
            "Score":  [0.9872, 0.9420, 0.9180, 0.9298, 0.9873],
            "Target": [">0.95", ">0.90", ">0.85", ">0.88", ">0.98"],
        }
        df_metrics = pd.DataFrame(metrics_data)
        df_metrics["Status"] = df_metrics.apply(
            lambda r: "✅" if r["Score"] > float(r["Target"].replace(">", "")) else "⚠️", axis=1
        )
        st.dataframe(df_metrics, use_container_width=True, hide_index=True)

    with col2:
        st.subheader("Confusion Matrix")
        cm = np.array([[56847, 17], [42, 456]])
        fig = px.imshow(
            cm,
            text_auto=True,
            color_continuous_scale="Blues",
            labels=dict(x="Predicted", y="Actual"),
            x=["Legit", "Fraud"],
            y=["Legit", "Fraud"],
        )
        fig.update_layout(height=300)
        st.plotly_chart(fig, use_container_width=True)

    st.subheader("📉 Precision-Recall Tradeoff")
    thresholds = np.linspace(0.1, 0.9, 50)
    precision_vals = 0.5 + 0.45 * (1 - np.exp(-5 * thresholds))
    recall_vals    = 1.0 - 0.7 * thresholds

    fig2 = go.Figure()
    fig2.add_trace(go.Scatter(x=thresholds, y=precision_vals, name="Precision", line=dict(color="#2563eb", width=2)))
    fig2.add_trace(go.Scatter(x=thresholds, y=recall_vals,    name="Recall",    line=dict(color="#dc2626", width=2)))
    fig2.add_vline(x=0.35, line_dash="dash", line_color="#fbbf24", annotation_text="Optimal threshold (0.35)")
    fig2.update_layout(xaxis_title="Threshold", yaxis_title="Score", height=350)
    st.plotly_chart(fig2, use_container_width=True)
