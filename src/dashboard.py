
import streamlit as st
import mlflow
import pandas as pd
import plotly.graph_objects as go
import mlflow.sklearn
import mlflow.pyfunc
from mlflow.tracking import MlflowClient
import random

# Page Config
st.set_page_config(page_title="Model Comparison Dashboard", layout="wide")

st.title("🛡️ Support Ticket Model Comparison")
st.markdown("Compare the **Baseline (Logistic Regression)** vs. **Candidate (DistilBERT)** models.")

# --- MLflow Connection ---
client = MlflowClient()

def get_latest_metrics(model_name):
    try:
        versions = client.get_latest_versions(model_name, stages=["None", "Staging", "Production"])
        if not versions:
            return None, None, None
        
        # Sort by version desc
        latest = sorted(versions, key=lambda x: int(x.version), reverse=True)[0]
        run = client.get_run(latest.run_id)
        return run.data.metrics, latest.version, latest.current_stage
    except Exception as e:
        return None, None, None

# Fetch Data
col1, col2 = st.columns(2)

with col1:
    st.header("Baseline Model")
    b_metrics, b_ver, b_stage = get_latest_metrics("support-ticket-baseline")
    if b_metrics:
        st.write(f"**Version:** {b_ver}")
        st.write(f"**Stage:** {b_stage}")
        st.metric("Macro F1", f"{b_metrics.get('macro_f1', 0):.4f}")
        st.metric("Accuracy", f"{b_metrics.get('accuracy', 0):.4f}")
    else:
        st.warning("No Baseline model found.")

with col2:
    st.header("Candidate Model")
    c_metrics, c_ver, c_stage = get_latest_metrics("support-ticket-candidate")
    if c_metrics:
        st.write(f"**Version:** {c_ver}")
        st.write(f"**Stage:** {c_stage}")
        st.metric("Macro F1", f"{c_metrics.get('macro_f1', 0):.4f}")
        st.metric("Accuracy", f"{c_metrics.get('accuracy', 0):.4f}")
    else:
        st.warning("No Candidate model found.")

st.divider()

# --- Visual Comparison ---
if b_metrics and c_metrics:
    st.subheader("📊 Performance Gap")
    
    categories = ['Macro F1', 'Accuracy']
    baseline_scores = [b_metrics.get('macro_f1', 0), b_metrics.get('accuracy', 0)]
    candidate_scores = [c_metrics.get('macro_f1', 0), c_metrics.get('accuracy', 0)]

    fig = go.Figure(data=[
        go.Bar(name='Baseline', x=categories, y=baseline_scores, marker_color='#808080'),
        go.Bar(name='Candidate', x=categories, y=candidate_scores, marker_color='#00CC96')
    ])
    fig.update_layout(barmode='group', height=400)
    st.plotly_chart(fig, use_container_width=True)

# --- Interactive Inference ---
st.divider()
st.subheader("🧪 Live Inference Test")
st.markdown("Test input text against both models to see real-world differences.")

sample_texts = [
    "I cannot access my outlook account, it keeps asking for password.",
    "The server is very slow today, loading times are terrible.",
    "I need a new license for Visio.",
    "Is there a way to export data to Excel?",
    "My laptop screen is flickering."
]

input_text = st.text_area("Enter Support Ticket Text:", value=random.choice(sample_texts))

if st.button("Predict"):
    c1, c2 = st.columns(2)
    
    # Load Models (Cached)
    @st.cache_resource
    def load_model(model_name):
        try:
            # Load latest version
            versions = client.get_latest_versions(model_name, stages=["None", "Staging", "Production"])
            if not versions: return None
            latest = sorted(versions, key=lambda x: int(x.version), reverse=True)[0]
            # Use pyfunc for generic inference
            return mlflow.pyfunc.load_model(f"models:/{model_name}/{latest.version}")
        except Exception as e:
            return None

    with st.spinner("Loading models and predicting..."):
        model_b = load_model("support-ticket-baseline")
        model_c = load_model("support-ticket-candidate")
        
        # Dataframe for prediction
        input_df = pd.DataFrame([input_text], columns=["body"])

        # Baseline Pred
        with c1:
            st.markdown("### Baseline Prediction")
            if model_b:
                try:
                    pred_b = model_b.predict(input_df["body"])
                    st.success(f"**{pred_b[0]}**")
                except Exception as e:
                    st.error(f"Error: {e}")
            else:
                st.warning("Model not available")

        # Candidate Pred
        with c2:
            st.markdown("### Candidate Prediction")
            if model_c:
                try:
                    # Pyfunc result from transformers might vary
                    pred_c = model_c.predict(input_df["body"])
                    
                    # Handle different return types
                    res = pred_c[0]
                    if isinstance(res, dict) and 'label' in res:
                        label = res['label']
                        score = res.get('score', 0)
                        st.success(f"**{label}**")
                        st.caption(f"Confidence: {score:.4f}")
                    else:
                        st.success(f"**{res}**")
                except Exception as e:
                    st.error(f"Error: {e}")
            else:
                st.warning("Model not available")

st.info("Run in terminal: `streamlit run src/dashboard.py`")
