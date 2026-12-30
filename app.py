
import streamlit as st
import pandas as pd
import joblib
import json
import os

st.set_page_config(
    page_title="CKD Risk Prediction Panel",
    page_icon="🩺",
    layout="wide"
)

st.title("🩺 Chronic Kidney Disease (CKD) Risk Assessment App")
st.subheader("Machine Learning in Drug Discovery & Toxicity Monitoring")

# Dynamic path setup to load schema and model weights
base_dir = "/content/ckd_streamlit_app" if os.path.exists("/content/ckd_streamlit_app") else "."
model_path = os.path.join(base_dir, "ckd_model.pkl")
schema_path = os.path.join(base_dir, "schema.json")

@st.cache_resource
def load_model():
    if os.path.exists(model_path):
        return joblib.load(model_path)
    else:
        st.error(f"Model weight file not found at {model_path}. Please check your directories.")
        return None

model = load_model()

if os.path.exists(schema_path):
    with open(schema_path, "r") as f:
        schema = json.load(f)
else:
    st.error(f"Feature schema JSON file not found at {schema_path}.")
    schema = {}

if model and schema:
    st.info("Please adjust patient parameters and drug exposure metrics in the form below to generate real-time evaluations.")
    
    user_input = {}
    with st.form("prediction_form"):
        st.header("Patient Clinical & Pharmaceutical Profiles")
        
        # Create nice columns layout for form variables
        cols = st.columns(3)
        for idx, (col, details) in enumerate(schema.items()):
            col_block = cols[idx % 3]
            label = col.replace("_", " ").title()
            
            if details["type"] == "categorical":
                options = details["values"]
                user_input[col] = col_block.selectbox(label, options)
            else:
                low = float(details["minimum"])
                high = float(details["maximum"])
                default = float(details["default"])
                user_input[col] = col_block.number_input(
                    label, 
                    min_value=low, 
                    max_value=high, 
                    value=default
                )
                
        submitted = st.form_submit_button("Run Diagnostic Inference")

    if submitted:
        input_df = pd.DataFrame([user_input])
        try:
            prediction = model.predict(input_df)[0]
            st.success("Pipeline Inference Completed Successfully!")
            
            col1, col2 = st.columns(2)
            with col1:
                st.metric(label="Predicted Risk Label", value=f"Class {prediction}")
            
            if hasattr(model, "predict_proba"):
                probabilities = model.predict_proba(input_df)[0]
                prob_df = pd.DataFrame({
                    "Risk Category": [f"Class {c}" for c in model.classes_],
                    "Probability (%)": probabilities * 100
                })
                with col2:
                    st.subheader("Confidence Distribution")
                    st.dataframe(prob_df, use_container_width=True)
                    st.bar_chart(prob_df.set_index("Risk Category"))
                    
        except Exception as e:
            st.error(f"Error processing prediction pipeline: {str(e)}")
