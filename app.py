# app.py
import streamlit as st
import pandas as pd
import pickle
import matplotlib.pyplot as plt

# --------------------------
# Load trained pipeline
# --------------------------
with open("heart_model_pipeline.pkl", "rb") as f:
    pipeline = pickle.load(f)

st.set_page_config(page_title="Heart Disease Prediction", layout="wide")
st.title("❤️ Heart Disease Prediction App")
st.markdown("Enter the patient details below to predict the risk of heart disease.")

# --------------------------
# User Input Form with Sliders
# --------------------------
with st.form(key="heart_form"):
    col1, col2, col3 = st.columns(3)
    
    with col1:
        age = st.slider("Age", min_value=1, max_value=120, value=30)
        sex = st.selectbox("Sex", ["male", "female"])
        cp = st.selectbox("Chest Pain Type (cp)", [0, 1, 2, 3])
        trestbps = st.slider("Resting Blood Pressure", min_value=80, max_value=200, value=120)
    
    with col2:
        chol = st.slider("Cholesterol", min_value=100, max_value=400, value=200)
        restecg = st.selectbox("Resting ECG (restecg)", [0, 1, 2])
        thalach = st.slider("Max Heart Rate Achieved", min_value=60, max_value=220, value=150)
        exang = st.selectbox("Exercise Induced Angina", [0, 1])
    
    with col3:
        oldpeak = st.slider("ST depression (oldpeak)", min_value=0.0, max_value=10.0, value=1.0, step=0.1)
        slope = st.selectbox("Slope of ST Segment", [0, 1, 2])
        ca = st.selectbox("Number of Major Vessels (ca)", [0, 1, 2, 3])
        thal = st.selectbox("Thalassemia (thal)", [1, 2, 3])
    
    submit_button = st.form_submit_button(label="Predict")

# --------------------------
# Create DataFrame from input
# --------------------------
input_df = pd.DataFrame({
    "age": [age],
    "sex": [sex],
    "cp": [cp],
    "trestbps": [trestbps],
    "chol": [chol],
    "restecg": [restecg],
    "thalach": [thalach],
    "exang": [exang],
    "oldpeak": [oldpeak],
    "slope": [slope],
    "ca": [ca],
    "thal": [thal]
})

# --------------------------
# Prediction & Advice
# --------------------------
if submit_button:
    prediction_proba = pipeline.predict_proba(input_df)[0][1]  # probability of heart disease
    
    st.markdown("---")
    
    # Determine risk category
    if prediction_proba > 0.7:
        risk_level = "High Risk"
        st.error(f"⚠️ {risk_level}")
        advice = [
            "Consult a cardiologist immediately.",
            "Avoid smoking, alcohol, and high-fat foods.",
            "Monitor blood pressure, cholesterol, and heart rate regularly.",
            "Incorporate light exercise after doctor's consultation."
        ]
    elif prediction_proba > 0.4:
        risk_level = "Medium Risk"
        st.warning(f"⚠️ {risk_level}")
        advice = [
            "Consider consulting a doctor for preventive checkups.",
            "Maintain a balanced diet and moderate exercise.",
            "Track blood pressure and cholesterol levels.",
            "Reduce stress and avoid smoking/alcohol."
        ]
    else:
        risk_level = "Low Risk"
        st.success(f"✅ {risk_level}")
        advice = [
            "Maintain healthy habits.",
            "Regular checkups are recommended.",
            "Stay active and manage stress effectively."
        ]
    
    # Show probability
    st.markdown(f"**Probability of Heart Disease:** {prediction_proba*100:.2f}%")
    st.progress(int(prediction_proba*100))
    
    # Show advice
    st.markdown("**Advice:**")
    for item in advice:
        st.markdown(f"- {item}")
    
    # --------------------------
    # Donut Chart: Risk Probability
    # --------------------------
    fig, ax = plt.subplots(figsize=(0.9,0.9))  # compact figure

    sizes = [prediction_proba, 1 - prediction_proba]
    colors = ["red" if prediction_proba > 0.7 else "orange" if prediction_proba > 0.4 else "green", "#e0e0e0"]
    labels = [f"Risk {prediction_proba*100:.1f}%", ""]

    wedges, texts = ax.pie(sizes, labels=labels, colors=colors, startangle=100, wedgeprops=dict(width=0.3, edgecolor='white'))
    ax.set(aspect="equal")
    ax.set_title("Heart Disease Risk Probability", fontsize=8)
    
    st.pyplot(fig)
    
    # --------------------------
    # Input Data Summary (Scrollable)
    # --------------------------
    st.markdown("---")
    st.subheader("Patient Data Summary")
    with st.expander("View All Patient Details"):
        st.dataframe(input_df.rename(columns={0: "Value"}), height=200)  # scrollable table
