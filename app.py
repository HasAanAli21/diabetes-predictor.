import streamlit as st
import numpy as np
import onnxruntime as ort

# --- إعداد الصفحة ---
st.set_page_config(page_title="Decision Tree ONNX Model", page_icon="🌳", layout="centered")

# --- تحميل الموديل مع التخزين المؤقت ---
@st.cache_resource
def load_model():
    return ort.InferenceSession("diabetes_model.onnx")

session = load_model()

# --- تنسيقات CSS ---
st.markdown("""
<style>
    .main {
        background: linear-gradient(135deg, #f1f8e9, #e0f7fa);
        padding: 2rem;
    }
    h1 {
        text-align: center;
        font-size: 2.2rem !important;
        color: #2e7d32;
    }
    .stNumberInput > div > div > input {
        border: 2px solid #2e7d32;
        border-radius: 8px;
        padding: 8px;
    }
    .stButton>button {
        background-color: #2e7d32;
        color: white;
        font-size: 1rem;
        border-radius: 8px;
        padding: 0.5rem 1rem;
        transition: background-color 0.3s ease;
    }
    .stButton>button:hover {
        background-color: #1b5e20;
    }
</style>
""", unsafe_allow_html=True)

# --- العنوان ---
st.markdown("<h1>🌳 Decision Tree ONNX Model</h1>", unsafe_allow_html=True)
st.write("### Enter the required values for prediction:")

# --- حقول الإدخال ---
pregnancies = st.number_input("Number of Pregnancies", min_value=0, max_value=20, value=0)
glucose = st.number_input("Glucose Level", min_value=0, max_value=200, value=100)
bp = st.number_input("Blood Pressure", min_value=0, max_value=150, value=70)
skin = st.number_input("Skin Thickness", min_value=0, max_value=100, value=20)
insulin = st.number_input("Insulin", min_value=0, max_value=900, value=80)
bmi = st.number_input("BMI", min_value=0.0, max_value=70.0, value=25.0, format="%.1f")
dpf = st.number_input("Diabetes Pedigree Function", min_value=0.0, max_value=3.0, value=0.5, format="%.2f")
age = st.number_input("Age", min_value=0, max_value=120, value=30)

# --- زر التنبؤ ---
if st.button("🔍 Predict", use_container_width=True):
    try:
        input_array = np.array([[pregnancies, glucose, bp, skin, insulin, bmi, dpf, age]], dtype=np.float32)

        input_name = session.get_inputs()[0].name
        ort_inputs = {input_name: input_array}

        pred = session.run(None, ort_inputs)
        result = int(pred[0][0])

        if result == 1:
            st.markdown(
                "<div style='background-color:#FFCDD2;padding:15px;border-radius:10px;text-align:center;font-size:18px;'>"
                "⚠️ Prediction: Positive (Diabetes)</div>",
                unsafe_allow_html=True
            )
        else:
            st.markdown(
                "<div style='background-color:#C8E6C9;padding:15px;border-radius:10px;text-align:center;font-size:18px;'>"
                "✅ Prediction: Negative (No Diabetes)</div>",
                unsafe_allow_html=True
            )
    except Exception as e:
        st.error(f"Error occurred: {e}")
