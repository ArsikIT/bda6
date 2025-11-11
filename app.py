# === app.py ===
# Streamlit App for Movie Rating Prediction (Assignment 6)

import streamlit as st
import pandas as pd
import numpy as np
import joblib

# =============================
# 🔧 CONFIGURATION
# =============================
st.set_page_config(
    page_title="Movie Rating Prediction",
    page_icon="🎬",
    layout="centered"
)

st.title("🎬 Movie Rating & Success Prediction")
st.write("""
This demo app uses optimized **XGBoost models** (regression & classification)  
from Assignment 6 to predict IMDb rating and movie success probability.
""")

# =============================
# 📦 LOAD MODELS
# =============================
@st.cache_resource
def load_models():
    try:
        reg_model = joblib.load("models/best_xgb_reg.pkl")
        cls_model = joblib.load("models/best_xgb_cls.pkl")
        scaler = joblib.load("models/scaler.pkl")
        return reg_model, cls_model, scaler
    except Exception as e:
        st.error(f"❌ Model loading failed: {e}")
        return None, None, None

reg_model, cls_model, scaler = load_models()

if reg_model is None:
    st.stop()

# =============================
# 🎛 USER INPUT
# =============================
st.subheader("🎥 Enter Movie Features")

col1, col2 = st.columns(2)

with col1:
    duration = st.number_input("Duration (minutes)", min_value=60, max_value=240, value=120)
    log_budget = st.number_input("log(Budget)", min_value=10.0, max_value=22.0, value=16.5)
    log_revenue = st.number_input("log(Revenue)", min_value=10.0, max_value=22.0, value=18.0)
with col2:
    log_num_reviews = st.number_input("log(Number of Reviews)", min_value=2.0, max_value=10.0, value=6.0)
    genre = st.selectbox("Genre", ["Action", "Romance", "Sci-Fi", "Drama", "Comedy"])

# One-hot encoding (matching training features)
genre_features = {
    "genre_Action": 0,
    "genre_Romance": 0,
    "genre_Sci-Fi": 0,
    "genre_Drama": 0,
    "genre_Comedy": 0
}
if f"genre_{genre}" in genre_features:
    genre_features[f"genre_{genre}"] = 1

# Combine all inputs into one dataframe
input_data = pd.DataFrame([{
    "duration": duration,
    "log_budget": log_budget,
    "log_revenue": log_revenue,
    "log_num_reviews": log_num_reviews,
    **genre_features
}])

# =============================
# 🧮 PREDICTION
# =============================
if st.button("🔮 Predict"):
    try:
        X_scaled = scaler.transform(input_data)
        rating_pred = reg_model.predict(X_scaled)[0]
        success_pred = cls_model.predict(X_scaled)[0]
        success_prob = cls_model.predict_proba(X_scaled)[0][1]

        st.success(f"🎯 **Predicted IMDb Rating:** {rating_pred:.2f}")
        st.write(f"📈 **Success Probability:** {success_prob*100:.1f}%")
        if success_pred == 1:
            st.markdown("✅ This movie is likely to be a **Hit!**")
        else:
            st.markdown("⚠️ This movie may be a **Flop**.")

        st.markdown("---")
        st.markdown("### 🧾 Input Summary")
        st.dataframe(input_data)

    except Exception as e:
        st.error(f"Prediction failed: {e}")
