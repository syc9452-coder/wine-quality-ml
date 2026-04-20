import streamlit as st
import pandas as pd
 
import Page1business
import Page2visualisation
import Page3prediction
import Page4explainability
import Page5tuning

 
# ─── Page Config ─────────────────────────────────────────────────────────────
st.set_page_config(page_title="🍷 Wine Quality Predictor", layout="wide")
 
# ─── Load Data (shared across all pages) ─────────────────────────────────────
@st.cache_data
def load_data():
    df = pd.read_csv("WineQT.csv")
    if "Id" in df.columns:
        df = df.drop(columns=["Id"])
    return df.dropna()
 
df = load_data()
 
# ─── Sidebar Navigation ───────────────────────────────────────────────────────
st.sidebar.title("🍷 Wine Quality App")
page = st.sidebar.radio(
    "Navigate",
    [
        "📋 Business Case & Data",
        "📊 Data Visualization",
        "🔮 Prediction Models",
        "🧠 Explainable AI",
        "⚙️ Hyperparameter Tuning",
    ]
)
 
# ─── Route to the correct page ────────────────────────────────────────────────
if page == "📋 Business Case & Data":
    Page1business.show(df)
 
elif page == "📊 Data Visualization":
    Page2visualisation.show(df)
 
elif page == "🔮 Prediction Models":
    Page3prediction.show(df)
 
elif page == "🧠 Explainable AI":
    Page4explainability.show(df)
 
elif page == "⚙️ Hyperparameter Tuning":
    Page5tuning.show(df)