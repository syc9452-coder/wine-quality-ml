import streamlit as st
import matplotlib.pyplot as plt
 
 
def show(df):
    TARGET = "quality"
    FEATURES = [c for c in df.columns if c != TARGET]
 
    st.title("🍷 Wine Quality Predictor")
    st.subheader("Helping Winemakers Craft the Perfect Bottle with Data Science")
 
    col1, col2 = st.columns([2, 1])
    with col1:
        st.markdown("""
        ### The Business Problem
        Wine quality certification is a costly, subjective, and time-consuming process that relies
        on expert tasters. Small and mid-sized wineries often lack access to consistent, objective
        quality evaluation — leading to inconsistent products and missed market opportunities.
 
        ### Our Solution
        We use **Machine Learning (Linear & Ensemble Regression)** trained on physicochemical
        measurements to predict wine quality scores. This allows winemakers to:
 
        1. **Predict quality** before expensive lab certification
        2. **Identify which chemical properties** drive higher quality
        3. **Optimize production parameters** to hit target quality tiers
        4. **Reduce waste** by catching low-quality batches early
        """)
    with col2:
        st.metric("Total Wine Samples", len(df))
        st.metric("Chemical Features", len(FEATURES))
        st.metric("Quality Range", f"{int(df[TARGET].min())} – {int(df[TARGET].max())}")
        st.metric("Average Quality Score", f"{df[TARGET].mean():.2f} / 10")
 
    st.divider()
 
    st.markdown("### 📂 Dataset: WineQT")
    st.markdown("""
    The **WineQT** dataset contains physicochemical tests for **red wine** samples,
    each labelled with a quality score between 3 and 8 given by expert tasters.
    The dataset originates from the UCI Machine Learning Repository (Cortez et al., 2009).
 
    | Feature | Description |
    |---|---|
    | fixed acidity | Tartaric acid content (g/dm³) |
    | volatile acidity | Acetic acid — high values taste like vinegar |
    | citric acid | Adds freshness and flavour |
    | residual sugar | Sugar remaining after fermentation |
    | chlorides | Amount of salt |
    | free sulfur dioxide | Free SO₂ — prevents microbial growth |
    | total sulfur dioxide | Total SO₂ concentration |
    | density | Density of the wine |
    | pH | Acidity (lower = more acidic) |
    | sulphates | Antimicrobial and antioxidant additive |
    | alcohol | Alcohol percentage |
    | **quality** | **Target: score between 3 and 8** |
    """)
 
    st.divider()
    st.markdown("### Data Preview")
    st.dataframe(df.head(10), use_container_width=True)
 
    st.markdown("### Descriptive Statistics")
    st.dataframe(df.describe().round(3), use_container_width=True)
 
    st.markdown("### Quality Score Distribution")
    fig, ax = plt.subplots(figsize=(8, 4))
    counts = df[TARGET].value_counts().sort_index()
    ax.bar(counts.index, counts.values, color="#8B0000", edgecolor="white")
    ax.set_xlabel("Quality Score")
    ax.set_ylabel("Number of Wines")
    ax.set_title("Distribution of Wine Quality Scores")
    st.pyplot(fig)
    plt.close()