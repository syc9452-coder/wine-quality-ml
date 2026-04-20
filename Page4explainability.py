import streamlit as st
import matplotlib.pyplot as plt
import pandas as pd
import shap

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor


def show(df):
    TARGET = "quality"
    FEATURES = [c for c in df.columns if c != TARGET]

    st.title("🧠 Explainable AI — What Drives Wine Quality?")
    st.markdown("""
    We use **SHAP (SHapley Additive exPlanations)** to explain how each feature contributes
    to each individual prediction. SHAP values are grounded in game theory and provide
    consistent, locally accurate explanations.
    """)

    X = df[FEATURES]
    y = df[TARGET]
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    @st.cache_resource
    def train_rf():
        rf = RandomForestRegressor(n_estimators=100, random_state=42)
        rf.fit(X_train, y_train)
        return rf

    rf_model = train_rf()

    # Global feature importance
    st.subheader("Global Feature Importance (Random Forest)")
    importances = rf_model.feature_importances_
    feat_imp_df = pd.DataFrame({"Feature": FEATURES, "Importance": importances})
    feat_imp_df = feat_imp_df.sort_values("Importance", ascending=True)

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.barh(feat_imp_df["Feature"], feat_imp_df["Importance"], color="#8B0000")
    ax.set_title("Feature Importance (Random Forest)")
    ax.set_xlabel("Mean Decrease in Impurity")
    st.pyplot(fig)
    plt.close()

    st.divider()

    # SHAP summary plot
    st.subheader("SHAP Summary Plot")

    @st.cache_data
    def compute_shap_values():
        explainer = shap.TreeExplainer(rf_model)
        sample = X_test.sample(200, random_state=42)
        shap_values = explainer.shap_values(sample)
        return shap_values, sample

    with st.spinner("Computing SHAP values..."):
        shap_vals, shap_sample = compute_shap_values()

    fig, ax = plt.subplots(figsize=(10, 6))
    shap.summary_plot(shap_vals, shap_sample, show=False, plot_size=None)
    st.pyplot(plt.gcf())
    plt.close()

    st.markdown("""
    **How to read the SHAP summary plot:**
    - Each dot is one wine sample.
    - **Pink** = high feature value; **Blue** = low feature value.
    - Features are ranked by their mean absolute SHAP impact.
    - A dot to the **right** means the feature pushed the prediction **higher**.
    """)

    st.divider()

    # SHAP dependence plot
    st.subheader("SHAP Dependence Plot")
    selected_feat = st.selectbox("Select a feature to explore:", FEATURES,
                                 index=FEATURES.index("alcohol"))

    fig2, ax2 = plt.subplots(figsize=(8, 5))
    shap.dependence_plot(selected_feat, shap_vals, shap_sample, ax=ax2, show=False)
    ax2.set_title(f"SHAP Dependence: {selected_feat}")
    st.pyplot(fig2)
    plt.close()




