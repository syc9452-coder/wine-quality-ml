import streamlit as st
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np


def show(df):
    st.title("📊 Key Insights from the Wine Dataset")

    # 1. Correlation heatmap
    st.subheader("1. Feature Correlation Heatmap")
    col1, col2 = st.columns([2, 1])
    with col1:
        fig, ax = plt.subplots(figsize=(10, 7))
        corr = df.corr()
        mask = np.triu(np.ones_like(corr, dtype=bool))
        sns.heatmap(corr, mask=mask, annot=True, fmt=".2f", cmap="RdYlGn",
                    center=0, ax=ax, linewidths=0.5)
        ax.set_title("Correlation Between Wine Features")
        st.pyplot(fig)
        plt.close()
    with col2:
        st.markdown("""
        **What this shows:** Pearson correlations between all numeric features and quality.

        **Key Takeaway:**
        - **Alcohol** has the strongest positive correlation with quality (+0.48).
        - **Volatile acidity** is the strongest negative driver (−0.39).
        - **Sulphates** and **citric acid** also positively influence quality.
        """)

    st.divider()

    # 2. Alcohol vs Quality
    st.subheader("2. Alcohol Content vs. Quality")
    col3, col4 = st.columns([2, 1])
    with col3:
        fig, ax = plt.subplots(figsize=(8, 5))
        df.groupby("quality")["alcohol"].mean().plot(kind="bar", color="#8B0000", ax=ax, edgecolor="white")
        ax.set_xlabel("Quality Score")
        ax.set_ylabel("Average Alcohol (%)")
        ax.set_title("Average Alcohol Content per Quality Score")
        st.pyplot(fig)
        plt.close()
    with col4:
        st.markdown("""
        **What this shows:** Mean alcohol percentage grouped by quality score.

        **Key Takeaway:** Higher-quality wines consistently have higher alcohol content.
        Quality 7–8 wines average ~12–13% alcohol, while quality 3–4 wines average ~10%.
        """)

    st.divider()

    # 3. Volatile Acidity vs Quality
    st.subheader("3. Volatile Acidity vs. Quality")
    col5, col6 = st.columns([2, 1])
    with col5:
        fig, ax = plt.subplots(figsize=(8, 5))
        sns.boxplot(data=df, x="quality", y="volatile acidity", palette="Reds_r", ax=ax)
        ax.set_title("Volatile Acidity Distribution by Quality")
        st.pyplot(fig)
        plt.close()
    with col6:
        st.markdown("""
        **What this shows:** Distribution of volatile acidity for each quality tier.

        **Key Takeaway:** Low-quality wines (3–4) have markedly higher volatile acidity.
        This metric alone can flag a problematic batch early in fermentation.
        """)

    st.divider()

    # 4. Sulphates vs Quality
    st.subheader("4. Sulphates vs. Quality")
    col7, col8 = st.columns([2, 1])
    with col7:
        fig, ax = plt.subplots(figsize=(8, 5))
        sns.violinplot(data=df, x="quality", y="sulphates", palette="Reds", ax=ax, inner="quartile")
        ax.set_title("Sulphates Distribution by Quality Score")
        st.pyplot(fig)
        plt.close()
    with col8:
        st.markdown("""
        **What this shows:** Violin plots reveal the full sulphate distribution per quality tier.

        **Key Takeaway:** Higher quality wines tend to have slightly elevated sulphate levels.
        Sulphates act as an antimicrobial agent — better-preserved wines score higher.
        """)

    st.divider()

    # 5. Pairplot
    st.subheader("5. Top Predictors — Pairwise Relationships")
    top_feats = ["alcohol", "volatile acidity", "sulphates", "citric acid", "quality"]
    fig = sns.pairplot(df[top_feats], hue="quality", palette="RdYlGn", plot_kws={"alpha": 0.5})
    fig.fig.suptitle("Pairwise Relationships of Top Predictors", y=1.02)
    st.pyplot(fig)
    plt.close()
    st.markdown("""
    **Key Takeaway:** Alcohol and sulphates together create a clear gradient toward high quality.
    Wines with high volatile acidity cluster in the low-quality region regardless of other factors.
    """)