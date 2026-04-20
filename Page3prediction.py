import streamlit as st
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.linear_model import LogisticRegression, LinearRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    mean_absolute_error, mean_squared_error, r2_score
)


def show(df):
    st.title("🍷 Wine Quality Prediction Models")
    st.markdown(
        """
        We tested both **regression** and **classification** approaches.

        Since **classification produced stronger and more actionable results** for this dataset,
        we emphasize classification in the final prediction tool.
        We also include **Linear Regression** as a comparison baseline to show why classification works better here.
        """
    )

    df = df.copy()

    # Binary target for classification
    df["quality_class"] = (df["quality"] >= 6).astype(int)

    # Features
    DROP_COLS = ["quality", "quality_class"]
    FEATURES = [c for c in df.columns if c not in DROP_COLS]

    X = df[FEATURES]
    y_class = df["quality_class"]
    y_reg = df["quality"]

    numeric_features = X.select_dtypes(include=["int64", "float64"]).columns.tolist()
    categorical_features = X.select_dtypes(include=["object"]).columns.tolist()

    # Preprocessing
    numeric_transformer = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler())
    ])

    categorical_transformer = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore"))
    ])

    preprocessor = ColumnTransformer([
        ("num", numeric_transformer, numeric_features),
        ("cat", categorical_transformer, categorical_features)
    ])

    # Same split for both tasks
    X_train, X_test, y_class_train, y_class_test, y_reg_train, y_reg_test = train_test_split(
        X, y_class, y_reg,
        test_size=0.2,
        random_state=42,
        stratify=y_class
    )

    # 4 classification models + 1 regression model
    classification_models = {
        "Logistic Regression": Pipeline([
            ("preprocessor", preprocessor),
            ("model", LogisticRegression(max_iter=3000, random_state=42))
        ]),
        "KNN Classifier": Pipeline([
            ("preprocessor", preprocessor),
            ("model", KNeighborsClassifier(n_neighbors=7))
        ]),
        "Decision Tree Classifier": Pipeline([
            ("preprocessor", preprocessor),
            ("model", DecisionTreeClassifier(max_depth=5, random_state=42))
        ]),
        "Random Forest Classifier": Pipeline([
            ("preprocessor", preprocessor),
            ("model", RandomForestClassifier(n_estimators=200, random_state=42))
        ]),
    }

    regression_model = {
        "Linear Regression": Pipeline([
            ("preprocessor", preprocessor),
            ("model", LinearRegression())
        ])
    }

    @st.cache_data
    def evaluate_models():
        classification_results = {}
        regression_results = {}

        for name, model in classification_models.items():
            model.fit(X_train, y_class_train)
            y_pred = model.predict(X_test)

            classification_results[name] = {
                "Accuracy": round(accuracy_score(y_class_test, y_pred), 4),
                "Precision": round(precision_score(y_class_test, y_pred, zero_division=0), 4),
                "Recall": round(recall_score(y_class_test, y_pred, zero_division=0), 4),
                "F1 Score": round(f1_score(y_class_test, y_pred, zero_division=0), 4),
            }

        for name, model in regression_model.items():
            model.fit(X_train, y_reg_train)
            y_pred = model.predict(X_test)

            regression_results[name] = {
                "MAE": round(mean_absolute_error(y_reg_test, y_pred), 4),
                "RMSE": round(np.sqrt(mean_squared_error(y_reg_test, y_pred)), 4),
                "R²": round(r2_score(y_reg_test, y_pred), 4),
            }

        classification_df = pd.DataFrame(classification_results).T.reset_index().rename(columns={"index": "Model"})
        regression_df = pd.DataFrame(regression_results).T.reset_index().rename(columns={"index": "Model"})

        return classification_df, regression_df

    classification_df, regression_df = evaluate_models()

    st.subheader("Classification Model Comparison")
    st.dataframe(classification_df, use_container_width=True)

    best_classifier = classification_df.sort_values("F1 Score", ascending=False).iloc[0]["Model"]
    st.success(f"Best classification model based on F1 Score: **{best_classifier}**")

    st.subheader("Regression Baseline Comparison")
    st.dataframe(regression_df, use_container_width=True)

    st.info(
        "The regression model is included as a baseline. "
        "Its lower explanatory power compared with the classification results supports focusing on classification."
    )

    # Charts
    st.subheader("📈 Classification Performance")

    fig1, axes = plt.subplots(2, 2, figsize=(14, 8))
    metric_names = ["Accuracy", "Precision", "Recall", "F1 Score"]

    for ax, metric in zip(axes.flatten(), metric_names):
        ax.barh(classification_df["Model"], classification_df[metric])
        ax.set_title(metric)
        ax.invert_yaxis()
        ax.set_xlim(0, 1)

    plt.tight_layout()
    st.pyplot(fig1)
    plt.close()

    st.subheader("📉 Linear Regression Performance")

    fig2, axes = plt.subplots(1, 3, figsize=(14, 4))
    reg_metrics = ["MAE", "RMSE", "R²"]

    for ax, metric in zip(axes, reg_metrics):
        ax.barh(regression_df["Model"], regression_df[metric])
        ax.set_title(metric)
        ax.invert_yaxis()

    plt.tight_layout()
    st.pyplot(fig2)
    plt.close()

    st.divider()

    # Interactive classification prediction only
    st.subheader("🎛️ Predict Whether a Wine is Good Quality")
    st.markdown(
        "The final prediction tool uses the **classification models only**, "
        "since they performed better than regression on this dataset."
    )

    selected_model_name = st.selectbox("Choose a classification model", list(classification_models.keys()))
    selected_model = classification_models[selected_model_name]
    selected_model.fit(X_train, y_class_train)

    input_data = {}

    col1, col2, col3 = st.columns(3)
    cols = [col1, col2, col3]

    for i, col in enumerate(FEATURES):
        with cols[i % 3]:
            if col in numeric_features:
                min_val = float(df[col].min())
                max_val = float(df[col].max())
                default_val = float(df[col].median())

                step = 0.01 if (max_val - min_val) < 20 else 1.0

                input_data[col] = st.slider(
                    col,
                    min_value=min_val,
                    max_value=max_val,
                    value=default_val,
                    step=step
                )
            else:
                options = sorted(df[col].dropna().unique().tolist())
                input_data[col] = st.selectbox(col, options=options)

    input_df = pd.DataFrame([input_data])

    prediction = selected_model.predict(input_df)[0]
    probability = selected_model.predict_proba(input_df)[0][1]

    st.divider()

    if prediction == 1:
        st.success("✅ Predicted Result: Good Quality Wine")
    else:
        st.error("❌ Predicted Result: Not Good Quality Wine")

    st.metric("Probability of Being Good Quality", f"{probability:.2%}")

    st.subheader("🧠 Business Interpretation")
    st.markdown(
        """
        This tool helps classify whether a wine is likely to be **good quality**
        based on its physicochemical properties.

        In a business setting, this can help:
        - support quality screening,
        - guide production decisions,
        - and identify wines with stronger market potential.
        """
    )