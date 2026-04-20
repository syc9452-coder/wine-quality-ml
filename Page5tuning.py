import streamlit as st
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import wandb

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn import metrics


def show(df):
    TARGET = "quality"
    FEATURES = [c for c in df.columns if c != TARGET]

    st.title("⚙️ Hyperparameter Tuning with Weights & Biases")
    st.markdown("""
    We use **Weights & Biases (W&B)** to systematically track experiments and find the best
    hyperparameters for our Random Forest model. Configure the sweep below and compare results.
    """)

    X = df[FEATURES]
    y = df[TARGET]
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    st.subheader("Configure Sweep Parameters")
    col1, col2, col3 = st.columns(3)
    with col1:
        n_estimators_opts = st.multiselect("n_estimators", [50, 100, 150, 200], default=[50, 100, 200])
    with col2:
        max_depth_opts = st.multiselect("max_depth", [3, 5, 7, 10, "None"], default=[3, 5, 10])
    with col3:
        min_samples_split_opts = st.multiselect("min_samples_split", [2, 5, 10], default=[2, 5])

    wandb_key = st.text_input("W&B API Key (optional — leave blank to run locally only)", type="password")

    if st.button("🚀 Run Hyperparameter Sweep"):
        use_wandb = False
        if wandb_key:
            try:
                wandb.login(key=wandb_key)
                use_wandb = True
                st.success("Logged in to W&B ✅")
            except Exception:
                st.warning("W&B login failed — running locally only.")

        results_list = []
        param_combinations = [
            (n, d, s)
            for n in n_estimators_opts
            for d in max_depth_opts
            for s in min_samples_split_opts
        ]

        progress = st.progress(0)
        status = st.empty()

        for i, (n_est, max_d, min_s) in enumerate(param_combinations):
            actual_depth = None if max_d == "None" else int(max_d)
            run_name = f"RF_n{n_est}_d{max_d}_s{min_s}"
            status.text(f"Running: {run_name}")

            if use_wandb:
                run = wandb.init(
                    project="wine-quality-tuning", name=run_name, reinit=True,
                    config={"n_estimators": n_est, "max_depth": actual_depth, "min_samples_split": min_s}
                )

            rf = RandomForestRegressor(
                n_estimators=n_est, max_depth=actual_depth,
                min_samples_split=min_s, random_state=42
            )
            rf.fit(X_train, y_train)
            y_pred = rf.predict(X_test)

            mae  = round(metrics.mean_absolute_error(y_test, y_pred), 4)
            rmse = round(np.sqrt(metrics.mean_squared_error(y_test, y_pred)), 4)
            r2   = round(metrics.r2_score(y_test, y_pred), 4)

            if use_wandb:
                wandb.log({"MAE": mae, "RMSE": rmse, "R2": r2})
                run.finish()

            results_list.append({
                "Run": run_name,
                "n_estimators": n_est,
                "max_depth": str(max_d),
                "min_samples_split": min_s,
                "MAE": mae,
                "RMSE": rmse,
                "R²": r2,
            })
            progress.progress((i + 1) / len(param_combinations))

        status.text("✅ Sweep complete!")
        sweep_df = pd.DataFrame(results_list).sort_values("R²", ascending=False)
        st.session_state["sweep_df"] = sweep_df

    if "sweep_df" in st.session_state:
        sweep_df = st.session_state["sweep_df"]

        st.divider()
        st.subheader("📊 Sweep Results")
        st.dataframe(
            sweep_df.style
                .highlight_max(subset=["R²"], color="#c6efce")
                .highlight_min(subset=["MAE", "RMSE"], color="#c6efce"),
            use_container_width=True
        )

        best = sweep_df.iloc[0]
        st.success(f"🏆 Best Model: **{best['Run']}** — R²: {best['R²']} | MAE: {best['MAE']} | RMSE: {best['RMSE']}")

        # Bar charts for each metric
        fig, axes = plt.subplots(1, 3, figsize=(15, 4))
        for ax, metric in zip(axes, ["MAE", "RMSE", "R²"]):
            ax.bar(range(len(sweep_df)), sweep_df[metric], color="#8B0000")
            ax.set_title(metric)
            ax.set_xticks(range(len(sweep_df)))
            ax.set_xticklabels(sweep_df["Run"], rotation=90, fontsize=7)
        plt.tight_layout()
        st.pyplot(fig)
        plt.close()

        # n_estimators vs R² line chart
        st.subheader("Effect of n_estimators on R²")
        fig2, ax2 = plt.subplots(figsize=(8, 4))
        for depth, group in sweep_df.groupby("max_depth"):
            ax2.plot(group["n_estimators"], group["R²"], marker="o", label=f"max_depth={depth}")
        ax2.set_xlabel("n_estimators")
        ax2.set_ylabel("R² Score")
        ax2.set_title("n_estimators vs R² (grouped by max_depth)")
        ax2.legend()
        st.pyplot(fig2)
        plt.close()

        if wandb_key:
            st.markdown("[🔗 View full W&B dashboard](https://wandb.ai)")