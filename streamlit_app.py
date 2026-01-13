# streamlit_app.py
import streamlit as st
import pandas as pd, os, joblib
import mlflow
from pathlib import Path
from mlflow.entities import ViewType
st.set_page_config(page_title="EMIPredict AI", layout="wide")
MODEL_CLS = "models/best_classification_model.pkl"
MODEL_REG = "models/best_regression_model.pkl"
st.title("EMIPredict AI — Financial Risk Assessment")
with st.sidebar:
    st.header("Controls")
    mode = st.radio("Mode", ["Quick demo", "Use uploaded CSV", "Run training (danger)"])
    uploaded = st.file_uploader("Upload dataset CSV (optional)", type=["csv"])
    if st.button("Generate synthetic 400k dataset (writes to data/emi_dataset.csv)"):
        st.info("Generating 400k rows — this may take a while.")
        import subprocess, sys
        subprocess.check_call([sys.executable, "data/generate_synthetic_dataset.py", "--out", "data/emi_dataset.csv", "--nrows", "400000", "--seed", "42"])
        st.success("Dataset generated at data/emi_dataset.csv")
    if st.button("Train models now (logs to mlruns/). This will be resource heavy."):
        st.info("Training started...")
        import subprocess, sys
        subprocess.check_call([sys.executable, "training/train_and_log_models.py", "--data", "data/emi_dataset.csv", "--out", "models/"])
        st.success("Training finished. Models saved to models/")
st.markdown('---')
if mode == "Quick demo":
    if uploaded is not None:
        df = pd.read_csv(uploaded)
    else:
        from data.generate_synthetic_dataset import main as gen_main
        gen_main("data/emi_demo.csv", nrows=5000, seed=123)
        df = pd.read_csv("data/emi_demo.csv")
    st.subheader("Demo data preview")
    st.dataframe(df.head(10))
elif mode == "Use uploaded CSV":
    if uploaded is None:
        st.info("Upload a dataset CSV with the same schema to proceed.")
        st.stop()
    df = pd.read_csv(uploaded)
    st.success("Loaded uploaded CSV — showing top 10 rows")
    st.dataframe(df.head(10))
st.sidebar.markdown('---')
st.sidebar.header("Single prediction")
if 'df' not in locals():
    st.info("Load or generate data first.")
else:
    default = df.iloc[0].to_dict()
    input_vals = {}
    for col in ['age','gender','marital_status','education','monthly_salary','employment_type','years_of_employment','company_type','house_type','monthly_rent','family_size','dependents','school_fees','college_fees','travel_expenses','groceries_utilities','other_monthly_expenses','existing_loans','current_emi_amount','credit_score','bank_balance','emergency_fund','emi_scenario','requested_amount','requested_tenure']:
        if col in df.columns:
            val = df[col].iloc[0]
            input_vals[col] = st.sidebar.text_input(col, value=str(val))
    if st.sidebar.button("Predict single record"):
        # rec = {k: pd.to_numeric(v, errors='ignore') for k,v in input_vals.items()}
        # single = pd.DataFrame([rec])
        rec = {k: pd.to_numeric(v, errors='ignore') for k,v in input_vals.items()}

        # -----------------------------
        # Derived feature engineering
        # -----------------------------
        monthly_income = (
            rec.get("monthly_salary", 0)
        )

        monthly_expenses = (
            rec.get("monthly_rent", 0)
            + rec.get("school_fees", 0)
            + rec.get("college_fees", 0)
            + rec.get("travel_expenses", 0)
            + rec.get("groceries_utilities", 0)
            + rec.get("other_monthly_expenses", 0)
        )

        total_monthly_debt = (
            rec.get("current_emi_amount", 0)
            + rec.get("existing_loans", 0)
        )

        income_safe = max(monthly_income, 1)

        rec["expense_to_income"] = monthly_expenses / income_safe
        rec["debt_to_income"] = total_monthly_debt / income_safe
        rec["affordability"] = monthly_income - monthly_expenses - total_monthly_debt

        single = pd.DataFrame([rec])

        if not Path(MODEL_CLS).exists() or not Path(MODEL_REG).exists():
            st.warning("Best models not found in models/. Run training or upload models.")
        else:
            clf = joblib.load(MODEL_CLS)
            reg = joblib.load(MODEL_REG)
            cls_prob = clf.predict_proba(single) if hasattr(clf, "predict_proba") else None
            cls_pred = clf.predict(single)
            reg_pred = reg.predict(single)
            st.write("Classification prediction (encoded):", cls_pred[0])
            if cls_prob is not None:
                st.write("Class probabilities:", cls_prob[0])
            st.write("Regression predicted max_monthly_emi:", float(reg_pred[0]))
st.markdown('---')
st.subheader("MLflow runs (local mlruns/)")
MLRUNS_PATH = Path(r"C:\emipredict_project\mlruns")  # 👈 YOUR REAL PATH HERE

if MLRUNS_PATH.exists():
    try:
        mlflow.set_tracking_uri(f"file:///{MLRUNS_PATH.as_posix()}")
        client = mlflow.tracking.MlflowClient()
        EXPERIMENT_ID = "2"

        experiments = client.search_experiments(EXPERIMENT_ID)

        if not experiments:
            st.info("No MLflow experiments found yet.")
        else:
            for exp in experiments:
                st.markdown(f"**Experiment:** {exp.name} (id: {exp.experiment_id})")

                runs = client.search_runs(
                    experiment_ids=[exp.experiment_id],
                    run_view_type=ViewType.ACTIVE_ONLY,
                    max_results=10,
                    order_by=["attributes.start_time DESC"]
                )

                for r in runs:
                    st.write(
                        f"- run_id: {r.info.run_id} | "
                        f"status: {r.info.status} | "
                        f"metrics: {r.data.metrics}"
                    )

    except Exception as e:
        st.error(f"MLflow read error: {e}")
else:
    st.info("No mlruns/ directory found yet.")
# MLRUNS_PATH = Path(__file__).resolve().parent / "mlruns"

# if MLRUNS_PATH.exists():
#     try:
#         # mlflow.set_tracking_uri(MLRUNS_PATH.as_posix())
#         mlflow.set_tracking_uri(f"file:///{MLRUNS_PATH.as_posix()}")
#         client = mlflow.tracking.MlflowClient()

#         experiments = client.search_experiments()

#         if not experiments:
#             st.info("No MLflow experiments found yet.")
#         else:
#             for exp in experiments:
#                 st.markdown(f"**Experiment:** {exp.name} (id: {exp.experiment_id})")

#                 runs = client.search_runs(
#                     experiment_ids=[exp.experiment_id],
#                     run_view_type=ViewType.ACTIVE_ONLY,
#                     max_results=10,
#                     order_by=["attributes.start_time DESC"]
#                 )

#                 if not runs:
#                     st.write("No runs found.")
#                 else:
#                     for r in runs:
#                         st.write(
#                             f"- run_id: {r.info.run_id} | "
#                             f"status: {r.info.status} | "
#                             f"metrics: {r.data.metrics}"
#                         )

#     except Exception as e:
#         st.error(f"MLflow read error: {e}")

# else:
#     st.info("No mlruns/ directory found yet. Run training to generate MLflow runs.")
# if os.path.exists("mlruns"):
#     try:
#         import mlflow
#         from mlflow.entities import ViewType

#         # ✅ Windows-safe MLflow setup
#         mlflow.set_tracking_uri("mlruns")
#         client = mlflow.tracking.MlflowClient()

#         experiments = client.search_experiments()

#         if not experiments:
#             st.info("No MLflow experiments found yet.")
#         else:
#             for exp in experiments:
#                 st.markdown(f"**Experiment:** {exp.name} (id: {exp.experiment_id})")

#                 runs = client.search_runs(
#                     experiment_ids=[exp.experiment_id],
#                     run_view_type=ViewType.ACTIVE_ONLY,
#                     max_results=10,
#                     order_by=["attributes.start_time DESC"]
#                 )

#                 if not runs:
#                     st.write("No runs found.")
#                 else:
#                     for r in runs:
#                         st.write(
#                             f"- run_id: {r.info.run_id} | "
#                             f"status: {r.info.status} | "
#                             f"metrics: {r.data.metrics}"
#                         )

#     except Exception as e:
#         st.error(f"MLflow read error: {e}")

# else:
#     st.info("No mlruns/ directory found yet. Run training to generate MLflow runs.")
