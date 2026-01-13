import os
import shutil
import joblib
import pandas as pd
import mlflow
import mlflow.sklearn

from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, OneHotEncoder, LabelEncoder
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression, LinearRegression
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.metrics import accuracy_score, mean_squared_error

from xgboost import XGBClassifier, XGBRegressor


# --------------------------------------------------
# Feature utilities
# --------------------------------------------------
def get_feature_sets(df):
    exclude = ['emi_eligibility', 'max_monthly_emi']
    features = [c for c in df.columns if c not in exclude]
    numeric = df[features].select_dtypes(include=['int64', 'float64']).columns.tolist()
    categorical = [c for c in features if c not in numeric]
    return features, numeric, categorical


def build_preprocessor(numeric, categorical):
    num_pipe = Pipeline([
        ('scaler', StandardScaler())
    ])

    cat_pipe = Pipeline([
        ('ohe', OneHotEncoder(handle_unknown='ignore', sparse_output=False))
    ])

    return ColumnTransformer(
        transformers=[
            ('num', num_pipe, numeric),
            ('cat', cat_pipe, categorical)
        ]
    )


# --------------------------------------------------
# Classification training
# --------------------------------------------------
def train_classification(X_train, X_test, y_train, y_test, preprocessor):

    models = {
        "logreg": LogisticRegression(max_iter=1000, n_jobs=-1),
        "rf": RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1),
        "xgb": XGBClassifier(
            n_estimators=200,
            max_depth=6,
            learning_rate=0.1,
            subsample=0.8,
            colsample_bytree=0.8,
            eval_metric="logloss",
            random_state=42
        )
    }

    os.makedirs("models", exist_ok=True)

    best_model_path = None
    best_acc = -1

    for name, model in models.items():
        mlflow.end_run()  # HARD reset – prevents collisions

        with mlflow.start_run(run_name=f"classification_{name}"):

            pipe = Pipeline([
                ("preproc", preprocessor),
                ("clf", model)
            ])

            pipe.fit(X_train, y_train)
            preds = pipe.predict(X_test)
            acc = accuracy_score(y_test, preds)

            # MLflow logging
            mlflow.log_param("task", "classification")
            mlflow.log_param("model_name", name)
            mlflow.log_param("model_class", model.__class__.__name__)
            mlflow.log_metric("accuracy", acc)

            mlflow.sklearn.log_model(pipe, "model")

            model_path = f"models/classification_{name}.pkl"
            joblib.dump(pipe, model_path)

            print(f"[classification] {name} accuracy = {acc:.4f}")

            if acc > best_acc:
                best_acc = acc
                best_model_path = model_path

    return best_model_path


# --------------------------------------------------
# Regression training
# --------------------------------------------------
def train_regression(X_train, X_test, y_train, y_test, preprocessor):

    models = {
        "linreg": LinearRegression(),
        "rf": RandomForestRegressor(n_estimators=100, random_state=42, n_jobs=-1),
        "xgb": XGBRegressor(
            n_estimators=300,
            max_depth=6,
            learning_rate=0.1,
            subsample=0.8,
            colsample_bytree=0.8,
            random_state=42
        )
    }

    os.makedirs("models", exist_ok=True)

    best_model_path = None
    best_rmse = float("inf")

    for name, model in models.items():
        mlflow.end_run()  # HARD reset

        with mlflow.start_run(run_name=f"regression_{name}"):

            pipe = Pipeline([
                ("preproc", preprocessor),
                ("reg", model)
            ])

            pipe.fit(X_train, y_train)
            preds = pipe.predict(X_test)
            mse = mean_squared_error(y_test, preds)
            rmse = mse ** 0.5
            # rmse = mean_squared_error(y_test, preds, squared=False)

            mlflow.log_param("task", "regression")
            mlflow.log_param("model_name", name)
            mlflow.log_param("model_class", model.__class__.__name__)
            mlflow.log_metric("rmse", rmse)

            mlflow.sklearn.log_model(pipe, "model")

            model_path = f"models/regression_{name}.pkl"
            joblib.dump(pipe, model_path)

            print(f"[regression] {name} RMSE = {rmse:.2f}")

            if rmse < best_rmse:
                best_rmse = rmse
                best_model_path = model_path

    return best_model_path


# --------------------------------------------------
# Main
# --------------------------------------------------
def main(data_path, out_dir):
    os.makedirs(out_dir, exist_ok=True)

    mlflow.set_experiment("emi_baseline_models")

    df = pd.read_csv(data_path)

    features, numeric, categorical = get_feature_sets(df)

    X = df[features]
    y_cls = LabelEncoder().fit_transform(df["emi_eligibility"])
    y_reg = df["max_monthly_emi"]

    X_train_c, X_test_c, y_train_c, y_test_c = train_test_split(
        X, y_cls, test_size=0.2, random_state=42, stratify=y_cls
    )

    X_train_r, X_test_r, y_train_r, y_test_r = train_test_split(
        X, y_reg, test_size=0.2, random_state=42
    )

    preprocessor = build_preprocessor(numeric, categorical)

    best_cls = train_classification(
        X_train_c, X_test_c, y_train_c, y_test_c, preprocessor
    )

    best_reg = train_regression(
        X_train_r, X_test_r, y_train_r, y_test_r, preprocessor
    )

    shutil.copy(best_cls, os.path.join(out_dir, "best_classification_model.pkl"))
    shutil.copy(best_reg, os.path.join(out_dir, "best_regression_model.pkl"))

    print("\n✅ Training complete")
    print("Saved best models to:", out_dir)


# --------------------------------------------------
# Entry point
# --------------------------------------------------
if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default="data/emi_dataset.csv")
    parser.add_argument("--out", default="models/")
    args = parser.parse_args()

    main(args.data, args.out)
