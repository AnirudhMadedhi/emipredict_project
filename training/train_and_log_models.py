# training/train_and_log_models.py

import os
import shutil
import joblib
import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, OneHotEncoder, LabelEncoder
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression, LinearRegression
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.metrics import accuracy_score, mean_squared_error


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

    preprocessor = ColumnTransformer(
        transformers=[
            ('num', num_pipe, numeric),
            ('cat', cat_pipe, categorical)
        ],
        remainder='drop'
    )

    return preprocessor


# --------------------------------------------------
# Classification training
# --------------------------------------------------
def train_classification(X_train, X_test, y_train, y_test, preprocessor):
    models = {
        'logreg': LogisticRegression(max_iter=1000, n_jobs=-1),
        'rf': RandomForestClassifier(
            n_estimators=100,
            n_jobs=-1,
            random_state=42
        )
    }

    os.makedirs("models", exist_ok=True)

    best_model_path = None
    best_acc = -1

    for name, model in models.items():
        pipe = Pipeline([
            ('preproc', preprocessor),
            ('clf', model)
        ])

        pipe.fit(X_train, y_train)
        preds = pipe.predict(X_test)
        acc = accuracy_score(y_test, preds)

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
        'linreg': LinearRegression(),
        'rf': RandomForestRegressor(
            n_estimators=100,
            n_jobs=-1,
            random_state=42
        )
    }

    os.makedirs("models", exist_ok=True)

    best_model_path = None
    best_rmse = float("inf")

    for name, model in models.items():
        pipe = Pipeline([
            ('preproc', preprocessor),
            ('reg', model)
        ])

        pipe.fit(X_train, y_train)
        preds = pipe.predict(X_test)
        rmse = mean_squared_error(y_test, preds) ** 0.5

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

    df = pd.read_csv(data_path)

    features, numeric, categorical = get_feature_sets(df)

    X = df[features]
    y_cls = df['emi_eligibility']
    y_reg = df['max_monthly_emi']

    # Encode classification target
    le = LabelEncoder()
    y_cls_enc = le.fit_transform(y_cls)

    # Train-test splits
    X_train_c, X_test_c, y_train_c, y_test_c = train_test_split(
        X, y_cls_enc, test_size=0.2, random_state=42, stratify=y_cls_enc
    )

    X_train_r, X_test_r, y_train_r, y_test_r = train_test_split(
        X, y_reg, test_size=0.2, random_state=42
    )

    preprocessor = build_preprocessor(numeric, categorical)

    # Train models
    best_cls = train_classification(
        X_train_c, X_test_c, y_train_c, y_test_c, preprocessor
    )

    best_reg = train_regression(
        X_train_r, X_test_r, y_train_r, y_test_r, preprocessor
    )

    # Copy best models to output directory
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
