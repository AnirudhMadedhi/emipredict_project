# training/train_and_log_models.py
import os, mlflow, joblib
import pandas as pd, numpy as np
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, OneHotEncoder, LabelEncoder
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression, LinearRegression
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from xgboost import XGBClassifier, XGBRegressor
from sklearn.metrics import accuracy_score, mean_squared_error, mean_absolute_error, r2_score

def get_feature_sets(df):
    exclude = ['emi_eligibility','max_monthly_emi']
    features = [c for c in df.columns if c not in exclude]
    numeric = df[features].select_dtypes(include=['int64','float64']).columns.tolist()
    categorical = [c for c in features if c not in numeric]
    return features, numeric, categorical

def build_preprocessor(numeric, categorical):
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import StandardScaler, OneHotEncoder
    from sklearn.compose import ColumnTransformer
    num_pipe = Pipeline([('scaler', StandardScaler())])
    cat_pipe = Pipeline([('ohe', OneHotEncoder(handle_unknown='ignore', sparse=False))])
    pre = ColumnTransformer([('num', num_pipe, numeric), ('cat', cat_pipe, categorical)], remainder='drop')
    return pre

def train_classification(X_train, X_test, y_train, y_test, pre):
    models = {
        'logreg': LogisticRegression(max_iter=1000),
        'rf': RandomForestClassifier(n_estimators=200, n_jobs=-1, random_state=42),
        'xgb': XGBClassifier(use_label_encoder=False, eval_metric='mlogloss', n_estimators=200, random_state=42)
    }
    best = None; best_score = -1
    for name, model in models.items():
        with mlflow.start_run(run_name=f"classification_{name}"):
            pipe = Pipeline([('preproc', pre), ('clf', model)])
            pipe.fit(X_train, y_train)
            preds = pipe.predict(X_test)
            acc = accuracy_score(y_test, preds)
            mlflow.log_param("model", name)
            mlflow.log_metric("accuracy", float(acc))
            fname = f"models/classification_{name}.pkl"
            os.makedirs("models", exist_ok=True)
            joblib.dump(pipe, fname)
            mlflow.log_artifact(fname, artifact_path="models")
            print(f"[classification] {name} acc={acc:.4f}")
            if acc > best_score:
                best_score = acc; best = fname
    return best

def train_regression(X_train, X_test, y_train, y_test, pre):
    models = {
        'linreg': LinearRegression(),
        'rf': RandomForestRegressor(n_estimators=200, n_jobs=-1, random_state=42),
        'xgb': XGBRegressor(n_estimators=200, random_state=42)
    }
    best = None; best_rmse = 1e12
    for name, model in models.items():
        with mlflow.start_run(run_name=f"regression_{name}"):
            pipe = Pipeline([('preproc', pre), ('reg', model)])
            pipe.fit(X_train, y_train)
            preds = pipe.predict(X_test)
            rmse = mean_squared_error(y_test, preds, squared=False)
            mlflow.log_param("model", name)
            mlflow.log_metric("rmse", float(rmse))
            fname = f"models/regression_{name}.pkl"
            os.makedirs("models", exist_ok=True)
            joblib.dump(pipe, fname)
            mlflow.log_artifact(fname, artifact_path="models")
            print(f"[regression] {name} rmse={rmse:.2f}")
            if rmse < best_rmse:
                best_rmse = rmse; best = fname
    return best

def main(data_path, out_dir):
    os.makedirs(out_dir, exist_ok=True)
    df = pd.read_csv(data_path)
    features, numeric, categorical = get_feature_sets(df)
    X = df[features]
    y_cls = df['emi_eligibility']
    y_reg = df['max_monthly_emi']
    le = LabelEncoder(); y_cls_enc = le.fit_transform(y_cls)
    X_train_c, X_test_c, y_train_c, y_test_c = train_test_split(X, y_cls_enc, test_size=0.2, random_state=42, stratify=y_cls_enc)
    X_train_r, X_test_r, y_train_r, y_test_r = train_test_split(X, y_reg, test_size=0.2, random_state=42)
    pre = build_preprocessor(numeric, categorical)
    mlflow.set_tracking_uri("file://" + os.path.abspath("mlruns"))
    mlflow.set_experiment("EMIPredict_Experiment")
    best_cls = train_classification(X_train_c, X_test_c, y_train_c, y_test_c, pre)
    best_reg = train_regression(X_train_r, X_test_r, y_train_r, y_test_r, pre)
    import shutil
    shutil.copy(best_cls, os.path.join(out_dir, "best_classification_model.pkl"))
    shutil.copy(best_reg, os.path.join(out_dir, "best_regression_model.pkl"))
    print("Saved best models to", out_dir)

if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--data', default='data/emi_dataset.csv')
    parser.add_argument('--out', default='models/')
    args = parser.parse_args()
    main(args.data, args.out)
