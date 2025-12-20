import os
import time
import json
import joblib
import mlflow
import mlflow.sklearn

from mlflow.tracking import MlflowClient
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report

# -----------------------------
# CONFIG
# -----------------------------
EXPERIMENT_NAME = "Iris_Classification_Exp"
MODEL_NAME = "IrisClassifier"
ACCURACY_THRESHOLD = 0.90
MLFLOW_TRACKING_URI = "http://127.0.0.1:5000"

VERSION = int(time.time())
ARTIFACT_DIR = "models"

os.makedirs(ARTIFACT_DIR, exist_ok=True)

# -----------------------------
# MLflow setup
# -----------------------------
mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
mlflow.set_experiment(EXPERIMENT_NAME)
client = MlflowClient()

# -----------------------------
# Data
# -----------------------------
X, y = load_iris(return_X_y=True)

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# -----------------------------
# Training
# -----------------------------
with mlflow.start_run(run_name=f"rf_train_{VERSION}") as run:

    model = RandomForestClassifier(
        n_estimators=100,
        max_depth=5,
        random_state=42
    )
    model.fit(X_train, y_train)

    preds = model.predict(X_test)
    acc = accuracy_score(y_test, preds)

    # -------------------------
    # Params & metrics
    # -------------------------
    mlflow.log_param("model", "RandomForest")
    mlflow.log_param("n_estimators", 100)
    mlflow.log_param("max_depth", 5)

    mlflow.log_metric("accuracy", acc)

    report = classification_report(y_test, preds, output_dict=True)
    for label, metrics in report.items():
        if isinstance(metrics, dict):
            for k, v in metrics.items():
                mlflow.log_metric(f"{label}_{k}", v)

    # -------------------------
    # Save artifacts
    # -------------------------
    model_path = f"{ARTIFACT_DIR}/iris_model_{VERSION}.pkl"
    joblib.dump(model, model_path)
    mlflow.log_artifact(model_path, artifact_path="deployment")

    report_path = f"{ARTIFACT_DIR}/classification_report.json"
    with open(report_path, "w") as f:
        json.dump(report, f, indent=2)
    mlflow.log_artifact(report_path, artifact_path="reports")

    # -------------------------
    # Log & register model (ONCE)
    # -------------------------
    model_uri = f"runs:/{run.info.run_id}/model"

    mlflow.sklearn.log_model(
        sk_model=model,
        artifact_path="model",
        registered_model_name=MODEL_NAME
    )

    # Fetch newly created version safely
    versions = client.search_model_versions(
        f"name='{MODEL_NAME}'"
    )
    latest_version = max(
        versions, key=lambda v: int(v.version)
    ).version

    print(f"Accuracy: {acc}")
    print(f"Registered model version: {latest_version}")

    # -------------------------
    # Alias-based promotion
    # -------------------------
    if acc >= ACCURACY_THRESHOLD:
        print("Accuracy threshold met; promoting to champion")

        # Remove existing champion (rollback-safe)
        try:
            client.delete_registered_model_alias(
                MODEL_NAME, "champion"
            )
        except:
            pass

        client.set_registered_model_alias(
            MODEL_NAME,
            alias="champion",
            version=latest_version
        )

        # client.set_registered_model_alias(
        #     MODEL_NAME,
        #     alias="champion",
        #     version=latest_version
        # )

        # Load back the champion model
        print("Loading champion model...")
        champion_model = mlflow.sklearn.load_model(
            model_uri=f"models:/{MODEL_NAME}@champion"
        )
        print(f"Promoted model version {latest_version} to 'champion'")

        y_pred = champion_model.predict(X_test)
        preds = y_pred[:4]

        print("Sample predictions from champion model:", preds)

    else:
        print("Accuracy below threshold; not promoted")
