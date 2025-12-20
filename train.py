import mlflow
import mlflow.sklearn
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    precision_score,
    recall_score,
    f1_score
)
import joblib
import os
import time

# ---------------------------
# Versioning & experiment
# ---------------------------
VERSION = int(time.time())
EXPERIMENT_NAME = "Iris_Classification_Experiment"

mlflow.set_tracking_uri("http://127.0.0.1:5000")
mlflow.set_experiment(EXPERIMENT_NAME)

# ---------------------------
# Data
# ---------------------------
X, y = load_iris(return_X_y=True)

TEST_SIZE = 0.2
RANDOM_STATE = 42
N_ESTIMATORS = 100

X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=TEST_SIZE,
    random_state=RANDOM_STATE
)

# ---------------------------
# Training
# ---------------------------
with mlflow.start_run():

    model = RandomForestClassifier(
        n_estimators=N_ESTIMATORS,
        random_state=RANDOM_STATE
    )
    model.fit(X_train, y_train)

    preds = model.predict(X_test)

    # ---------------------------
    # Metrics
    # ---------------------------
    acc = accuracy_score(y_test, preds)
    precision = precision_score(y_test, preds, average="macro")
    recall = recall_score(y_test, preds, average="macro")
    f1 = f1_score(y_test, preds, average="macro")

    # ---------------------------
    # Log parameters
    # ---------------------------
    mlflow.log_param("n_estimators", N_ESTIMATORS)
    mlflow.log_param("test_size", TEST_SIZE)
    mlflow.log_param("random_state", RANDOM_STATE)

    # ---------------------------
    # Log metrics
    # ---------------------------
    mlflow.log_metric("accuracy", acc)
    mlflow.log_metric("precision_macro", precision)
    mlflow.log_metric("recall_macro", recall)
    mlflow.log_metric("f1_macro", f1)

    # ---------------------------
    # Log MLflow model
    # ---------------------------
    mlflow.sklearn.log_model(
        sk_model=model,
        artifact_path="model",
        registered_model_name="IrisClassifier"
    )

    # ---------------------------
    # Save deployment artifacts
    # ---------------------------
    os.makedirs("models", exist_ok=True)
    os.makedirs("reports", exist_ok=True)

    model_path = f"models/iris_model_v{VERSION}.pkl"
    joblib.dump(model, model_path)

    report = classification_report(y_test, preds)
    report_path = f"reports/classification_report_v{VERSION}.txt"

    with open(report_path, "w") as f:
        f.write(report)

    # ---------------------------
    # Log artifacts
    # ---------------------------
    mlflow.log_artifact(model_path, artifact_path="deployment_model")
    mlflow.log_artifact(report_path, artifact_path="reports")

    # ---------------------------
    # Metadata / tags
    # ---------------------------
    mlflow.set_tag("model_version", VERSION)
    mlflow.set_tag("model_type", "RandomForestClassifier")
    mlflow.set_tag("deployment_ready", "true")

    # ---------------------------
    # Latest pointer for runtime
    # ---------------------------
    with open("models/latest.txt", "w") as f:
        f.write(model_path)

    mlflow.log_artifact("models/latest.txt", artifact_path="deployment_model")

    print(f"Accuracy: {acc}")
    print(f"Model saved at: {model_path}")
