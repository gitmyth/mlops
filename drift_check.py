import mlflow
import pandas as pd
from sklearn.datasets import load_iris
from evidently.report import Report
from evidently.metric_preset import DataDriftPreset
from mlflow.tracking import MlflowClient

MODEL_NAME = "IrisClassifier"
MLFLOW_TRACKING_URI = "http://127.0.0.1:5000"

mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
client = MlflowClient()

# ---------------------------
# Reference data
# ---------------------------
X_ref, _ = load_iris(return_X_y=True)
reference = pd.DataFrame(
    X_ref,
    columns=[
        "sepal_length",
        "sepal_width",
        "petal_length",
        "petal_width",
    ]
)

# ---------------------------
# Simulated production data
# ---------------------------
current = reference.sample(frac=0.5, random_state=42).copy()

# FORCE DRIFT
current["petal_length"] *= 4
current["petal_width"] *= 4
current["sepal_width"] *= 0.1

# ---------------------------
# Drift detection
# ---------------------------
report = Report(metrics=[DataDriftPreset()])
report.run(reference_data=reference, current_data=current)

result = report.as_dict()
dataset_drift = result["metrics"][0]["result"]["dataset_drift"]

print("Dataset drift detected:", dataset_drift)

# ---------------------------
# Auto rollback
# ---------------------------
if dataset_drift:
    print("Drift detected; rolling back production model")

    try:
        client.delete_registered_model_alias(
            MODEL_NAME, "candidate"
        )
        print("Candidate alias removed")
        # exit(1)
    except:
        print("No candidate alias found")
        # exit(1)
else:
    print("No drift detected; Candidate retained")
