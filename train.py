import mlflow
import mlflow.sklearn
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report
import joblib
import os
import time

VERSION = int(time.time())

experiment_version = f"Iris_Classification_Experiment"
mlflow.set_experiment(experiment_version)
mlflow.set_tracking_uri("http://127.0.0.1:5000/")

# Load data
X, y = load_iris(return_X_y=True)

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Start MLflow run
with mlflow.start_run():
    model = RandomForestClassifier(n_estimators=100, random_state=42)
    model.fit(X_train, y_train)

    preds = model.predict(X_test)
    acc = accuracy_score(y_test, preds)

    # Log metrics & model
    mlflow.log_metric("accuracy", acc)
    mlflow.sklearn.log_model(model, "Iris_Classification_model")

    report = classification_report(y_test, preds)
    print("Classification Report:\n", report)

    os.makedirs("models", exist_ok=True)

    model_path = f"models/iris_model_v{VERSION}.pkl"
    joblib.dump(model, model_path)

    with open("models/latest.txt", "w") as f:
        f.write(model_path)

    # joblib.dump(model, "models/iris_model.pkl")

    print("Accuracy:", acc)
