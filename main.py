from fastapi import FastAPI
from pydantic import BaseModel
import joblib
import numpy as np

app = FastAPI()

with open("models/latest.txt") as f:
    model_path = f.read().strip()

model = joblib.load(model_path)

# model = joblib.load("models/iris_model.pkl")

class IrisInput(BaseModel):
    Sepal_Length: float
    Sepal_Width: float
    Petal_Length: float
    Petal_Width: float

@app.post("/predict")
def predict(data: IrisInput):
    features = np.array([[  
        data.Sepal_Length,
        data.Sepal_Width,
        data.Petal_Length,
        data.Petal_Width
    ]])
    prediction = model.predict(features)

    LABELS = {
    0: "Iris-setosa",
    1: "Iris-versicolor",
    2: "Iris-virginica"
    }

    return {
        "class_id": int(prediction[0]),
        "class_name": LABELS[int(prediction[0])],
        "model_version": model_path
    }

    # return {"prediction": int(prediction[0])}
