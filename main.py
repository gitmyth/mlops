from fastapi import FastAPI
from pydantic import BaseModel
import numpy as np
import mlflow.pyfunc
import os

app = FastAPI()

MODEL_URI = "models:/IrisClassifier@candidate"

model = mlflow.pyfunc.load_model(MODEL_URI)

class IrisInput(BaseModel):
    Sepal_Length: float
    Sepal_Width: float
    Petal_Length: float
    Petal_Width: float

LABELS = {
    0: "Iris-setosa",
    1: "Iris-versicolor",
    2: "Iris-virginica"
}

@app.post("/predict")
def predict(data: IrisInput):
    features = np.array([[  
        data.Sepal_Length,
        data.Sepal_Width,
        data.Petal_Length,
        data.Petal_Width
    ]])

    prediction = model.predict(features)

    return {
        "class_id": int(prediction[0]),
        "class_name": LABELS[int(prediction[0])],
        "model_uri": MODEL_URI
    }

@app.get("/")
def read_root():
    return {"message": "Iris Classifier API is running."}