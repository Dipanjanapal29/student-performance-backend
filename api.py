from fastapi import FastAPI
import pickle
import numpy as np

app = FastAPI()

with open("student_model.pkl", "rb") as f:
    model = pickle.load(f)

@app.get("/")
def home():
    return {"message": "Student Performance API Running"}

@app.post("/predict")
def predict(data: dict):
    values = np.array(list(data.values())).reshape(1, -1)
    prediction = model.predict(values)
    return {"prediction": int(prediction[0])}