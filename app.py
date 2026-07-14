from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
import joblib

# Load trained model
model = joblib.load("model.pkl")

# Create FastAPI app
app = FastAPI()

# Input schema
class StudentInput(BaseModel):
    hours: float

# Home endpoint
@app.get("/")
def home():
    return {
        "message": "Student Score Prediction API"
    }

# Prediction endpoint
@app.post("/predict")
def predict(data: StudentInput):

    if data.hours < 0:
        raise HTTPException(
            status_code=400,
            detail="Hours cannot be negative"
        )

    prediction = model.predict([[data.hours]])

    return {
        "hours_studied": data.hours,
        "predicted_score": round(prediction[0], 2)
    }