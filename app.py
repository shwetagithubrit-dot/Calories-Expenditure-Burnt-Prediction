from fastapi import FastAPI, Form, Request
from fastapi.templating import Jinja2Templates
import pickle
import pandas as pd
import math
app = FastAPI()

try:
    with open("pipeline_model.pkl", "rb") as f:
        pipeline = pickle.load(f)
except FileNotFoundError:
    print("WARNING: 'pipeline_model.pkl' not found. Prediction will fail.")
    pipeline = None
templates = Jinja2Templates(directory="templates")
def calculate_bmr_tdee(gender, age, height, weight):
    if gender.lower() == 'male':
        bmr = (10 * weight) + (6.25 * height) - (5 * age) + 5
    else: 
        bmr = (10 * weight) + (6.25 * height) - (5 * age) - 161
    activity_multiplier = 1.55 
    tdee = bmr * activity_multiplier
    
    return round(bmr, 1), round(tdee, 1)

def calculate_diet_goals(tdee):
    """Calculates Bulking and Cutting targets based on TDEE."""
    maintenance = round(tdee, 0)
    bulking = round(tdee + 300, 0)
    cutting = round(tdee - 500, 0)
    
    return int(maintenance), int(bulking), int(cutting)
# ------------------------------------------

@app.get("/")
def home(request: Request):
    return templates.TemplateResponse("index.html", {"request": request})

@app.post("/predict")
def predict(
    request: Request,
    Gender: str = Form(...),
    Age: float = Form(...),
    Height: float = Form(...),
    Weight: float = Form(...),
    Duration: float = Form(...),
    Heart_Rate: float = Form(...),
    Body_Temp: float = Form(...)
):
    sample = pd.DataFrame({
        "Gender": [Gender],
        "Age": [Age],
        "Height": [Height],
        "Weight": [Weight],
        "Duration": [Duration],
        "Heart_Rate": [Heart_Rate],
        "Body_Temp": [Body_Temp]
    }, index=[0])

    if pipeline:
        result = pipeline.predict(sample)[0]
    else:
        result = 0.0 
    bmr, tdee = calculate_bmr_tdee(Gender, Age, Height, Weight)
    maintenance_cals, bulking_cals, cutting_cals = calculate_diet_goals(tdee)
    return templates.TemplateResponse("result.html", {
        "request": request, 
        "calories": result,
        "Gender": Gender,
        "Age": Age,
        "Height": Height,
        "Weight": Weight,
        "Duration": Duration,
        "Heart_Rate": Heart_Rate,
        "Body_Temp": Body_Temp,
        "BMR": bmr,
        "TDEE": tdee,
        "MAINTENANCE_CALS": maintenance_cals,
        "BULKING_CALS": bulking_cals,
        "CUTTING_CALS": cutting_cals,
    })

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, port=8000)