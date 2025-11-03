from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
import pickle
from src.f1_scripts import read_clean_data, convert_id, personalize_data, find_deltas, forecast, validate_driver, validate_circuit, validate_qual_pos
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse
import os

with open("f1_model.pkl", "rb") as f:
    model = pickle.load(f)

filtered_df, drivers, circuits = read_clean_data()

app = FastAPI()
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

class QualInput(BaseModel):
    driver_name: str
    circuit_name: str
    qualify_pos: int

app.mount("/static", StaticFiles(directory="static"), name="static")

@app.get("/")
def root():
    return FileResponse(os.path.join("static", "index.html"))

@app.post("/predict")
def predict(qual_input: QualInput):

    driverRefs = drivers['driverRef'].tolist()
    circuitRefs = circuits['circuitRef'].tolist()

    try:
        validate_driver(qual_input.driver_name, driverRefs)
        validate_circuit(qual_input.circuit_name, circuitRefs)
        validate_qual_pos(qual_input.qualify_pos)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    
    driver_id, circuit_id = convert_id(qual_input.driver_name, qual_input.circuit_name, drivers, circuits)
    user_df = personalize_data(driver_id, circuit_id, filtered_df)

    if user_df.empty:
        raise HTTPException(status_code = 404, detail="No data found for that driver and circuit!")
    
    deltas = find_deltas(user_df)
    prediction = forecast(user_df[['qualify_pos']], deltas, qual_input.qualify_pos)
    final_pos = qual_input.qualify_pos + prediction
    
    return {"prediction": round(final_pos)}