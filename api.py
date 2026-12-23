import os
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import requests
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

BASE = Path(__file__).parent
REF_YEAR = 2026  # training me yahi use hua tha
LUXURY = ["Mercedes-Benz", "BMW", "Audi", "Jaguar", "Land Rover",
          "Porsche", "Volvo", "Bentley", "Lamborghini", "Mini"]

model = joblib.load(BASE / "car_price_model.pkl")
df = pd.read_csv(BASE / "used_car_clean.csv")
MIN_YEAR = int(REF_YEAR - df["Car_Age"].max())
MAX_YEAR = int(REF_YEAR - df["Car_Age"].min())

app = FastAPI(title="CarDaam API")


def supabase(method, **kwargs):
    url, key = os.getenv("SUPABASE_URL"), os.getenv("SUPABASE_KEY")
    if not url or not key:
        raise HTTPException(503, "Database set nahi hai")
    try:
        r = requests.request(method, f"{url.rstrip('/')}/rest/v1/history",
                             headers={"apikey": key}, timeout=15, **kwargs)
        r.raise_for_status()
    except requests.RequestException as error:
        print("Database error:", error)
        raise HTTPException(503, "Database se baat nahi ho payi")
    return r.json() if method == "GET" else None


@app.get("/history")
def history():
    return supabase("GET", params={"select": "created_at,car,year,km,city,price",
                                   "order": "id.desc", "limit": 100})


class Car(BaseModel):
    model: str = Field(examples=["Maruti Swift"])
    year: int = Field(ge=MIN_YEAR, le=MAX_YEAR, examples=[2015])
    km: int = Field(ge=0, le=500000, examples=[50000])
    fuel: str = Field(examples=["Petrol"])
    transmission: str = Field(examples=["Manual"])
    owner: str = Field(examples=["First"])
    city: str = Field(examples=["Pune"])


def check(value, column):
    allowed = sorted(df[column].unique())
    if value not in allowed:
        raise HTTPException(422, f"{column} galat hai. Sahi options: {allowed}")


@app.get("/")
def home():
    return {"status": "ok"}


@app.post("/predict")
def predict(car: Car):
    cars = df[df["Model"] == car.model]
    if cars.empty:
        raise HTTPException(404, "Ye car model data me nahi hai")
    check(car.fuel, "Fuel_Type")
    check(car.transmission, "Transmission")
    check(car.owner, "Owner_Type")
    check(car.city, "Location")

    same = cars[(cars["Fuel_Type"] == car.fuel)
                & (cars["Transmission"] == car.transmission)]
    if same.empty:
        same = cars
    brand = cars["Brand"].iloc[0]
    age = REF_YEAR - car.year
    row = pd.DataFrame([{
        "Location": car.city, "Fuel_Type": car.fuel,
        "Transmission": car.transmission, "Owner_Type": car.owner,
        "Brand": brand, "Model": car.model,
        "Mileage": same["Mileage"].median(), "Engine": same["Engine"].median(),
        "Power": same["Power"].median(), "Seats": same["Seats"].median(),
        "Mileage_units": "km/kg" if car.fuel in ["CNG", "LPG"] else "kmpl",
        "Car_Age": age, "Km_per_year": car.km / age,
        "Log_Km": np.log1p(car.km), "Is_Luxury": int(brand in LUXURY),
    }])
    price = round(float(model.predict(row)[0]), 2)
    try:
        supabase("POST", json={"car": car.model, "year": car.year, "km": car.km,
                               "city": car.city, "price": price})
    except HTTPException:
        pass  # database band ho to bhi price milni chahiye
    return {"price_lakh": price}
