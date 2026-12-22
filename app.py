import sqlite3
from contextlib import closing
from datetime import datetime
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import streamlit as st

BASE = Path(__file__).parent
DB = BASE / "history.db"
REF_YEAR = 2026  # training me yahi use hua tha, mat badalna
LUXURY = ["Mercedes-Benz", "BMW", "Audi", "Jaguar", "Land Rover",
          "Porsche", "Volvo", "Bentley", "Lamborghini", "Mini"]

st.set_page_config(page_title="CarDaam", page_icon="🚗", layout="wide")

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Barlow:wght@400;600;800&display=swap');
html, body, h1, h2, h3, p, label, button {font-family:'Barlow',sans-serif !important;}
.hero {background:#17212B; padding:28px 32px; border-radius:14px;
       border-bottom:6px dashed #F4C20D; margin-bottom:24px;}
.hero h1, .hero p {color:#fff; margin:0; padding:0;}
.plate {background:#F4C20D; color:#111; border:4px solid #111; border-radius:10px;
        text-align:center; padding:18px; font-size:2.6rem; font-weight:800;}
</style>
""", unsafe_allow_html=True)


@st.cache_resource
def load_model():
    return joblib.load(BASE / "car_price_model.pkl")


@st.cache_data
def load_data():
    return pd.read_csv(BASE / "used_car_clean.csv")


def run_sql(query, params=()):
    with closing(sqlite3.connect(DB)) as con, con:
        con.execute("""CREATE TABLE IF NOT EXISTS history (
            time TEXT, car TEXT, year INTEGER, km INTEGER,
            city TEXT, price REAL)""")
        return con.execute(query, params).fetchall()


def hero(title, text):
    st.markdown(f'<div class="hero"><h1>{title}</h1><p>{text}</p></div>',
                unsafe_allow_html=True)


df = load_data()


def predict_page():
    hero("Apni car ka daam jaano", "Details bharo aur estimated price dekho.")
    left, right = st.columns([3, 2], gap="large")

    with left:
        a, b = st.columns(2)
        brand = a.selectbox("Brand", sorted(df["Brand"].unique()))
        name = b.selectbox("Model", sorted(df[df["Brand"] == brand]["Model"].unique()))
        cars = df[df["Model"] == name]
        year = a.number_input("Year", int(REF_YEAR - df["Car_Age"].max()),
                              int(REF_YEAR - df["Car_Age"].min()), 2015)
        km = b.number_input("Kilometers driven", 0, 500000, 50000, step=5000)
        fuel = a.selectbox("Fuel", sorted(cars["Fuel_Type"].unique()))
        trans = b.selectbox("Transmission", sorted(cars["Transmission"].unique()))
        owner = a.selectbox("Owner", sorted(df["Owner_Type"].unique()))
        city = b.selectbox("City", sorted(df["Location"].unique()))
        clicked = st.button("Predict price", type="primary")

    with right:
        if not clicked:
            st.info("Form bharkar Predict price dabao.")
            return
        same = cars[(cars["Fuel_Type"] == fuel) & (cars["Transmission"] == trans)]
        if same.empty:
            same = cars
        age = REF_YEAR - year
        row = pd.DataFrame([{
            "Location": city, "Fuel_Type": fuel, "Transmission": trans,
            "Owner_Type": owner, "Brand": brand, "Model": name,
            "Mileage": same["Mileage"].median(), "Engine": same["Engine"].median(),
            "Power": same["Power"].median(), "Seats": same["Seats"].median(),
            "Mileage_units": "km/kg" if fuel in ["CNG", "LPG"] else "kmpl",
            "Car_Age": age, "Km_per_year": km / age, "Log_Km": np.log1p(km),
            "Is_Luxury": int(brand in LUXURY),
        }])
        price = float(load_model().predict(row)[0])
        st.markdown(f'<div class="plate">₹ {price:.2f} lakh</div>',
                    unsafe_allow_html=True)
        st.caption("Ye purane data par based estimate hai, aaj ka market rate nahi.")
        run_sql("INSERT INTO history VALUES (?,?,?,?,?,?)",
                (datetime.now().strftime("%d-%m-%Y %H:%M"), name, int(year),
                 int(km), city, round(price, 2)))


def history_page():
    hero("Search history", "Ab tak ke saare predictions.")
    rows = run_sql("SELECT * FROM history ORDER BY rowid DESC")
    if not rows:
        st.info("Abhi koi prediction nahi hai. Predict page se shuru karo.")
        return
    table = pd.DataFrame(rows, columns=["Time", "Car", "Year", "Km", "City", "Price (lakh)"])
    st.dataframe(table, hide_index=True)
    st.download_button("Download CSV", table.to_csv(index=False), "history.csv")


def insights_page():
    hero("Market insights", "Dataset me cars ke daam kaise hain.")
    brand = st.selectbox("Brand", ["All brands"] + sorted(df["Brand"].unique()))
    data = df if brand == "All brands" else df[df["Brand"] == brand]
    a, b = st.columns(2)
    a.metric("Cars in data", f"{len(data):,}")
    b.metric("Median price", f"₹ {data['Price'].median():.2f} lakh")
    st.subheader("Median price by city (lakh)")
    st.bar_chart(data.groupby("Location")["Price"].median())
    st.subheader("Median price by car age (lakh)")
    st.line_chart(data.groupby("Car_Age")["Price"].median())


def about_page():
    hero("About", "Ye project kaise bana.")
    st.write(f"Model **{len(df):,} used cars** ke data par train hua hai. "
             "Algorithm LightGBM hai, jisme price ka log transform use hua hai.")
    a, b, c = st.columns(3)
    a.metric("R² (test)", "0.895")
    b.metric("Average error", "₹ 1.23 lakh")
    c.metric("MAPE", "12.2%")


st.navigation([
    st.Page(predict_page, title="Predict", icon="🚗", default=True),
    st.Page(history_page, title="History", icon="🕘"),
    st.Page(insights_page, title="Insights", icon="📊"),
    st.Page(about_page, title="About", icon="ℹ️"),
]).run()