import os
from pathlib import Path

import pandas as pd
import requests
import streamlit as st

BASE = Path(__file__).parent
REF_YEAR = 2026  # training me yahi use hua tha, mat badalna
API_URL = os.getenv("API_URL", "http://127.0.0.1:8000")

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


@st.cache_data
def load_data():
    return pd.read_csv(BASE / "used_car_clean.csv")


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
        payload = {"model": name, "year": int(year), "km": int(km), "fuel": fuel,
                   "transmission": trans, "owner": owner, "city": city}
        try:
            r = requests.post(f"{API_URL}/predict", json=payload, timeout=90)
            r.raise_for_status()
        except requests.RequestException:
            st.error("API se price nahi mili. Check karo ki API chal rahi hai.")
            return
        price = r.json()["price_lakh"]
        st.markdown(f'<div class="plate">₹ {price:.2f} lakh</div>',
                    unsafe_allow_html=True)
        st.caption("Ye purane data par based estimate hai, aaj ka market rate nahi.")


def history_page():
    hero("Search history", "Ab tak ke saare predictions.")
    try:
        r = requests.get(f"{API_URL}/history", timeout=90)
        r.raise_for_status()
    except requests.RequestException:
        st.error("History load nahi hui. API aur database check karo.")
        return
    rows = r.json()
    if not rows:
        st.info("Abhi koi prediction nahi hai. Predict page se shuru karo.")
        return
    table = pd.DataFrame(rows)
    table.columns = ["Time (UTC)", "Car", "Year", "Km", "City", "Price (lakh)"]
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