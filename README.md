# CarDaam: Used Car Price Predictor

**Live app:** https://used-car-price-app-hbsgzemrqohhqs9gha7cdg.streamlit.app/

**API docs:** https://used-car-price-app.onrender.com/docs

The free API server sleeps when idle, so the first request may be slow.

A web app that estimates the price of a used car (in ₹ lakh) from its model, year, kilometres driven, fuel, transmission, owner history and city.

## Features
- Sign up and login with Supabase Auth; each user sees only their own history
- Price prediction through a FastAPI backend with input validation
- Streamlit frontend with Predict, History, Insights and About pages
- Prediction history stored in Supabase (PostgreSQL), with CSV download
- Charts of median price by city and by car age

## Architecture
```mermaid
flowchart LR
    U[User] --> S[Streamlit app]
    S -->|token + requests| A[FastAPI]
    A --> M[LightGBM model]
    A --> D[(Supabase PostgreSQL)]
```

## Model
- Data: 5,843 used car records after cleaning, 80/20 train/test split
- Features: car age, log of kilometres, kilometres per year, brand, model, luxury flag and specs
- scikit-learn pipeline for imputation, scaling and one-hot encoding
- Log-transformed target to handle skewed prices
- Compared linear models, Random Forest, Gradient Boosting, XGBoost and LightGBM with 5-fold cross-validation
- Deployed model in the app: tuned LightGBM

| Metric (test set) | Value |
|---|---|
| R² | 0.895 |
| Mean absolute error | ₹1.23 lakh |
| MAPE | 12.2% |

Untuned XGBoost scored slightly higher on the same test set (R² 0.905, MAE ₹1.21 lakh).

## Run locally
Python 3.13 is recommended.

```bash
pip install -r requirements.txt
python -m uvicorn api:app --reload
```

Set `SUPABASE_URL`, `SUPABASE_KEY` and `SUPABASE_PUBLISHABLE_KEY` before starting the API.

In a second terminal:

```bash
python -m streamlit run app.py
```

API docs: http://127.0.0.1:8000/docs

## Limitations
- The data is old, so estimates do not reflect current market prices.
- Engine, power, mileage and seats are filled with typical values for the chosen model.
- Email confirmation is off, and a page refresh logs the user out.

## Future improvements
- Automated tests
- Rate limiting
