from datetime import datetime
from pathlib import Path

import joblib
import pandas as pd
from fastapi import FastAPI
from pydantic import BaseModel, Field

from app.pricing import price_multiplier

BASE = Path(__file__).resolve().parent.parent
model = joblib.load(BASE / 'model.joblib')
typical = joblib.load(BASE / 'typical.joblib')

FEATURES = ['hour', 'dayofweek', 'month', 'holiday', 'workingday',
            'weather', 'temp', 'humidity', 'windspeed']

app = FastAPI(title='Demand forecasting service')


class PredictRequest(BaseModel):
    timestamp: datetime
    temp: float
    humidity: float = Field(ge=0, le=100)
    windspeed: float = Field(ge=0)
    weather: int = Field(ge=1, le=4)
    holiday: int = Field(ge=0, le=1)
    base_price: float = Field(gt=0)


def to_features(r: PredictRequest) -> pd.DataFrame:
    t = r.timestamp
    row = {
        'hour': t.hour,
        'dayofweek': t.weekday(),
        'month': t.month,
        'holiday': r.holiday,
        'workingday': int(t.weekday() < 5 and r.holiday == 0),
        'weather': r.weather,
        'temp': r.temp,
        'humidity': r.humidity,
        'windspeed': r.windspeed,
    }
    return pd.DataFrame([row])[FEATURES]


@app.get('/health')
def health():
    return {'status': 'ok'}


@app.post('/predict')
def predict(req: PredictRequest):
    x = to_features(req)
    demand = max(float(model.predict(x)[0]), 0.0)
    key = (int(x.loc[0, 'workingday']), int(x.loc[0, 'hour']))
    typ = typical.get(key, demand)
    k = price_multiplier(demand, typ)
    return {
        'predicted_demand': round(demand),
        'typical_demand': round(typ),
        'price_multiplier': round(k, 2),
        'price': round(req.base_price * k, 2),
    }