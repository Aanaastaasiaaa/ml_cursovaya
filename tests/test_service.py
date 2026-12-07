from fastapi.testclient import TestClient

from app.main import app
from app.pricing import price_multiplier

client = TestClient(app)

VALID = {
    'timestamp': '2012-09-10T18:00:00',
    'temp': 25,
    'humidity': 50,
    'windspeed': 10,
    'weather': 1,
    'holiday': 0,
    'base_price': 5,
}


def test_peak_is_capped():
    assert price_multiplier(1000, 200) == 1.5


def test_low_demand_is_floored():
    assert price_multiplier(20, 200) == 0.8


def test_typical_demand_is_neutral():
    assert price_multiplier(200, 200) == 1.0


def test_health():
    r = client.get('/health')
    assert r.status_code == 200
    assert r.json() == {'status': 'ok'}


def test_predict_returns_price_in_bounds():
    r = client.post('/predict', json=VALID)
    assert r.status_code == 200
    data = r.json()
    assert 0.8 <= data['price_multiplier'] <= 1.5
    assert data['price'] > 0


def test_predict_rejects_invalid_humidity():
    r = client.post('/predict', json={**VALID, 'humidity': 150})
    assert r.status_code == 422