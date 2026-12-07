from pathlib import Path

import joblib
import pandas as pd
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

BASE = Path(__file__).resolve().parent
DATA = BASE / 'data' / 'train.csv'

FEATURES = ['hour', 'dayofweek', 'month', 'holiday', 'workingday',
            'weather', 'temp', 'humidity', 'windspeed']


def load_data(path):
    df = pd.read_csv(path, parse_dates=['datetime'])
    df = df.sort_values('datetime').reset_index(drop=True)
    df['hour'] = df['datetime'].dt.hour
    df['dayofweek'] = df['datetime'].dt.dayofweek
    df['month'] = df['datetime'].dt.month
    return df


def evaluate(name, y_true, y_pred):
    return {
        'Модель': name,
        'MAE': mean_absolute_error(y_true, y_pred),
        'RMSE': mean_squared_error(y_true, y_pred) ** 0.5,
        'R2': r2_score(y_true, y_pred),
    }


def main():
    df = load_data(DATA)
    split = int(len(df) * 0.8)
    train, test = df.iloc[:split], df.iloc[split:]
    X_train, y_train = train[FEATURES], train['count']
    X_test, y_test = test[FEATURES], test['count']

    # эталон: среднее по (тип дня, час) из обучающей выборки
    typical = train.groupby(['workingday', 'hour'])['count'].mean()
    keys = pd.MultiIndex.from_frame(test[['workingday', 'hour']])
    rows = [evaluate('Эталон', y_test, typical.reindex(keys).values)]

    models = {
        'Линейная регрессия': LinearRegression(),
        'Случайный лес': RandomForestRegressor(n_estimators=300, random_state=42, n_jobs=-1),
        'Градиентный бустинг': GradientBoostingRegressor(random_state=42),
    }
    for name, model in models.items():
        model.fit(X_train, y_train)
        pred = model.predict(X_test).clip(min=0)
        rows.append(evaluate(name, y_test, pred))

    results = pd.DataFrame(rows).sort_values('MAE')
    print(results.to_string(index=False))
    results.to_csv(BASE / 'results.csv', index=False)

    joblib.dump(models['Случайный лес'], BASE / 'model.joblib')
    joblib.dump(typical.to_dict(), BASE / 'typical.joblib')
    print('Модель сохранена: model.joblib, typical.joblib')


if __name__ == '__main__':
    main()