# sales_forecast/src/train.py  (memory-safe)
import os, argparse, joblib, pandas as pd, numpy as np
from sklearn.model_selection import TimeSeriesSplit
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error

def add_lags(df, target_col, group_cols, lags=(1,7,14)):
    df = df.sort_values(group_cols + ["date"])
    for lag in lags:
        df[f"lag_{lag}"] = df.groupby(group_cols)[target_col].shift(lag)
    # календарные признаки
    df["dow"]   = df["date"].dt.dayofweek
    df["month"] = df["date"].dt.month
    return df.dropna().reset_index(drop=True)

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", default="data/train.csv")
    parser.add_argument("--output", default="model/model.pkl")
    # чтобы сильно не раздувать данные — возьмём последние 730 дней (≈2 года)
    parser.add_argument("--last_days", type=int, default=730)
    args = parser.parse_args()

    df = pd.read_csv(args.input, parse_dates=["date"])
    if args.last_days:
        cutoff = df["date"].max() - pd.Timedelta(days=args.last_days)
        df = df[df["date"] >= cutoff].copy()

    df = add_lags(df, "sales", ["store", "item"])

    y = df["sales"].astype("float32")
    X = df.drop(columns=["sales"])
    if "date" in X.columns:
        X = X.drop(columns=["date"])

    # экономим память
    for c in X.columns:
        if X[c].dtype == "int64":
            X[c] = X[c].astype("int32")
        elif X[c].dtype == "float64":
            X[c] = X[c].astype("float32")

    tscv = TimeSeriesSplit(n_splits=5)
    best_model, best_rmse = None, 1e18
    rmses = []

    # более компактная модель
    model_params = dict(
        n_estimators=120,
        max_depth=12,
        min_samples_leaf=5,
        max_features="sqrt",
        n_jobs=1,              # отключаем параллелизм — меньше пиковая память
        random_state=42
    )

    for tr_idx, va_idx in tscv.split(X):
        X_tr, X_va = X.iloc[tr_idx], X.iloc[va_idx]
        y_tr, y_va = y.iloc[tr_idx], y.iloc[va_idx]

        model = RandomForestRegressor(**model_params)
        model.fit(X_tr, y_tr)
        pred = model.predict(X_va).astype("float32")
        rmse = np.sqrt(mean_squared_error(y_va, pred))
        rmses.append(rmse)
        if rmse < best_rmse:
            best_rmse, best_model = rmse, model

    print("CV RMSEs:", [round(r, 2) for r in rmses])
    print(f"Best RMSE: {best_rmse:.2f}")

    # дообучим на всём доступном куске
    best_model.fit(X, y)
    os.makedirs("model", exist_ok=True)
    joblib.dump(best_model, args.output)
    print("Saved:", args.output)

if __name__ == "__main__":
    main()