# -*- coding: utf-8 -*-
# XGBoost forecasting (monthly asylum applications): train 2015–2024, forecast 24 months

import json
from datetime import datetime

import duckdb
import numpy as np
import pandas as pd
from xgboost import XGBRegressor
from sklearn.model_selection import TimeSeriesSplit

# ---------------- config ----------------
DB_PATH = r"C:\...\eurostats.db"
SCHEMA = "eurostat"
SOURCE = f"{SCHEMA}.asylum_applications"
OUT_TBL = f"{SCHEMA}.asylum_applications_XGBoost"

TRAIN_START = pd.Timestamp("2015-01-01")
TRAIN_END   = pd.Timestamp("2024-12-01")
H = 24
N_LAGS = 12

XGB_PARAMS = {
    "objective": "reg:squarederror",
    "n_estimators": 300,
    "learning_rate": 0.05,
    "max_depth": 3,
    "subsample": 0.8,
    "colsample_bytree": 0.8,
    "reg_lambda": 1.0,
    "random_state": 42,
}

# ---------------- helpers ----------------
def ensure_monthly(ts: pd.Series) -> pd.Series:
    # keep months continuous (fill gaps with 0)
    idx = pd.period_range(ts.index.min(), ts.index.max(), freq="M").to_timestamp()
    return ts.reindex(idx, fill_value=0.0)

def make_supervised(ts: pd.Series, n_lags: int):
    # build lag/rolling/calendar features on log-scale
    y_log = np.log1p(ts.astype(float))
    df = pd.DataFrame({"y_log": y_log})

    for lag in range(1, n_lags + 1):
        df[f"lag_{lag}"] = df["y_log"].shift(lag)

    df["roll3"] = df["y_log"].rolling(3).mean()
    df["roll6"] = df["y_log"].rolling(6).mean()
    df["diff1"] = df["y_log"].diff(1)

    df["month"] = df.index.month
    df["year"] = df.index.year
    df["t"] = np.arange(len(df))

    df = df.dropna()
    y = df["y_log"].astype(float)
    X = df.drop(columns=["y_log"])
    return X, y

def ts_cv_metrics(X: pd.DataFrame, y_log: pd.Series, n_splits: int = 3):
    # CV on log target, metrics on original scale
    if len(X) < 36:
        return {"status": "too_few_points", "MAE": None, "RMSE": None, "MAPE": None, "n_points": 0}

    tscv = TimeSeriesSplit(n_splits=min(n_splits, max(1, len(X) // 24)))
    maes, rmses, mapes, n_total = [], [], [], 0

    for tr, te in tscv.split(X.values):
        m = XGBRegressor(**XGB_PARAMS)
        m.fit(X.values[tr], y_log.values[tr])
        pred_log = m.predict(X.values[te])

        y_true = np.expm1(y_log.values[te])
        y_pred = np.expm1(pred_log)

        mae = np.mean(np.abs(y_true - y_pred))
        rmse = np.sqrt(np.mean((y_true - y_pred) ** 2))
        denom = np.where(y_true == 0, np.nan, y_true)
        mape = np.nanmean(np.abs((y_true - y_pred) / denom)) * 100.0

        maes.append(mae); rmses.append(rmse); mapes.append(mape)
        n_total += len(y_true)

    return {"status": "ok", "MAE": float(np.nanmean(maes)), "RMSE": float(np.nanmean(rmses)),
            "MAPE": float(np.nanmean(mapes)), "n_points": int(n_total)}

def fit_and_forecast(ts: pd.Series, horizon: int, n_lags: int):
    # fit on all supervised rows, then forecast recursively in log space
    ts = ensure_monthly(ts)
    X, y_log = make_supervised(ts, n_lags=n_lags)

    cvm = ts_cv_metrics(X, y_log)
    model = XGBRegressor(**XGB_PARAMS)
    model.fit(X.values, y_log.values)

    hist = ts.copy()
    hist_log = np.log1p(hist.astype(float))
    out = []

    last = hist.index.max()
    for _ in range(horizon):
        nxt = (last.to_period("M") + 1).to_timestamp()

        # one-row feature vector from latest history_log
        lags = hist_log.iloc[-n_lags:].to_numpy()
        if len(lags) < n_lags:
            lags = np.pad(lags, (n_lags - len(lags), 0), constant_values=0.0)

        feats = {f"lag_{i}": lags[-i] for i in range(1, n_lags + 1)}
        feats["roll3"] = hist_log.iloc[-3:].mean() if len(hist_log) >= 3 else hist_log.mean()
        feats["roll6"] = hist_log.iloc[-6:].mean() if len(hist_log) >= 6 else hist_log.mean()
        feats["diff1"] = (hist_log.iloc[-1] - hist_log.iloc[-2]) if len(hist_log) >= 2 else 0.0
        feats["month"] = nxt.month
        feats["year"] = nxt.year
        feats["t"] = len(hist_log)

        yhat_log = float(model.predict(pd.DataFrame([feats]))[0])
        yhat = max(0.0, float(np.expm1(yhat_log)))  # no negative forecasts

        out.append((nxt, yhat))
        hist.loc[nxt] = yhat
        hist_log.loc[nxt] = yhat_log
        last = nxt

    return pd.Series([v for _, v in out], index=[d for d, _ in out]), cvm

# ---------------- main ----------------
def main():
    con = duckdb.connect(DB_PATH)

    # table exists + clean current horizon window
    con.execute(f"""
        CREATE TABLE IF NOT EXISTS {OUT_TBL} (
          geo VARCHAR, month_date DATE, algo VARCHAR, yhat DOUBLE,
          train_start DATE, train_end DATE, created_at TIMESTAMP, params JSON,
          cv_mae DOUBLE, cv_rmse DOUBLE, cv_mape DOUBLE, cv_n_points INTEGER
        );
    """)

    df = con.execute(f"""
        WITH base AS (
          SELECT geo, month_date::DATE AS month_date, applications
          FROM {SOURCE}
          WHERE citizenship <> 'Extra-EU27 (from 2020)'
            AND geo <> 'European Union - 27 countries (from 2020)'
            AND geo <> 'United Kingdom'
            AND geo IS NOT NULL AND month_date IS NOT NULL
        ),
        agg AS (
          SELECT geo, month_date, SUM(applications)::BIGINT AS y
          FROM base
          GROUP BY 1,2
        )
        SELECT geo, month_date, y FROM agg;
    """).fetch_df()

    df["month_date"] = pd.to_datetime(df["month_date"]).dt.to_period("M").dt.to_timestamp()
    df = df[(df["month_date"] >= TRAIN_START) & (df["month_date"] <= TRAIN_END)].copy()

    forecast_start = (TRAIN_END + pd.offsets.MonthBegin(1)).to_period("M").to_timestamp()
    forecast_end   = (TRAIN_END + pd.offsets.MonthBegin(H)).to_period("M").to_timestamp()
    con.execute(f"DELETE FROM {OUT_TBL} WHERE month_date BETWEEN ? AND ?;",
                [forecast_start.date(), forecast_end.date()])

    now_ts = pd.Timestamp(datetime.utcnow())
    params = json.dumps({"target": "log1p/expm1", "n_lags": N_LAGS, "hyperparams": XGB_PARAMS})

    recs = []
    for geo in df["geo"].dropna().unique():
        ts = (df[df["geo"] == geo].sort_values("month_date")
              .set_index("month_date")["y"])

        if ts.size < (N_LAGS + 12):
            continue  # too short

        fc, cvm = fit_and_forecast(ts, H, N_LAGS)

        for dt, yhat in fc.items():
            recs.append({
                "geo": geo,
                "month_date": pd.Timestamp(dt).date(),
                "algo": "xgboost_ts_lags_log",
                "yhat": float(yhat),
                "train_start": TRAIN_START.date(),
                "train_end": TRAIN_END.date(),
                "created_at": now_ts.to_pydatetime(),
                "params": params,
                "cv_mae": cvm.get("MAE"),
                "cv_rmse": cvm.get("RMSE"),
                "cv_mape": cvm.get("MAPE"),
                "cv_n_points": cvm.get("n_points"),
            })

    if recs:
        out = pd.DataFrame(recs)
        con.register("tmp", out)
        con.execute(f"INSERT INTO {OUT_TBL} SELECT * FROM tmp;")
        con.unregister("tmp")

    con.close()

if __name__ == "__main__":
    main()
