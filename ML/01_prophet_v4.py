# -*- coding: utf-8 -*-
# Prophet forecasting (asylum applications): train 2015–2024, forecast 2025–2026

import json
from datetime import datetime

import duckdb
import pandas as pd
import numpy as np
from prophet import Prophet
from prophet.diagnostics import cross_validation

# ---------------- config ----------------
DB_PATH = r"C:\...\eurostats.db"
SCHEMA = "eurostat"
SOURCE_TABLE   = f"{SCHEMA}.asylum_applications"
FORECAST_TABLE = f"{SCHEMA}.forecast_asylum_applications"

TRAIN_START = pd.Timestamp("2015-01-01")
TRAIN_END   = pd.Timestamp("2024-12-01")
HORIZON     = 24

TOP_N = 10              # Prophet only for top-volume geos
CAP_VALUE = 100_000.0   # cap for yhat and intervals (avoid crazy spikes)

CV_INITIAL = "2190 days"   # ~6 years
CV_PERIOD  = "365 days"
CV_HORIZON = "365 days"

# ---------------- helpers ----------------
def ensure_monthly(ts: pd.Series) -> pd.Series:
    # make sure months are continuous (fill gaps with 0)
    idx = pd.period_range(ts.index.min(), ts.index.max(), freq="M").to_timestamp()
    return ts.reindex(idx, fill_value=0)

def fit_prophet(ts: pd.Series):
    # train on log1p(y) to smooth + reduce outlier impact
    df = ts.reset_index()
    df.columns = ["ds", "y"]
    df["y"] = np.log1p(df["y"].astype(float))

    m = Prophet(
        yearly_seasonality=False,
        weekly_seasonality=False,
        daily_seasonality=False,
        seasonality_mode="additive",
        changepoint_prior_scale=0.01,
        n_changepoints=10,
        seasonality_prior_scale=0.2,
        interval_width=0.80
    )
    m.add_seasonality(name="monthly", period=12, fourier_order=2, prior_scale=0.2)
    m.fit(df)
    return m

def predict(m: Prophet, horizon: int):
    # forecast and back-transform to original scale (+ cap)
    future = m.make_future_dataframe(periods=horizon, freq="MS", include_history=False)
    fc = m.predict(future).set_index("ds")

    yhat = np.expm1(fc["yhat"]).clip(0, CAP_VALUE)
    lo   = np.expm1(fc["yhat_lower"]).clip(0, CAP_VALUE)
    hi   = np.expm1(fc["yhat_upper"]).clip(0, CAP_VALUE)
    return yhat, lo, hi

def seasonal_naive(last_12: pd.Series, horizon: int):
    # repeat last 12 months (+/- 15% band)
    rep = pd.concat([last_12] * ((horizon // 12) + 1))[:horizon].reset_index(drop=True)
    idx = pd.period_range(TRAIN_END + pd.offsets.MonthBegin(1), periods=horizon, freq="M").to_timestamp()

    yhat = pd.Series(rep.values.astype(float), index=idx).clip(0, CAP_VALUE)
    lo = (yhat * 0.85).clip(0, CAP_VALUE)
    hi = (yhat * 1.15).clip(0, CAP_VALUE)
    return yhat, lo, hi

def cv_metrics(m: Prophet):
    # rolling CV, then metrics on original scale (since training used log1p)
    try:
        df_cv = cross_validation(m, initial=CV_INITIAL, period=CV_PERIOD, horizon=CV_HORIZON)
    except Exception as e:
        return {"status": f"cv_failed: {e}"}

    for c in ["y", "yhat", "yhat_lower", "yhat_upper"]:
        df_cv[c] = np.expm1(df_cv[c].astype(float)).clip(0, CAP_VALUE)

    y  = df_cv["y"].to_numpy()
    yh = df_cv["yhat"].to_numpy()
    lo = df_cv["yhat_lower"].to_numpy()
    hi = df_cv["yhat_upper"].to_numpy()

    mae  = float(np.mean(np.abs(y - yh)))
    rmse = float(np.sqrt(np.mean((y - yh) ** 2)))
    denom = np.where(y == 0, np.nan, y)
    mape = float(np.nanmean(np.abs((y - yh) / denom)) * 100.0)
    cov  = float(np.mean((y >= lo) & (y <= hi)) * 100.0)

    return {"status": "ok", "MAE": mae, "RMSE": rmse, "MAPE_%": mape, "Coverage_%": cov, "n_points": int(np.isfinite(y).sum())}

# ---------------- main ----------------
def main():
    con = duckdb.connect(DB_PATH)

    # overwrite output table (keeps schema stable)
    con.execute(f"DROP TABLE IF EXISTS {FORECAST_TABLE};")
    con.execute(f"""
        CREATE TABLE {FORECAST_TABLE} (
          geo VARCHAR, month_date DATE, algo VARCHAR,
          yhat DOUBLE, yhat_lower DOUBLE, yhat_upper DOUBLE,
          train_start DATE, train_end DATE, created_at TIMESTAMP,
          params JSON,
          cv_mae DOUBLE, cv_rmse DOUBLE, cv_mape DOUBLE, cv_coverage DOUBLE, cv_n_points INTEGER
        );
    """)

    # aggregate to monthly total per geo (exclude EU total + Extra-EU + UK)
    df = con.execute(f"""
        WITH filt AS (
          SELECT geo, month_date::DATE AS month_date, applications
          FROM {SOURCE_TABLE}
          WHERE citizenship <> 'Extra-EU27 (from 2020)'
            AND geo <> 'European Union - 27 countries (from 2020)'
            AND geo <> 'United Kingdom'
            AND geo IS NOT NULL AND month_date IS NOT NULL
        ),
        agg AS (
          SELECT geo, month_date, SUM(applications)::BIGINT AS y
          FROM filt
          GROUP BY 1,2
        )
        SELECT geo, month_date, y FROM agg;
    """).fetch_df()

    if df.empty:
        print("No data after filters.")
        con.close()
        return

    df["month_date"] = pd.to_datetime(df["month_date"]).dt.to_period("M").dt.to_timestamp()
    df_train = df[(df["month_date"] >= TRAIN_START) & (df["month_date"] <= TRAIN_END)].copy()

    vol = df_train.groupby("geo")["y"].sum().sort_values(ascending=False)
    top_geos = set(vol.head(TOP_N).index.tolist())
    geos = df_train["geo"].dropna().unique().tolist()

    now_ts = pd.Timestamp(datetime.utcnow())
    rows = []

    for geo in geos:
        ts = (df_train[df_train["geo"] == geo]
              .sort_values("month_date")
              .set_index("month_date")["y"])

        # not enough history -> fallback
        if ts.size < 24:
            yhat, lo, hi = seasonal_naive(ts.iloc[-12:] if ts.size else pd.Series(dtype=float), HORIZON)
            algo = "fallback_seasonal_naive"
            cvm = {}
            params = {"variant": "fallback_repeat_last_12", "cap_value": CAP_VALUE}
        else:
            ts = ensure_monthly(ts)
            if geo in top_geos:
                try:
                    m = fit_prophet(ts)
                    yhat, lo, hi = predict(m, HORIZON)
                    algo = "prophet_smoothed_log1p"
                    cvm = cv_metrics(m)
                    params = {"variant": algo, "transform": "log1p/expm1", "cap_value": CAP_VALUE}
                except Exception:
                    yhat, lo, hi = seasonal_naive(ts.iloc[-12:], HORIZON)
                    algo = "fallback_seasonal_naive"
                    cvm = {}
                    params = {"variant": "fallback_repeat_last_12", "cap_value": CAP_VALUE}
            else:
                yhat, lo, hi = seasonal_naive(ts.iloc[-12:], HORIZON)
                algo = "fallback_seasonal_naive"
                cvm = {}
                params = {"variant": "fallback_repeat_last_12", "cap_value": CAP_VALUE}

        # store forecast rows (month-level)
        for dt in yhat.index:
            rows.append({
                "geo": geo,
                "month_date": pd.Timestamp(dt).date(),
                "algo": algo,
                "yhat": float(yhat.loc[dt]),
                "yhat_lower": float(lo.loc[dt]),
                "yhat_upper": float(hi.loc[dt]),
                "train_start": TRAIN_START.date(),
                "train_end": TRAIN_END.date(),
                "created_at": now_ts.to_pydatetime(),
                "params": json.dumps(params),
                "cv_mae": cvm.get("MAE"),
                "cv_rmse": cvm.get("RMSE"),
                "cv_mape": cvm.get("MAPE_%"),
                "cv_coverage": cvm.get("Coverage_%"),
                "cv_n_points": cvm.get("n_points"),
            })

    out = pd.DataFrame(rows)
    con.register("tmp_fc", out)
    con.execute(f"INSERT INTO {FORECAST_TABLE} SELECT * FROM tmp_fc;")
    con.close()

if __name__ == "__main__":
    main()
