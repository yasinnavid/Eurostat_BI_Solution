# -*- coding: utf-8 -*-
"""
Prophet evaluation: forecast 2024 monthly asylum applications per country (geo)
using training data from 2015-01 to 2023-12.

Exclusions:
  - citizenship = 'Extra-EU27 (from 2020)'
  - geo = 'European Union - 27 countries (from 2020)'
  - geo = 'United Kingdom'

Writes results into eurostat.prophet_evaluation.

This script:
  • Uses the same Prophet configuration as the main script (log1p/expm1).
  • Caps forecasts at 100,000 applications per geo–month.
  • Applies Prophet to top-N geos and a seasonal-naive fallback to the rest.
"""

import json
from datetime import datetime
import duckdb
import pandas as pd
import numpy as np
from prophet import Prophet

# -------------------- CONFIG --------------------
DB_PATH = r"04_DWH\eurostats.db"
SCHEMA = "eurostat"
SOURCE_TABLE = f"{SCHEMA}.asylum_applications"
EVAL_TABLE = f"{SCHEMA}.prophet_evaluation"

TRAIN_START = pd.Timestamp("2015-01-01")
TRAIN_END   = pd.Timestamp("2023-12-01")
HORIZON = 12             # 12 months → 2024-01 .. 2024-12
TOP_N = 10               # top-volume geos that get Prophet; others use fallback

CAP_VALUE = 100_000.0    # maximum plausible level for yhat / intervals

# -------------------- UTILITIES --------------------
def ensure_monthly_contiguous(ts: pd.Series) -> pd.Series:
    """Ensure a continuous monthly index; fill missing months with 0."""
    full_idx = pd.period_range(ts.index.min(), ts.index.max(), freq="M").to_timestamp()
    return ts.reindex(full_idx, fill_value=0)

def fit_prophet_very_smoothed(ts: pd.Series):
    """
    Fit Prophet with stronger trend smoothing and reduced seasonality.
    Model log1p(y), then later back-transform via expm1.
    """
    df = ts.reset_index()
    df.columns = ["ds", "y"]
    df["y"] = np.log1p(df["y"].astype(float))

    m = Prophet(
        growth="linear",
        yearly_seasonality=False,
        weekly_seasonality=False,
        daily_seasonality=False,
        seasonality_mode="additive",
        changepoint_prior_scale=0.005,
        n_changepoints=10,
        seasonality_prior_scale=0.2,
        interval_width=0.80
    )
    # modest monthly seasonality
    m.add_seasonality(
        name="monthly",
        period=12,
        fourier_order=2,
        prior_scale=0.2,
    )

    m.fit(df)
    return m, df

def predict_future(m: Prophet, horizon: int):
    """Forecast 'horizon' months ahead and back-transform to original scale with cap."""
    future = m.make_future_dataframe(periods=horizon, freq="MS", include_history=False)
    fc = m.predict(future).set_index("ds")

    mean  = np.expm1(fc["yhat"]).clip(lower=0.0, upper=CAP_VALUE)
    lower = np.expm1(fc["yhat_lower"]).clip(lower=0.0, upper=CAP_VALUE)
    upper = np.expm1(fc["yhat_upper"]).clip(lower=0.0, upper=CAP_VALUE)
    return mean, lower, upper

def fit_predict_prophet_smoothed(ts: pd.Series, horizon: int):
    """Fit Prophet and produce capped forecasts plus parameter metadata."""
    m, df_log = fit_prophet_very_smoothed(ts)
    mean, lower, upper = predict_future(m, horizon)
    params = {
        "variant": "prophet_very_smoothed_log_additive_eval2024",
        "growth": "linear",
        "cap_value": CAP_VALUE,
        "yearly_seasonality": False,
        "monthly_seasonality": {
            "period": 12,
            "fourier_order": 2,
            "prior_scale": 0.2,
        },
        "seasonality_mode": "additive",
        "changepoint_prior_scale": 0.01,
        "n_changepoints": 10,
        "seasonality_prior_scale": 0.2,
        "interval_width": 0.80,
        "uncertainty_samples": 500,
        "transform": "log1p/expm1",
    }
    return mean, lower, upper, params, m, df_log

def fallback_seasonal_naive(last_12: pd.Series, horizon: int):
    """
    Seasonal naive fallback:
    - Repeat the last 12 observed months.
    - Construct a ±15% interval, also capped.
    """
    if last_12.empty:
        idx = pd.period_range(
            TRAIN_END + pd.offsets.MonthBegin(1),
            periods=horizon,
            freq="M",
        ).to_timestamp()
        yhat = pd.Series([0.0] * horizon, index=idx)
        return yhat, yhat.copy(), yhat.copy(), {
            "variant": "seasonal_naive_empty"
        }

    repeated = pd.concat(
        [last_12] * ((horizon // 12) + 1)
    )[:horizon].reset_index(drop=True)

    idx = pd.period_range(
        TRAIN_END + pd.offsets.MonthBegin(1),
        periods=horizon,
        freq="M",
        ).to_timestamp()

    yhat = pd.Series(repeated.values.astype(float), index=idx).clip(upper=CAP_VALUE)
    lower = (yhat * 0.85).clip(lower=0.0, upper=CAP_VALUE)
    upper = (yhat * 1.15).clip(lower=0.0, upper=CAP_VALUE)
    params = {
        "variant": "seasonal_naive_repeat_last_12",
        "band_pct": 0.15,
        "cap_value": CAP_VALUE,
    }
    return yhat, lower, upper, params

# -------------------- MAIN --------------------
def main():
    con = duckdb.connect(DB_PATH)

    # Recreate evaluation table with consistent schema
    con.execute(f"DROP TABLE IF EXISTS {EVAL_TABLE};")
    con.execute(f"""
    CREATE TABLE {EVAL_TABLE} (
      geo VARCHAR,
      month_date DATE,
      algo VARCHAR,
      yhat DOUBLE,
      yhat_lower DOUBLE,
      yhat_upper DOUBLE,
      train_start DATE,
      train_end DATE,
      created_at TIMESTAMP,
      params JSON
    );
    """)

    # Load aggregated applications from source table
    query = f"""
    WITH filt AS (
      SELECT
        geo,
        month_date::DATE AS month_date,
        applications
      FROM {SOURCE_TABLE}
      WHERE citizenship <> 'Extra-EU27 (from 2020)'
        AND geo <> 'European Union - 27 countries (from 2020)'
        AND geo <> 'United Kingdom'
        AND geo IS NOT NULL
        AND month_date IS NOT NULL
    ),
    agg AS (
      SELECT geo, month_date, SUM(applications)::BIGINT AS y
      FROM filt
      GROUP BY 1,2
    )
    SELECT geo, month_date, y FROM agg;
    """
    df = con.execute(query).fetch_df()
    if df.empty:
        print("No data found after exclusions.")
        con.close()
        return

    # Restrict to 2015–2023 training window
    df["month_date"] = (
        pd.to_datetime(df["month_date"])
        .dt.to_period("M")
        .dt.to_timestamp()
    )
    df_train = df[
        (df["month_date"] >= TRAIN_START)
        & (df["month_date"] <= TRAIN_END)
    ].copy()

    all_geos = df_train["geo"].dropna().unique().tolist()
    if not all_geos:
        print("No geos in training window.")
        con.close()
        return

    # Identify top-N volume geos
    vol = df_train.groupby("geo")["y"].sum().sort_values(ascending=False)
    top_geos = vol.head(TOP_N).index.tolist()

    now_ts = pd.Timestamp(datetime.utcnow())
    recs = []

    for geo in all_geos:
        ts_full = (
            df_train.loc[df_train["geo"] == geo]
            .sort_values("month_date")
            .set_index("month_date")["y"]
        )

        if ts_full.size < 24:
            # too short: fallback
            yhat, lower, upper, params = fallback_seasonal_naive(
                pd.Series(dtype=float),
                HORIZON,
            )
            algo = "fallback_seasonal_naive"
        else:
            ts = ensure_monthly_contiguous(ts_full)
            if geo in top_geos:
                try:
                    mean, lower, upper, params, m, _ = fit_predict_prophet_smoothed(
                        ts,
                        HORIZON,
                    )
                    yhat = mean
                    algo = "prophet_very_smoothed"
                except Exception as e:
                    print(f"[WARN] Prophet smoothed failed for {geo}: {e} → fallback.")
                    last_12 = ts.iloc[-12:] if ts.size >= 12 else ts
                    yhat, lower, upper, params = fallback_seasonal_naive(
                        last_12,
                        HORIZON,
                    )
                    algo = "fallback_seasonal_naive"
            else:
                # not in top geos: fallback
                last_12 = ts.iloc[-12:] if ts.size >= 12 else ts
                yhat, lower, upper, params = fallback_seasonal_naive(
                    last_12,
                    HORIZON,
                )
                algo = "fallback_seasonal_naive"

        # Store the 12 forecast months (2024-01 .. 2024-12)
        for dt in yhat.index:
            recs.append({
                "geo": geo,
                "month_date": pd.Timestamp(dt).date(),
                "algo": algo,
                "yhat": float(yhat.loc[dt]),
                "yhat_lower": float(lower.loc[dt]),
                "yhat_upper": float(upper.loc[dt]),
                "train_start": TRAIN_START.date(),
                "train_end": TRAIN_END.date(),
                "created_at": now_ts.to_pydatetime(),
                "params": json.dumps(params),
            })

    if not recs:
        print("No forecasts generated.")
        con.close()
        return

    out = pd.DataFrame(recs)
    con.register("tmp_eval", out)
    con.execute(f"INSERT INTO {EVAL_TABLE} SELECT * FROM tmp_eval;")
    con.unregister("tmp_eval")

    print(
        f"Inserted {len(out)} 2024 forecasts into {EVAL_TABLE} "
        f"(Prophet(very_smoothed) for top {TOP_N}: "
        f"{sum(out['algo']=='prophet_very_smoothed')}, "
        f"fallback: {sum(out['algo']=='fallback_seasonal_naive')})."
    )

    con.close()


if __name__ == "__main__":
    main()
