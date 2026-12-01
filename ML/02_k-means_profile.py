# -*- coding: utf-8 -*-
# K-Means clustering of countries of asylum by origin composition (per year)

import duckdb
import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from itertools import permutations

# ---------------- config ----------------
DB_PATH = r"C:\...\eurostats.db"
SCHEMA = "eurostat"
SOURCE_TABLE = f"{SCHEMA}.asylum_applications"

YEAR_START, YEAR_END = 2020, 2025
TOP_N = 20
K = 5
RANDOM_STATE = 42

LABEL_TABLE = f"{SCHEMA}.origin_clusters_labels"
CENTROID_TABLE = f"{SCHEMA}.origin_clusters_centroids"

ALGO = "kmeans_origin_by_year_top20_stable"
RUN_TS = pd.Timestamp.utcnow()

EXCLUDE_GEOS = [
    'European Union - 27 countries (from 2020)',
    'European Union - 28 countries (2013-2020)'
]
EXCLUDE_CITS = ['Extra-EU27 (from 2020)', 'Unknown']

# ---------------- helpers ----------------
def load_year(con, year):
    # load one year and apply basic filters
    return con.execute(f"""
        SELECT
          geo,
          citizenship AS cit,
          month_date::DATE AS month_date,
          applications
        FROM {SOURCE_TABLE}
        WHERE EXTRACT(year FROM month_date) = {year}
          AND geo NOT IN ({",".join(f"'{g}'" for g in EXCLUDE_GEOS)})
          AND citizenship NOT IN ({",".join(f"'{c}'" for c in EXCLUDE_CITS)})
          AND applications IS NOT NULL
    """).df()

def build_features(df):
    # top-20 citizenships globally for the year
    top_cits = (
        df.groupby("cit")["applications"]
        .sum().sort_values(ascending=False)
        .head(TOP_N).index.tolist()
    )

    totals = df.groupby("geo")["applications"].sum()
    pivot = (
        df[df["cit"].isin(top_cits)]
        .pivot_table(index="geo", columns="cit", values="applications",
                     aggfunc="sum", fill_value=0)
        .div(totals, axis=0)   # convert to shares
        .fillna(0)
        .reset_index()
    )

    return pivot, top_cits

def match_centers(prev, curr):
    # align clusters year-to-year by minimum distance
    best_p, best_cost = None, np.inf
    for p in permutations(range(len(curr))):
        cost = sum(np.linalg.norm(curr[i] - prev[j]) for i, j in enumerate(p))
        if cost < best_cost:
            best_cost, best_p = cost, p
    return list(best_p)

def run_kmeans(features, cols, prev_centers=None):
    # standardize + KMeans, optional warm start
    X = features[cols].values
    scaler = StandardScaler()
    Xs = scaler.fit_transform(X)

    km = KMeans(
        n_clusters=K,
        random_state=RANDOM_STATE,
        n_init=1 if prev_centers is not None else 10,
        init=scaler.transform(prev_centers) if prev_centers is not None else "k-means++"
    )
    labels = km.fit_predict(Xs)

    centers = scaler.inverse_transform(km.cluster_centers_)
    centers = np.clip(centers, 0, 1)

    if prev_centers is not None:
        perm = match_centers(prev_centers, centers)
        labels = np.array([perm[l] for l in labels])
        centers = centers[perm]

    return labels, centers

# ---------------- main ----------------
def main():
    con = duckdb.connect(DB_PATH)

    # reset output tables
    con.execute(f"DELETE FROM {LABEL_TABLE};")
    con.execute(f"DELETE FROM {CENTROID_TABLE};")

    prev_centers, prev_cols = None, None
    all_labels, all_centroids = [], []

    for year in range(YEAR_START, YEAR_END + 1):
        df = load_year(con, year)
        if df.empty:
            continue

        features, cols = build_features(df)
        can_warm = prev_centers is not None and cols == prev_cols

        labels, centers = run_kmeans(
            features, cols,
            prev_centers if can_warm else None
        )

        prev_centers, prev_cols = centers.copy(), cols.copy()

        # store labels
        all_labels.append(pd.DataFrame({
            "year": year,
            "geo": features["geo"],
            "cluster_id": labels,
            "algo": ALGO,
            "k": K,
            "run_ts_utc": RUN_TS
        }))

        # store centroids (long format)
        cdf = pd.DataFrame(centers, columns=cols)
        cdf["cluster_id"] = range(K)
        cdf["year"] = year
        cdf["algo"] = ALGO
        cdf["k"] = K
        cdf["run_ts_utc"] = RUN_TS
        all_centroids.append(
            cdf.melt(
                id_vars=["year", "cluster_id", "algo", "k", "run_ts_utc"],
                var_name="feature",
                value_name="value"
            )
        )

    # write results
    con.register("lbl", pd.concat(all_labels))
    con.execute(f"INSERT INTO {LABEL_TABLE} SELECT * FROM lbl;")
    con.unregister("lbl")

    con.register("ctr", pd.concat(all_centroids))
    con.execute(f"INSERT INTO {CENTROID_TABLE} SELECT * FROM ctr;")
    con.unregister("ctr")

    con.close()

if __name__ == "__main__":
    main()
