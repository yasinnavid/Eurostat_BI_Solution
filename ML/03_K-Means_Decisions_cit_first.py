# -*- coding: utf-8 -*-
# K-Means: cluster citizenships (EU-wide) by first-instance decision shares (per year)

import duckdb
import pandas as pd
import numpy as np
from sklearn.cluster import KMeans

# ---------------- config ----------------
DB_PATH = r"C:\...\eurostats.db"
SCHEMA = "eurostat"
SRC = f"{SCHEMA}.decisions"

FIRST_STAGE = "First instance"
DECISIONS = ["Refugee status", "Subsidiary status", "Humanitarian status", "Rejected"]

EXCLUDE_GEOS = [
    "European Union - 27 countries (from 2020)",
    "European Union - 28 countries (2013-2020)",
    "Euro area - 19 countries (2015-2022)",
    "Euro area - 20 countries (from 2023)",
    "European Free Trade Association",
    "Europe",
    "United Kingdom",
]
MIN_TOTAL = 100     # drop low-volume citizenships (2015+ total)
START_YEAR = 2015

K = 3
N_INIT = 25
RANDOM_STATE = 42
MIN_POINTS = K * 5

LABEL_TBL = f"{SCHEMA}.decision_cluster_overall_labels"
CENTROID_TBL = f"{SCHEMA}.decision_cluster_overall_centroids"
ALGO = "kmeans_decisions_firstinstance_cit_peryear_stable"
RUN_TS = pd.Timestamp.utcnow()

# ---------------- helpers ----------------
def ensure_tables(con):
    # keep outputs clean each run
    con.execute(f"CREATE SCHEMA IF NOT EXISTS {SCHEMA};")
    con.execute(f"""
        CREATE TABLE IF NOT EXISTS {LABEL_TBL} (
          year INTEGER, citizenship VARCHAR, cluster_id INTEGER,
          algo VARCHAR, k INTEGER, run_ts_utc TIMESTAMP
        );
    """)
    con.execute(f"""
        CREATE TABLE IF NOT EXISTS {CENTROID_TBL} (
          year INTEGER, cluster_id INTEGER, decision_type VARCHAR, value DOUBLE,
          algo VARCHAR, k INTEGER, run_ts_utc TIMESTAMP
        );
    """)
    con.execute(f"DELETE FROM {LABEL_TBL};")
    con.execute(f"DELETE FROM {CENTROID_TBL};")

def valid_citizenships(con):
    # citizenships with enough cumulative first-instance decisions since 2015
    geos_sql = ",".join(f"'{g}'" for g in EXCLUDE_GEOS)
    return con.execute(f"""
        SELECT citizenship
        FROM {SRC}
        WHERE decision_stage = ?
          AND year >= ?
          AND geo NOT IN ({geos_sql})
          AND citizenship IS NOT NULL
        GROUP BY citizenship
        HAVING SUM(CAST(number_decisions AS BIGINT)) >= ?;
    """, [FIRST_STAGE, START_YEAR, MIN_TOTAL]).df()["citizenship"].tolist()

def load_year(con, year, cits):
    # EU-wide totals by (citizenship, decision) for one year (first instance only)
    geos_sql = ",".join(f"'{g}'" for g in EXCLUDE_GEOS)
    dec_sql  = ",".join("?" for _ in DECISIONS)
    cit_sql  = ",".join("?" for _ in cits)

    return con.execute(f"""
        SELECT
          CAST(year AS INTEGER) AS year,
          CAST(citizenship AS VARCHAR) AS citizenship,
          CAST(decision AS VARCHAR) AS decision,
          SUM(CAST(number_decisions AS BIGINT)) AS n
        FROM {SRC}
        WHERE decision_stage = ?
          AND year = ?
          AND decision IN ({dec_sql})
          AND geo NOT IN ({geos_sql})
          AND citizenship IN ({cit_sql})
        GROUP BY 1,2,3;
    """, [FIRST_STAGE, year] + DECISIONS + cits).df()

def to_share_features(df_counts):
    # pivot counts -> shares per citizenship (4 columns)
    if df_counts.empty:
        return pd.DataFrame(columns=["citizenship"] + [f"share_{d}" for d in DECISIONS])

    p = (df_counts.pivot_table(index="citizenship", columns="decision", values="n",
                               aggfunc="sum", fill_value=0).reset_index())
    for d in DECISIONS:
        if d not in p.columns:
            p[d] = 0

    p["total"] = p[DECISIONS].sum(axis=1)
    p = p[p["total"] > 0].copy()

    for d in DECISIONS:
        p[f"share_{d}"] = p[d] / p["total"]

    share_cols = [f"share_{d}" for d in DECISIONS]
    return p[["citizenship"] + share_cols], share_cols

def reorder_clusters(centers, share_cols):
    # stable meaning: order clusters by which decision share dominates
    wanted = [share_cols.index(f"share_{d}") for d in DECISIONS]

    mapping, used = {}, set()
    for idx in wanted:
        best, best_val = None, -1
        for c in range(centers.shape[0]):
            if c in used:
                continue
            if centers[c, idx] > best_val:
                best, best_val = c, centers[c, idx]
        if best is not None:
            mapping[best] = len(mapping)
            used.add(best)

    for c in range(centers.shape[0]):
        if c not in mapping:
            mapping[c] = len(mapping)

    order = [old for old, new in sorted(mapping.items(), key=lambda kv: kv[1])]
    inv = {old: new for new, old in enumerate(order)}
    return centers[order, :], inv

# ---------------- main ----------------
def main():
    con = duckdb.connect(DB_PATH)
    ensure_tables(con)

    cits = valid_citizenships(con)

    years = [r[0] for r in con.execute(
        f"SELECT DISTINCT CAST(year AS INTEGER) FROM {SRC} "
        f"WHERE decision_stage = ? AND year IS NOT NULL ORDER BY 1;",
        [FIRST_STAGE]
    ).fetchall()]

    labels_all, centroids_all = [], []

    for y in years:
        df_counts = load_year(con, y, cits)
        feats, share_cols = to_share_features(df_counts)
        if feats.empty or len(feats) < MIN_POINTS:
            continue

        X = feats[share_cols].values
        km = KMeans(n_clusters=K, n_init=N_INIT, random_state=RANDOM_STATE)
        raw_labels = km.fit_predict(X)

        centers = km.cluster_centers_
        centers = centers / centers.sum(axis=1, keepdims=True)

        centers, id_map = reorder_clusters(centers, share_cols)
        labels = np.array([id_map.get(l, l) for l in raw_labels])

        labels_all.append(pd.DataFrame({
            "year": y,
            "citizenship": feats["citizenship"].values,
            "cluster_id": labels.astype(int),
            "algo": ALGO,
            "k": K,
            "run_ts_utc": RUN_TS
        }))

        # centroids as long table (decision_type, share)
        cwide = pd.DataFrame(centers, columns=[d for d in DECISIONS])
        cwide.insert(0, "cluster_id", range(K))
        cwide["year"] = y
        cwide["algo"] = ALGO
        cwide["k"] = K
        cwide["run_ts_utc"] = RUN_TS

        centroids_all.append(
            cwide.melt(
                id_vars=["year", "cluster_id", "algo", "k", "run_ts_utc"],
                var_name="decision_type",
                value_name="value"
            )
        )

    out_labels = pd.concat(labels_all, ignore_index=True)
    out_centroids = pd.concat(centroids_all, ignore_index=True)

    con.register("tmp_lbl", out_labels)
    con.execute(f"INSERT INTO {LABEL_TBL} SELECT * FROM tmp_lbl;")
    con.unregister("tmp_lbl")

    con.register("tmp_ctr", out_centroids)
    con.execute(f"INSERT INTO {CENTROID_TBL} SELECT * FROM tmp_ctr;")
    con.unregister("tmp_ctr")

    con.close()
if __name__ == "__main__":
    main()
