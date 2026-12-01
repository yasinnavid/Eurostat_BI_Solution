# -*- coding: utf-8 -*-
# 1. Import libraries
import csv
import pandas as pd
import numpy as np
import os
import json
import seaborn as sns
import matplotlib.pyplot as plt
import duckdb
import time
import psutil

# ================= Performance Monitoring ==================
script_start_time = time.time()
phase_times = {}
process = psutil.Process(os.getpid())
mem_start = process.memory_info().rss / (1024 * 1024)  # MB

#==================================================================================================
# 2. Load configuration
CONFIG_FILE = r"00_config.json"
with open(CONFIG_FILE, "r", encoding="utf-8") as f:
    cfg = json.load(f)

# Helper to join list into comma-separated string
def join_vals(v):
    return ",".join(v) if isinstance(v, list) else str(v)

#==================================================================================================
# 3. Connect with Eurostat API
# Build URL template based on config
url_tpl = (
    "https://ec.europa.eu/eurostat/api/dissemination/sdmx/3.0/data/dataflow/"
    f"ESTAT/{cfg['dataset']}/1.0/*.*.*.*.*.*.*?"
    f"c[freq]={cfg['freq']}&c[unit]={cfg['unit']}"
    f"&c[citizen]={{citizens}}"
    f"&c[sex]={join_vals(cfg['sex'])}"
    f"&c[applicant]={join_vals(cfg['applicant'])}"
    f"&c[age]={join_vals(cfg['age'])}"
    f"&c[geo]={join_vals(cfg['geo'])}"
    f"&c[TIME_PERIOD]={{time_periods}}"
    "&compress=true&format=tsv"
)

# Build DYNAMIC TIME_PERIOD list from config
def build_time_periods(cfg):
    start = cfg["time_start_25"]
    if cfg.get("dynamic_end_25", False):
        lag = int(cfg.get("lag_months", 0))      # e.g., 1 to avoid partial/latest month
        # last month (current month as Period) minus lag
        end_period = (pd.Timestamp.today().to_period('M') - lag).strftime('%Y-%m')
    else:
        end_period = cfg["time_end"]
    months = pd.period_range(start, end_period, freq="M").strftime("%Y-%m").tolist()
    return ",".join(months)

time_periods = build_time_periods(cfg)

# Citizens and chunking
citizen_list = [c for c in cfg["citizens"].split(",") if c]
chunk_size = int(cfg.get("chunk_size", 40))
chunks = [citizen_list[i:i+chunk_size] for i in range(0, len(citizen_list), chunk_size)]

# Fetch & concat (tolerant loader; keep as simple/close to your original as possible)
frames = []

# ---- Start timing: API extraction phase ----
phase_times["api_extraction_start"] = time.time()

for i, ch in enumerate(chunks, start=1):
    url = url_tpl.format(citizens=",".join(ch), time_periods=time_periods)
    print(f"[INFO] Loading chunk {i}/{len(chunks)} with {len(ch)} citizens...")
    try:
        df_part = pd.read_csv(url, sep="\t", compression="infer")
    except UnicodeDecodeError:
        df_part = pd.read_csv(url, sep="\t", compression="gzip")
    except Exception as e:
        if "Not a gzipped file" in str(e):
            df_part = pd.read_csv(url, sep="\t")  # plain text fallback
        else:
            raise
    frames.append(df_part)

data = pd.concat(frames, ignore_index=True)

# ---- End timing: API extraction phase ----
phase_times["api_extraction"] = time.time() - phase_times["api_extraction_start"]

#================================================================================================
# 4. Connect with reference list (Country)
Country = pd.read_csv(cfg["reference_country_codes"], encoding="latin1")
#=====================================================================================================
# 5. Data Engineering

# ---- Start timing: Transformation phase ----
phase_times["transformation_start"] = time.time()

# rename first column to 'code'
data.columns.values[0] = "code"

# Split SDMX key into dimensions
split_cols = data['code'].astype(str).str.split(r'[,.]', n=6, expand=True)
if split_cols.shape[1] != 7:
    raise ValueError(
        f"Unexpected key format: got {split_cols.shape[1]} parts instead of 7. "
        f"Sample: {data['code'].iloc[0]}"
    )
split_cols.columns = ["freq", "unit", "citizen", "sex", "applicant", "age", "geo"]

data = pd.concat([data, split_cols], axis=1)
data = data.drop(columns=["freq", "unit", "code", "applicant"])

# Below loop will go thorugh all the dataframe columns and will remove the extra characters like d or b.
str_cols = data.select_dtypes(include=['object']).columns

for column in str_cols:
    data[column] = (
        data[column].astype(str)
        .str.replace('d', '', regex=False) # definition differs, see metadata
        .str.replace('b', '', regex=False) # break in time series
        .str.replace(':', '', regex=False) # not available
        .str.replace('p', '', regex=False) # provisional value
        .str.replace('e', '', regex=False) # estimated value
    )

# replacing values
data.loc[data["sex"] == "M", "sex"] = "Male"
data.loc[data["sex"] == "F", "sex"] = "Female"
data.loc[data["sex"] == "UNK", "sex"] = "Unknown"

data.loc[data["age"] == "Y_LT14", "age"] = "0-13"
data.loc[data["age"] == "Y14-17", "age"] = "14-17"
data.loc[data["age"] == "Y18-34", "age"] = "18-34"
data.loc[data["age"] == "Y35-64", "age"] = "35-64"
data.loc[data["age"] == "Y_GE65", "age"] = "65+"
data.loc[data["age"] == "UNK", "age"] = "Unknown"

#==============================================================================================================
# 6. Map with Country_codes.csv
country_name = Country.set_index("Code")["Country_name"]
data["country of asylum label"]      = data["geo"].map(country_name)
data["country of citizenship label"] = data["citizen"].map(country_name)

data.loc[data["country of citizenship label"] == "", "country of citizenship label"] = "Namibia"

#==============================================================================================================
# Drop geo and citizen code columns and unpivot all other columns
data = data.drop(columns=["geo", "citizen"])
data = data.melt(
    id_vars=[
        'country of citizenship label',
        'sex',
        'age',
        'country of asylum label'
    ],
    var_name='month-year',
    value_name='applications'
)

# create a new date column with yyyy-mm-dd format
# Clean and parse: handle spaces, slashes, single-digit months
s = (
    data['month-year'].astype(str)
                      .str.strip()
                      .str.replace('/', '-', regex=False)
                      .str.replace(r'\s+', '', regex=True)
                      .str.replace(r'^(\d{4})-(\d{1})$', r'\1-0\2', regex=True)
)

# Parse as Year-Month; pandas accepts '%Y-%m'
data['month_date'] = pd.to_datetime(s, format='%Y-%m')  # gives day=1 by default
data = data.drop(columns=["month-year"])

# ---- End timing: Transformation phase ----
phase_times["transformation"] = time.time() - phase_times["transformation_start"]

# 7. Results
# print(data)

# Save CSV using config paths
output_folder = cfg.get("output_folder", "01_exports")
os.makedirs(output_folder, exist_ok=True)
output_path = os.path.join(
    output_folder,
    cfg.get("output_filename3", "monthly_asylum_applications_25.csv")
)
data.to_csv(output_path, index=False, encoding="utf-8")
print(f"[SUCCESS] Data successfully saved to: {output_path}")

#====================================================== Insert in eurostats database ================================================

DB = r"C:\Users\NAVID\OneDrive - UNHCR\Desktop\Business Intellegence\Thesis\02_Implementation\Pipeline\04_DWH\eurostats.db"

# 2) clean 'applications' -> numeric with NULLs for blanks/symbols
#    - strip spaces
#    - treat common placeholders as NaN
#    - coerce anything non-numeric to NaN
placeholders = {'', ' ', ':', 'NA', 'Na', 'N/A', 'n/a', 'na'}
s = data['applications'].astype(str).str.strip()
s = s.mask(s.isin(placeholders))
data['applications'] = pd.to_numeric(s, errors='coerce').astype('Int64')  # nullable int

# Defensive: keep one row per key (avoid accidental dupes from upstream)
key_cols = [
    'country of citizenship label',
    'sex',
    'age',
    'country of asylum label',
    'month_date'
]
df_2025 = data.drop_duplicates(subset=key_cols)

# ---- Start timing: Loading phase ----
phase_times["loading_start"] = time.time()

con = duckdb.connect(DB)
con.register("df_2025", df_2025)

con.execute("""
BEGIN TRANSACTION;
-- 1) Remove only the current-year slice
DELETE FROM eurostat.asylum_applications
 WHERE year(month_date) = 2025;

-- 2) Insert the fresh slice
INSERT INTO eurostat.asylum_applications
SELECT * FROM df_2025
WHERE "country of asylum label" <> 'European Union - 27 countries (from 2020)'
  AND "country of citizenship label" <> 'Extra-EU27 (from 2020)';
COMMIT;
""")

# Quick sanity checks
print(con.execute("""
SELECT COUNT(*) FROM eurostat.asylum_applications WHERE year(month_date)=2025;
""").fetchone())
print(con.execute("""
SELECT MIN(month_date), MAX(month_date) FROM eurostat.asylum_applications WHERE year(month_date)=2025;
""").fetchone())
con.close()

# ---- End timing: Loading phase ----
phase_times["loading"] = time.time() - phase_times["loading_start"]

# ================= Performance Summary ==================
script_end_time = time.time()
total_runtime = script_end_time - script_start_time

# Memory usage
mem_end = process.memory_info().rss / (1024 * 1024)  # MB
mem_info = process.memory_info()
peak_mem = None
# On Windows, peak working set may be available as 'peak_wset'
if hasattr(mem_info, 'peak_wset'):
    peak_mem = mem_info.peak_wset / (1024 * 1024)

# File size
file_size_mb = os.path.getsize(output_path) / (1024 * 1024)

print("\n================ ETL PERFORMANCE SUMMARY ================")
print(f"Total runtime: {total_runtime:.2f} seconds ({total_runtime/60:.2f} minutes)")
print(f"API extraction time: {phase_times['api_extraction']:.2f} seconds")
print(f"Transformation time: {phase_times['transformation']:.2f} seconds")
print(f"Loading to DuckDB time: {phase_times['loading']:.2f} seconds")
print("---------------------------------------------------------")
print(f"Memory at start: {mem_start:.2f} MB")
print(f"Memory at end: {mem_end:.2f} MB")
if peak_mem is not None:
    print(f"Peak memory usage: {peak_mem:.2f} MB")
print("---------------------------------------------------------")
print(f"Output CSV size: {file_size_mb:.2f} MB")
print(f"Final dataset rows (2025 slice): {len(df_2025):,}")
print("==========================================================\n")
