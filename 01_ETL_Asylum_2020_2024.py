
# -*- coding: utf-8 -*-
# 1. Import libraries
import csv
import pandas as pd
import numpy as np
import os
import json
import re
import seaborn as sns
import matplotlib.pyplot as plt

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

# Build TIME_PERIOD list explicitly from config
months = pd.period_range(cfg["time_start_20"], cfg["time_end_24"], freq="M").strftime("%Y-%m").tolist()
time_periods = ",".join(months)

# Citizens and chunking
citizen_list = [c for c in cfg["citizens"].split(",") if c]
chunk_size = int(cfg.get("chunk_size", 40))
chunks = [citizen_list[i:i+chunk_size] for i in range(0, len(citizen_list), chunk_size)]

# Fetch & concat (tolerant loader; keep as simple/close to your original as possible)
frames = []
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
#====================================================================================================
# 4. Connect with reference list (Country)
Country = pd.read_csv(cfg["reference_country_codes"], encoding="latin1")
#=====================================================================================================
# 5. Data Engineering

# rename first column to 'code'
data.columns.values[0] = "code"

# Split SDMX key into dimensions
split_cols = data['code'].astype(str).str.split(r'[,.]', n=6, expand=True)
if split_cols.shape[1] != 7:
    raise ValueError(f"Unexpected key format: got {split_cols.shape[1]} parts instead of 7. "
                     f"Sample: {data['code'].iloc[0]}")
split_cols.columns = ["freq", "unit", "citizen", "sex", "applicant", "age", "geo"]

data = pd.concat([data, split_cols], axis=1)
data = data.drop(columns=["freq", "unit", "code", "applicant"])

# Below loop will go thorugh all the dataframe columns and will remove the extra characters like d or b.
str_cols = data.select_dtypes(include=['object']).columns

for column in str_cols:
    data[column] = (
        data[column].astype(str)
        .str.replace('d', '', regex=False) #definition differs, see metadata
        .str.replace('b', '', regex=False) #break in time series
        .str.replace(':', '', regex=False) #not available
        .str.replace('p', '', regex=False) #provisional value
        .str.replace('e', '', regex=False) #estimated value
    )

#replacing values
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
#Drop geo and citizen code columns and unpivot all other columns
data = data.drop(columns=["geo", "citizen"])
data = data.melt(id_vars=['country of citizenship label', 'sex', 'age', 'country of asylum label'],var_name='month-year', value_name='applications')

# 7. Results
print(data)

# Save CSV using config paths
output_folder = cfg.get("output_folder", "01_exports")
os.makedirs(output_folder, exist_ok=True)
output_path = os.path.join(output_folder, cfg.get("output_filename2", "monthly_asylum_applications_20_24.csv"))
data.to_csv(output_path, index=False, encoding="utf-8")
print(f"[SUCCESS] Data successfully saved to: {output_path}")
