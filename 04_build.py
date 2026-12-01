# -*- coding: utf-8 -*-
# build.py — Merge the three exported CSVs from the original ETL scripts into one file.

import os
import json
import pandas as pd

# --- Config
CONFIG_FILE = r"00_config.json"

with open(CONFIG_FILE, "r", encoding="utf-8") as f:
    cfg = json.load(f)

# Input files from config (original keys)
output_folder = cfg.get("output_folder", "01_exports")
f1 = os.path.join(output_folder, cfg.get("output_filename1", "monthly_asylum_applications_2015_2019.csv"))
f2 = os.path.join(output_folder, cfg.get("output_filename2", "monthly_asylum_applications_2020_2024.csv"))

# Merged output name
merged_out = os.path.join(output_folder, cfg.get("output_filename_merged", "asylum_applications_2015_2024.csv"))

# Expected schema produced by original scripts
expected_cols = [
    'country of citizenship label',
    'sex',
    'age',
    'country of asylum label',
    'month-year',
    'applications'
]

def read_csv_expected(path):
    if not os.path.exists(path):
        raise FileNotFoundError(f"File not found: {path}")
    df = pd.read_csv(path)
    missing = [c for c in expected_cols if c not in df.columns]
    if missing:
        raise ValueError(f"{os.path.basename(path)} is missing columns: {missing}")
    # Keep original types as-is (no extra parsing)
    return df[expected_cols]

print("[INFO] Reading:")
print("  -", f1)
print("  -", f2)

df1 = read_csv_expected(f1)
df2 = read_csv_expected(f2)

# Concatenate and drop exact duplicates only
df = pd.concat([df1, df2], ignore_index=True).drop_duplicates()

# Sort for deterministic output
df = df.sort_values(
    by=['country of asylum label', 'country of citizenship label', 'sex', 'age', 'month-year']
).reset_index(drop=True)

#create a new date column with yyyy-mm-dd format
# Clean and parse: handle spaces, slashes, single-digit months
s = (df['month-year'].astype(str)
                   .str.strip()
                   .str.replace('/', '-', regex=False)
                   .str.replace(r'\s+', '', regex=True)
                   .str.replace(r'^(\d{4})-(\d{1})$', r'\1-0\2', regex=True))

# Parse as Year-Month; pandas accepts '%Y-%m'
df['month_date'] = pd.to_datetime(s, format='%Y-%m')  # gives day=1 by default

df = df.drop(columns=["month-year"])

# Save
os.makedirs(output_folder, exist_ok=True)
df.to_csv(merged_out, index=False, encoding="utf-8")

print(f"[SUCCESS] Merged dataset saved to: {merged_out}")
print(f"[INFO] Rows: {len(df):,} | Columns: {len(df.columns)}")

print(df.head)
