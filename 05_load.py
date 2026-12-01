import duckdb
import pandas as pd

DB = r"04_DWH\eurostat.db"
CSV = r"01_exports\asylum_applications_2015_2024.csv"


con = duckdb.connect(DB)
con.execute("CREATE SCHEMA IF NOT EXISTS eurostat;")

# Create table if not exists using an empty SELECT to stamp schema cleanly.
# Adjust types if you know them (recommended).
con.execute("""
CREATE TABLE IF NOT EXISTS eurostat.asylum_applications (
    citizenship VARCHAR,
    sex VARCHAR,
    age VARCHAR,
    geo VARCHAR,
    applications BIGINT,
    month_date DATE,
);
""")

# Helpful index for filtering by year & geo (optional but good):
con.execute("CREATE INDEX IF NOT EXISTS idx_year_geo ON eurostat.asylum_applications (year(month_date), geo);")

# --- Load ---
df = pd.read_csv(CSV)  # for TSV: sep='\t'
df.columns = [c.strip().lower().replace(' ', '_') for c in df.columns]

# 2) clean 'applications' -> numeric with NULLs for blanks/symbols
#    - strip spaces
#    - treat common placeholders as NaN
#    - coerce anything non-numeric to NaN
placeholders = {'', ' ', ':', 'NA', 'Na', 'N/A', 'n/a', 'na'}
s = df['applications'].astype(str).str.strip()
s = s.mask(s.isin(placeholders))
df['applications'] = pd.to_numeric(s, errors='coerce').astype('Int64')  # nullable int

# Defensive dedupe
df = df.drop_duplicates()

con.register("df", df)
# Clear any accidental prior loads for these years, then append
con.execute("""
BEGIN TRANSACTION;
DELETE FROM eurostat.asylum_applications
 WHERE year(month_date) BETWEEN 2015 AND 2024;
INSERT INTO eurostat.asylum_applications
SELECT * FROM df
WHERE "country_of_asylum_label" <> 'European Union - 27 countries (from 2020)'
  AND "country_of_citizenship_label" <> 'Extra-EU27 (from 2020)';
COMMIT;
""")

print(con.execute("""
SELECT MIN(month_date), MAX(month_date), COUNT(*) FROM eurostat.asylum_applications;
""").fetchall())
con.close()
