import os
import glob
import pandas as pd
from sqlalchemy import create_engine, text

from config import DB_NAME, engine, execute_sql_file

# 1. Locate the downloaded accepted loans CSV
csv_files = [
    f for f in glob.glob("**/*accepted*.csv*", recursive=True)
    if os.path.isfile(f)
]

if not csv_files:
  csv_files = [
      f for f in glob.glob("**/*.csv", recursive=True)
      if os.path.isfile(f) and "rejected" not in f.lower()
  ]

if not csv_files:
  raise FileNotFoundError(
      "Could not find the accepted loans CSV file. Check your kagglehub download path."
  )

print("Found CSV files:", csv_files)
target_csv = csv_files[0]

# 2. Load key credit risk columns
cols_to_keep = [
    "id",
    "member_id",
    "loan_amnt",
    "funded_amnt",
    "term",
    "int_rate",
    "grade",
    "sub_grade",
    "emp_length",
    "home_ownership",
    "annual_inc",
    "verification_status",
    "issue_d",
    "loan_status",
    "purpose",
    "dti",
    "delinq_2yrs",
    "earliest_cr_line",
    "inq_last_6mths",
    "open_acc",
    "pub_rec",
    "revol_bal",
    "revol_util",
    "total_acc",
    "out_prncp",
]

print(f"Reading {target_csv}...")
df = pd.read_csv(
    target_csv, usecols=lambda c: c in cols_to_keep, nrows=250000, low_memory=False
)

# 3. Create synthetic borrower_id if member_id is mostly null
if df["member_id"].isna().mean() > 0.5:
    df["borrower_id"] = (
        df["annual_inc"].fillna(0).astype(str)
        + "_"
        + df["earliest_cr_line"].fillna("UNK")
        + "_"
        + df["home_ownership"].fillna("UNK")
    ).factorize()[0] + 100000
else:
    df["borrower_id"] = df["member_id"]

# 4. Write to MySQL in chunks
print("Writing raw_loans to MySQL...")
df.to_sql(
    name="raw_loans",
    con=engine,
    if_exists="replace",
    index=False,
    chunksize=10000,
    method="multi",
)

# Add index on borrower_id for fast Window Function execution
with engine.begin() as conn:
    execute_sql_file("sql/01_init_schema.sql", conn)

print(
    f"Successfully loaded {len(df):,} rows into MySQL table '{DB_NAME}.raw_loans'."
)
