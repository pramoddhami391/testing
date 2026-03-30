"""
STEP 2 — ETL (Extract → Transform → Load)
Your DataCleaner class, extended and fixed, plus a loader into SQLite.
SQLite is used here instead of MySQL so the demo runs with zero setup.
In production: swap sqlite3 for mysql-connector-python.
"""

import pandas as pd
import numpy as np
import sqlite3
import logging
import os
from datetime import datetime

# ── logging setup (writes to logs/ folder) ────────────────────────────────────
os.makedirs("logs", exist_ok=True)
logging.basicConfig(
    filename=f"logs/pipeline_{datetime.today().strftime('%Y%m%d')}.log",
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s"
)
log = logging.getLogger(__name__)


# ─────────────────────────────────────────────────────────────────────────────
# EXTRACT
# ─────────────────────────────────────────────────────────────────────────────

def extract(filepath: str) -> pd.DataFrame:
    """Load raw CSV. Handles the quoted-comma issue in hospital names."""
    log.info(f"EXTRACT | reading {filepath}")
    df = pd.read_csv(filepath, quotechar='"')        # handles "Hernandez, Rogers" correctly
    log.info(f"EXTRACT | {len(df)} rows loaded, {df.shape[1]} columns")
    return df


# ─────────────────────────────────────────────────────────────────────────────
# TRANSFORM  (your fixed DataCleaner class)
# ─────────────────────────────────────────────────────────────────────────────

class DataCleaner:
    def __init__(self,
                 numeric_fill="mean",
                 categorical_fill="mode",
                 date_columns=None,
                 z_thresh=3):
        self.numeric_fill      = numeric_fill
        self.categorical_fill  = categorical_fill
        self.date_columns      = date_columns or []
        self.z_thresh          = z_thresh

    def clean(self, df: pd.DataFrame) -> pd.DataFrame:
        df = df.copy()                               # never mutate the original
        original_shape = df.shape

        df = df.drop_duplicates()
        df = self._fix_names(df)
        df = self._fix_billing(df)
        df = self.handle_missing(df)
        df = self.convert_dates(df)
        df = self.remove_outliers(df)
        df = self._add_derived_columns(df)

        # ── cleaning report ──────────────────────────────────────────────────
        report = {
            "original_rows"  : original_shape[0],
            "cleaned_rows"   : len(df),
            "rows_removed"   : original_shape[0] - len(df),
            "remaining_nulls": int(df.isnull().sum().sum()),
        }
        log.info(f"TRANSFORM | {report}")
        print("\n=== Cleaning Report ===")
        for k, v in report.items():
            print(f"  {k:<20}: {v}")
        print()
        return df

    # ── private helpers ───────────────────────────────────────────────────────

    def _fix_names(self, df: pd.DataFrame) -> pd.DataFrame:
        """Standardize messy casing: 'BoBbY jAcKsOn' → 'Bobby Jackson'"""
        if "Name" in df.columns:
            df["Name"] = df["Name"].str.strip().str.title()
        return df

    def _fix_billing(self, df: pd.DataFrame) -> pd.DataFrame:
        """Round billing to 2 decimal places — 18856.281305... → 18856.28"""
        if "Billing Amount" in df.columns:
            df["Billing Amount"] = df["Billing Amount"].round(2)
        return df

    def handle_missing(self, df: pd.DataFrame) -> pd.DataFrame:
        # strip whitespace from all string columns first
        for col in df.select_dtypes(include="object").columns:
            df[col] = df[col].str.strip()

        # fill numeric columns
        for col in df.select_dtypes(include=np.number).columns:
            if self.numeric_fill == "mean":
                df[col] = df[col].fillna(df[col].mean())
            elif self.numeric_fill == "median":
                df[col] = df[col].fillna(df[col].median())    # fixed typo from your original
            elif isinstance(self.numeric_fill, (int, float)):
                df[col] = df[col].fillna(self.numeric_fill)

        # fill categorical columns
        for col in df.select_dtypes(include="object").columns:
            if self.categorical_fill == "mode":
                if not df[col].mode().empty:
                    df[col] = df[col].fillna(df[col].mode()[0])
            elif isinstance(self.categorical_fill, str):
                df[col] = df[col].fillna(self.categorical_fill)

        return df

    def convert_dates(self, df: pd.DataFrame) -> pd.DataFrame:
        for col in self.date_columns:
            if col in df.columns:
                df[col] = pd.to_datetime(df[col], errors="coerce")  # fixed typo
        return df

    def remove_outliers(self, df: pd.DataFrame) -> pd.DataFrame:
        """Build a single combined mask — fixes the silent data loss bug."""
        numeric_cols = df.select_dtypes(include=np.number).columns
        mask = pd.Series(True, index=df.index)
        for col in numeric_cols:
            std = df[col].std()
            if std == 0:                             # skip constant columns
                continue
            z = (df[col] - df[col].mean()) / std
            mask &= z.abs() <= self.z_thresh
        return df[mask]

    def _add_derived_columns(self, df: pd.DataFrame) -> pd.DataFrame:
        """Compute length of stay and age group — useful for reporting."""
        if "Date of Admission" in df.columns and "Discharge Date" in df.columns:
            df["Length of Stay"] = (
                df["Discharge Date"] - df["Date of Admission"]
            ).dt.days

        if "Age" in df.columns:
            df["Age Group"] = pd.cut(
                df["Age"],
                bins=[0, 17, 35, 60, 200],
                labels=["Child (0-17)", "Young Adult (18-35)",
                        "Adult (36-60)", "Senior (60+)"]
            )
        return df


# ─────────────────────────────────────────────────────────────────────────────
# LOAD  (into SQLite — swap for MySQL in production)
# ─────────────────────────────────────────────────────────────────────────────

def load(df: pd.DataFrame, db_path: str = "data/db/hospital.db"):
    """Append cleaned records into the patients table."""
    os.makedirs(os.path.dirname(db_path), exist_ok=True)

    # convert date columns and categoricals to strings for SQLite
    df_db = df.copy()
    for col in df_db.select_dtypes(include=["datetime64[ns]", "category"]).columns:
        df_db[col] = df_db[col].astype(str)

    conn = sqlite3.connect(db_path)
    df_db.to_sql("patients", conn, if_exists="append", index=False)
    conn.close()

    log.info(f"LOAD | {len(df)} rows appended to {db_path}")
    print(f"[LOAD] {len(df)} rows → {db_path}")


# ─────────────────────────────────────────────────────────────────────────────
# VALIDATE  (basic schema checks before loading)
# ─────────────────────────────────────────────────────────────────────────────

def validate(df: pd.DataFrame) -> bool:
    """Returns True if data passes all checks, False otherwise."""
    checks = {
        "no nulls in Name"       : df["Name"].isnull().sum() == 0,
        "Age between 0-120"      : df["Age"].between(0, 120).all(),
        "Billing Amount positive" : (df["Billing Amount"] > 0).all(),
        "row count >= 200"       : len(df) >= 200,
    }
    all_passed = True
    for check, result in checks.items():
        status = "PASS" if result else "FAIL"
        log.info(f"VALIDATE | {check}: {status}")
        print(f"  [{status}] {check}")
        if not result:
            all_passed = False
    return all_passed


# ─────────────────────────────────────────────────────────────────────────────
# MAIN ETL RUNNER
# ─────────────────────────────────────────────────────────────────────────────

def run_etl(raw_filepath: str):
    print("\n" + "="*50)
    print("  HEALTHCARE PIPELINE — ETL STAGE")
    print("="*50)

    # 1. Extract
    df_raw = extract(raw_filepath)

    # 2. Transform
    cleaner  = DataCleaner(
        numeric_fill    = "mean",
        categorical_fill= "mode",
        date_columns    = ["Date of Admission", "Discharge Date"],
        z_thresh        = 3
    )
    df_clean = cleaner.clean(df_raw)

    # 3. Validate
    print("\n--- Validation Checks ---")
    passed = validate(df_clean)
    if not passed:
        log.warning("VALIDATE | one or more checks failed — review before loading")
        print("\n[WARNING] Some checks failed. Review logs.")

    # 4. Load
    load(df_clean)

    print("\n[ETL COMPLETE]\n")
    return df_clean


if __name__ == "__main__":
    from datetime import datetime
    today    = datetime.today().strftime("%Y%m%d")
    filepath = f"data/raw/patients_{today}.csv"
    run_etl(filepath)
