"""
STEP 1 — DATA INGESTION (from real dataset)
Instead of generating random records, this samples 250 rows
from your actual 50,000-row healthcare CSV each day.

Simulates a real hospital EHR system releasing a daily batch —
each run picks a fresh non-overlapping slice of 250 patients.

Usage:
    Place your dataset at:  data/raw/healthcare_dataset.csv
    Then run:               python step1_generate_data.py
"""

import pandas as pd
import os
import json
from datetime import datetime

DATASET_PATH = "healthcare_dataset.csv"
BATCH_SIZE   = 250
POINTER_FILE = "data/raw/.pointer.json"


def _load_pointer() -> int:
    """Read the current row offset so each day picks a fresh batch."""
    if os.path.exists(POINTER_FILE):
        with open(POINTER_FILE) as f:
            return json.load(f).get("next_row", 0)
    return 0


def _save_pointer(next_row: int):
    """Save the offset for tomorrow's run."""
    os.makedirs(os.path.dirname(POINTER_FILE), exist_ok=True)
    with open(POINTER_FILE, "w") as f:
        json.dump({"next_row": next_row, "updated": datetime.now().isoformat()}, f)


def generate_daily_batch(date: datetime, n: int = BATCH_SIZE) -> pd.DataFrame:
    """
    Fetch the next n rows from the real dataset.
    Wraps around to row 0 when it reaches the end —
    so the pipeline can run every day for 50000/250 = 200 days
    before repeating.
    """
    if not os.path.exists(DATASET_PATH):
        raise FileNotFoundError(
            f"\n[ERROR] Dataset not found at '{DATASET_PATH}'\n"
            f"  Copy your healthcare CSV to that path and re-run.\n"
            f"  Expected columns: Name, Age, Gender, Blood Type, Medical Condition,\n"
            f"  Date of Admission, Doctor, Hospital, Insurance Provider,\n"
            f"  Billing Amount, Room Number, Admission Type, Discharge Date,\n"
            f"  Medication, Test Results\n"
        )

    df_full   = pd.read_csv(DATASET_PATH, quotechar='"')
    total     = len(df_full)
    start_row = _load_pointer()

    if start_row >= total:
        start_row = 0
        print(f"[INGESTION] Wrapped around — dataset fully cycled ({total} rows)")

    end_row = min(start_row + n, total)
    batch   = df_full.iloc[start_row:end_row].copy()

    # if we hit the end mid-batch, pull the shortfall from the top
    shortfall = n - len(batch)
    if shortfall > 0:
        batch = pd.concat([batch, df_full.iloc[:shortfall]], ignore_index=True)

    # stamp with processing date for audit trail
    batch["Processed Date"] = date.strftime("%Y-%m-%d")

    _save_pointer(end_row % total)

    print(f"[INGESTION] Rows {start_row}-{end_row} of {total} fetched "
          f"(next batch starts at row {end_row % total})")

    return batch


if __name__ == "__main__":
    today    = datetime.today()
    raw_path = f"data/raw/patients_{today.strftime('%Y%m%d')}.csv"
    os.makedirs("data/raw", exist_ok=True)
    df = generate_daily_batch(today, n=BATCH_SIZE)
    df.to_csv(raw_path, index=False)
    print(f"[INGESTION] {len(df)} records written → {raw_path}")
