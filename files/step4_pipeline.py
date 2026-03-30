"""
STEP 4 — PIPELINE ORCHESTRATOR + SCHEDULER
Ties steps 1-3 together and schedules them to run daily.
Uses Python's built-in `sched` module (no extra dependencies).

To run:
    python step4_pipeline.py          # runs once immediately
    python step4_pipeline.py --daily  # runs daily at 02:00 AM
"""

import os
import sys
import time
import sched
import logging
from datetime import datetime, timedelta

# add project root to path
sys.path.insert(0, os.path.dirname(__file__))

from step1_generate_data import generate_daily_batch
from step2_etl            import run_etl
from step3_report         import run_report

# ── logging ───────────────────────────────────────────────────────────────────
os.makedirs("logs", exist_ok=True)
logging.basicConfig(
    filename=f"logs/pipeline_{datetime.today().strftime('%Y%m%d')}.log",
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
)
log = logging.getLogger(__name__)


# ─────────────────────────────────────────────────────────────────────────────
# FULL PIPELINE RUN
# ─────────────────────────────────────────────────────────────────────────────

def run_pipeline():
    """Execute all 3 steps in sequence. Called once per scheduled run."""
    start = datetime.now()
    log.info("PIPELINE | ===== START =====")
    print("\n" + "█"*50)
    print(f"  PIPELINE START — {start.strftime('%Y-%m-%d %H:%M:%S')}")
    print("█"*50)

    try:
        # ── STEP 1: Generate/ingest 250 patient records ───────────────────────
        print("\n[1/3] Generating daily patient batch...")
        today    = datetime.today()
        raw_path = f"data/raw/patients_{today.strftime('%Y%m%d')}.csv"
        os.makedirs("data/raw", exist_ok=True)
        df_raw = generate_daily_batch(today, n=250)
        df_raw.to_csv(raw_path, index=False)
        log.info(f"PIPELINE | step 1 done — {len(df_raw)} records → {raw_path}")
        print(f"  250 records written → {raw_path}")

        # ── STEP 2: ETL ────────────────────────────────────────────────────────
        print("\n[2/3] Running ETL...")
        run_etl(raw_path)
        log.info("PIPELINE | step 2 done — ETL complete")

        # ── STEP 3: Report ─────────────────────────────────────────────────────
        print("\n[3/3] Generating report...")
        run_report()
        log.info("PIPELINE | step 3 done — report generated")

        duration = (datetime.now() - start).seconds
        log.info(f"PIPELINE | ===== DONE in {duration}s =====")
        print(f"\n{'█'*50}")
        print(f"  PIPELINE DONE — {duration}s elapsed")
        print(f"  Report → reports/hospital_report_{today.strftime('%Y-%m-%d')}.pdf")
        print("█"*50 + "\n")

    except Exception as e:
        log.error(f"PIPELINE | FAILED — {e}", exc_info=True)
        print(f"\n[ERROR] Pipeline failed: {e}")
        raise


# ─────────────────────────────────────────────────────────────────────────────
# SCHEDULER  (runs daily at 02:00 AM)
# ─────────────────────────────────────────────────────────────────────────────

def schedule_daily(run_hour: int = 2):
    """
    Schedules run_pipeline() to fire every day at run_hour:00.
    Uses Python's built-in sched — no pip install needed.
    In production replace with Airflow, Prefect, or a cron job:
        0 2 * * * /usr/bin/python3 /path/to/step4_pipeline.py
    """
    scheduler = sched.scheduler(time.time, time.sleep)

    def _next_run_timestamp():
        now  = datetime.now()
        next = now.replace(hour=run_hour, minute=0, second=0, microsecond=0)
        if next <= now:
            next += timedelta(days=1)
        return next.timestamp(), next

    def _scheduled_job():
        run_pipeline()
        # re-schedule for the next day
        ts, next_dt = _next_run_timestamp()
        print(f"[SCHEDULER] Next run scheduled at {next_dt.strftime('%Y-%m-%d %H:%M')}")
        log.info(f"SCHEDULER | next run at {next_dt.strftime('%Y-%m-%d %H:%M')}")
        scheduler.enterabs(ts, 1, _scheduled_job)

    ts, next_dt = _next_run_timestamp()
    print(f"[SCHEDULER] First run scheduled at {next_dt.strftime('%Y-%m-%d %H:%M')}")
    log.info(f"SCHEDULER | first run at {next_dt.strftime('%Y-%m-%d %H:%M')}")
    scheduler.enterabs(ts, 1, _scheduled_job)

    try:
        scheduler.run()
    except KeyboardInterrupt:
        print("\n[SCHEDULER] Stopped by user.")


# ─────────────────────────────────────────────────────────────────────────────
# ENTRY POINT
# ─────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    if "--daily" in sys.argv:
        print("[SCHEDULER] Daily mode — pipeline will run at 02:00 AM every day.")
        print("  Press Ctrl+C to stop.\n")
        schedule_daily(run_hour=2)
    else:
        # run once immediately — great for demos and testing
        run_pipeline()
