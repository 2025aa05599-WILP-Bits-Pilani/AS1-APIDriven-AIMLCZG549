"""
local_scheduler.py
==================
Local pipeline scheduler for the AIMLCZG549 — API-Driven Cloud Native
Solutions assignment, Activity 1.5: DataOps.

Runs the full Titanic ML data-pipeline in an infinite loop, every 120 seconds,
WITHOUT requiring Apache Airflow to be installed.  After each run it:
  - Appends a timestamped entry to pipeline_log.txt
  - Writes a JSON status file to dashboard/pipeline_status.json

Usage:
    python3 local_scheduler.py

Stop with Ctrl-C.
"""

import os
import sys
import json
import time
import logging
import traceback
from datetime import datetime

import matplotlib
matplotlib.use("Agg")  # Suppress GUI window

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
_BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(_BASE, "data")
DASHBOARD_DIR = os.path.join(_BASE, "dashboard")
RAW_CSV = os.path.join(DATA_DIR, "titanic.csv")
CLEANED_CSV = os.path.join(DATA_DIR, "titanic_cleaned.csv")
LOG_FILE = os.path.join(DATA_DIR, "pipeline_log.txt")
STATUS_FILE = os.path.join(DASHBOARD_DIR, "pipeline_status.json")

SLEEP_SECONDS = 120  # 2 minutes between runs

# ---------------------------------------------------------------------------
# Logging setup — mirrors output to both stdout and pipeline_log.txt
# ---------------------------------------------------------------------------
os.makedirs(DATA_DIR, exist_ok=True)
os.makedirs(DASHBOARD_DIR, exist_ok=True)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
    handlers=[
        logging.StreamHandler(sys.stdout),
        logging.FileHandler(LOG_FILE, mode="a"),
    ],
)
logger = logging.getLogger(__name__)


def _log(message: str):
    logger.info(message)


# ---------------------------------------------------------------------------
# Pipeline step functions
# ---------------------------------------------------------------------------

def run_ingestion() -> int:
    """
    Data Ingestion step.
    Loads the Titanic dataset using seaborn and saves it to titanic.csv.
    Returns the number of records loaded.
    """
    import pandas as pd
    import seaborn as sns

    _log("  [ingestion] Loading Titanic dataset from seaborn …")
    os.makedirs(DATA_DIR, exist_ok=True)
    try:
        df = sns.load_dataset("titanic")
        df.to_csv(RAW_CSV, index=False)
    except Exception as exc:
        if os.path.exists(RAW_CSV):
            df = pd.read_csv(RAW_CSV)
            _log(f"  [ingestion] Remote load failed ({exc}); using staged {RAW_CSV}")
        else:
            raise
    _log(f"  [ingestion] Saved {len(df)} records → {RAW_CSV}")
    return len(df)


def run_preprocessing() -> int:
    """
    Data Preprocessing step.
    Reads titanic.csv, imputes missing values, normalises numerics,
    and saves titanic_cleaned.csv.
    Returns the number of records in the cleaned dataset.
    """
    import pandas as pd
    import numpy as np
    from sklearn.preprocessing import MinMaxScaler

    _log("  [preprocessing] Loading raw data …")
    df = pd.read_csv(RAW_CSV)

    # Impute numeric with median
    numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    for col in numeric_cols:
        if df[col].isnull().any():
            df[col] = df[col].fillna(df[col].median())

    # Impute categorical with mode
    cat_cols = df.select_dtypes(include=["object", "category"]).columns.tolist()
    for col in cat_cols:
        if df[col].isnull().any():
            df[col] = df[col].fillna(df[col].mode()[0])

    # Normalize numeric feature columns (exclude target 'survived')
    scale_cols = [c for c in numeric_cols if c != "survived"]
    scaler = MinMaxScaler()
    df[scale_cols] = scaler.fit_transform(df[scale_cols])

    df.to_csv(CLEANED_CSV, index=False)
    _log(f"  [preprocessing] Cleaned {len(df)} records → {CLEANED_CSV}")
    return len(df)


def run_eda():
    """
    EDA step.
    Generates a correlation heatmap and a feature-importance chart,
    saves them as PNG files in DATA_DIR.
    """
    import pandas as pd
    import numpy as np
    import matplotlib.pyplot as plt
    import seaborn as sns
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.preprocessing import LabelEncoder

    _log("  [eda] Running EDA …")
    df = pd.read_csv(CLEANED_CSV)

    # Correlation heatmap
    numeric_df = df.select_dtypes(include=[np.number])
    fig, ax = plt.subplots(figsize=(12, 8))
    sns.heatmap(numeric_df.corr(), annot=True, fmt=".2f", cmap="coolwarm",
                linewidths=0.5, ax=ax)
    ax.set_title("Titanic — Numeric Feature Correlation Heatmap")
    plt.tight_layout()
    heatmap_path = os.path.join(DATA_DIR, "correlation_heatmap.png")
    plt.savefig(heatmap_path, dpi=150)
    plt.close(fig)
    _log(f"  [eda] Saved heatmap → {heatmap_path}")

    # Feature importance
    df_model = df.copy()
    for col in df_model.select_dtypes(include=["object", "category"]).columns:
        le = LabelEncoder()
        df_model[col] = le.fit_transform(df_model[col].astype(str))

    target_col = "survived" if "survived" in df_model.columns else None
    if target_col:
        leak_cols = [c for c in [target_col, "alive", "who", "class", "embark_town"] if c in df_model.columns]
        X = df_model.drop(columns=leak_cols).fillna(0)
        y = df_model[target_col]
        rf = RandomForestClassifier(n_estimators=100, random_state=42)
        rf.fit(X, y)
        importances = pd.Series(rf.feature_importances_, index=X.columns).sort_values(ascending=False)

        fig, ax = plt.subplots(figsize=(10, 6))
        importances.plot(kind="bar", ax=ax, color="steelblue")
        ax.set_title("Feature Importance — RandomForest on 'survived'")
        ax.set_ylabel("Importance Score")
        plt.xticks(rotation=45, ha="right")
        plt.tight_layout()
        fi_path = os.path.join(DATA_DIR, "feature_importance.png")
        plt.savefig(fi_path, dpi=150)
        plt.close(fig)
        _log(f"  [eda] Saved feature importance → {fi_path}")

    _log("  [eda] EDA complete.")


# ---------------------------------------------------------------------------
# Status file helper
# ---------------------------------------------------------------------------

def write_status(run_number: int, status: str, tasks_completed: list,
                 records_processed: int, duration_seconds: float,
                 error: str = None):
    """Write pipeline_status.json consumed by the dashboard."""
    os.makedirs(DASHBOARD_DIR, exist_ok=True)
    payload = {
        "run_number": run_number,
        "last_run": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "status": status,
        "tasks_completed": tasks_completed,
        "records_processed": records_processed,
        "duration_seconds": round(duration_seconds, 2),
    }
    if error:
        payload["error"] = error
    with open(STATUS_FILE, "w") as fh:
        json.dump(payload, fh, indent=2)
    _log(f"  [status] Written → {STATUS_FILE}")


# ---------------------------------------------------------------------------
# Main scheduler loop
# ---------------------------------------------------------------------------

def run_pipeline(run_number: int):
    """Execute the full pipeline for one run, returning (tasks_completed, records)."""
    tasks_completed = []
    records = 0

    records = run_ingestion()
    tasks_completed.append("task_data_ingestion")

    run_preprocessing()
    tasks_completed.append("task_preprocessing")

    run_eda()
    tasks_completed.append("task_eda")

    tasks_completed.append("task_log_activity")

    return tasks_completed, records


def main():
    _log("=" * 60)
    _log("Local Pipeline Scheduler — AIMLCZG549 Activity 1.5")
    _log(f"Interval: {SLEEP_SECONDS}s | Log: {LOG_FILE}")
    _log("=" * 60)

    run_number = 0

    while True:
        run_number += 1
        start_time = time.time()
        _log(f"\n{'='*60}")
        _log(f"RUN #{run_number} started at {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
        _log(f"{'='*60}")

        try:
            tasks_completed, records = run_pipeline(run_number)
            duration = time.time() - start_time
            _log(f"RUN #{run_number} SUCCEEDED in {duration:.2f}s — "
                 f"tasks: {tasks_completed}, records: {records}")

            write_status(
                run_number=run_number,
                status="SUCCESS",
                tasks_completed=tasks_completed,
                records_processed=records,
                duration_seconds=duration,
            )

        except Exception as exc:
            duration = time.time() - start_time
            err_msg = traceback.format_exc()
            _log(f"RUN #{run_number} FAILED after {duration:.2f}s — {exc}")
            _log(f"Traceback:\n{err_msg}")

            write_status(
                run_number=run_number,
                status="FAILED",
                tasks_completed=[],
                records_processed=0,
                duration_seconds=duration,
                error=str(exc),
            )

        _log(f"Next run in {SLEEP_SECONDS}s … (Ctrl-C to stop)\n")
        time.sleep(SLEEP_SECONDS)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        _log("\nScheduler stopped by user (KeyboardInterrupt).")
        sys.exit(0)
