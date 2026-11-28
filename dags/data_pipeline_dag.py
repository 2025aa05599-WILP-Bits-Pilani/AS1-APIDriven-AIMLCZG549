"""
data_pipeline_dag.py
====================
Airflow DAG for the AIMLCZG549 – API-Driven Cloud Native Solutions assignment.
Activity 1.5: DataOps — Automated Titanic Data Pipeline

This DAG orchestrates a full ML data pipeline that:
  1. Ingests the Titanic dataset from seaborn and saves it as CSV.
  2. Preprocesses the data (imputation + normalization) and saves a cleaned CSV.
  3. Performs EDA (correlation heatmap + feature importance chart).
  4. Logs pipeline activity summary to a log file.

Schedule: Every 2 minutes (*/2 * * * *)
Compatible with: Apache Airflow 2.x and GCP Cloud Composer 2.x
"""

import os
import logging
from datetime import datetime, timedelta

import matplotlib
matplotlib.use("Agg")  # Non-interactive backend — required for Cloud Composer

from airflow import DAG
from airflow.operators.python import PythonOperator

# ---------------------------------------------------------------------------
# Paths — using absolute paths compatible with GCP Cloud Composer GCS-mounted
# buckets. When deploying to Cloud Composer, set DATA_DIR to the GCS-fused
# path (e.g. /home/airflow/gcs/data/).
# ---------------------------------------------------------------------------
_BASE = os.path.join(
    os.path.expanduser("~"),
    "Jarvis Organized",
    "study",
    "bits-pilani-Mtech",
    "assignments",
    "API-Driven",
    "assignment1",
)
DATA_DIR = os.path.join(_BASE, "data")
RAW_CSV = os.path.join(DATA_DIR, "titanic.csv")
CLEANED_CSV = os.path.join(DATA_DIR, "titanic_cleaned.csv")
LOG_FILE = os.path.join(DATA_DIR, "pipeline_log.txt")


def _ensure_dirs():
    """Ensure all required directories exist."""
    os.makedirs(DATA_DIR, exist_ok=True)


def _log(message: str):
    """Append a timestamped message to the pipeline log file."""
    _ensure_dirs()
    ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    entry = f"[{ts}] {message}\n"
    with open(LOG_FILE, "a") as fh:
        fh.write(entry)
    logging.info(message)


# ---------------------------------------------------------------------------
# Task functions
# ---------------------------------------------------------------------------

def data_ingestion():
    """
    Task 1 — Data Ingestion.

    Loads the Titanic dataset using seaborn and saves it as a CSV file to
    DATA_DIR/titanic.csv.  Also logs ingestion metadata (shape, columns).
    """
    import seaborn as sns
    import pandas as pd

    _log("=== TASK: data_ingestion STARTED ===")
    _ensure_dirs()

    df = sns.load_dataset("titanic")
    df.to_csv(RAW_CSV, index=False)

    _log(f"Ingested {len(df)} records with {len(df.columns)} columns.")
    _log(f"Columns: {list(df.columns)}")
    _log(f"Saved raw data to: {RAW_CSV}")
    _log("=== TASK: data_ingestion COMPLETED ===")
    return len(df)


def preprocessing():
    """
    Task 2 — Data Preprocessing.

    Reads titanic.csv, imputes missing values (median for numeric, mode for
    categorical), applies MinMaxScaler normalization on numeric columns, and
    saves the cleaned DataFrame to titanic_cleaned.csv.
    """
    import pandas as pd
    import numpy as np
    from sklearn.preprocessing import MinMaxScaler

    _log("=== TASK: preprocessing STARTED ===")

    df = pd.read_csv(RAW_CSV)
    _log(f"Loaded raw data: {df.shape[0]} rows, {df.shape[1]} columns.")

    # --- Missing value report ---
    missing = df.isnull().sum()
    _log(f"Missing values before imputation:\n{missing[missing > 0].to_string()}")

    # --- Impute numeric columns with median ---
    numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    for col in numeric_cols:
        if df[col].isnull().any():
            median_val = df[col].median()
            df[col].fillna(median_val, inplace=True)
            _log(f"  Imputed numeric column '{col}' with median={median_val:.4f}")

    # --- Impute categorical columns with mode ---
    cat_cols = df.select_dtypes(include=["object", "category"]).columns.tolist()
    for col in cat_cols:
        if df[col].isnull().any():
            mode_val = df[col].mode()[0]
            df[col].fillna(mode_val, inplace=True)
            _log(f"  Imputed categorical column '{col}' with mode='{mode_val}'")

    _log(f"Missing values after imputation: {df.isnull().sum().sum()}")

    # --- Normalize numeric columns ---
    scaler = MinMaxScaler()
    df[numeric_cols] = scaler.fit_transform(df[numeric_cols])
    _log(f"Applied MinMaxScaler normalization to: {numeric_cols}")

    # --- Save ---
    df.to_csv(CLEANED_CSV, index=False)
    _log(f"Saved cleaned data to: {CLEANED_CSV}")
    _log("=== TASK: preprocessing COMPLETED ===")
    return df.shape[0]


def eda():
    """
    Task 3 — Exploratory Data Analysis.

    Loads the cleaned dataset and produces:
      - A correlation heatmap saved as correlation_heatmap.png
      - A feature importance bar chart saved as feature_importance.png

    Uses a RandomForestClassifier on the 'survived' column for feature importance.
    """
    import pandas as pd
    import numpy as np
    import matplotlib.pyplot as plt
    import seaborn as sns
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.preprocessing import LabelEncoder

    _log("=== TASK: eda STARTED ===")

    df = pd.read_csv(CLEANED_CSV)
    _log(f"Loaded cleaned data: {df.shape}")

    # ---- Correlation Heatmap ----
    numeric_df = df.select_dtypes(include=[np.number])
    corr = numeric_df.corr()

    fig, ax = plt.subplots(figsize=(12, 8))
    sns.heatmap(
        corr,
        annot=True,
        fmt=".2f",
        cmap="coolwarm",
        linewidths=0.5,
        ax=ax,
    )
    ax.set_title("Titanic — Numeric Feature Correlation Heatmap", fontsize=14)
    plt.tight_layout()
    heatmap_path = os.path.join(DATA_DIR, "correlation_heatmap.png")
    plt.savefig(heatmap_path, dpi=150)
    plt.close(fig)
    _log(f"Saved correlation heatmap: {heatmap_path}")

    # ---- Feature Importance ----
    df_model = df.copy()
    # Encode remaining categoricals for RandomForest
    for col in df_model.select_dtypes(include=["object", "category"]).columns:
        le = LabelEncoder()
        df_model[col] = le.fit_transform(df_model[col].astype(str))

    if "survived" in df_model.columns:
        target_col = "survived"
    elif "alive" in df_model.columns:
        target_col = "alive"
    else:
        _log("WARNING: No 'survived' column found — skipping feature importance.")
        target_col = None

    if target_col:
        X = df_model.drop(columns=[target_col])
        y = df_model[target_col]
        # Coerce any non-finite values
        X = X.fillna(0).replace([np.inf, -np.inf], 0)
        rf = RandomForestClassifier(n_estimators=100, random_state=42)
        rf.fit(X, y)
        importances = pd.Series(rf.feature_importances_, index=X.columns)
        importances = importances.sort_values(ascending=False)

        fig, ax = plt.subplots(figsize=(10, 6))
        importances.plot(kind="bar", ax=ax, color="steelblue")
        ax.set_title("Feature Importance — RandomForest on 'survived'", fontsize=13)
        ax.set_ylabel("Importance Score")
        ax.set_xlabel("Features")
        plt.xticks(rotation=45, ha="right")
        plt.tight_layout()
        fi_path = os.path.join(DATA_DIR, "feature_importance.png")
        plt.savefig(fi_path, dpi=150)
        plt.close(fig)
        _log(f"Saved feature importance chart: {fi_path}")
        _log(f"Top 3 features: {list(importances.head(3).index)}")

    _log("=== TASK: eda COMPLETED ===")


def log_activity():
    """
    Task 4 — Log Activity Summary.

    Reads the pipeline_log.txt file and prints the last 20 lines as a
    summary.  This task provides an audit trail visible in the Airflow task
    logs and Cloud Logging on GCP.
    """
    _log("=== TASK: log_activity STARTED ===")

    if not os.path.exists(LOG_FILE):
        _log("Pipeline log file not found — nothing to summarise.")
    else:
        with open(LOG_FILE, "r") as fh:
            lines = fh.readlines()

        last_lines = lines[-20:] if len(lines) >= 20 else lines
        summary = "".join(last_lines)
        logging.info("=== PIPELINE LOG SUMMARY (last 20 lines) ===\n%s", summary)
        _log(f"Log summary printed. Total log lines: {len(lines)}")

    _log("=== TASK: log_activity COMPLETED ===")
    _log("=" * 60)


# ---------------------------------------------------------------------------
# Default arguments — GCP Cloud Composer compatible
# ---------------------------------------------------------------------------
default_args = {
    "owner": "airflow",
    "depends_on_past": False,
    "start_date": datetime(2024, 1, 1),
    "email": [],
    "email_on_failure": False,
    "email_on_retry": False,
    "retries": 1,
    "retry_delay": timedelta(minutes=1),
}

# ---------------------------------------------------------------------------
# DAG definition
# ---------------------------------------------------------------------------
with DAG(
    dag_id="data_pipeline_dag",
    default_args=default_args,
    description=(
        "AIMLCZG549 Activity 1.5 — DataOps: Titanic ML Data Pipeline. "
        "Ingests, preprocesses, and analyses the Titanic dataset on a "
        "2-minute cadence. Compatible with GCP Cloud Composer 2.x."
    ),
    schedule_interval="*/2 * * * *",
    catchup=False,
    max_active_runs=1,
    tags=["bits-pilani", "dataops", "titanic", "ml-pipeline"],
) as dag:

    dag.doc_md = """
    ## Titanic Data Pipeline DAG

    **Course:** AIMLCZG549 — API-Driven Cloud Native Solutions (BITS Pilani M.Tech)
    **Activity:** 1.5 — DataOps

    ### Pipeline Overview
    ```
    task_data_ingestion → task_preprocessing → task_eda → task_log_activity
    ```

    | Task | Description |
    |------|-------------|
    | `task_data_ingestion` | Loads Titanic from seaborn, saves `titanic.csv` |
    | `task_preprocessing` | Imputes + normalises, saves `titanic_cleaned.csv` |
    | `task_eda` | Heatmap + feature importance PNGs |
    | `task_log_activity` | Reads & prints log summary |

    ### GCP Cloud Composer Notes
    - Set `DATA_DIR` env var or update `_BASE` to point to your GCS-fused mount.
    - Ensure the Composer environment has `seaborn`, `scikit-learn`, and
      `matplotlib` in its PyPI packages.
    """

    task_data_ingestion = PythonOperator(
        task_id="task_data_ingestion",
        python_callable=data_ingestion,
        doc_md="Ingests the Titanic dataset using seaborn and saves it as CSV.",
    )

    task_preprocessing = PythonOperator(
        task_id="task_preprocessing",
        python_callable=preprocessing,
        doc_md="Imputes missing values and normalizes numeric columns.",
    )

    task_eda = PythonOperator(
        task_id="task_eda",
        python_callable=eda,
        doc_md="Generates correlation heatmap and feature importance chart.",
    )

    task_log_activity = PythonOperator(
        task_id="task_log_activity",
        python_callable=log_activity,
        doc_md="Prints a summary of the pipeline log file.",
    )

    # Task dependency chain
    task_data_ingestion >> task_preprocessing >> task_eda >> task_log_activity
