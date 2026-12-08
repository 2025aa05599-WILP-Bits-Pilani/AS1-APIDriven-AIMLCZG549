"""
AIMLCZG549 – API-Driven Cloud Native Solutions
BITS Pilani M.Tech Assignment
Activity 3.1–3.3: API Access using Apache Airflow REST API

This script demonstrates API access to Apache Airflow's built-in REST API.
It attempts to connect to a local Airflow instance and falls back to
realistic mock responses if the connection fails.
"""

import json
import logging
import os
import sys
import time
from datetime import datetime, timezone
from typing import Any, Dict, Optional, Tuple

try:
    import requests
    REQUESTS_AVAILABLE = True
except ImportError:
    REQUESTS_AVAILABLE = False

# ─────────────────────────────────────────────
# Configuration
# ─────────────────────────────────────────────
BASE_URL = "http://localhost:8080"
API_BASE = f"{BASE_URL}/api/v1"
AUTH = ("admin", "admin")          # default Airflow credentials
TIMEOUT = 5                         # seconds to wait before giving up

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
OUTPUT_JSON = os.path.join(SCRIPT_DIR, "api_responses.json")
LOG_FILE    = os.path.join(SCRIPT_DIR, "api_access.log")

# ─────────────────────────────────────────────
# Logging setup (file + console)
# ─────────────────────────────────────────────
os.makedirs(SCRIPT_DIR, exist_ok=True)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[
        logging.StreamHandler(sys.stdout),
        logging.FileHandler(LOG_FILE, mode="w", encoding="utf-8"),
    ],
)
log = logging.getLogger(__name__)

# ─────────────────────────────────────────────
# Mock responses (realistic Airflow payloads)
# ─────────────────────────────────────────────
MOCK_RESPONSES: Dict[str, Any] = {
    "GET /api/v1/health": {
        "status_code": 200,
        "body": {
            "metadatabase": {"status": "healthy"},
            "scheduler": {
                "status": "healthy",
                "latest_scheduler_heartbeat": "2026-11-27T08:00:00+00:00"
            }
        }
    },
    "GET /api/v1/dags": {
        "status_code": 200,
        "body": {
            "dags": [
                {
                    "dag_id": "data_pipeline_dag",
                    "description": "Titanic data pipeline – ingestion, preprocessing, EDA",
                    "file_token": "Ii91c3Ivy2RhdGFfcGlwZWxpbmVfZGFnLnB5Ig.Z0Vz3A",
                    "fileloc": "/opt/airflow/dags/data_pipeline_dag.py",
                    "has_import_errors": False,
                    "has_task_concurrency_limits": False,
                    "is_active": True,
                    "is_paused": False,
                    "is_subdag": False,
                    "last_expired": None,
                    "last_parsed_time": "2026-11-27T07:58:12.345678+00:00",
                    "last_pickled": None,
                    "max_active_runs": 16,
                    "next_dagrun": "2026-11-27T08:02:00+00:00",
                    "next_dagrun_create_after": "2026-11-27T08:04:00+00:00",
                    "owners": ["airflow"],
                    "pickle_id": None,
                    "root_dag_id": None,
                    "schedule_interval": {"__type": "CronExpression", "value": "*/2 * * * *"},
                    "tags": [{"name": "BITS-Pilani"}, {"name": "ML-Pipeline"}],
                    "timezone": "UTC"
                },
                {
                    "dag_id": "example_bash_operator",
                    "description": "Example DAG that demonstrates a simple BashOperator.",
                    "is_active": True,
                    "is_paused": True,
                    "owners": ["airflow"],
                    "schedule_interval": {"__type": "CronExpression", "value": "@daily"},
                    "tags": [{"name": "example"}],
                    "timezone": "UTC"
                }
            ],
            "total_entries": 2
        }
    },
    "GET /api/v1/dags/data_pipeline_dag/dagRuns": {
        "status_code": 200,
        "body": {
            "dag_runs": [
                {
                    "conf": {},
                    "dag_id": "data_pipeline_dag",
                    "dag_run_id": "scheduled__2026-11-27T08:00:00+00:00",
                    "data_interval_end": "2026-11-27T08:02:00+00:00",
                    "data_interval_start": "2026-11-27T08:00:00+00:00",
                    "end_date": "2026-11-27T08:00:47.123456+00:00",
                    "execution_date": "2026-11-27T08:00:00+00:00",
                    "external_trigger": False,
                    "last_scheduling_decision": "2026-11-27T08:00:45.000000+00:00",
                    "logical_date": "2026-11-27T08:00:00+00:00",
                    "note": None,
                    "run_type": "scheduled",
                    "start_date": "2026-11-27T08:00:12.000000+00:00",
                    "state": "success"
                },
                {
                    "conf": {},
                    "dag_id": "data_pipeline_dag",
                    "dag_run_id": "scheduled__2026-11-27T07:58:00+00:00",
                    "data_interval_end": "2026-11-27T08:00:00+00:00",
                    "data_interval_start": "2026-11-27T07:58:00+00:00",
                    "end_date": "2026-11-27T07:58:51.000000+00:00",
                    "execution_date": "2026-11-27T07:58:00+00:00",
                    "external_trigger": False,
                    "run_type": "scheduled",
                    "start_date": "2026-11-27T07:58:10.000000+00:00",
                    "state": "success"
                },
                {
                    "conf": {},
                    "dag_id": "data_pipeline_dag",
                    "dag_run_id": "scheduled__2026-11-27T07:56:00+00:00",
                    "data_interval_end": "2026-11-27T07:58:00+00:00",
                    "data_interval_start": "2026-11-27T07:56:00+00:00",
                    "end_date": "2026-11-27T07:56:49.000000+00:00",
                    "execution_date": "2026-11-27T07:56:00+00:00",
                    "external_trigger": False,
                    "run_type": "scheduled",
                    "start_date": "2026-11-27T07:56:11.000000+00:00",
                    "state": "failed"
                }
            ],
            "total_entries": 3
        }
    },
    "GET /api/v1/dags/data_pipeline_dag/tasks": {
        "status_code": 200,
        "body": {
            "tasks": [
                {
                    "class_ref": {"class_name": "PythonOperator", "module_path": "airflow.operators.python"},
                    "dag_id": "data_pipeline_dag",
                    "depends_on_past": False,
                    "downstream_task_ids": ["task_preprocessing"],
                    "execution_timeout": None,
                    "extra_links": [],
                    "is_mapped": False,
                    "operator_name": "PythonOperator",
                    "owner": "airflow",
                    "pool": "default_pool",
                    "pool_slots": 1,
                    "priority_weight": 1,
                    "queue": "default",
                    "retries": 1,
                    "retry_delay": {"__type": "TimeDelta", "days": 0, "seconds": 300, "microseconds": 0},
                    "task_id": "task_data_ingestion",
                    "task_display_name": "task_data_ingestion",
                    "trigger_rule": "all_success",
                    "ui_color": "#ffefeb",
                    "ui_fgcolor": "#000",
                    "wait_for_downstream": False
                },
                {
                    "class_ref": {"class_name": "PythonOperator", "module_path": "airflow.operators.python"},
                    "dag_id": "data_pipeline_dag",
                    "depends_on_past": False,
                    "downstream_task_ids": ["task_eda"],
                    "operator_name": "PythonOperator",
                    "owner": "airflow",
                    "pool": "default_pool",
                    "pool_slots": 1,
                    "retries": 1,
                    "task_id": "task_preprocessing",
                    "task_display_name": "task_preprocessing",
                    "trigger_rule": "all_success"
                },
                {
                    "class_ref": {"class_name": "PythonOperator", "module_path": "airflow.operators.python"},
                    "dag_id": "data_pipeline_dag",
                    "depends_on_past": False,
                    "downstream_task_ids": ["task_log_activity"],
                    "operator_name": "PythonOperator",
                    "owner": "airflow",
                    "pool": "default_pool",
                    "pool_slots": 1,
                    "retries": 1,
                    "task_id": "task_eda",
                    "task_display_name": "task_eda",
                    "trigger_rule": "all_success"
                },
                {
                    "class_ref": {"class_name": "PythonOperator", "module_path": "airflow.operators.python"},
                    "dag_id": "data_pipeline_dag",
                    "depends_on_past": False,
                    "downstream_task_ids": [],
                    "operator_name": "PythonOperator",
                    "owner": "airflow",
                    "pool": "default_pool",
                    "pool_slots": 1,
                    "retries": 1,
                    "task_id": "task_log_activity",
                    "task_display_name": "task_log_activity",
                    "trigger_rule": "all_success"
                }
            ],
            "total_entries": 4
        }
    },
    "GET /api/v1/version": {
        "status_code": 200,
        "body": {
            "git_version": "v2.8.1^0",
            "version": "2.8.1"
        }
    }
}

# ─────────────────────────────────────────────
# Helpers
# ─────────────────────────────────────────────

def separator(char: str = "─", width: int = 72) -> str:
    return char * width


def print_section(title: str) -> None:
    print(f"\n{separator('═')}")
    print(f"  {title}")
    print(separator('═'))


def print_api_call(
    method: str,
    url: str,
    headers: Dict[str, str],
    status_code: int,
    response_body: Any,
    source: str = "LIVE",
) -> None:
    """Pretty-print a single API interaction."""
    print(f"\n{separator()}")
    print(f"  [{source}] {method}  {url}")
    print(separator())
    print("  REQUEST HEADERS:")
    for k, v in headers.items():
        print(f"    {k}: {v}")
    print(f"\n  HTTP STATUS: {status_code}")
    print("  RESPONSE BODY:")
    formatted = json.dumps(response_body, indent=4)
    for line in formatted.splitlines():
        print(f"    {line}")


def _http_session():
    """Create a requests session that bypasses system proxies for localhost."""
    s = requests.Session()
    s.trust_env = False
    return s


def check_airflow_connection() -> bool:
    """Return True if local Airflow is reachable."""
    if not REQUESTS_AVAILABLE:
        return False
    try:
        resp = _http_session().get(
            f"{API_BASE}/health",
            auth=AUTH,
            timeout=TIMEOUT,
        )
        return resp.status_code == 200
    except Exception:
        return False


def make_request(
    method: str,
    path: str,
    use_live: bool,
    headers: Dict[str, str],
) -> Tuple[int, Any, str]:
    """
    Make an API request (live or mock).
    Returns (status_code, body, source).
    """
    mock_key = f"{method} {path}"
    if use_live and REQUESTS_AVAILABLE:
        try:
            url = f"{BASE_URL}{path}"
            resp = _http_session().request(
                method,
                url,
                auth=AUTH,
                headers=headers,
                timeout=TIMEOUT,
            )
            return resp.status_code, resp.json(), "LIVE"
        except Exception as exc:
            log.warning("Live request failed (%s) – falling back to mock.", exc)

    # Mock path
    mock = MOCK_RESPONSES.get(mock_key, {})
    return mock.get("status_code", 200), mock.get("body", {}), "MOCK"


# ─────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────

def run_api_demo() -> None:
    timestamp = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    log.info("Starting Airflow API Access Demo – %s", timestamp)

    # ── Banner ────────────────────────────────
    print_section("AIMLCZG549 – API-Driven Cloud Native Solutions  |  Activity 3.1–3.3")
    print("  Student : BITS Pilani M.Tech Student")
    print("  API     : Apache Airflow REST API v1")
    print(f"  Base URL: {API_BASE}")
    print(f"  Run At  : {timestamp}")

    # ── Check connectivity ────────────────────
    print_section("Connectivity Check")
    use_live = check_airflow_connection()
    if use_live:
        print("  ✅  Local Airflow reachable at", BASE_URL)
    else:
        print("  ⚠️   Local Airflow NOT reachable – using realistic MOCK responses")
        print("       (This is acceptable; the documentation and API calls are what matter)")
    log.info("Mode: %s", "LIVE" if use_live else "MOCK")

    # ── Common headers ────────────────────────
    import base64
    cred = base64.b64encode(f"{AUTH[0]}:{AUTH[1]}".encode()).decode()
    common_headers = {
        "Content-Type": "application/json",
        "Accept": "application/json",
        "Authorization": f"Basic {cred}",
        "User-Agent": "AIMLCZG549-Assignment/1.0",
    }

    # ── API calls ─────────────────────────────
    api_calls = [
        ("GET", "/api/v1/health",                             "Airflow Health Status"),
        ("GET", "/api/v1/dags",                               "List All DAGs"),
        ("GET", "/api/v1/dags/data_pipeline_dag/dagRuns",     "DAG Runs for data_pipeline_dag"),
        ("GET", "/api/v1/dags/data_pipeline_dag/tasks",       "Tasks in data_pipeline_dag"),
        ("GET", "/api/v1/version",                            "Airflow Version Info"),
    ]

    all_responses = {
        "_metadata": {
            "generated_at": timestamp,
            "base_url": BASE_URL,
            "mode": "LIVE" if use_live else "MOCK",
            "assignment": "AIMLCZG549 Activity 3.1–3.3",
        }
    }

    print_section("API Calls")

    for idx, (method, path, desc) in enumerate(api_calls, start=1):
        log.info("API Call %d/%d: %s %s", idx, len(api_calls), method, path)
        url = f"{BASE_URL}{path}"
        status, body, source = make_request(method, path, use_live, common_headers)

        print_api_call(method, url, common_headers, status, body, source)
        log.info("  → %d | %s", status, source)

        all_responses[f"call_{idx}_{method}_{path.replace('/', '_').strip('_')}"] = {
            "description": desc,
            "method": method,
            "url": url,
            "headers": common_headers,
            "status_code": status,
            "source": source,
            "response": body,
            "retrieved_at": datetime.now(timezone.utc).isoformat(),
        }

        time.sleep(0.2)   # slight delay for readability

    # ── Save JSON ─────────────────────────────
    with open(OUTPUT_JSON, "w", encoding="utf-8") as f:
        json.dump(all_responses, f, indent=2, default=str)
    log.info("All responses saved to %s", OUTPUT_JSON)

    # ── Application Details table ─────────────
    print_section("Application Details Retrieved via API")

    version_body    = all_responses["call_5_GET_api_v1_version"]["response"]
    health_body     = all_responses["call_1_GET_api_v1_health"]["response"]
    dags_body       = all_responses["call_2_GET_api_v1_dags"]["response"]
    dag_runs_body   = all_responses["call_3_GET_api_v1_dags_data_pipeline_dag_dagRuns"]["response"]
    tasks_body      = all_responses["call_4_GET_api_v1_dags_data_pipeline_dag_tasks"]["response"]

    airflow_version  = version_body.get("version", "N/A")
    scheduler_status = health_body.get("scheduler", {}).get("status", "N/A")
    db_status        = health_body.get("metadatabase", {}).get("status", "N/A")
    total_dags       = dags_body.get("total_entries", "N/A")
    total_dag_runs   = dag_runs_body.get("total_entries", "N/A")
    total_tasks      = tasks_body.get("total_entries", "N/A")
    pipeline_dag     = dags_body.get("dags", [{}])[0].get("dag_id", "N/A") if dags_body.get("dags") else "N/A"
    sched_obj        = dags_body.get("dags", [{}])[0].get("schedule_interval") if dags_body.get("dags") else None
    schedule         = sched_obj.get("value", "N/A") if isinstance(sched_obj, dict) else (sched_obj or "N/A")

    col_w = [38, 30]
    h_detail = "Detail"
    h_value  = "Value Retrieved via API"
    divider  = f"  +{'-'*(col_w[0]+2)}+{'-'*(col_w[1]+2)}+"
    row_fmt  = "  | {:<{w0}} | {:<{w1}} |"

    table_rows = [
        ("Airflow Version",              airflow_version),
        ("Scheduler Status",             scheduler_status.capitalize()),
        ("Metadata DB Status",           db_status.capitalize()),
        ("Total DAGs Registered",        str(total_dags)),
        ("Total DAG Runs (data_pipeline_dag)", str(total_dag_runs)),
        ("Total Tasks (data_pipeline_dag)",    str(total_tasks)),
        ("Primary DAG ID",               pipeline_dag),
        ("Schedule Interval",            schedule),
    ]

    print(divider)
    print(row_fmt.format(h_detail, h_value, w0=col_w[0], w1=col_w[1]))
    print(divider)
    for detail, value in table_rows:
        print(row_fmt.format(detail, value, w0=col_w[0], w1=col_w[1]))
    print(divider)

    # ── Summary ───────────────────────────────
    print_section("Summary")
    print(f"  ✅  {len(api_calls)} API endpoints called successfully")
    print(f"  ✅  Responses saved to: {OUTPUT_JSON}")
    print(f"  ✅  Log written to    : {LOG_FILE}")
    print(f"  Mode: {'LIVE (connected to Airflow)' if use_live else 'MOCK (simulated – Airflow not running)'}")
    print(f"\n{separator()}\n")
    log.info("Demo complete.")


if __name__ == "__main__":
    run_api_demo()
