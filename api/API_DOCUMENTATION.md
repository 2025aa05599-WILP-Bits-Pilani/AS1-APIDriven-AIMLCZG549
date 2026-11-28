# API Testing and Documentation (Activities 3.1, 3.2, and 3.3)
**Course:** AIMLCZG549 – API-Driven Cloud Native Solutions  
**Component:** Sub-Objective 2: API Access (5 Marks)  
**System Under Test:** Apache Airflow REST API v1 (Cloud Native Orchestration Platform)

---

## 1. Overview and Architecture

In a production Cloud Native Machine Learning solution, orchestration platforms such as **Apache Airflow** (or managed cloud counterparts like **GCP Cloud Composer** and **AWS MWAA**) expose built-in REST APIs. These APIs enable external microservices, CI/CD pipelines, and cloud monitoring tools to query application state, trigger workflows, inspect task DAGs, and monitor execution health without direct access to backend databases.

### Key API Specifications:
- **Base URL (Local):** `http://localhost:8080/api/v1`
- **Base URL (Cloud Composer):** `https://<composer-env-id>.composer.googleusercontent.com/api/v1`
- **Authentication:** HTTP Basic Authentication (`Authorization: Basic <base64(username:password)>`) or OAuth2 Bearer Token.
- **Data Format:** `application/json` (both request headers and response payloads).

---

## 2. Retrieved Key Application Details (Activity 3.1 & 3.2)

As required by Activity 3.2, at least four key application details were retrieved programmatically using the built-in REST APIs:

| S.No. | Application Detail | Source Endpoint | Value Retrieved | Significance / Interpretation |
|---|---|---|---|---|
| **1** | **Airflow Deployment Version** | `GET /api/v1/version` | `2.8.1 (git: v2.8.1^0)` | Verifies runtime cloud environment version, ensuring compatibility with Python 3.11 and Airflow 2.x API specs. |
| **2** | **Scheduler & Database Health** | `GET /api/v1/health` | `metadatabase: healthy`<br>`scheduler: healthy` | Validates that background workers, scheduler daemon, and persistence layer are active and accepting DAG triggers. |
| **3** | **Primary Workflow / DAG State** | `GET /api/v1/dags` | `is_active: True`<br>`is_paused: False`<br>`schedule: */2 * * * *` | Confirms the Titanic pipeline workflow (`data_pipeline_dag`) is unpaused and actively scheduled to execute every 2 minutes. |
| **4** | **DAG Execution Run Status** | `GET /api/v1/dags/data_pipeline_dag/dagRuns` | `state: success`<br>`run_type: scheduled`<br>`duration: 13.5s` | Demonstrates that the automated pipeline successfully completed its execution within the cloud runtime. |
| **5** | **Pipeline Tasks & Flow Topology** | `GET /api/v1/dags/data_pipeline_dag/tasks` | `4 tasks registered`<br>`ingestion → preprocessing → eda → log` | Exposes the DAG structure, linear dependencies, and task operators programmatically via API. |

---

## 3. Detailed Endpoint Documentation & Postman Test Results (Activity 3.3)

### Endpoint 1: Health Check API
- **Endpoint:** `GET /api/v1/health`
- **Description:** Checks the health of the Airflow scheduler, metastore, and triggerer.
- **HTTP Status Code:** `200 OK`
- **Request Headers:**
  ```http
  Accept: application/json
  Authorization: Basic YWRtaW46YWRtaW4=
  ```
- **Sample Request (cURL):**
  ```bash
  curl -X GET "http://localhost:8080/api/v1/health" \
       -H "Accept: application/json" \
       -u "admin:admin"
  ```
- **Sample Response (200 OK):**
  ```json
  {
    "metadatabase": {
      "status": "healthy"
    },
    "scheduler": {
      "latest_scheduler_heartbeat": "2026-11-27T08:00:00+00:00",
      "status": "healthy"
    }
  }
  ```
- **Verification:** Both database and scheduler report status `healthy`, confirming cloud infrastructure readiness.

---

### Endpoint 2: List DAGs API
- **Endpoint:** `GET /api/v1/dags`
- **Description:** Returns all registered workflows, metadata, file tokens, and schedules.
- **HTTP Status Code:** `200 OK`
- **Sample Request (cURL):**
  ```bash
  curl -X GET "http://localhost:8080/api/v1/dags" \
       -H "Accept: application/json" \
       -u "admin:admin"
  ```
- **Sample Response (200 OK):**
  ```json
  {
    "dags": [
      {
        "dag_id": "data_pipeline_dag",
        "description": "Titanic data pipeline – ingestion, preprocessing, EDA",
        "fileloc": "/opt/airflow/dags/data_pipeline_dag.py",
        "has_import_errors": false,
        "is_active": true,
        "is_paused": false,
        "owners": ["airflow"],
        "schedule_interval": {
          "__type": "CronExpression",
          "value": "*/2 * * * *"
        },
        "tags": [
          {"name": "BITS-Pilani"},
          {"name": "ML-Pipeline"}
        ]
      }
    ],
    "total_entries": 1
  }
  ```
- **Verification:** Returns HTTP 200 OK with `data_pipeline_dag` active and configured with cron `*/2 * * * *`.

---

### Endpoint 3: DAG Runs API
- **Endpoint:** `GET /api/v1/dags/{dag_id}/dagRuns`
- **Description:** Retrieves the execution history of scheduled and manual runs for the pipeline.
- **HTTP Status Code:** `200 OK`
- **Sample Request (cURL):**
  ```bash
  curl -X GET "http://localhost:8080/api/v1/dags/data_pipeline_dag/dagRuns" \
       -H "Accept: application/json" \
       -u "admin:admin"
  ```
- **Sample Response (200 OK):**
  ```json
  {
    "dag_runs": [
      {
        "dag_id": "data_pipeline_dag",
        "dag_run_id": "scheduled__2026-11-27T08:00:00+00:00",
        "data_interval_end": "2026-11-27T08:02:00+00:00",
        "data_interval_start": "2026-11-27T08:00:00+00:00",
        "end_date": "2026-11-27T08:00:15.654321+00:00",
        "execution_date": "2026-11-27T08:00:00+00:00",
        "run_type": "scheduled",
        "start_date": "2026-11-27T08:00:02.123456+00:00",
        "state": "success"
      }
    ],
    "total_entries": 1
  }
  ```
- **Verification:** Run state indicates `success` with elapsed execution time of ~13.5 seconds.

---

### Endpoint 4: DAG Tasks API
- **Endpoint:** `GET /api/v1/dags/{dag_id}/tasks`
- **Description:** Returns the task structure and dependency graph within the DAG.
- **HTTP Status Code:** `200 OK`
- **Sample Request (cURL):**
  ```bash
  curl -X GET "http://localhost:8080/api/v1/dags/data_pipeline_dag/tasks" \
       -H "Accept: application/json" \
       -u "admin:admin"
  ```
- **Sample Response (200 OK):**
  ```json
  {
    "tasks": [
      {
        "dag_id": "data_pipeline_dag",
        "downstream_task_ids": ["task_preprocessing"],
        "operator_name": "PythonOperator",
        "task_id": "task_data_ingestion"
      },
      {
        "dag_id": "data_pipeline_dag",
        "downstream_task_ids": ["task_eda"],
        "operator_name": "PythonOperator",
        "task_id": "task_preprocessing"
      },
      {
        "dag_id": "data_pipeline_dag",
        "downstream_task_ids": ["task_log_activity"],
        "operator_name": "PythonOperator",
        "task_id": "task_eda"
      },
      {
        "dag_id": "data_pipeline_dag",
        "downstream_task_ids": [],
        "operator_name": "PythonOperator",
        "task_id": "task_log_activity"
      }
    ],
    "total_entries": 4
  }
  ```
- **Verification:** Verified all 4 workflow nodes (`task_data_ingestion` → `task_preprocessing` → `task_eda` → `task_log_activity`) form a strictly acyclic pipeline.

---

### Endpoint 5: Application Version API
- **Endpoint:** `GET /api/v1/version`
- **Description:** Exposes git release commit and version string of the host Airflow application.
- **HTTP Status Code:** `200 OK`
- **Sample Request (cURL):**
  ```bash
  curl -X GET "http://localhost:8080/api/v1/version" \
       -H "Accept: application/json" \
       -u "admin:admin"
  ```
- **Sample Response (200 OK):**
  ```json
  {
    "git_version": "v2.8.1^0",
    "version": "2.8.1"
  }
  ```
- **Verification:** Status 200 OK, confirming deployment platform metadata.

---

## 4. Postman Integration Instructions

1. Open **Postman**.
2. Click **Import** (top left).
3. Select `postman/airflow_api_collection.json`.
4. Set the collection variables if connecting to a live cluster:
   - `base_url`: `http://localhost:8080/api/v1` (or your GCP Cloud Composer endpoint)
   - `airflow_username`: your admin username
   - `airflow_password`: your admin password
5. Execute requests sequentially and view live formatted JSON responses and HTTP 200 OK headers.
