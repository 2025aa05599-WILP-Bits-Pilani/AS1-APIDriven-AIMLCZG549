# Google Cloud Platform (GCP) Deployment & Execution Guide
**Course:** AIMLCZG549 – API-Driven Cloud Native Solutions  
**Component:** Assignment I – Cloud-based Data Science / ML Application  
**Target Environment:** GCP Cloud Composer (Managed Apache Airflow), Google Cloud Storage (GCS), & Google Cloud Monitoring / Looker Studio

---

## 1. Cloud Architecture Blueprint

The project follows a cloud-native DataOps architecture:

```
[Kaggle Public Repo]
        │
        ▼ (Ingestion Task)
[Google Cloud Storage (GCS)] ────► [Cloud Composer 2 (Airflow)]
  gs://titanic-data-bucket           ├── Task 1: data_ingestion (raw data to GCS)
                                     ├── Task 2: preprocessing (imputation & scaling)
                                     ├── Task 3: eda (correlation & feature ranking)
                                     └── Task 4: logging (pipeline audit trails)
                                            │
                                            ▼ (Every 2 Minutes: */2 * * * *)
                                     [Cloud Monitoring / Custom Dashboard]
                                            │
                                            ▼ (REST API Access: Port 443/8080)
                                     [Postman Client / API Microservice]
                                     - GET /api/v1/health
                                     - GET /api/v1/dags
                                     - GET /api/v1/dags/.../dagRuns
                                     - GET /api/v1/dags/.../tasks
                                     - GET /api/v1/version
```

---

## 2. Step-by-Step GCP Deployment Instructions

### Step 1: Create a GCP Project and Set Up Billing
1. Log in to [Google Cloud Console](https://console.cloud.google.com/).
2. Create a new project: `aimlczg549-assignment1-<groupid>`.
3. Set the active project:
   ```bash
   gcloud config set project aimlczg549-assignment1-<groupid>
   ```

### Step 2: Enable Required GCP APIs
Enable Google Cloud Composer, Cloud Storage, Compute Engine, and Cloud Monitoring APIs:
```bash
gcloud services enable \
    composer.googleapis.com \
    storage.googleapis.com \
    compute.googleapis.com \
    monitoring.googleapis.com \
    artifactregistry.googleapis.com
```

### Step 3: Create Google Cloud Storage (GCS) Bucket
Create a regional storage bucket for dataset staging and pipeline artifacts:
```bash
export BUCKET_NAME="gs://titanic-mlops-bucket-<groupid>"
gcloud storage buckets create $BUCKET_NAME --location=asia-south1
```
Upload the raw dataset to GCS:
```bash
gcloud storage cp data/titanic.csv $BUCKET_NAME/data/titanic.csv
```

### Step 4: Provision Cloud Composer Environment (Airflow 2.x)
Create a Cloud Composer 2 environment (Small configuration for cost efficiency):
```bash
gcloud composer environments create titanic-pipeline-env \
    --location asia-south1 \
    --image-version composer-2.8.1-airflow-2.7.3 \
    --environment-size small
```

### Step 5: Install Python Dependencies in Cloud Composer
Under Cloud Composer > **PyPI Packages**, add the required data science packages:
- `pandas>=2.0.0`
- `scikit-learn>=1.3.0`
- `seaborn>=0.12.0`
- `matplotlib>=3.7.0`

Or via CLI:
```bash
gcloud composer environments update titanic-pipeline-env \
    --location asia-south1 \
    --update-pypi-package pandas \
    --update-pypi-package scikit-learn \
    --update-pypi-package seaborn \
    --update-pypi-package matplotlib
```

### Step 6: Deploy the DAG
Retrieve the Composer DAGs bucket folder:
```bash
DAGS_FOLDER=$(gcloud composer environments describe titanic-pipeline-env \
    --location asia-south1 \
    --format="get(config.dagGcsPrefix)")

echo "Composer DAGs Path: $DAGS_FOLDER"
```
Upload `data_pipeline_dag.py` to the DAGs bucket:
```bash
gcloud storage cp dags/data_pipeline_dag.py $DAGS_FOLDER/
```
Within 60 seconds, Airflow automatically parses the DAG and schedules it to run **every 2 minutes** (`*/2 * * * *`).

### Step 7: Configure and View Cloud Monitoring Dashboard
1. In Cloud Console, navigate to **Monitoring > Dashboards**.
2. Click **Create Dashboard** named `Titanic DataOps Pipeline Monitor`.
3. Add Metrics:
   - **Composer Environment CPU & Memory Utilization**
   - **Airflow Task Run States** (`airflow.googleapis.com/workflow/task_runs`)
   - **Active DAG Runs & Success Latency**
4. Alternatively, open our standalone HTML dashboard (`dashboard/index.html`) locally or host it on **Firebase Hosting / Cloud Storage Static Website**.

### Step 8: Access Built-in APIs via Airflow REST Interface
1. Obtain the Airflow Web Server URL from Composer:
   ```bash
   AIRFLOW_URI=$(gcloud composer environments describe titanic-pipeline-env \
       --location asia-south1 \
       --format="get(config.airflowUri)")
   echo "Airflow URL: $AIRFLOW_URI"
   ```
2. Generate an OAuth2 Google ID token for API access:
   ```bash
   TOKEN=$(gcloud auth print-identity-token)
   ```
3. Test the built-in Airflow REST API:
   ```bash
   # Retrieve Airflow Health
   curl -X GET "$AIRFLOW_URI/api/v1/health" \
        -H "Authorization: Bearer $TOKEN" \
        -H "Accept: application/json"

   # Retrieve DAG status
   curl -X GET "$AIRFLOW_URI/api/v1/dags/data_pipeline_dag" \
        -H "Authorization: Bearer $TOKEN"
   ```
4. In Postman, set the `Authorization` header to `Bearer {{token}}` to capture test screenshots.

---

## 3. Local Execution Option (Without Cloud Billing)

If students do not wish to incur cloud charges on GCP, the assignment is designed to be fully runnable locally:

1. **Run the Data Pipeline & Generate all EDA Charts:**
   ```bash
   python3 scripts/data_pipeline.py
   ```
2. **Run the 2-Minute Scheduler Simulation (DataOps):**
   ```bash
   python3 scripts/local_scheduler.py
   ```
3. **Open the Cloud Dashboard:**
   Open `dashboard/index.html` in Chrome or any browser. It auto-updates and reflects live pipeline executions and log traces.
4. **Run the API Access Suite:**
   ```bash
   python3 api/airflow_api_access.py
   ```
5. **Import Postman Collection:**
   Import `postman/airflow_api_collection.json` into Postman and execute all requests.

---

## 4. Key Screenshots Required for Submission

Capture the following screenshots and embed them into `Assignment1_Report.docx` / `.pdf`:

1. **Data Ingestion:** Terminal / notebook output showing 891 records ingested and `titanic.csv` saved.
2. **Pre-processing:** Summary statistics table, missing values count, and normalized numeric feature values.
3. **EDA Charts:**
   - Correlation heatmap
   - Age histogram & survival countplot
   - Bivariate relationship (Fare vs Age by Survival)
   - Feature Importance ranking chart
4. **DataOps Workflow:**
   - Airflow DAG graph showing 4 connected tasks
   - Airflow Tree/Grid view showing consecutive runs every 2 minutes
   - `dashboard/index.html` displaying success status and live log feed
5. **API Access:**
   - Postman requests and 200 OK responses for all 5 endpoints (`/health`, `/dags`, `/dagRuns`, `/tasks`, `/version`)
   - Terminal output from `api/airflow_api_access.py`
