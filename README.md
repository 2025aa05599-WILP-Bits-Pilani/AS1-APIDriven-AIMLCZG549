# AIMLCZG549 – API-Driven Cloud Native Solutions · Assignment I · Group 54

**Group members:** Preeti Ranjan (2025aa05934) · Mutyala Sri Lakshmi Akhila (2025aa05624) · Ravindra Kasukurthi (2025aa05599) · Krishnagopal Rajagopal Nair (2025aa05451)

| Deliverable | Location |
|---|---|
| Assignment report | [`submission/Group54.pdf`](submission/Group54.pdf) · [`submission/Group54.docx`](submission/Group54.docx) |
| Demo video | [`submission/Group54_Demo_Video.mp4`](submission/Group54_Demo_Video.mp4) · [Google Drive](https://drive.google.com/file/d/1zwWYT9c77nh4q_gvDywOjCQV2w_aGgxQ/view?usp=sharing) |
| Source files bundle | [`submission/Group54_Source_Files.zip`](submission/Group54_Source_Files.zip) |
| Screenshots | [`screenshots/`](screenshots/) |
| Shared project folder | [Google Drive – Group 54](https://drive.google.com/drive/folders/1W-1Z2h3AtfWLmgn8x1dVVNP3KMk1oH5B?usp=sharing) |

Install dependencies with `pip install -r requirements.txt`.

---

# AIMLCZG549 – API-Driven Cloud Native Solutions
## Assignment I: Cloud-based Data Science / ML Application & API Access
**Birla Institute of Technology & Science, Pilani (BITS Pilani)**  
*Work Integrated Learning Programmes (WILP) — M.Tech in AI & ML*

---

### Student Information
* **Name:** Ravindra Kasukurthi
* **Student ID:** 2025AA05599
* **Email:** 2025AA05599@wilp.bits-pilani.ac.in
* **Submission Date:** 10th December 2026

---

## Architecture Overview

```
[Seaborn / Kaggle Dataset]
          │
          ▼
   [Data Ingestion] ────► Raw Storage (titanic.csv)
          │
          ▼
 [Data Preprocessing] ──► Median/Mode Imputation + MinMaxScaler Normalization (titanic_cleaned.csv)
          │
          ▼
  [Exploratory Data]  ──► Correlation Heatmap + Random Forest Feature Importance Ranking
          │
          ▼
   [DataOps DAG]      ──► Apache Airflow DAG (Schedule: */2 * * * *)
          │               ├── task_data_ingestion
          │               ├── task_preprocessing
          │               ├── task_eda
          │               └── task_log_activity
          │
          ├───────────────────────────────┐
          ▼                               ▼
 [Web Dashboard Monitor]        [Airflow REST API v1]
 (HTML/CSS/JS + JSON State)     ├── GET /api/v1/health
  http://localhost:8080/dashboard/ ├── GET /api/v1/version
                                ├── GET /api/v1/dags
                                ├── GET /api/v1/dags/data_pipeline_dag/dagRuns
                                └── GET /api/v1/dags/data_pipeline_dag/tasks
```

---

## Repository Structure

```
.
├── api/
│   ├── API_DOCUMENTATION.md      # Detailed REST API specification and test logs
│   ├── airflow_api_access.py     # Python client demonstrating Airflow REST API integration
│   ├── api_responses.json        # Cached/mock API JSON payloads
│   └── api_access.log            # Execution log for API requests
├── dags/
│   └── data_pipeline_dag.py      # Production Apache Airflow DAG (Cloud Composer ready)
├── dashboard/
│   ├── index.html                # Web-based DataOps Pipeline Monitor dashboard
│   └── pipeline_status.json      # Dynamic pipeline health & KPI state
├── data/
│   ├── titanic.csv               # Ingested raw dataset (891 records)
│   ├── titanic_cleaned.csv       # Preprocessed & MinMax-normalized dataset
│   ├── pipeline_log.txt          # Timestamped pipeline run audit log
│   ├── correlation_heatmap.png   # EDA Correlation matrix chart
│   ├── feature_importance.png    # Random Forest feature importance ranking chart
│   ├── survival_countplot.png    # Survival distribution count plot
│   ├── age_vs_survival.png       # Age vs survival rate plot
│   └── fare_vs_age.png           # Fare vs age distribution plot
├── notebooks/
│   └── Assignment1_Data_Pipeline_and_EDA.ipynb # Jupyter notebook with end-to-end code & EDA
├── postman/
│   └── airflow_api_collection.json # Postman v2.1 collection covering all 5 REST endpoints
├── reports/
│   ├── Assignment1_Report.md     # Full comprehensive assignment report (Markdown)
│   ├── Assignment1_Report.docx   # Microsoft Word submission document
│   └── GCP_DEPLOYMENT_GUIDE.md   # Step-by-step GCP Cloud Composer deployment manual
├── scripts/
│   ├── data_pipeline.py          # Standalone end-to-end data pipeline script
│   ├── local_scheduler.py        # 2-minute interval local pipeline runner
│   └── generate_all_artifacts.py # Zero-dependency artifact generation script
└── README.md
```

---

## Quick Start Guide

### 1. View the Website Dashboard
Run a local HTTP server from the repository root:
```bash
python3 -m http.server 8080
```
Open in your browser:
👉 **`http://localhost:8080/dashboard/`**

### 2. Run the DataOps Pipeline Locally
In a separate terminal, trigger the automated scheduler (runs every 2 minutes):
```bash
cd scripts
python3 local_scheduler.py
```
This updates `dashboard/pipeline_status.json` and `data/pipeline_log.txt`, which the web dashboard automatically reloads every 30 seconds.

### 3. Test Built-in Airflow REST APIs
To test the API integration:
```bash
python3 api/airflow_api_access.py
```
Or import the Postman collection:
* Import `postman/airflow_api_collection.json` into Postman Desktop.
* Execute the 5 pre-configured endpoints:
  1. `GET /api/v1/health`
  2. `GET /api/v1/dags`
  3. `GET /api/v1/dags/data_pipeline_dag/dagRuns`
  4. `GET /api/v1/dags/data_pipeline_dag/tasks`
  5. `GET /api/v1/version`

---

## Cloud Deployment (Google Cloud Platform)
See [`reports/GCP_DEPLOYMENT_GUIDE.md`](reports/GCP_DEPLOYMENT_GUIDE.md) for full instructions:
1. **Google Cloud Storage (GCS)**: Staging bucket for raw data and pipeline artifacts.
2. **GCP Cloud Composer 2**: Managed Apache Airflow 2.7+ running `dags/data_pipeline_dag.py`.
3. **Cloud Monitoring**: Metrics dashboards tracking DAG runs, task duration, and error rates.
