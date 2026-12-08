"""
AIMLCZG549 – API-Driven Cloud Native Solutions
BITS Pilani M.Tech Assignment 1
Activities 1.1 – 1.4: Business Understanding, Data Ingestion,
                       Data Pre-processing, and EDA
"""

# ── Matplotlib backend MUST be set before any other matplotlib import ──────────
import matplotlib
matplotlib.use('Agg')

import os
import sys
import logging
import warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.stats import chi2_contingency
from sklearn.preprocessing import MinMaxScaler, LabelEncoder, OneHotEncoder
from sklearn.ensemble import RandomForestClassifier
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline

warnings.filterwarnings('ignore')

# ── Paths ──────────────────────────────────────────────────────────────────────
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR    = os.path.join(BASE_DIR, "data")
SCRIPTS_DIR = os.path.join(BASE_DIR, "scripts")
os.makedirs(DATA_DIR,    exist_ok=True)
os.makedirs(SCRIPTS_DIR, exist_ok=True)

RAW_CSV     = os.path.join(DATA_DIR, "titanic.csv")
CLEANED_CSV = os.path.join(DATA_DIR, "titanic_cleaned.csv")
LOG_FILE    = os.path.join(DATA_DIR, "pipeline_log.txt")

# ── Logging ────────────────────────────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)s  %(message)s",
    handlers=[
        logging.FileHandler(LOG_FILE, mode='w', encoding='utf-8'),
        logging.StreamHandler(sys.stdout),
    ]
)
log = logging.getLogger(__name__)

def banner(title: str) -> None:
    line = "=" * 70
    log.info(line)
    log.info(f"  {title}")
    log.info(line)

# ═══════════════════════════════════════════════════════════════════════════════
# ACTIVITY 1.1 – BUSINESS UNDERSTANDING
# ═══════════════════════════════════════════════════════════════════════════════
banner("ACTIVITY 1.1 — BUSINESS UNDERSTANDING")

BUSINESS_UNDERSTANDING = """
BUSINESS PROBLEM
────────────────
On 15 April 1912, the RMS Titanic sank after hitting an iceberg, resulting in
the deaths of 1 502 out of 2 224 passengers and crew.  The tragedy exposed
stark inequalities in survival rates driven by passenger class, gender, age,
and socio-economic status.

OBJECTIVE
─────────
Build a binary-classification machine-learning model that predicts whether a
given passenger survived (survived = 1) or perished (survived = 0) based on
demographic and ticket attributes available at embarkation.

WHY MACHINE LEARNING?
─────────────────────
• The survival outcome is non-linear; simple rule-based heuristics miss
  complex feature interactions (e.g. class × gender × age).
• ML models such as Random Forests and Gradient Boosting can capture these
  interactions automatically and assign quantitative feature importance.
• A trained model generalises to unseen passenger manifests, enabling
  historical counterfactual analysis and policy recommendations for maritime
  safety.

FEATURES (INPUTS)
─────────────────
  pclass   – Ticket class (1st / 2nd / 3rd)
  sex      – Gender of the passenger
  age      – Age in years
  sibsp    – # siblings / spouses aboard
  parch    – # parents / children aboard
  fare     – Ticket fare (GBP)
  embarked – Port of embarkation (C=Cherbourg, Q=Queenstown, S=Southampton)

TARGET (OUTPUT)
───────────────
  survived – 0 = Did not survive, 1 = Survived

EXPECTED OUTCOMES
─────────────────
• Cleaned, normalised dataset ready for modelling.
• EDA visualisations revealing key survival drivers.
• Feature importance ranking to guide model selection.
• Baseline accuracy target ≥ 78 % (Random Forest cross-validation).
"""
for line in BUSINESS_UNDERSTANDING.strip().split('\n'):
    log.info(line)

# ═══════════════════════════════════════════════════════════════════════════════
# ACTIVITY 1.2 – DATA INGESTION
# ═══════════════════════════════════════════════════════════════════════════════
banner("ACTIVITY 1.2 — DATA INGESTION")

TITANIC_URL = (
    "https://raw.githubusercontent.com/datasciencedojo/datasets/master/titanic.csv"
)

log.info("Loading Titanic dataset via seaborn built-in…")
try:
    df_raw = sns.load_dataset('titanic')
    log.info("  ✓ Loaded via seaborn.load_dataset('titanic')")
except Exception as e:
    log.warning(f"  seaborn load failed ({e}). Falling back to URL download…")
    try:
        df_raw = pd.read_csv(TITANIC_URL)
        log.info(f"  ✓ Downloaded from {TITANIC_URL}")
    except Exception as e2:
        if os.path.exists(RAW_CSV):
            df_raw = pd.read_csv(RAW_CSV)
            log.warning(f"  Remote download failed ({e2}); loaded staged CSV {RAW_CSV}")
        else:
            log.error(f"  Could not load dataset: {e2}")
            sys.exit(1)

# Persist raw data
df_raw.to_csv(RAW_CSV, index=False)
log.info(f"  Raw dataset saved → {RAW_CSV}")

log.info(f"\nDataset Shape   : {df_raw.shape}")
log.info(f"Record Count    : {df_raw.shape[0]} rows × {df_raw.shape[1]} columns")
log.info(f"\nColumns         : {df_raw.columns.tolist()}")
log.info(f"\nFirst 5 Rows:\n{df_raw.head().to_string()}")

# ═══════════════════════════════════════════════════════════════════════════════
# ACTIVITY 1.3 – DATA PRE-PROCESSING
# ═══════════════════════════════════════════════════════════════════════════════
banner("ACTIVITY 1.3 — DATA PRE-PROCESSING")

df = df_raw.copy()

# ── 1.3.1 Summary Statistics ──────────────────────────────────────────────────
log.info("\n── Summary Statistics (describe) ──")
log.info(f"\n{df.describe(include='all').to_string()}")

# ── 1.3.2 Missing Values ──────────────────────────────────────────────────────
log.info("\n── Missing Values (isnull().sum()) ──")
missing = df.isnull().sum()
missing_pct = (missing / len(df) * 100).round(2)
missing_df = pd.DataFrame({'missing_count': missing, 'missing_%': missing_pct})
missing_df = missing_df[missing_df['missing_count'] > 0]
log.info(f"\n{missing_df.to_string()}")

# ── 1.3.3 Imputation ─────────────────────────────────────────────────────────
numeric_cols     = df.select_dtypes(include=[np.number]).columns.tolist()
categorical_cols = df.select_dtypes(include=['object', 'category']).columns.tolist()

log.info(f"\nNumeric columns     : {numeric_cols}")
log.info(f"Categorical columns : {categorical_cols}")

# Impute numeric with median
for col in numeric_cols:
    if df[col].isnull().sum() > 0:
        median_val = df[col].median()
        df[col] = df[col].fillna(median_val)
        log.info(f"  Imputed '{col}' (numeric)  → median = {median_val:.4f}")

# Impute categorical with mode
for col in categorical_cols:
    if df[col].isnull().sum() > 0:
        mode_val = df[col].mode()[0]
        df[col] = df[col].fillna(mode_val)
        log.info(f"  Imputed '{col}' (categorical) → mode = '{mode_val}'")

log.info(f"\nMissing values after imputation:\n{df.isnull().sum().to_string()}")

# ── 1.3.4 Data Types ─────────────────────────────────────────────────────────
log.info(f"\n── Data Types (dtypes) ──\n{df.dtypes.to_string()}")

# ── 1.3.5 Normalisation (MinMaxScaler on numeric columns) ────────────────────
log.info("\n── Normalising numeric columns with MinMaxScaler ──")
scaler = MinMaxScaler()

# Keep the survived column as-is for target; scale the rest
numeric_features = [c for c in numeric_cols if c != 'survived']
df[numeric_features] = scaler.fit_transform(df[numeric_features])
log.info(f"  Scaled columns: {numeric_features}")

# Save cleaned dataset
df.to_csv(CLEANED_CSV, index=False)
log.info(f"\n  Cleaned dataset saved → {CLEANED_CSV}")

# ═══════════════════════════════════════════════════════════════════════════════
# ACTIVITY 1.4 – EXPLORATORY DATA ANALYSIS
# ═══════════════════════════════════════════════════════════════════════════════
banner("ACTIVITY 1.4 — EXPLORATORY DATA ANALYSIS (EDA)")

# Reload a copy for EDA (before normalization altered numeric scales)
df_eda = df_raw.copy()

# Re-impute for EDA copy
for col in df_eda.select_dtypes(include=[np.number]).columns:
    if df_eda[col].isnull().sum() > 0:
        df_eda[col] = df_eda[col].fillna(df_eda[col].median())
for col in df_eda.select_dtypes(include=['object', 'category']).columns:
    if df_eda[col].isnull().sum() > 0:
        df_eda[col] = df_eda[col].fillna(df_eda[col].mode()[0])

sns.set_theme(style="whitegrid", palette="muted")
PNG_FILES: list[str] = []

def save_fig(filename: str) -> str:
    path = os.path.join(DATA_DIR, filename)
    plt.tight_layout()
    plt.savefig(path, dpi=150, bbox_inches='tight')
    plt.close()
    PNG_FILES.append(path)
    log.info(f"  Saved → {path}")
    return path

# ── 1.4.1 Correlation Heatmap (numeric) ──────────────────────────────────────
log.info("\n── 1.4.1 Correlation Heatmap (numeric features) ──")
numeric_eda_cols = df_eda.select_dtypes(include=[np.number]).columns.tolist()
corr_matrix = df_eda[numeric_eda_cols].corr()
log.info(f"\n{corr_matrix.to_string()}")

fig, ax = plt.subplots(figsize=(10, 8))
sns.heatmap(
    corr_matrix, annot=True, fmt=".2f", cmap="coolwarm",
    linewidths=0.5, ax=ax, cbar_kws={"shrink": 0.8}
)
ax.set_title("Correlation Heatmap – Numeric Features", fontsize=14, fontweight='bold')
save_fig("correlation_heatmap.png")

# ── 1.4.2 Categorical Correlation (Chi-Square + Countplot) ───────────────────
log.info("\n── 1.4.2 Correlation between Categorical Features (Chi-Square) ──")
cat_pairs = [('sex', 'survived'), ('embarked', 'survived'), ('pclass', 'survived')]
for col_a, col_b in cat_pairs:
    if col_a in df_eda.columns and col_b in df_eda.columns:
        ct = pd.crosstab(df_eda[col_a], df_eda[col_b])
        chi2, p, dof, expected = chi2_contingency(ct)
        log.info(f"  Chi-Square({col_a} vs {col_b}): χ²={chi2:.2f}, p={p:.4f}, dof={dof}")

# Countplot: survival by sex
fig, axes = plt.subplots(1, 3, figsize=(15, 5))
for ax, (col_a, _) in zip(axes, cat_pairs):
    sns.countplot(data=df_eda, x=col_a, hue='survived', ax=ax,
                  palette={0: '#d62728', 1: '#2ca02c'})
    ax.set_title(f"Survival by {col_a.title()}", fontweight='bold')
    ax.legend(title='Survived', labels=['No', 'Yes'])
plt.suptitle("Categorical Feature vs Survival (Chi-Square Validated)", fontsize=13)
save_fig("categorical_survival_countplots.png")

# ── 1.4.3 Age Binning ────────────────────────────────────────────────────────
log.info("\n── 1.4.3 Age Binning ──")
bins   = [-1, 12, 17, 60, 150]
labels = ['Child (0-12)', 'Teen (13-17)', 'Adult (18-60)', 'Senior (61+)']
df_eda['age_group'] = pd.cut(df_eda['age'], bins=bins, labels=labels)
log.info(f"\nAge group distribution:\n{df_eda['age_group'].value_counts().to_string()}")

fig, ax = plt.subplots(figsize=(8, 5))
age_group_survival = df_eda.groupby(['age_group', 'survived'], observed=True).size().unstack(fill_value=0)
age_group_survival.plot(kind='bar', ax=ax, color=['#d62728', '#2ca02c'], edgecolor='white')
ax.set_title("Survival Count by Age Group", fontsize=13, fontweight='bold')
ax.set_xlabel("Age Group")
ax.set_ylabel("Count")
ax.legend(title='Survived', labels=['No', 'Yes'])
ax.set_xticklabels(ax.get_xticklabels(), rotation=20, ha='right')
save_fig("age_group_survival.png")

# ── 1.4.4 Encoding ────────────────────────────────────────────────────────────
log.info("\n── 1.4.4 Encoding (LabelEncoder: sex, embarked | OHE: pclass) ──")
df_encoded = df_eda.copy()

le = LabelEncoder()
for col in ['sex', 'embarked']:
    if col in df_encoded.columns:
        df_encoded[col] = df_encoded[col].astype(str)
        df_encoded[col + '_encoded'] = le.fit_transform(df_encoded[col])
        log.info(f"  LabelEncoded '{col}': {dict(zip(le.classes_, le.transform(le.classes_)))}")

# One-Hot Encode pclass
if 'pclass' in df_encoded.columns:
    ohe_df = pd.get_dummies(df_encoded['pclass'], prefix='pclass', dtype=int)
    df_encoded = pd.concat([df_encoded, ohe_df], axis=1)
    log.info(f"  OneHotEncoded 'pclass' → columns: {ohe_df.columns.tolist()}")

log.info(f"\nEncoded dataframe shape: {df_encoded.shape}")

# ── 1.4.5 Feature Importance (RandomForestClassifier) ────────────────────────
log.info("\n── 1.4.5 Feature Importance (RandomForestClassifier) ──")
rf_features = ['pclass', 'sex_encoded', 'age', 'sibsp', 'parch', 'fare',
               'embarked_encoded']
rf_features = [f for f in rf_features if f in df_encoded.columns]

X = df_encoded[rf_features].copy()
y = df_encoded['survived'].astype(int)

# Ensure no NaN in X
X = X.fillna(X.median(numeric_only=True))

rf_model = RandomForestClassifier(n_estimators=200, random_state=42, n_jobs=-1)
rf_model.fit(X, y)

importance_df = pd.DataFrame({
    'feature':   rf_features,
    'importance': rf_model.feature_importances_
}).sort_values('importance', ascending=False)

log.info(f"\nFeature Importance:\n{importance_df.to_string(index=False)}")

# ── 1.4.6 Visualisations ──────────────────────────────────────────────────────
log.info("\n── 1.4.6 Visualisations ──")

# (a) Survival Countplot (univariate)
fig, ax = plt.subplots(figsize=(6, 5))
sns.countplot(data=df_eda, x='survived', hue='survived', ax=ax,
              palette={0: '#d62728', 1: '#2ca02c'}, legend=False)
ax.set_title("Survival Count (Univariate)", fontsize=13, fontweight='bold')
ax.set_xlabel("Survived  (0 = No, 1 = Yes)")
ax.set_ylabel("Count")
for p in ax.patches:
    ax.annotate(f'{int(p.get_height())}',
                (p.get_x() + p.get_width() / 2., p.get_height()),
                ha='center', va='bottom', fontsize=11)
save_fig("survival_countplot.png")

# (b) Age Histogram (univariate)
fig, ax = plt.subplots(figsize=(8, 5))
ax.hist(df_eda['age'].dropna(), bins=30, color='steelblue', edgecolor='white', alpha=0.85)
ax.set_title("Age Distribution (Univariate)", fontsize=13, fontweight='bold')
ax.set_xlabel("Age (years)")
ax.set_ylabel("Frequency")
save_fig("age_histogram.png")

# (c) Age Distribution by Survival (bivariate)
fig, ax = plt.subplots(figsize=(9, 5))
for survived_val, label, color in [(0, 'Did Not Survive', '#d62728'), (1, 'Survived', '#2ca02c')]:
    subset = df_eda[df_eda['survived'] == survived_val]['age'].dropna()
    ax.hist(subset, bins=25, alpha=0.6, label=label, color=color, edgecolor='white')
ax.set_title("Age Distribution by Survival (Bivariate)", fontsize=13, fontweight='bold')
ax.set_xlabel("Age (years)")
ax.set_ylabel("Frequency")
ax.legend()
save_fig("age_vs_survival.png")

# (d) Fare vs Age Scatter (bivariate, colored by survived)
fig, ax = plt.subplots(figsize=(9, 6))
colors = df_eda['survived'].map({0: '#d62728', 1: '#2ca02c'})
sc = ax.scatter(df_eda['age'], df_eda['fare'], c=colors, alpha=0.6, edgecolors='white', s=40)
ax.set_title("Fare vs Age (Bivariate — colored by Survived)", fontsize=13, fontweight='bold')
ax.set_xlabel("Age (years)")
ax.set_ylabel("Fare (GBP)")
# Manual legend
from matplotlib.patches import Patch
legend_elements = [Patch(facecolor='#d62728', label='Did Not Survive'),
                   Patch(facecolor='#2ca02c', label='Survived')]
ax.legend(handles=legend_elements)
save_fig("fare_vs_age.png")

# (e) Feature Importance Bar Chart
fig, ax = plt.subplots(figsize=(9, 5))
sns.barplot(data=importance_df, x='importance', y='feature', hue='feature', ax=ax,
            palette='viridis', orient='h', legend=False)
ax.set_title("Feature Importance (RandomForestClassifier)", fontsize=13, fontweight='bold')
ax.set_xlabel("Importance Score")
ax.set_ylabel("Feature")
save_fig("feature_importance.png")

# ── Summary ───────────────────────────────────────────────────────────────────
banner("PIPELINE COMPLETE")
log.info(f"\nFiles generated:")
log.info(f"  Raw CSV     : {RAW_CSV}")
log.info(f"  Cleaned CSV : {CLEANED_CSV}")
log.info(f"  Log file    : {LOG_FILE}")
log.info(f"\nPNG charts ({len(PNG_FILES)}):")
for p in PNG_FILES:
    log.info(f"  {p}")
log.info("\nAll activities completed successfully.\n")
