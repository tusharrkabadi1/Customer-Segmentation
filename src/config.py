"""Shared paths, features and settings for the customer segmentation project."""

# --------------------------------------------------
# DATA PATHS
# --------------------------------------------------

RAW_PATH = "data/raw/online_retail_II.xlsx"
RAW_CACHE_PATH = "data/processed/raw_transactions.parquet"
TRANSACTIONS_PATH = "data/processed/transactions_clean.parquet"
RETURNS_PATH = "data/processed/returns_clean.parquet"
CUSTOMERS_PATH = "data/processed/customer_features.parquet"

# --------------------------------------------------
# OUTPUT FOLDERS AND FILES
# --------------------------------------------------

MODELS_DIR = "models"
REPORTS_DIR = "reports"
FIGURES_DIR = "reports/figures"

MODEL_FILE = "models/segmentation_model.pkl"
SEGMENT_NAMES_FILE = "models/segment_names.json"

DATASET_SUMMARY_FILE = "reports/dataset_summary.json"
COMPARISON_FILE = "reports/model_comparison.csv"
SELECTION_FILE = "reports/model_selection.json"
SEGMENTS_FILE = "reports/customer_segments.csv"
PROFILES_FILE = "reports/segment_profiles.csv"
VALIDATION_FILE = "reports/segment_validation.csv"
VALIDATION_SUMMARY_FILE = "reports/validation_summary.json"

# --------------------------------------------------
# CLEANING RULES
# --------------------------------------------------

# Stock codes that are not products (postage, fees, manual adjustments, samples...)
# Real products start with five digits, e.g. 85123A.
PRODUCT_CODE_PATTERN = r"^\d{5}"

# --------------------------------------------------
# CUSTOMER FEATURES USED FOR CLUSTERING
# --------------------------------------------------

CUSTOMER_ID = "customer_id"

# Heavily right-skewed: log-transformed before scaling
LOG_FEATURES = [
    "recency_days",
    "frequency",
    "monetary",
    "avg_order_value",
]

# Not skewed (a log would make it worse): only scaled
LINEAR_FEATURES = [
    "tenure_days",
]

# Already bounded 0..1
RATIO_FEATURES = [
    "return_rate",
]

FEATURES = LOG_FEATURES + LINEAR_FEATURES + RATIO_FEATURES

FEATURE_LABELS = {
    "recency_days": "Days since last purchase",
    "frequency": "Number of orders",
    "monetary": "Total spend (£)",
    "avg_order_value": "Average order value (£)",
    "tenure_days": "Days since first purchase",
    "return_rate": "Share of spend returned",
}

# --------------------------------------------------
# MODEL SEARCH
# --------------------------------------------------

K_RANGE = range(2, 9)

# Segment counts considered for the final choice. k = 2 only separates
# "big" from "small" customers, which is not actionable for marketing,
# and more than 6 segments is hard for a team to act on.
SELECTABLE_K = range(3, 7)

STABILITY_RUNS = 10
STABILITY_SAMPLE = 0.8

# --------------------------------------------------
# TIME-BASED VALIDATION
# --------------------------------------------------

# Segments are rebuilt from data before this date, then checked against
# what customers actually did in the following six months.
CALIBRATION_END = "2011-06-10"
OUTCOME_MONTHS = 6

RANDOM_STATE = 42
