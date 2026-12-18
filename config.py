
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent

DATA_DIR = BASE_DIR / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
PROCESSED_DATA_DIR = DATA_DIR / "processed"
ARTIFACTS_DIR = BASE_DIR / "artifacts"
REPORTS_DIR = BASE_DIR / "reports"

DATASET_FILE = RAW_DATA_DIR / "CEAS_08.csv"

PROCESSED_FILE = PROCESSED_DATA_DIR / "cleaned_emails.csv"
MODEL_FILE = ARTIFACTS_DIR / "email_classifier.joblib"
METRICS_FILE = REPORTS_DIR / "model_metrics.json"
CLASSIFICATION_REPORT_FILE = REPORTS_DIR / "classification_report.txt"

LABELS = [
    "Legitimate",
    "Phishing"
]


RANDOM_STATE = 42
TEST_SIZE = 0.25

