from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent

# Raw Kaggle dataset (already in your repo)
RAW_DATA_PATH = BASE_DIR / "data" / "raw" / "supply_chain_risk_dataset.csv"

# Where you’ll save trained models
STRUCTURAL_MODEL_PATH = BASE_DIR / "models" / "structural_model.pt"
TEXT_MODEL_DIR = BASE_DIR / "models" / "text_model"

DEVICE = "cpu"  # or "cuda" if available

# ---- Column configs (ADJUST THESE TO MATCH YOUR CSV) ----
# Only numeric features here, suitable for VAE + classic ML models
FEATURE_COLUMNS = [
    "temperature",
    "humidity",
    "vibration_level",
    "stock_quantity",
    "supplier_rating",
]

# Column that represents risk/disruption type
# (in this dataset: manual risk label is the closest)
RISK_TYPE_COLUMN = "manual_risk_label"

# Optional: numeric risk severity column in the *real* dataset
# Not present in this CSV, so keep as None for now
RISK_SCORE_COLUMN = None

# Text column to fine-tune SLM on (logs describing issues)
TEXT_COLUMN = "system_log_message"
