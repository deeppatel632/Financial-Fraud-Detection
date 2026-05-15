"""
data_loader.py
--------------
Auto-detects environment (Kaggle notebook vs local) and loads the
Credit Card Fraud Detection dataset accordingly.

Kaggle dataset: mlg-ulb/creditcardfraud
  - 284,807 transactions | 492 frauds (0.172% fraud rate)
  - 28 PCA-transformed features (V1–V28) + Time + Amount + Class
"""

import os
import sys
import zipfile
import pandas as pd
from pathlib import Path


# ─── Paths ────────────────────────────────────────────────────────────────────
KAGGLE_DATA_PATH = Path("/kaggle/input/creditcardfraud/creditcard.csv")
LOCAL_DATA_DIR   = Path("data")
LOCAL_CSV_PATH   = LOCAL_DATA_DIR / "creditcard.csv"
DATASET_SLUG     = "mlg-ulb/creditcardfraud"


def is_kaggle_environment() -> bool:
    """Returns True when running inside a Kaggle kernel."""
    return KAGGLE_DATA_PATH.exists() or os.environ.get("KAGGLE_KERNEL_RUN_TYPE") is not None


def download_dataset_locally() -> Path:
    """
    Downloads the dataset via the Kaggle API CLI.

    Requirements
    ------------
    1. `kaggle` package installed  →  pip install kaggle
    2. API token at  ~/.kaggle/kaggle.json
       (Download from: https://www.kaggle.com/account → API → Create New Token)
    """
    LOCAL_DATA_DIR.mkdir(parents=True, exist_ok=True)

    if LOCAL_CSV_PATH.exists():
        print(f"[data_loader] Dataset already present at {LOCAL_CSV_PATH}")
        return LOCAL_CSV_PATH

    print(f"[data_loader] Downloading '{DATASET_SLUG}' via Kaggle API …")
    ret = os.system(
        f"kaggle datasets download -d {DATASET_SLUG} -p {LOCAL_DATA_DIR} --unzip"
    )
    if ret != 0:
        raise RuntimeError(
            "Kaggle download failed. Make sure:\n"
            "  1) kaggle is installed: pip install kaggle\n"
            "  2) ~/.kaggle/kaggle.json exists with valid credentials\n"
            f"  3) You have accepted the dataset terms at: "
            f"https://www.kaggle.com/datasets/{DATASET_SLUG}"
        )

    if not LOCAL_CSV_PATH.exists():
        # Handle possible zip that wasn't auto-extracted
        zip_path = LOCAL_DATA_DIR / "creditcardfraud.zip"
        if zip_path.exists():
            with zipfile.ZipFile(zip_path, "r") as z:
                z.extractall(LOCAL_DATA_DIR)
        else:
            raise FileNotFoundError(
                f"Expected {LOCAL_CSV_PATH} after download but file not found."
            )

    print(f"[data_loader] Dataset saved to {LOCAL_CSV_PATH}")
    return LOCAL_CSV_PATH


def load_data() -> pd.DataFrame:
    """
    Load the credit-card fraud dataset.

    Returns
    -------
    pd.DataFrame with columns: Time, V1–V28, Amount, Class
        Class = 1 → Fraud, Class = 0 → Legitimate
    """
    if is_kaggle_environment():
        csv_path = KAGGLE_DATA_PATH
        print(f"[data_loader] Kaggle environment detected. Loading from {csv_path}")
    else:
        csv_path = download_dataset_locally()

    df = pd.read_csv(csv_path)
    print(f"[data_loader] Loaded {len(df):,} rows × {df.shape[1]} columns")
    print(f"[data_loader] Fraud rate: {df['Class'].mean()*100:.4f}%  "
          f"({df['Class'].sum():,} frauds / {len(df):,} total)")
    return df
