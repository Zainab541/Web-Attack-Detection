"""
Step 1: Data Collection, Missing-Value Audit & Duplicate Removal
(Project Proposal Sections 3 & 4)
"""

from typing import Tuple

import numpy as np
import pandas as pd

CONSTANT_OR_ID_HEADERS = [
    "Cookie",           # Unique per-request JSESSIONID identifier
    "Host-Header",      # Constant HTTP/1.1
    "Connection",       # Constant close
    "Accept",           # Constant header
    "Accept-Charset",   # Constant header
    "Accept-Language",  # Constant header
    "Cache-control",    # Constant header
    "Pragma",           # Constant header
    "User-Agent",       # Constant header
    "Content-Type",     # 70.6% missing (GET) and constant when present
]


def load_csic_dataset(csv_path: str) -> pd.DataFrame:
    """Load the raw CSIC 2010 HTTP dataset."""
    return pd.read_csv(csv_path, low_memory=False)


def clean_and_deduplicate(df_raw: pd.DataFrame) -> pd.DataFrame:
    """
    Drop constant/identifier headers, remove duplicate requests BEFORE splitting
    (ignoring session Cookie), and impute remaining missing values.
    """
    df = df_raw.drop(columns=CONSTANT_OR_ID_HEADERS).copy()
    df = df.drop_duplicates(
        subset=["Method", "URI", "POST-Data", "GET-Query", "Host"]
    ).reset_index(drop=True)

    # Missing values: text fields -> "", Content-Length -> 0 for GET requests, categorical -> mode
    df["POST-Data"] = df["POST-Data"].fillna("")
    df["GET-Query"] = df["GET-Query"].fillna("")
    df["Content-Length"] = df["Content-Length"].fillna(0.0).astype(float)
    df["Method"] = df["Method"].fillna(df["Method"].mode()[0])
    df["Host"] = df["Host"].fillna(df["Host"].mode()[0])
    return df


def summarize_regression_targets(y_sev: np.ndarray, y_tok: np.ndarray) -> pd.DataFrame:
    """Compute range, median, mean, skewness, and zero percentage for regression targets."""
    return pd.DataFrame(
        {
            "Attack Severity (0-100)": [
                y_sev.min(), np.median(y_sev), y_sev.mean(), y_sev.std(),
                y_sev.max(), pd.Series(y_sev).skew(), (y_sev == 0).mean() * 100,
            ],
            "Suspicious Token Count (>=0)": [
                y_tok.min(), np.median(y_tok), y_tok.mean(), y_tok.std(),
                y_tok.max(), pd.Series(y_tok).skew(), (y_tok == 0).mean() * 100,
            ],
        },
        index=["min", "median", "mean", "std", "max", "skewness", "zero_pct (%)"],
    ).round(3)
