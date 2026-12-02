"""ULB Credit Card Fraud dataset downloader and loader."""

from __future__ import annotations

from pathlib import Path

import httpx
import pandas as pd

ULB_URL = "https://storage.googleapis.com/download.tensorflow.org/data/creditcard.csv"
DEFAULT_ULB_DIR = Path("data/raw/ulb")
ULB_FILENAME = "creditcard.csv"
EXPECTED_ROWS = 284_807
EXPECTED_FRAUDS = 492
ULB_FEATURE_COLS = ["Time", *[f"V{i}" for i in range(1, 29)], "Amount"]


def validate_ulb_dataframe(df: pd.DataFrame) -> None:
    """Verify expected row count, fraud count, and required columns."""
    missing = [col for col in [*ULB_FEATURE_COLS, "Class"] if col not in df.columns]
    if missing:
        msg = f"Missing required ULB columns: {missing}"
        raise ValueError(msg)
    if len(df) != EXPECTED_ROWS:
        msg = f"Expected {EXPECTED_ROWS} rows, found {len(df)}"
        raise ValueError(msg)
    frauds = int(df["Class"].sum())
    if frauds != EXPECTED_FRAUDS:
        msg = f"Expected {EXPECTED_FRAUDS} fraud rows, found {frauds}"
        raise ValueError(msg)


def download(
    dest_dir: Path = DEFAULT_ULB_DIR,
    *,
    url: str = ULB_URL,
    force: bool = False,
) -> Path:
    """Download the ULB creditcard.csv file and validate row and fraud counts."""
    dest_dir.mkdir(parents=True, exist_ok=True)
    target = dest_dir / ULB_FILENAME
    if target.exists() and not force:
        df = pd.read_csv(target)
        validate_ulb_dataframe(df)
        return target

    tmp_path = dest_dir / f"{ULB_FILENAME}.tmp"
    with httpx.stream("GET", url, follow_redirects=True, timeout=120.0) as response:
        response.raise_for_status()
        with tmp_path.open("wb") as handle:
            for chunk in response.iter_bytes(chunk_size=1024 * 1024):
                handle.write(chunk)
    tmp_path.replace(target)

    df = pd.read_csv(target)
    validate_ulb_dataframe(df)
    return target


def load(path: Path | None = None, *, download_if_missing: bool = False) -> pd.DataFrame:
    """Load the ULB Credit Card Fraud dataset from disk."""
    csv_path = path if path is not None else DEFAULT_ULB_DIR / ULB_FILENAME
    if not csv_path.exists():
        if download_if_missing:
            csv_path = download(csv_path.parent)
        else:
            msg = f"ULB dataset not found at {csv_path}. Run download() first."
            raise FileNotFoundError(msg)
    return pd.read_csv(csv_path)
