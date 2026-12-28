"""Public benchmark datasets: acquisition, integrity checks and model-ready loading.

ULB Credit Card Fraud (real, anonymised European card transactions, Sept 2013) downloads from a
Google-hosted mirror. PaySim (simulated mobile money) is on Kaggle.
"""

import shutil
import subprocess
import urllib.request
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

from ..models.train import Dataset, chronological_split

ULB_URL = "https://storage.googleapis.com/download.tensorflow.org/data/creditcard.csv"
ULB_SHA256 = "76274b691b16a6c49d3f159c883398e03ccd6d1ee12d9d8ee38f4b4b98551a89"
PAYSIM_URL = "https://www.kaggle.com/api/v1/datasets/download/ealaxi/paysim1"
PAYSIM_COLUMNS = ["step", "type", "amount", "nameOrig", "oldbalanceOrg", "newbalanceOrig",
                  "nameDest", "oldbalanceDest", "newbalanceDest", "isFraud", "isFlaggedFraud"]


def ulb_path(data_dir: Path) -> Path:
    """Expected location of the ULB file."""
    return data_dir / "raw" / "creditcard" / "creditcard.csv"


def paysim_path(data_dir: Path) -> Path:
    """Expected location of the PaySim file."""
    return data_dir / "raw" / "paysim" / "paysim.csv"


def _fetch(url: str, dest: Path) -> None:
    """Download to a temporary name first, so an interrupted transfer never looks complete."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    req = urllib.request.Request(url, headers={"User-Agent": "python-dataset-download"})
    with urllib.request.urlopen(req, timeout=60) as r, open(tmp, "wb") as f:
        shutil.copyfileobj(r, f, 1 << 20)
    tmp.rename(dest)


def sha256(path: Path) -> str:
    """Checksum of a file."""
    import hashlib
    with open(path, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def download_ulb(data_dir: Path) -> Path:
    """Download ULB if needed and verify its checksum."""
    path = ulb_path(data_dir)
    if not path.exists():
        _fetch(ULB_URL, path)
    if sha256(path) != ULB_SHA256:
        raise ValueError(f"checksum mismatch for {path}; delete it and download again")
    return path


def download_paysim(data_dir: Path) -> Path:
    """Download PaySim from Kaggle's public endpoint and extract its single CSV."""
    path = paysim_path(data_dir)
    if path.exists():
        return path
    archive = path.with_suffix(".zip")
    _fetch(PAYSIM_URL, archive)
    with zipfile.ZipFile(archive) as z:
        member = next(n for n in z.namelist() if n.lower().endswith(".csv"))
        tmp = path.with_suffix(".part")
        with z.open(member) as src, open(tmp, "wb") as dst:  # fixed output name: no path traversal
            shutil.copyfileobj(src, dst, 1 << 20)
        tmp.rename(path)
    archive.unlink()
    return path


def load_ulb(path: Path) -> tuple[Dataset, dict]:
    """ULB with exact duplicates removed *before* splitting, so none straddles train and test."""
    raw = pd.read_csv(path)
    df = raw.drop_duplicates().sort_values("Time", kind="stable").reset_index(drop=True)
    X = df[[f"V{i}" for i in range(1, 29)]].astype(np.float32)
    X["log_amount"] = np.log1p(df["Amount"]).astype(np.float32)
    X["hour_of_day"] = ((df["Time"] / 3600) % 24).astype(np.float32)
    order = df["Time"].to_numpy()
    info = {"rows_raw": len(raw), "duplicates_removed": len(raw) - len(df), "rows": len(df),
            "frauds": int(df["Class"].sum())}
    return Dataset("ulb_creditcard", X, df["Class"].to_numpy(), order, df["Amount"].to_numpy(),
                   chronological_split(order, (0.55, 0.675, 0.8))), info


def paysim_features(df: pd.DataFrame) -> pd.DataFrame:
    """Pre-transaction features only.

    Post-transaction balances (`newbalance*`) are excluded: PaySim reverses detected frauds, so
    those columns reveal the label. `isFlaggedFraud` is a rule output and is excluded too.

    The payer's balance is excluded as well. PaySim scripts fraud as "empty the account", so the one
    rule `amount == oldbalanceOrg` finds 97.8% of fraud with 100% precision. Models given that column
    score PR-AUC of about 1.0 by rediscovering the script, which says nothing about real fraud.
    """
    X = pd.DataFrame(index=df.index)
    X["log_amount"] = np.log1p(df["amount"])
    X["hour_of_day"] = df["step"] % 24
    for t in ("TRANSFER", "CASH_OUT", "PAYMENT", "CASH_IN", "DEBIT"):
        X[f"type_{t.lower()}"] = (df["type"] == t).astype(np.float32)
    X["log_payee_balance"] = np.log1p(df["oldbalanceDest"])
    X["payee_is_merchant"] = df["nameDest"].str.startswith("M").astype(np.float32)
    # Payee history from strictly earlier hours: same-step order is arbitrary in PaySim.
    g = df.groupby(["nameDest", "step"], sort=True)["amount"].agg(["size", "sum"])
    prior = g.groupby(level=0).cumsum() - g
    prior = prior.reindex(pd.MultiIndex.from_frame(df[["nameDest", "step"]]))
    X["payee_prior_count"] = prior["size"].to_numpy()
    X["log_payee_prior_amount"] = np.log1p(prior["sum"].clip(lower=0).to_numpy())
    return X.astype(np.float32)


def load_paysim(path: Path) -> tuple[Dataset, dict]:
    """PaySim with leak-prone columns dropped and a chronological split."""
    df = pd.read_csv(path)
    missing = set(PAYSIM_COLUMNS) - set(df.columns)
    if missing:
        raise ValueError(f"not a PaySim file; missing {sorted(missing)}")
    df = df.sort_values("step", kind="stable").reset_index(drop=True)
    order = df["step"].to_numpy()
    info = {"rows_raw": len(df), "rows": len(df), "frauds": int(df["isFraud"].sum())}
    return Dataset("paysim", paysim_features(df), df["isFraud"].to_numpy(), order, df["amount"].to_numpy(),
                   chronological_split(order), train_negative_cap=400_000), info


def git_commit(root: Path) -> str:
    """Short commit id for provenance, or 'unknown' outside git."""
    try:
        return subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=root, capture_output=True,
                              text=True, check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"
