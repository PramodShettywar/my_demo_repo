"""Cleaning and validation of the raw transaction feed.

Rows that cannot be trusted are quarantined with a reason, never silently repaired. Missing
optional fields are kept and flagged, because missingness is itself information.
"""

from dataclasses import asdict, dataclass, field

import pandas as pd

from .schema import BENEFICIARY_TYPES, CHANNELS, CITIES, RAW_COLUMNS, TXN_TYPES

MAX_AMOUNT = 10_000_000


class DataValidationError(ValueError):
    """The feed as a whole is unusable (missing columns, too many bad rows)."""


@dataclass
class ValidationReport:
    """What the cleaning stage saw and did."""

    rows_in: int = 0
    rows_out: int = 0
    duplicates_removed: int = 0
    quarantined: dict[str, int] = field(default_factory=dict)
    missing_filled: dict[str, int] = field(default_factory=dict)

    def to_dict(self) -> dict:
        """JSON-friendly form."""
        return asdict(self)


def clean(raw: pd.DataFrame, max_reject_rate: float = 0.05) -> tuple[pd.DataFrame, pd.DataFrame, ValidationReport]:
    """Return (clean rows sorted by time, quarantined rows with `reason`, report)."""
    missing = [c for c in RAW_COLUMNS if c not in raw.columns]
    if missing:
        raise DataValidationError(f"missing required columns: {missing}")
    rep = ValidationReport(rows_in=len(raw))

    # Exact re-deliveries of the same transaction id.
    df = raw.drop_duplicates("txn_id", keep="first").copy()
    rep.duplicates_removed = len(raw) - len(df)

    # Coerce types first, so unparseable values surface as nulls.
    df["timestamp"] = pd.to_datetime(df["timestamp"], errors="coerce")
    for col in ("amount", "account_balance", "failed_logins_24h", "hours_since_credential_reset", "account_age_days"):
        df[col] = pd.to_numeric(df[col], errors="coerce")

    # Hard rules: the first failing rule is the quarantine reason.
    valid_types = {t for types in TXN_TYPES.values() for t in types}
    rules = {
        "bad_timestamp": df["timestamp"].isna(),
        "bad_amount": ~df["amount"].between(0.01, MAX_AMOUNT),
        "missing_party": df["customer_id"].isna() | df["beneficiary_id"].isna(),
        "unknown_channel": ~df["channel"].isin(CHANNELS) | ~df["txn_type"].isin(valid_types),
        "unknown_beneficiary_type": ~df["beneficiary_type"].isin(BENEFICIARY_TYPES),
    }
    reason = pd.Series("", index=df.index)
    for name, mask in rules.items():
        hit = mask & (reason == "")
        reason[hit] = name
        if hit.any():
            rep.quarantined[name] = int(hit.sum())
    rejected = df[reason != ""].assign(reason=reason[reason != ""])
    df = df[reason == ""]
    if len(raw) and len(rejected) / len(raw) > max_reject_rate:
        raise DataValidationError(f"{len(rejected)}/{len(raw)} rows rejected: {rep.quarantined}")

    # Soft rules: optional context may be absent. "UNKNOWN" is handled by the feature engine.
    df["city"] = df["city"].where(df["city"].isin(list(CITIES)))
    for col in ("city", "device_id"):
        rep.missing_filled[col] = int(df[col].isna().sum())
        df[col] = df[col].fillna("UNKNOWN")
    df["merchant_category"] = df["merchant_category"].fillna("none")
    df["failed_logins_24h"] = df["failed_logins_24h"].fillna(0).clip(0, 50).astype(int)
    df["account_age_days"] = df["account_age_days"].fillna(0).clip(lower=0).astype(int)
    rep.missing_filled["account_balance (kept null, flagged)"] = int(df["account_balance"].isna().sum())

    df = df.sort_values(["timestamp", "txn_id"], kind="stable").reset_index(drop=True)
    rep.rows_out = len(df)
    return df, rejected, rep
