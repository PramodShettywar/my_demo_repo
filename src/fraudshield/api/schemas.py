"""Request models. Invalid input is rejected with 422 before it reaches the service."""

from datetime import datetime, timedelta, timezone
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from ..data.schema import CITIES, TXN_TYPES

IST = timezone(timedelta(hours=5, minutes=30))
Identifier = Field(min_length=1, max_length=40, pattern=r"^[A-Za-z0-9_\-]+$")


class TransactionIn(BaseModel):
    """A transaction to score."""

    model_config = ConfigDict(extra="forbid", allow_inf_nan=False, json_schema_extra={"example": {
        "customer_id": "C00042", "channel": "UPI", "txn_type": "P2P", "amount": 24000, "beneficiary_id": "X99999",
        "beneficiary_type": "ACCOUNT", "device_id": "D999999", "city": "Delhi", "account_balance": 31000,
        "failed_logins_24h": 4, "hours_since_credential_reset": 0.5}})

    customer_id: str = Identifier
    channel: Literal["UPI", "CARD"]
    txn_type: Literal["P2P", "P2M", "COLLECT", "POS", "ECOM", "ATM"]
    amount: float = Field(gt=0, le=10_000_000)
    beneficiary_id: str = Identifier
    beneficiary_type: Literal["ACCOUNT", "MERCHANT"]
    merchant_category: str = Field("none", max_length=40)
    device_id: str = Field("UNKNOWN", max_length=40, pattern=r"^[A-Za-z0-9_\-]+$")
    city: str = Field("UNKNOWN", max_length=40)
    account_balance: float | None = Field(None, ge=0)
    failed_logins_24h: int = Field(0, ge=0, le=50)
    hours_since_credential_reset: float | None = Field(None, ge=0)
    account_age_days: int | None = Field(None, ge=0, le=40_000)
    timestamp: datetime | None = Field(None, description="Defaults to just after the latest processed transaction")

    @field_validator("customer_id", "beneficiary_id", "device_id")
    @classmethod
    def _upper(cls, v: str) -> str:
        return v.upper()

    @field_validator("city")
    @classmethod
    def _city(cls, v: str) -> str:
        """Unrecognised cities are treated as missing, exactly as in batch cleaning."""
        return v if v in CITIES else "UNKNOWN"

    @field_validator("timestamp")
    @classmethod
    def _bank_time(cls, v: datetime | None) -> datetime | None:
        """Offsets are converted to Indian bank time; naive values are assumed to be in it."""
        return v.astimezone(IST).replace(tzinfo=None) if v and v.tzinfo else v

    @model_validator(mode="after")
    def _consistent(self):
        if self.txn_type not in TXN_TYPES[self.channel]:
            raise ValueError(f"{self.txn_type} is not a {self.channel} transaction type")
        if self.customer_id == self.beneficiary_id:
            raise ValueError("payer and payee must differ")
        return self


class PredictionRequest(BaseModel):
    """Score one transaction."""

    transaction: TransactionIn
    commit: bool = Field(False, description="Store the result and update customer behaviour (false = what-if)")


class BatchRequest(BaseModel):
    """Score several transactions independently, without storing them."""

    transactions: list[TransactionIn] = Field(min_length=1, max_length=200)


class ReviewIn(BaseModel):
    """An analyst decision."""

    model_config = ConfigDict(extra="forbid")
    status: Literal["IN_REVIEW", "CONFIRMED_FRAUD", "FALSE_POSITIVE"]
    note: str = Field("", max_length=2000)
    analyst: str = Field("analyst", min_length=1, max_length=60)


class Turn(BaseModel):
    """One earlier chat message."""

    role: Literal["user", "assistant"]
    content: str = Field(min_length=1, max_length=8000)


class AskRequest(BaseModel):
    """A question for the investigation assistant."""

    question: str = Field(min_length=2, max_length=2000)
    txn_id: str | None = Field(None, max_length=40)
    history: list[Turn] = Field(default_factory=list, max_length=20)

    @field_validator("history")
    @classmethod
    def _alternating(cls, v: list[Turn]) -> list[Turn]:
        """History must be complete user/assistant exchanges."""
        if [t.role for t in v] != ["user", "assistant"] * (len(v) // 2):
            raise ValueError("history must alternate user, assistant")
        return v


class ReportRequest(BaseModel):
    """Generate a report for one transaction."""

    txn_id: str = Identifier
