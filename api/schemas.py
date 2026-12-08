"""Public request/response contract for the frozen financial risk prototype."""
from datetime import datetime
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

# Technical input bounds, not empirically validated business limits.
Money = Annotated[float, Field(ge=0.01, le=1e12, allow_inf_nan=False)]
Count = Annotated[int, Field(ge=0, le=1_000_000)]
BinaryFlag = Annotated[int, Field(ge=0, le=1)]
Score = Annotated[float, Field(ge=0, le=1, allow_inf_nan=False)]
MAX_BATCH_SIZE = 100


class TransactionInput(BaseModel):
    """Exactly the 12 prediction-time inputs; no labels or customer identifiers."""
    model_config = ConfigDict(strict=True, extra="forbid")

    transaction_timestamp: Annotated[str, Field(
        pattern=r"^\d{4}-\d{2}-\d{2}[T ]\d{2}:\d{2}:\d{2}$",
        description="Timezone-naive timestamp, whole seconds, YYYY-MM-DDTHH:MM:SS"
    )]
    transaction_amount: Money
    customer_account_age_days: Count
    avg_transaction_amount_30d: Money
    transactions_last_24h: Count
    failed_attempts_last_24h: Count
    new_device_flag: BinaryFlag
    international_transaction_flag: BinaryFlag
    location_mismatch_flag: BinaryFlag
    transaction_type: Literal["purchase", "transfer", "bill_payment"]
    merchant_category: Literal["retail", "grocery", "travel", "electronics", "services", "other"]
    payment_channel: Literal["mobile", "web", "pos"]

    @field_validator("transaction_timestamp")
    @classmethod
    def normalize_timestamp(cls, value: str) -> str:
        # Reject invalid calendar dates and normalize mixed T/space separators.
        parsed = datetime.fromisoformat(value)
        if not 1900 <= parsed.year <= 2100:
            raise ValueError("Timestamp year must be between 1900 and 2100")
        return parsed.isoformat(sep=" ", timespec="seconds")


class BatchPredictionRequest(BaseModel):
    model_config = ConfigDict(strict=True, extra="forbid")
    transactions: Annotated[list[TransactionInput], Field(min_length=1, max_length=MAX_BATCH_SIZE)]


class PredictionResponse(BaseModel):
    model_config = ConfigDict(strict=True, extra="forbid")
    model_version: str
    risk_score: Score
    threshold: Score
    review_required: bool
    decision: Literal["FLAG_FOR_REVIEW", "NO_REVIEW_FLAG"]

    @model_validator(mode="after")
    def check_decision(self):
        expected = self.risk_score >= self.threshold
        if self.review_required != expected:
            raise ValueError("Review flag does not match score and threshold")
        if self.decision != ("FLAG_FOR_REVIEW" if expected else "NO_REVIEW_FLAG"):
            raise ValueError("Decision does not match review flag")
        return self


class BatchPredictionResponse(BaseModel):
    model_config = ConfigDict(strict=True, extra="forbid")
    count: Annotated[int, Field(ge=1, le=MAX_BATCH_SIZE)]
    predictions: Annotated[list[PredictionResponse], Field(min_length=1, max_length=MAX_BATCH_SIZE)]

    @model_validator(mode="after")
    def check_count(self):
        if self.count != len(self.predictions):
            raise ValueError("Count does not match predictions")
        return self
