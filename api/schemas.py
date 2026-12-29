"""Formats d'entrée et de sortie de l'API."""

from typing import Annotated

from pydantic import BaseModel, ConfigDict, Field, create_model


FiniteFloat = Annotated[float, Field(allow_inf_nan=False)]
PositiveFloat = Annotated[float, Field(ge=0, allow_inf_nan=False)]

MAX_BATCH_SIZE = 1000

EXAMPLE = {
    "Time": 61290.0,
    **{f"V{i}": 0.0 for i in range(1, 29)},
    "Amount": 11.5
}

# Time, V1 à V28 (composantes ACP) et Amount, comme dans le dataset
Transaction = create_model(
    "Transaction",
    __config__=ConfigDict(
        extra="forbid",
        json_schema_extra={"example": EXAMPLE}
    ),
    Time=(PositiveFloat, ...),
    **{f"V{i}": (FiniteFloat, ...) for i in range(1, 29)},
    Amount=(PositiveFloat, ...)
)


class Batch(BaseModel):
    transactions: list[Transaction] = Field(
        min_length=1, max_length=MAX_BATCH_SIZE
    )


class Prediction(BaseModel):
    transaction_id: str
    fraud_probability: float
    is_fraud: bool


class BatchPrediction(BaseModel):
    predictions: list[Prediction]


class Feedback(BaseModel):
    transaction_id: str
    is_fraud: bool
