# app/schemas.py
from datetime import datetime
from typing import List, Optional, Literal

from pydantic import BaseModel, Field


class GenerateRequest(BaseModel):
    n_records: int = Field(..., gt=0, le=10_000, description="Number of synthetic events to generate")
    risk_type: Optional[
        Literal["delay", "equipment_failure", "supply_shortage"]
    ] = Field(
        default=None,
        description="Optional filter to bias generation toward a specific disruption type.",
    )
    min_risk_score: Optional[float] = Field(
        default=None,
        ge=0.0,
        le=1.0,
        description="Optional lower bound on risk score (0–1) to focus on high-risk scenarios.",
    )
    as_csv: bool = Field(
        default=False,
        description="If true, API will return a CSV string instead of JSON list.",
    )


class SyntheticEvent(BaseModel):
    # Core operational / sensor-like features – adapt names to match your Kaggle columns
    event_id: int
    timestamp: datetime
    temperature: float
    humidity: float
    vibration_level: float
    stock_quantity: int
    supplier_rating: float

    # Labels / derived fields
    risk_type: str
    risk_score: float
    predicted_disruption: str  # e.g. 'delay', 'equipment_failure', 'supply_shortage'

    # Generated text explanation
    explanation: str


class GenerateResponse(BaseModel):
    records: List[SyntheticEvent]
    n_records: int
    as_csv: bool = False
