"""Pydantic schemas for instrument term sheets (ingestion + API)."""

from __future__ import annotations

import datetime as dt
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from ..domain.conventions import RATINGS, SECTORS, SENIORITIES


class Instrument(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    isin: str = Field(min_length=3, max_length=24)
    issuer_id: str = Field(min_length=1, max_length=32)
    sector: str
    rating: str
    coupon: float = Field(ge=0.0, le=0.5, description="annual coupon, decimal")
    frequency: Literal[0, 1, 2, 4, 12]
    issue_date: dt.date
    maturity: dt.date
    outstanding_cr: float = Field(gt=0, le=1e6)
    seniority: str = "unsecured"
    callable: bool = False
    currency: Literal["INR"] = "INR"

    @field_validator("sector")
    @classmethod
    def _sector(cls, v: str) -> str:
        if v not in SECTORS:
            raise ValueError(f"sector must be one of {SECTORS}")
        return v

    @field_validator("rating")
    @classmethod
    def _rating(cls, v: str) -> str:
        if v not in RATINGS:
            raise ValueError(f"rating must be one of {RATINGS}")
        return v

    @field_validator("seniority")
    @classmethod
    def _sen(cls, v: str) -> str:
        if v not in SENIORITIES:
            raise ValueError(f"seniority must be one of {SENIORITIES}")
        return v

    @model_validator(mode="after")
    def _dates(self) -> Instrument:
        if self.maturity <= self.issue_date:
            raise ValueError("maturity must be after issue_date")
        if self.frequency == 0 and self.coupon != 0.0:
            raise ValueError("zero-coupon instruments must have coupon 0")
        return self
