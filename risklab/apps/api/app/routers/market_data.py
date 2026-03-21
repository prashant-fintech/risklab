from __future__ import annotations

import math
from datetime import date
from typing import Dict, List, Literal, Optional

import pandas as pd
from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field

from risklab_core.market_data.sources import YahooFinanceSource
from risklab_core.market_data.transforms import to_returns, resample_prices, align_assets
from risklab_core.market_data.outliers import handle_outliers
from risklab_core.contracts.market_data import (
    PriceRequest,
    ReturnsSpec,
    ReSampleSpec,
    OutlierSpec,
    AlignSpec,
)

router = APIRouter(prefix="/market-data", tags=["market-data"])


# ---------- Shared helpers ----------

def _safe(v) -> Optional[float]:
    if v is None:
        return None
    try:
        f = float(v)
        return None if (math.isnan(f) or math.isinf(f)) else f
    except (TypeError, ValueError):
        return None


def _df_to_payload(df: pd.DataFrame) -> dict:
    """Convert a DataFrame (DatetimeIndex, symbol columns) to a JSON-safe dict."""
    df_clean = df.copy()
    df_clean.index = df_clean.index.strftime("%Y-%m-%d")
    return {
        "dates": df_clean.index.tolist(),
        "columns": df_clean.columns.tolist(),
        "data": {col: [_safe(v) for v in df_clean[col].tolist()]
                 for col in df_clean.columns},
    }


# ---------- Request / Response models ----------

class PricesRequest(BaseModel):
    symbols: List[str]
    start_date: date
    end_date: date
    field: Literal["adj_close", "close", "open", "high", "low", "volume"] = "adj_close"


class ResampleConfig(BaseModel):
    rule: Literal["D", "W", "M", "Q", "Y"] = "W"
    how: Literal["mean", "sum", "first", "last"] = "last"


class OutlierConfig(BaseModel):
    method: Optional[Literal["winsorize", "clip"]] = None
    lower_q: float = Field(0.01, ge=0.0, le=0.5)
    upper_q: float = Field(0.99, ge=0.5, le=1.0)
    clip_low: Optional[float] = None
    clip_high: Optional[float] = None


class ReturnsConfig(BaseModel):
    enabled: bool = True
    method: Literal["simple", "log"] = "log"


class TransformRequest(BaseModel):
    # Raw price data passed back from the client
    dates: List[str]
    columns: List[str]
    data: Dict[str, List[Optional[float]]]
    # Transform specs
    resample: Optional[ResampleConfig] = None
    outliers: Optional[OutlierConfig] = None
    returns: ReturnsConfig = Field(default_factory=ReturnsConfig)


class DataPayload(BaseModel):
    dates: List[str]
    columns: List[str]
    data: Dict[str, List[Optional[float]]]


class CorrelateRequest(BaseModel):
    dates: List[str]
    columns: List[str]
    data: Dict[str, List[Optional[float]]]


# ---------- Helpers ----------

def _payload_to_df(dates: List[str], columns: List[str], data: Dict) -> pd.DataFrame:
    df = pd.DataFrame(data, index=pd.to_datetime(dates))
    df = df[columns]  # preserve order
    return df


# ---------- Endpoints ----------

@router.post("/prices")
def fetch_prices(req: PricesRequest):
    """Fetch raw prices from Yahoo Finance."""
    try:
        src = YahooFinanceSource()
        price_req = PriceRequest(
            symbols=req.symbols,
            start_date=req.start_date,
            end_date=req.end_date,
            field=req.field,
        )
        df = src.get_prices(price_req)
        if df.empty:
            raise HTTPException(status_code=404, detail="No data returned for the given symbols/date range.")
        return _df_to_payload(df)
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@router.post("/transform")
def transform_prices(req: TransformRequest):
    """Apply resample → outlier → returns pipeline to price data."""
    try:
        df = _payload_to_df(req.dates, req.columns, req.data)

        # 1. Resample
        if req.resample is not None:
            spec = ReSampleSpec(rule=req.resample.rule, how=req.resample.how)
            df = resample_prices(df, spec)

        # 2. Outliers
        if req.outliers is not None and req.outliers.method is not None:
            spec = OutlierSpec(
                method=req.outliers.method,
                lower_q=req.outliers.lower_q,
                upper_q=req.outliers.upper_q,
                clip_low=req.outliers.clip_low,
                clip_high=req.outliers.clip_high,
            )
            df = handle_outliers(df, spec)

        # 3. Returns
        if req.returns.enabled:
            spec = ReturnsSpec(method=req.returns.method)
            df = to_returns(df, spec)

        payload = _df_to_payload(df)
        payload["shape"] = list(df.shape)
        payload["date_range"] = [
            df.index.min().strftime("%Y-%m-%d"),
            df.index.max().strftime("%Y-%m-%d"),
        ]
        return payload
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@router.post("/correlate")
def correlate(req: CorrelateRequest):
    """Compute pairwise correlation matrix from a returns DataFrame."""
    try:
        df = _payload_to_df(req.dates, req.columns, req.data)
        corr = df.corr()
        return {
            "columns": corr.columns.tolist(),
            "matrix": corr.values.tolist(),
        }
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc
