"""
Volatility Models API Router

Endpoints:
    POST /api/v1/vol/ewma          — EWMA conditional volatility series
    POST /api/v1/vol/garch/fit     — Fit GARCH(p,q) + in-sample vol + forecast
"""

from __future__ import annotations

import math
import traceback
from typing import Dict, List, Literal, Optional

import numpy as np
import pandas as pd
from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field

from risklab_core.vol import (
    ewma_vol,
    fit_garch,
    forecast_vol,
    eval_vol_forecast,
)

router = APIRouter(prefix="/vol", tags=["vol"])


# ---------------------------------------------------------------------------
# Shared helpers
# ---------------------------------------------------------------------------

def _safe(v) -> Optional[float]:
    if v is None:
        return None
    try:
        f = float(v)
        return None if (math.isnan(f) or math.isinf(f)) else f
    except (TypeError, ValueError):
        return None


def _df_from_payload(dates, columns, data) -> pd.DataFrame:
    df = pd.DataFrame(data, index=pd.to_datetime(dates))
    df = df[columns]
    return df.where(df.notna(), other=np.nan)


# ---------------------------------------------------------------------------
# Request / Response models
# ---------------------------------------------------------------------------

class DataPayload(BaseModel):
    dates: List[str]
    columns: List[str]
    data: Dict[str, List[Optional[float]]]


class EWMARequest(BaseModel):
    dates: List[str]
    columns: List[str]
    data: Dict[str, List[Optional[float]]]
    lam: float = Field(default=0.94, ge=0.01, le=0.999, description="EWMA decay factor λ")
    annualize: bool = Field(default=False, description="Multiply σ by √252")
    min_periods: int = Field(default=1, ge=1, description="Seed window for σ²_0")


class GARCHFitRequest(BaseModel):
    dates: List[str]
    columns: List[str]
    data: Dict[str, List[Optional[float]]]
    column: str = Field(..., description="Which column to fit GARCH on")
    p: int = Field(default=1, ge=1, le=5)
    q: int = Field(default=1, ge=1, le=5)
    dist: Literal["normal", "t", "skewt", "ged"] = "normal"
    horizon: int = Field(default=10, ge=1, le=252, description="Forecast steps ahead")
    annualize: bool = Field(default=False)
    eval_window: int = Field(default=21, ge=5, description="Realized-vol proxy window for metrics")


# ---------------------------------------------------------------------------
# Endpoints
# ---------------------------------------------------------------------------

@router.post("/ewma")
def compute_ewma(req: EWMARequest):
    """
    Compute EWMA (RiskMetrics) conditional volatility for every column.

    Returns a DataPayload-shaped response with one σ series per input column.
    No NaN warm-up: all values are populated using a bootstrapped seed.
    """
    try:
        df = _df_from_payload(req.dates, req.columns, req.data)

        result: Dict[str, List[Optional[float]]] = {}
        for col in df.columns:
            sigma = ewma_vol(
                df[col],
                lam=req.lam,
                annualize=req.annualize,
                min_periods=req.min_periods,
            )
            result[col] = [_safe(v) for v in sigma.tolist()]

        dates_out = df.index.strftime("%Y-%m-%d").tolist()
        return {
            "dates": dates_out,
            "columns": req.columns,
            "data": result,
            "params": {"lam": req.lam, "annualize": req.annualize},
        }
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"{exc}\n\n{traceback.format_exc()}") from exc


@router.post("/garch/fit")
def garch_fit(req: GARCHFitRequest):
    """
    Fit GARCH(p, q) to a single column, return in-sample conditional vol,
    multi-step ahead forecast, fitted parameters, and evaluation metrics.
    """
    try:
        df = _df_from_payload(req.dates, req.columns, req.data)

        if req.column not in df.columns:
            raise HTTPException(
                status_code=422,
                detail=f"Column '{req.column}' not in data. Available: {list(df.columns)}",
            )

        series = df[req.column].dropna()
        gr = fit_garch(series, p=req.p, q=req.q, dist=req.dist)

        # In-sample conditional vol (reindex to full date range, NaN for dropped rows)
        cond_vol_full = gr.conditional_vol.reindex(df.index)
        cond_vol_out = [_safe(v) for v in cond_vol_full.tolist()]

        # Multi-step forecast
        fc = forecast_vol(gr, horizon=req.horizon, annualize=req.annualize)
        forecast_out = [_safe(v) for v in fc.tolist()]

        # Evaluation metrics
        metrics = eval_vol_forecast(
            gr.conditional_vol,
            series,
            realized_window=req.eval_window,
        )

        dates_out = df.index.strftime("%Y-%m-%d").tolist()
        return {
            "column": req.column,
            "dates": dates_out,
            "conditional_vol": cond_vol_out,
            "forecast": {
                "horizon": req.horizon,
                "values": forecast_out,
                "annualize": req.annualize,
            },
            "params": gr.params,
            "info_criteria": {
                "aic": _safe(gr.aic),
                "bic": _safe(gr.bic),
                "loglikelihood": _safe(gr.loglikelihood),
            },
            "metrics": {k: _safe(v) if isinstance(v, float) else v for k, v in metrics.items()},
        }
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"{exc}\n\n{traceback.format_exc()}") from exc
