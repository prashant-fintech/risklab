from __future__ import annotations

import math
import traceback
from typing import Dict, List, Literal, Optional

import numpy as np
import pandas as pd
from fastapi import APIRouter, HTTPException
from pydantic import BaseModel

from risklab_core.factors import compute_factors
from risklab_core.contracts.factors import FactorConfig, FactorSpec

router = APIRouter(prefix="/factors", tags=["factors"])


# ---------- Models ----------

class FactorSpecRequest(BaseModel):
    name: str
    kind: Literal["rolling_mean", "rolling_vol", "rolling_corr", "drawdown"]
    window: Optional[int] = None
    benchmark: Optional[str] = None
    min_periods: Optional[int] = None


class ComputeFactorsRequest(BaseModel):
    dates: List[str]
    columns: List[str]
    data: Dict[str, List[Optional[float]]]
    factors: List[FactorSpecRequest]


# ---------- Helpers ----------

def _safe_value(v) -> Optional[float]:
    """Convert NaN/Inf to None so FastAPI can JSON-encode the response."""
    if v is None:
        return None
    try:
        f = float(v)
        return None if (math.isnan(f) or math.isinf(f)) else f
    except (TypeError, ValueError):
        return None


# ---------- Endpoint ----------

@router.post("/compute")
def compute(req: ComputeFactorsRequest):
    """Compute risk factors from a returns DataFrame."""
    try:
        df = pd.DataFrame(req.data, index=pd.to_datetime(req.dates))
        df = df[req.columns]
        # Replace None (sent as null from JS) with NaN so pandas handles it
        df = df.where(df.notna(), other=np.nan)

        specs = [
            FactorSpec(
                name=s.name,
                kind=s.kind,
                window=s.window,
                benchmark=s.benchmark,
                min_periods=s.min_periods,
            )
            for s in req.factors
        ]

        # Validate benchmarks exist in data
        for s in specs:
            if s.kind == "rolling_corr" and s.benchmark and s.benchmark not in df.columns:
                raise ValueError(
                    f"Benchmark '{s.benchmark}' not found in data columns: {list(df.columns)}"
                )

        config = FactorConfig(factors=specs)
        df_factors = compute_factors(df, config)

        if df_factors.empty:
            raise ValueError("Factor computation returned empty DataFrame. Check window sizes vs data length.")

        # JSON-safe index
        df_factors.index = df_factors.index.strftime("%Y-%m-%d")

        # Completeness: count finite (non-NaN, non-Inf) values
        total = df_factors.size
        finite_mask = df_factors.apply(lambda col: col.apply(lambda v: _safe_value(v) is not None if v is not None else False))
        completeness = round(finite_mask.sum().sum() / total * 100, 1) if total > 0 else 0.0

        return {
            "dates": df_factors.index.tolist(),
            "columns": df_factors.columns.tolist(),
            "data": {
                col: [_safe_value(v) for v in df_factors[col].tolist()]
                for col in df_factors.columns
            },
            "stats": {
                "total_factors": df_factors.shape[1],
                "time_series_length": df_factors.shape[0],
                "completeness_pct": completeness,
            },
        }
    except HTTPException:
        raise
    except Exception as exc:
        tb = traceback.format_exc()
        raise HTTPException(status_code=500, detail=f"{exc}\n\n{tb}") from exc
