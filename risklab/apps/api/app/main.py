from __future__ import annotations

import os
import sys

# Ensure risklab_core is importable
_current = os.path.dirname(os.path.abspath(__file__))
_core_src = os.path.join(_current, "..", "..", "..", "packages", "risklab_core", "src")
sys.path.insert(0, os.path.abspath(_core_src))

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.routers import market_data, factors, vol

app = FastAPI(
    title="RiskLab API",
    description="Market data, pipeline transforms, and risk factor computation",
    version="0.1.0",
)

# CORS — allow Next.js dev server and configurable prod origin
_allowed_origins = os.getenv(
    "CORS_ORIGINS",
    "http://localhost:3000,http://127.0.0.1:3000",
).split(",")

app.add_middleware(
    CORSMiddleware,
    allow_origins=[o.strip() for o in _allowed_origins],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(market_data.router, prefix="/api/v1")
app.include_router(factors.router, prefix="/api/v1")
app.include_router(vol.router, prefix="/api/v1")


@app.get("/health", tags=["health"])
def health() -> dict:
    return {"status": "ok", "version": "0.1.0"}
