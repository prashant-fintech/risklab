"""
Volatility Models: EWMA and GARCH(1,1)

Provides:
    ewma_vol          — RiskMetrics EWMA conditional volatility series
    fit_garch         — Fit GARCH(p,q) via arch library; returns GARCHResult
    forecast_vol      — Multi-step ahead vol forecast from a fitted GARCHResult
    eval_vol_forecast — MSE and QLIKE scores against a realized-vol proxy
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass, field
from typing import Optional

import numpy as np
import pandas as pd
from arch import arch_model
from arch.univariate.base import ARCHModelResult


# ---------------------------------------------------------------------------
# EWMA
# ---------------------------------------------------------------------------

def ewma_vol(
    returns: pd.Series,
    lam: float = 0.94,
    annualize: bool = False,
    min_periods: int = 1,
) -> pd.Series:
    """
    RiskMetrics EWMA (Exponentially Weighted Moving Average) volatility.

    Recursion:
        σ²_t = λ·σ²_{t-1} + (1 − λ)·r²_t

    The series is the *same length* as ``returns``.  The first estimate is
    bootstrapped from the unconditional variance of the first
    ``max(min_periods, 1)`` observations so no leading NaN is produced (unless
    the input itself starts with NaN).

    Args:
        returns:     Series of returns (daily or periodic).
        lam:         Decay factor λ ∈ (0, 1).  Default 0.94 (daily RiskMetrics).
        annualize:   If True, multiply σ by √252 to get annualised vol.
        min_periods: Number of initial observations used to seed σ²_0.
                     Must be ≥ 1.  Values before this index are still returned
                     (using the seed variance), not NaN.

    Returns:
        pd.Series of conditional volatility (σ, not σ²), same index as returns.

    Raises:
        ValueError: if lam not in (0, 1) or min_periods < 1.
    """
    if not 0 < lam < 1:
        raise ValueError(f"lam must be in (0, 1), got {lam}")
    if min_periods < 1:
        raise ValueError(f"min_periods must be >= 1, got {min_periods}")

    r = returns.to_numpy(dtype=float, na_value=np.nan)
    n = len(r)
    sigma2 = np.empty(n)

    # Seed: unconditional variance from first min_periods observations
    seed_window = min(min_periods, n)
    seed_returns = r[:seed_window]
    finite_seed = seed_returns[np.isfinite(seed_returns)]
    if len(finite_seed) == 0:
        var0 = 1e-8  # fallback for all-NaN seed
    else:
        var0 = float(np.mean(finite_seed ** 2)) or 1e-8

    sigma2[0] = var0

    for t in range(1, n):
        rt = r[t - 1]  # use lagged return so σ²_t is the *ex-ante* forecast
        rt2 = rt * rt if np.isfinite(rt) else sigma2[t - 1]
        sigma2[t] = lam * sigma2[t - 1] + (1.0 - lam) * rt2

    sigma = np.sqrt(sigma2)
    if annualize:
        sigma = sigma * np.sqrt(252)

    return pd.Series(sigma, index=returns.index, name=returns.name or "ewma_vol")


# ---------------------------------------------------------------------------
# GARCH
# ---------------------------------------------------------------------------

@dataclass
class GARCHResult:
    """Fitted GARCH model artefacts."""
    params: dict                       # {omega, alpha[1..p], beta[1..q]}
    conditional_vol: pd.Series         # in-sample σ_t (same length as returns)
    aic: float
    bic: float
    loglikelihood: float
    arch_result: ARCHModelResult = field(repr=False)  # full arch object
    _scale: float = field(default=100.0, repr=False)  # internal scaling factor


def fit_garch(
    returns: pd.Series,
    p: int = 1,
    q: int = 1,
    dist: str = "normal",
    scale: float = 100.0,
) -> GARCHResult:
    """
    Fit a GARCH(p, q) model to a return series.

    Internally scales returns by ``scale`` (default 100) because the arch
    library is numerically more stable with percentage-scale returns.

    Args:
        returns:  Series of returns (not scaled — function handles scaling).
        p:        ARCH lag order (number of lagged squared return terms).
        q:        GARCH lag order (number of lagged variance terms).
        dist:     Innovation distribution: "normal", "t", "skewt", "ged".
        scale:    Internal scaling factor for numerical stability.

    Returns:
        GARCHResult with params, conditional_vol, and information criteria.

    Raises:
        ValueError: if returns has fewer than 2*(p+q)+10 finite observations.
        RuntimeError: if the optimizer fails to converge.
    """
    finite = returns.dropna()
    min_obs = 2 * (p + q) + 10
    if len(finite) < min_obs:
        raise ValueError(
            f"GARCH({p},{q}) requires at least {min_obs} finite observations, "
            f"got {len(finite)}."
        )

    scaled = finite * scale

    am = arch_model(scaled, vol="GARCH", p=p, q=q, dist=dist, rescale=False)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        res = am.fit(disp="off", show_warning=False)

    # Extract and descale params (omega is in variance of scaled units)
    raw_params = res.params.to_dict()
    params: dict = {}
    if "omega" in raw_params:
        params["omega"] = raw_params["omega"] / (scale ** 2)
    for k in sorted(raw_params):
        if k.startswith("alpha") or k.startswith("beta"):
            params[k] = raw_params[k]

    # Conditional vol: descale from percentage space back to return space
    cond_vol_scaled = res.conditional_volatility  # σ in scaled space
    cond_vol = pd.Series(
        cond_vol_scaled.values / scale,
        index=finite.index,
        name=returns.name or "garch_vol",
    )

    if cond_vol.isna().all() or (cond_vol <= 0).all():
        raise RuntimeError("GARCH fit produced non-positive conditional volatility.")

    return GARCHResult(
        params=params,
        conditional_vol=cond_vol,
        aic=res.aic,
        bic=res.bic,
        loglikelihood=res.loglikelihood,
        arch_result=res,
        _scale=scale,
    )


def forecast_vol(
    garch_result: GARCHResult,
    horizon: int = 1,
    annualize: bool = False,
) -> pd.Series:
    """
    Produce out-of-sample volatility forecasts from a fitted GARCHResult.

    Args:
        garch_result: Output of ``fit_garch()``.
        horizon:      Number of steps ahead to forecast (≥ 1).
        annualize:    If True, multiply by √252 for annualised vol.

    Returns:
        pd.Series of length ``horizon`` with integer index [1 … horizon].
        Values are positive conditional volatility forecasts (not variance).

    Raises:
        ValueError: if horizon < 1.
    """
    if horizon < 1:
        raise ValueError(f"horizon must be >= 1, got {horizon}")

    res = garch_result.arch_result
    scale = garch_result._scale

    # arch forecasts variance in scaled-return space (returns * scale)²
    fc = res.forecast(horizon=horizon, reindex=False)
    var_scaled = fc.variance.iloc[-1].values  # shape (horizon,)

    # Descale: var_return = var_scaled / scale²
    sigma = np.sqrt(var_scaled) / scale
    if annualize:
        sigma = sigma * np.sqrt(252)

    return pd.Series(
        sigma,
        index=pd.RangeIndex(1, horizon + 1),
        name="garch_forecast",
    )


# ---------------------------------------------------------------------------
# Evaluation metrics
# ---------------------------------------------------------------------------

def mse_vol(forecast: pd.Series, realized: pd.Series) -> float:
    """
    Mean Squared Error between forecast volatility and a realized-vol proxy.

    MSE = mean( (σ̂_t − σ_t)² )

    Args:
        forecast: Predicted σ (not variance), aligned index with realized.
        realized: Realized vol proxy (e.g. rolling std of high-frequency returns).

    Returns:
        float MSE.  Returns NaN if no overlapping finite pairs exist.
    """
    df = pd.DataFrame({"f": forecast, "r": realized}).dropna()
    if df.empty:
        return float("nan")
    return float(np.mean((df["f"] - df["r"]) ** 2))


def qlike(forecast: pd.Series, realized: pd.Series) -> float:
    """
    QLIKE loss (quasi-likelihood loss for volatility models).

    QLIKE = mean( σ_t² / σ̂_t² − log(σ_t² / σ̂_t²) − 1 )

    Lower is better.  Penalises underprediction more than MSE.

    Args:
        forecast: Predicted σ (> 0).
        realized: Realized vol proxy (> 0).

    Returns:
        float QLIKE.  Returns NaN if no overlapping finite pairs exist.
    """
    df = pd.DataFrame({"f": forecast, "r": realized}).dropna()
    df = df[(df["f"] > 0) & (df["r"] > 0)]
    if df.empty:
        return float("nan")
    ratio = (df["r"] ** 2) / (df["f"] ** 2)
    return float(np.mean(ratio - np.log(ratio) - 1))


def eval_vol_forecast(
    forecast: pd.Series,
    returns: pd.Series,
    realized_window: int = 21,
) -> dict:
    """
    Evaluate a volatility forecast against a realized-vol proxy.

    The realized vol proxy is the rolling standard deviation of ``returns``
    over ``realized_window`` periods — a standard academic benchmark.

    Args:
        forecast:        Predicted σ series (same-frequency as returns).
        returns:         Return series used to build the realized proxy.
        realized_window: Window for rolling-std realized vol proxy.

    Returns:
        dict with keys:
            mse       — Mean Squared Error
            qlike     — QLIKE loss
            corr      — Pearson correlation between forecast and realized
            n_obs     — Number of overlapping observations used
    """
    realized = returns.rolling(realized_window, min_periods=realized_window // 2).std()
    aligned = pd.DataFrame({"forecast": forecast, "realized": realized}).dropna()

    if aligned.empty:
        return {"mse": float("nan"), "qlike": float("nan"), "corr": float("nan"), "n_obs": 0}

    mse_val = mse_vol(aligned["forecast"], aligned["realized"])
    qlike_val = qlike(aligned["forecast"], aligned["realized"])
    corr_val = float(aligned["forecast"].corr(aligned["realized"]))

    return {
        "mse": mse_val,
        "qlike": qlike_val,
        "corr": corr_val,
        "n_obs": len(aligned),
    }
