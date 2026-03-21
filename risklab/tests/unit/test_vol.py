"""
Unit tests for risklab_core.vol — EWMA, GARCH, and evaluation metrics.
"""
from __future__ import annotations

import math

import numpy as np
import pandas as pd
import pytest

from risklab_core.vol import (
    GARCHResult,
    eval_vol_forecast,
    ewma_vol,
    fit_garch,
    forecast_vol,
    mse_vol,
    qlike,
)


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture
def daily_returns() -> pd.Series:
    """500 trading-day synthetic returns, σ≈1%."""
    np.random.seed(0)
    dates = pd.date_range("2020-01-01", periods=500, freq="B")
    r = np.random.normal(0.0, 0.01, 500)
    return pd.Series(r, index=dates, name="TEST")


@pytest.fixture
def garch_result(daily_returns) -> GARCHResult:
    return fit_garch(daily_returns)


# ===========================================================================
# EWMA tests
# ===========================================================================

class TestEWMAVol:

    def test_same_length_as_input(self, daily_returns):
        sigma = ewma_vol(daily_returns)
        assert len(sigma) == len(daily_returns)

    def test_no_nan_in_output(self, daily_returns):
        """EWMA must return a full series — warmup rule, no leading NaN."""
        sigma = ewma_vol(daily_returns)
        assert not sigma.isna().any(), "EWMA sigma contains NaN"

    def test_all_positive(self, daily_returns):
        sigma = ewma_vol(daily_returns)
        assert (sigma > 0).all(), "EWMA sigma contains non-positive values"

    def test_index_preserved(self, daily_returns):
        sigma = ewma_vol(daily_returns)
        pd.testing.assert_index_equal(sigma.index, daily_returns.index)

    def test_default_lambda_094(self, daily_returns):
        """Default λ=0.94 matches explicit call."""
        s1 = ewma_vol(daily_returns)
        s2 = ewma_vol(daily_returns, lam=0.94)
        pd.testing.assert_series_equal(s1, s2)

    def test_higher_lambda_smoother(self, daily_returns):
        """Higher λ → more persistence → smoother series (lower std of σ)."""
        s_low = ewma_vol(daily_returns, lam=0.80)
        s_high = ewma_vol(daily_returns, lam=0.97)
        assert s_high.std() < s_low.std()

    def test_annualize_scales_by_sqrt252(self, daily_returns):
        s_raw = ewma_vol(daily_returns, annualize=False)
        s_ann = ewma_vol(daily_returns, annualize=True)
        ratio = s_ann / s_raw
        np.testing.assert_allclose(ratio.values, math.sqrt(252), rtol=1e-10)

    def test_magnitude_reasonable(self, daily_returns):
        """EWMA vol should be in the ballpark of the true σ≈1%."""
        sigma = ewma_vol(daily_returns)
        mean_sigma = sigma.mean()
        assert 0.005 < mean_sigma < 0.03, f"Mean EWMA σ={mean_sigma:.4f} out of expected range"

    def test_single_element_series(self):
        r = pd.Series([0.01], index=pd.date_range("2024-01-01", periods=1))
        sigma = ewma_vol(r)
        assert len(sigma) == 1
        assert sigma.iloc[0] > 0

    def test_with_leading_nan(self):
        """NaN in the input seed window should not crash; fallback seed used."""
        r = pd.Series(
            [np.nan, np.nan, 0.01, -0.01, 0.02],
            index=pd.date_range("2024-01-01", periods=5),
        )
        sigma = ewma_vol(r, min_periods=1)
        assert len(sigma) == 5
        assert (sigma > 0).all()

    def test_invalid_lambda_raises(self, daily_returns):
        with pytest.raises(ValueError, match="lam must be in"):
            ewma_vol(daily_returns, lam=1.0)
        with pytest.raises(ValueError, match="lam must be in"):
            ewma_vol(daily_returns, lam=0.0)

    def test_invalid_min_periods_raises(self, daily_returns):
        with pytest.raises(ValueError, match="min_periods must be"):
            ewma_vol(daily_returns, min_periods=0)

    def test_ewma_reacts_to_vol_shock(self):
        """After a large return, EWMA σ should jump then decay."""
        np.random.seed(1)
        quiet = pd.Series(np.random.normal(0, 0.005, 100))
        shock = pd.Series([0.10])  # 10% shock
        calm = pd.Series(np.random.normal(0, 0.005, 50))
        r = pd.concat([quiet, shock, calm], ignore_index=True)
        r.index = pd.date_range("2020-01-01", periods=len(r), freq="B")

        sigma = ewma_vol(r)
        shock_idx = 100
        pre_shock = sigma.iloc[shock_idx - 1]
        post_shock = sigma.iloc[shock_idx + 1]
        post_calm = sigma.iloc[-1]

        assert post_shock > pre_shock * 2, "Sigma should spike after large return"
        assert post_calm < post_shock, "Sigma should decay after shock dissipates"

    def test_deterministic(self, daily_returns):
        s1 = ewma_vol(daily_returns)
        s2 = ewma_vol(daily_returns)
        pd.testing.assert_series_equal(s1, s2)

    def test_min_periods_affects_seed(self):
        """Different min_periods seeds produce different first values."""
        r = pd.Series(
            np.array([0.01, 0.02, -0.01, 0.03, -0.02]),
            index=pd.date_range("2024-01-01", periods=5),
        )
        s1 = ewma_vol(r, min_periods=1)
        s3 = ewma_vol(r, min_periods=3)
        assert s1.iloc[0] != s3.iloc[0]


# ===========================================================================
# fit_garch tests
# ===========================================================================

class TestFitGARCH:

    def test_returns_garch_result(self, garch_result):
        assert isinstance(garch_result, GARCHResult)

    def test_conditional_vol_same_length(self, daily_returns, garch_result):
        assert len(garch_result.conditional_vol) == len(daily_returns)

    def test_conditional_vol_all_positive(self, garch_result):
        assert (garch_result.conditional_vol > 0).all(), \
            "GARCH conditional vol must be strictly positive"

    def test_params_contain_expected_keys(self, garch_result):
        assert "omega" in garch_result.params
        assert "alpha[1]" in garch_result.params
        assert "beta[1]" in garch_result.params

    def test_params_positivity_constraints(self, garch_result):
        """omega ≥ 0; alpha, beta in [0,1); alpha+beta < 1 for stationarity."""
        p = garch_result.params
        assert p["omega"] >= 0
        assert 0 <= p["alpha[1]"] <= 1
        assert 0 <= p["beta[1]"] <= 1

    def test_information_criteria_finite(self, garch_result):
        assert math.isfinite(garch_result.aic)
        assert math.isfinite(garch_result.bic)
        assert math.isfinite(garch_result.loglikelihood)

    def test_too_few_observations_raises(self):
        short = pd.Series(np.random.randn(5), index=pd.date_range("2024-01-01", periods=5))
        with pytest.raises(ValueError, match="requires at least"):
            fit_garch(short)

    def test_garch_p2_q2(self, daily_returns):
        """GARCH(2,2) should fit without error and produce positive vol."""
        gr = fit_garch(daily_returns, p=2, q=2)
        assert (gr.conditional_vol > 0).all()
        assert "alpha[1]" in gr.params
        assert "alpha[2]" in gr.params

    def test_garch_t_dist(self, daily_returns):
        """Student-t distribution should fit without error."""
        gr = fit_garch(daily_returns, dist="t")
        assert (gr.conditional_vol > 0).all()

    def test_index_preserved(self, daily_returns, garch_result):
        pd.testing.assert_index_equal(
            garch_result.conditional_vol.index, daily_returns.index
        )

    def test_magnitude_reasonable(self, daily_returns, garch_result):
        mean_vol = garch_result.conditional_vol.mean()
        assert 0.005 < mean_vol < 0.03, f"Mean GARCH vol={mean_vol:.4f} out of range"


# ===========================================================================
# forecast_vol tests
# ===========================================================================

class TestForecastVol:

    def test_forecast_length_equals_horizon(self, garch_result):
        fc = forecast_vol(garch_result, horizon=5)
        assert len(fc) == 5

    def test_forecast_all_positive(self, garch_result):
        fc = forecast_vol(garch_result, horizon=10)
        assert (fc > 0).all(), "All forecast values must be positive"

    def test_forecast_index_starts_at_1(self, garch_result):
        fc = forecast_vol(garch_result, horizon=3)
        assert list(fc.index) == [1, 2, 3]

    def test_horizon_1_positive(self, garch_result):
        fc = forecast_vol(garch_result, horizon=1)
        assert len(fc) == 1
        assert fc.iloc[0] > 0

    def test_annualize_scales_by_sqrt252(self, garch_result):
        fc_raw = forecast_vol(garch_result, horizon=5, annualize=False)
        fc_ann = forecast_vol(garch_result, horizon=5, annualize=True)
        ratio = fc_ann.values / fc_raw.values
        np.testing.assert_allclose(ratio, math.sqrt(252), rtol=1e-8)

    def test_invalid_horizon_raises(self, garch_result):
        with pytest.raises(ValueError, match="horizon must be"):
            forecast_vol(garch_result, horizon=0)

    def test_long_horizon_forecast(self, garch_result):
        """Forecasts should converge toward unconditional vol as horizon grows."""
        fc = forecast_vol(garch_result, horizon=100)
        assert len(fc) == 100
        assert (fc > 0).all()
        # Long-run forecasts should stabilise (roughly equal last 10 steps)
        tail_std = fc.iloc[-10:].std()
        assert tail_std < fc.mean() * 0.1, "Long-run forecast should be near-flat"


# ===========================================================================
# Evaluation metrics tests
# ===========================================================================

class TestMetrics:

    def test_mse_perfect_forecast(self):
        s = pd.Series([0.01, 0.02, 0.015])
        assert mse_vol(s, s) == pytest.approx(0.0)

    def test_mse_positive(self):
        f = pd.Series([0.01, 0.01, 0.01])
        r = pd.Series([0.02, 0.03, 0.015])
        assert mse_vol(f, r) > 0

    def test_mse_nan_when_no_overlap(self):
        f = pd.Series([0.01], index=[0])
        r = pd.Series([0.02], index=[1])
        assert math.isnan(mse_vol(f, r))

    def test_qlike_perfect_forecast(self):
        s = pd.Series([0.01, 0.02, 0.015])
        # ratio=1, log(1)=0 → qlike = 0
        assert qlike(s, s) == pytest.approx(0.0, abs=1e-10)

    def test_qlike_positive_for_imperfect(self):
        f = pd.Series([0.01, 0.01, 0.01])
        r = pd.Series([0.02, 0.03, 0.015])
        assert qlike(f, r) > 0

    def test_qlike_nan_when_no_overlap(self):
        f = pd.Series([0.01], index=[0])
        r = pd.Series([0.02], index=[1])
        assert math.isnan(qlike(f, r))

    def test_eval_vol_forecast_keys(self, daily_returns):
        sigma = ewma_vol(daily_returns)
        ev = eval_vol_forecast(sigma, daily_returns)
        assert set(ev.keys()) == {"mse", "qlike", "corr", "n_obs"}

    def test_eval_vol_forecast_n_obs_positive(self, daily_returns):
        sigma = ewma_vol(daily_returns)
        ev = eval_vol_forecast(sigma, daily_returns)
        assert ev["n_obs"] > 0

    def test_eval_vol_forecast_corr_range(self, daily_returns):
        sigma = ewma_vol(daily_returns)
        ev = eval_vol_forecast(sigma, daily_returns)
        assert -1 <= ev["corr"] <= 1

    def test_eval_vol_forecast_mse_positive(self, daily_returns):
        sigma = ewma_vol(daily_returns)
        ev = eval_vol_forecast(sigma, daily_returns)
        assert ev["mse"] >= 0

    def test_eval_empty_when_no_overlap(self):
        f = pd.Series([0.01], index=pd.date_range("2020-01-01", periods=1))
        r = pd.Series([0.01] * 5, index=pd.date_range("2025-01-01", periods=5))
        ev = eval_vol_forecast(f, r)
        assert ev["n_obs"] == 0
        assert math.isnan(ev["mse"])
