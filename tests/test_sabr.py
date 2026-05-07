"""Tests for SABR model calibration."""
import numpy as np
import pytest
from sabr import SABRModel, SABRParams


class TestSABRModel:
    def test_atm_vol_positive(self):
        model = SABRModel(beta=0.5)
        p = SABRParams(0.3, 0.5, -0.3, 0.4)
        iv = model.implied_vol(100.0, 100.0, 1.0, p)
        assert float(iv) > 0

    def test_smile_shape(self):
        """Negative rho → OTM put vol > OTM call vol."""
        model = SABRModel(beta=0.5)
        p = SABRParams(0.3, 0.5, -0.5, 0.5)
        iv_put  = float(model.implied_vol(100, 90,  1.0, p))
        iv_call = float(model.implied_vol(100, 110, 1.0, p))
        assert iv_put > iv_call

    def test_calibration_accuracy(self):
        true_p = SABRParams(0.3, 0.5, -0.4, 0.6)
        model = SABRModel(beta=0.5)
        F, T = 100.0, 1.0
        K = np.array([80, 85, 90, 95, 100, 105, 110, 115, 120], dtype=float)
        iv_true = model.implied_vol(F, K, T, true_p)

        model.fit(F, T, K, iv_true)
        iv_fit = model.implied_vol(F, K, T)
        rmse = np.sqrt(np.mean((iv_fit - iv_true)**2))
        assert rmse < 0.002  # < 0.2 vol points

    def test_bad_params_raises(self):
        with pytest.raises(ValueError):
            SABRParams(0.3, 1.5, -0.3, 0.4)  # beta > 1

    def test_vectorized_output(self):
        model = SABRModel()
        p = SABRParams(0.3, 0.5, -0.3, 0.4)
        K = np.linspace(80, 120, 20)
        iv = model.implied_vol(100.0, K, 1.0, p)
        assert iv.shape == K.shape
        assert np.all(iv > 0)


class TestVannaVolga:
    def test_vv_price_positive(self):
        from sabr import VannaVolga
        from sabr.vanna_volga import FXSmileQuote
        vv = VannaVolga()
        quote = FXSmileQuote(
            atm_vol=0.08, rr25=-0.005, bf25=0.001,
            S=1.08, T=0.5, r_dom=0.05, r_for=0.03
        )
        vv.calibrate(quote)
        K = np.linspace(1.0, 1.2, 10)
        prices = vv.price(K, call=True)
        assert np.all(prices >= 0)

    def test_vv_atm_close_to_bs(self):
        from sabr import VannaVolga
        from sabr.vanna_volga import FXSmileQuote, bs_price
        vv = VannaVolga()
        # Zero skew/butterfly → VV = BS
        quote = FXSmileQuote(
            atm_vol=0.10, rr25=0.0, bf25=0.0,
            S=1.0, T=1.0, r_dom=0.05, r_for=0.02
        )
        vv.calibrate(quote)
        K_atm = np.array([vv.K_atm])
        vv_price = vv.price(K_atm, call=True)[0]
        bs = bs_price(1.0, vv.K_atm, 1.0, 0.05, 0.02, 0.10, call=True)
        assert abs(vv_price - bs) < 0.01
