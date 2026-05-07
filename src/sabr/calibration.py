"""Multi-expiry SABR surface calibration pipeline."""
from __future__ import annotations

import numpy as np
import pandas as pd
from typing import List, Optional
from .model import SABRModel, SABRParams


def calibrate_sabr_surface(expiries: List[float],
                             forwards: List[float],
                             strikes_list: List[np.ndarray],
                             market_vols_list: List[np.ndarray],
                             beta: float = 0.5,
                             weights_list: Optional[List[np.ndarray]] = None
                             ) -> tuple[List[SABRModel], pd.DataFrame]:
    """
    Calibrate SABR to full implied vol surface (multiple expiries).

    Args:
        expiries:       List of expiry times (years)
        forwards:       List of forward prices per expiry
        strikes_list:   List of strike arrays per expiry
        market_vols_list: List of market IV arrays per expiry
        beta:           CEV exponent (fixed across surface)
        weights_list:   Optional list of weight arrays

    Returns:
        (models, summary_df): List of calibrated SABRModel per expiry + summary
    """
    models = []
    rows = []

    for i, (T, F, K, iv_mkt) in enumerate(zip(expiries, forwards, strikes_list, market_vols_list)):
        w = weights_list[i] if weights_list else None
        model = SABRModel(beta=beta)
        try:
            params = model.fit(F, T, K, iv_mkt, weights=w)
            iv_fit = model.implied_vol(F, K, T)
            rmse  = float(np.sqrt(np.mean((iv_fit - iv_mkt)**2)))
            max_e = float(np.max(np.abs(iv_fit - iv_mkt)))
            rows.append({
                "expiry": T,
                "forward": F,
                "alpha": params.alpha,
                "beta": params.beta,
                "rho": params.rho,
                "nu": params.nu,
                "rmse_vols": rmse,
                "max_error": max_e,
                "converged": True,
            })
        except Exception as e:
            rows.append({"expiry": T, "converged": False, "error": str(e)})
        models.append(model)

    summary = pd.DataFrame(rows)
    return models, summary


def generate_fx_surface(n_expiries: int = 7, n_strikes: int = 13,
                         seed: int = 42) -> tuple:
    """
    Generate realistic FX (EUR/USD style) synthetic implied vol surface.
    Typical FX features: negative rho, moderate vol, smile shape.
    """
    np.random.seed(seed)
    expiries = np.array([7/365, 1/12, 3/12, 6/12, 1.0, 1.5, 2.0])[:n_expiries]
    S0 = 1.08  # EUR/USD spot
    r_eur = 0.03
    r_usd = 0.05

    true_params = [
        SABRParams(alpha=0.08, beta=0.5, rho=-0.25, nu=0.35),
        SABRParams(alpha=0.10, beta=0.5, rho=-0.28, nu=0.38),
        SABRParams(alpha=0.12, beta=0.5, rho=-0.30, nu=0.40),
        SABRParams(alpha=0.13, beta=0.5, rho=-0.32, nu=0.42),
        SABRParams(alpha=0.14, beta=0.5, rho=-0.33, nu=0.44),
        SABRParams(alpha=0.14, beta=0.5, rho=-0.34, nu=0.45),
        SABRParams(alpha=0.15, beta=0.5, rho=-0.35, nu=0.46),
    ][:n_expiries]

    forwards, strikes_list, vols_list = [], [], []
    model = SABRModel(beta=0.5)

    for i, T in enumerate(expiries):
        F = S0 * np.exp((r_usd - r_eur) * T)
        forwards.append(F)
        k_range = np.linspace(-0.3, 0.3, n_strikes)
        K = F * np.exp(k_range)
        iv = model.implied_vol(F, K, T, true_params[i])
        # Add market noise
        iv_noisy = iv + np.random.normal(0, 0.0005, len(K))
        strikes_list.append(K)
        vols_list.append(np.clip(iv_noisy, 0.001, None))

    return expiries, forwards, strikes_list, vols_list
