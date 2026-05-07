"""Smile extrapolation and diagnostics."""
from __future__ import annotations

import numpy as np
from typing import Callable, Optional
from .model import SABRModel, SABRParams


def smile_extrapolation(model: SABRModel, F: float, T: float,
                          k_range: Optional[np.ndarray] = None) -> tuple[np.ndarray, np.ndarray]:
    """
    Extrapolate smile beyond market quotes.

    Uses flat extrapolation for extreme strikes to avoid SABR blow-up.
    """
    if k_range is None:
        k_range = np.linspace(-2.0, 2.0, 500)

    K = F * np.exp(k_range)
    iv = model.implied_vol(F, K, T)

    # Flatten extreme wings
    tail_lo, tail_hi = np.percentile(k_range, [5, 95])
    iv_lo = model.implied_vol(F, np.array([F * np.exp(tail_lo)]), T)[0]
    iv_hi = model.implied_vol(F, np.array([F * np.exp(tail_hi)]), T)[0]

    iv = np.where(k_range < tail_lo, iv_lo, iv)
    iv = np.where(k_range > tail_hi, iv_hi, iv)

    return K, iv


def calibration_report(model: SABRModel, F: float, T: float,
                         K: np.ndarray, iv_market: np.ndarray) -> dict:
    """Compute calibration error statistics."""
    iv_fit = model.implied_vol(F, K, T)
    errors = (iv_fit - iv_market) * 100  # In vol points

    return {
        "rmse_vol_pts": float(np.sqrt(np.mean(errors**2))),
        "max_abs_error": float(np.max(np.abs(errors))),
        "mean_error": float(np.mean(errors)),
        "params": model.params_,
    }
