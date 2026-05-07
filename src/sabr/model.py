"""
SABR (Stochastic Alpha Beta Rho) model.

dF = α F^β dW₁
dα = ν α dW₂
ρ dt = dW₁ dW₂

Hagan, P.S., Kumar, D., Lesniewski, A.S., Woodward, D.E. (2002).
"Managing Smile Risk." Wilmott Magazine, pp. 84–108.
"""
from __future__ import annotations

import numpy as np
from dataclasses import dataclass
from typing import Optional, Union


@dataclass
class SABRParams:
    alpha: float  # Initial stochastic vol (σ_0)
    beta: float   # CEV exponent [0,1]: 0=normal, 1=log-normal
    rho: float    # Spot-vol correlation [-1,1]
    nu: float     # Vol of vol

    def __post_init__(self):
        if not (0 <= self.beta <= 1):
            raise ValueError(f"beta must be in [0,1], got {self.beta}")
        if not (-1 < self.rho < 1):
            raise ValueError(f"|rho| must be < 1, got {self.rho}")
        if self.nu <= 0:
            raise ValueError(f"nu must be > 0, got {self.nu}")
        if self.alpha <= 0:
            raise ValueError(f"alpha must be > 0, got {self.alpha}")

    def to_array(self) -> np.ndarray:
        return np.array([self.alpha, self.rho, self.nu])

    @classmethod
    def from_array(cls, x: np.ndarray, beta: float) -> "SABRParams":
        return cls(alpha=abs(x[0]), beta=beta, rho=np.clip(x[1], -0.999, 0.999),
                   nu=abs(x[2]))


class SABRModel:
    """
    SABR model with Hagan (2002) approximation formula.

    For FX options: typically β = 0 (normal SABR) or β = 0.5
    For equity:     typically β = 1 (log-normal SABR)
    For rates:      typically β = 0.5 (square-root SABR)
    """

    def __init__(self, beta: float = 0.5):
        self.beta = beta
        self.params_: Optional[SABRParams] = None

    def implied_vol(self, F: Union[float, np.ndarray],
                    K: Union[float, np.ndarray],
                    T: float,
                    params: Optional[SABRParams] = None) -> np.ndarray:
        """
        SABR implied volatility via Hagan (2002) approximation.

        Args:
            F: Forward price
            K: Strike (scalar or array)
            T: Time to expiry (years)
            params: SABR parameters (uses fitted params if None)

        Returns:
            Black-Scholes implied volatility σ_imp (annualized)
        """
        p = params or self.params_
        if p is None:
            raise RuntimeError("SABR not calibrated. Call fit() first.")

        F = np.asarray(F, dtype=float)
        K = np.asarray(K, dtype=float)

        return np.vectorize(self._hagan)(F, K, T, p.alpha, p.beta, p.rho, p.nu)

    @staticmethod
    def _hagan(F: float, K: float, T: float,
               alpha: float, beta: float, rho: float, nu: float) -> float:
        """Hagan (2002) SABR approximation formula."""
        if T <= 0:
            return alpha / (F ** (1 - beta))

        if abs(F - K) < 1e-10:
            # ATM formula (l'Hôpital limit)
            FK_b = F ** beta
            A = alpha / (FK_b * (1 + (1-beta)**2/24 * np.log(F/K)**2
                                   + (1-beta)**4/1920 * np.log(F/K)**4))
            B1 = (1-beta)**2 * alpha**2 / (24 * F**(2*(1-beta)))
            B2 = rho * beta * nu * alpha / (4 * FK_b)
            B3 = (2 - 3*rho**2) * nu**2 / 24
            return A * (1 + (B1 + B2 + B3) * T)

        log_FK = np.log(F / K)
        FK_mid = (F * K) ** (0.5 * (1 - beta))
        z = nu / alpha * FK_mid * log_FK

        # χ(z)
        sqrt_term = np.sqrt(1 - 2*rho*z + z**2)
        chi = np.log((sqrt_term + z - rho) / (1 - rho))

        x_z = z / chi if abs(chi) > 1e-10 else 1.0

        log2 = log_FK**2
        A_num = alpha
        A_den = FK_mid * (1 + (1-beta)**2/24 * log2
                            + (1-beta)**4/1920 * log2**2)

        B1 = (1-beta)**2 * alpha**2 / (24 * (F*K)**(1-beta))
        B2 = rho * beta * nu * alpha / (4 * FK_mid)
        B3 = (2 - 3*rho**2) * nu**2 / 24

        return (A_num / A_den) * x_z * (1 + (B1 + B2 + B3) * T)

    def fit(self, F: float, T: float,
            strikes: np.ndarray, market_vols: np.ndarray,
            weights: Optional[np.ndarray] = None,
            beta: Optional[float] = None) -> SABRParams:
        """
        Calibrate SABR parameters (α, ρ, ν) to market implied vols.
        β is fixed (by market convention or passed in).

        Args:
            F:           Forward price
            T:           Time to expiry (years)
            strikes:     Market strikes
            market_vols: Market implied vols (annualized)
            weights:     Optional bid-ask weights
            beta:        CEV exponent (uses self.beta if None)

        Returns:
            Calibrated SABRParams
        """
        from scipy.optimize import minimize

        beta = beta or self.beta
        K = np.asarray(strikes, dtype=float)
        iv_mkt = np.asarray(market_vols, dtype=float)
        if weights is None:
            weights = np.ones_like(K)

        # Find ATM for initial alpha guess
        atm_idx = np.argmin(np.abs(K - F))
        atm_vol = iv_mkt[atm_idx]

        def objective(x):
            try:
                p = SABRParams.from_array(x, beta)
                iv_fit = np.array([self._hagan(F, k, T, p.alpha, p.beta, p.rho, p.nu)
                                   for k in K])
                return float(np.sum(weights * (iv_fit - iv_mkt)**2))
            except Exception:
                return 1e12

        # Grid search for robust initialization
        best_x0 = None
        best_err = 1e18
        for rho_t in [-0.6, -0.4, -0.2, 0.0, 0.2]:
            for nu_t in [0.2, 0.5, 0.8, 1.2]:
                alpha_t = atm_vol * F**(1-beta)
                err = objective(np.array([alpha_t, rho_t, nu_t]))
                if err < best_err:
                    best_err = err
                    best_x0 = np.array([alpha_t, rho_t, nu_t])

        bounds = [(1e-6, 5.0), (-0.999, 0.999), (1e-6, 5.0)]
        result = minimize(objective, best_x0, method="L-BFGS-B", bounds=bounds,
                          options={"ftol": 1e-12, "maxiter": 5000})

        self.params_ = SABRParams.from_array(result.x, beta)
        self.calibration_rmse_ = float(np.sqrt(result.fun / len(K)))
        return self.params_

    def __repr__(self) -> str:
        if self.params_ is None:
            return f"SABRModel(β={self.beta}, uncalibrated)"
        p = self.params_
        return (f"SABRModel(α={p.alpha:.4f}, β={p.beta:.2f}, "
                f"ρ={p.rho:.4f}, ν={p.nu:.4f})")
