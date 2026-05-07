"""
Vanna-Volga pricing method for FX options.

Standard market approach for pricing first-generation exotics using:
    price_VV = price_BS + x₁(K)*cost₁ + x₂(K)*cost₂ + x₃(K)*cost₃

Three replicating instruments: 25Δ put, ATM, 25Δ call.

Reference:
    Castagna, A. & Mercurio, F. (2007). "The vanna-volga method for
    implied volatilities." Risk Magazine, 106-111.
"""
from __future__ import annotations

import numpy as np
from scipy.stats import norm
from scipy.optimize import brentq
from typing import Optional
from dataclasses import dataclass


def bs_price(S, K, T, r, q, sigma, call=True):
    """Black-Scholes price."""
    if T <= 0:
        return max(S - K, 0) if call else max(K - S, 0)
    sqrtT = np.sqrt(T)
    d1 = (np.log(S/K) + (r - q + 0.5*sigma**2)*T) / (sigma*sqrtT)
    d2 = d1 - sigma*sqrtT
    if call:
        return S*np.exp(-q*T)*norm.cdf(d1) - K*np.exp(-r*T)*norm.cdf(d2)
    return K*np.exp(-r*T)*norm.cdf(-d2) - S*np.exp(-q*T)*norm.cdf(-d1)

def bs_vega(S, K, T, r, q, sigma):
    sqrtT = np.sqrt(T)
    d1 = (np.log(S/K) + (r - q + 0.5*sigma**2)*T) / (sigma*sqrtT)
    return S * np.exp(-q*T) * norm.pdf(d1) * sqrtT

def bs_vanna(S, K, T, r, q, sigma):
    sqrtT = np.sqrt(T)
    d1 = (np.log(S/K) + (r - q + 0.5*sigma**2)*T) / (sigma*sqrtT)
    d2 = d1 - sigma*sqrtT
    return -np.exp(-q*T) * norm.pdf(d1) * d2 / sigma

def bs_volga(S, K, T, r, q, sigma):
    sqrtT = np.sqrt(T)
    d1 = (np.log(S/K) + (r - q + 0.5*sigma**2)*T) / (sigma*sqrtT)
    d2 = d1 - sigma*sqrtT
    return S * np.exp(-q*T) * norm.pdf(d1) * sqrtT * d1 * d2 / sigma


@dataclass
class FXSmileQuote:
    """FX smile quoted in delta space (market convention)."""
    atm_vol:       float   # ATM straddle vol
    rr25:          float   # 25Δ risk reversal = σ(25Δcall) - σ(25Δput)
    bf25:          float   # 25Δ butterfly = (σ(25Δcall) + σ(25Δput))/2 - ATM
    S:             float   # Spot
    T:             float   # Time to expiry (years)
    r_dom:         float   # Domestic risk-free rate
    r_for:         float   # Foreign risk-free rate (= div yield)


class VannaVolga:
    """
    Vanna-Volga method for FX options.

    Calibrated to 3 market quotes: 25Δ put, ATM, 25Δ call.
    Applies VV correction to price exotic options consistently
    with the market smile.
    """

    def __init__(self):
        self.S = self.T = self.r = self.q = None
        self.K_put = self.K_atm = self.K_call = None
        self.vol_put = self.vol_atm = self.vol_call = None

    def calibrate(self, quote: FXSmileQuote):
        """Set up from FX market quotes (delta-space convention)."""
        self.S = quote.S
        self.T = quote.T
        self.r = quote.r_dom
        self.q = quote.r_for

        # Reconstruct individual vols
        self.vol_atm  = quote.atm_vol
        self.vol_put  = quote.atm_vol - 0.5 * quote.rr25 + quote.bf25
        self.vol_call = quote.atm_vol + 0.5 * quote.rr25 + quote.bf25

        # Reconstruct strikes from deltas
        def delta_to_K(delta, vol, call=True):
            """Solve for K such that BS delta = target delta."""
            sign = 1 if call else -1
            d1 = norm.ppf(sign * delta * np.exp(self.q * self.T))
            return self.S * np.exp(-d1 * vol * np.sqrt(self.T)
                                   + (self.r - self.q + 0.5*vol**2)*self.T)

        self.K_atm  = self.S * np.exp((self.r - self.q + 0.5*self.vol_atm**2) * self.T)
        self.K_put  = delta_to_K(0.25, self.vol_put,  call=False)
        self.K_call = delta_to_K(0.25, self.vol_call, call=True)

    def price(self, K: np.ndarray, call: bool = True) -> np.ndarray:
        """
        VV-adjusted price for vanilla options at strike K.

        Args:
            K:    Strikes (array)
            call: True for call, False for put

        Returns:
            VV-adjusted prices
        """
        K = np.asarray(K, dtype=float)
        S, T, r, q = self.S, self.T, self.r, self.q

        # Market-to-BS cost at the three pillars
        def market_cost(K_pillar, vol_market, vol_atm):
            bs_mkt = bs_price(S, K_pillar, T, r, q, vol_market, call)
            bs_atm = bs_price(S, K_pillar, T, r, q, vol_atm, call)
            return bs_mkt - bs_atm

        cost1 = market_cost(self.K_put,  self.vol_put,  self.vol_atm)
        cost2 = market_cost(self.K_atm,  self.vol_atm,  self.vol_atm)  # = 0
        cost3 = market_cost(self.K_call, self.vol_call, self.vol_atm)

        costs = np.array([cost1, cost2, cost3])

        prices = np.zeros_like(K)
        for i, k in enumerate(K):
            # VV weights from vega/vanna/volga decomposition
            vega_k  = bs_vega (S, k, T, r, q, self.vol_atm)
            vanna_k = bs_vanna(S, k, T, r, q, self.vol_atm)
            volga_k = bs_volga(S, k, T, r, q, self.vol_atm)

            # Pillar second-order sensitivities
            vega1  = bs_vega (S, self.K_put,  T, r, q, self.vol_atm)
            vega3  = bs_vega (S, self.K_call, T, r, q, self.vol_atm)
            vanna1 = bs_vanna(S, self.K_put,  T, r, q, self.vol_atm)
            vanna3 = bs_vanna(S, self.K_call, T, r, q, self.vol_atm)
            volga1 = bs_volga(S, self.K_put,  T, r, q, self.vol_atm)
            volga3 = bs_volga(S, self.K_call, T, r, q, self.vol_atm)

            # Solve 3x3 system: A @ [x1, x2, x3] = [vega_k, vanna_k, volga_k]
            # Simplified 2-instrument (vanna + volga) version
            denom = vanna1 * volga3 - vanna3 * volga1
            if abs(denom) < 1e-15:
                x1 = x3 = 0.0
            else:
                x1 = (vanna_k * volga3 - vanna3 * volga_k) / denom
                x3 = (vanna1 * volga_k - vanna_k * volga1) / denom

            bs_base = bs_price(S, k, T, r, q, self.vol_atm, call)
            prices[i] = bs_base + x1 * cost1 + x3 * cost3

        return prices

    def implied_vol_surface(self, K: np.ndarray) -> np.ndarray:
        """Recover VV-implied vol by inverting VV prices."""
        from scipy.optimize import brentq as brentq_inner

        prices = self.price(K, call=True)
        ivols  = np.zeros_like(K)
        for i, (k, px) in enumerate(zip(K, prices)):
            try:
                ivols[i] = brentq_inner(
                    lambda v: bs_price(self.S, k, self.T, self.r, self.q, v, True) - px,
                    1e-6, 5.0, xtol=1e-8
                )
            except Exception:
                ivols[i] = self.vol_atm
        return ivols
