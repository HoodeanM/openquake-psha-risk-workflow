"""
Cornell-McGuire Probabilistic Seismic Hazard Analysis (PSHA) & Disaggregation Engine.

Implements:
    - Truncated Gutenberg-Richter magnitude recurrence (Youngs & Coppersmith, 1985)
    - Near-source and areal seismic source integration
    - Ground-Motion Prediction Equation (GMPE) with distance saturation, Vs30 site
      term, aleatory sigma truncation, and 3-branch epistemic logic tree
    - 475-year and 2,475-year hazard interpolation and M-R disaggregation
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Tuple
import numpy as np
from scipy.stats import norm


@dataclass
class SeismicSource:
    """Seismic source characterization for PSHA integration."""
    name: str
    nu_min: float            # Annual rate of earthquakes with M >= m_min
    m_min: float             # Minimum magnitude
    m_max: float             # Maximum magnitude
    b_value: float           # Gutenberg-Richter b-value
    r_values_km: np.ndarray  # Discrete rupture distances (km)
    r_weights: np.ndarray    # Probability weights summing to 1.0


def truncated_gr_pmf(m_bins: np.ndarray, m_min: float, m_max: float, b_value: float) -> np.ndarray:
    """Compute discrete probability mass function for a doubly truncated GR distribution."""
    beta = b_value * np.log(10.0)
    dm = m_bins[1] - m_bins[0]
    edges = np.concatenate(([m_bins[0] - 0.5 * dm], m_bins + 0.5 * dm))
    edges = np.clip(edges, m_min, m_max)
    denom = 1.0 - np.exp(-beta * (m_max - m_min))
    cdf = (1.0 - np.exp(-beta * (edges - m_min))) / denom
    pmf = np.diff(cdf)
    return pmf / np.sum(pmf)


def gmpe_sa_median_sigma(
    mw: np.ndarray,
    r_rup_km: np.ndarray,
    vs30_ms: float = 400.0,
    epistemic_shift: float = 0.0,
) -> Tuple[np.ndarray, float]:
    """
    Illustrative shallow-crustal GMPE for Sa(T=0.5s) in g with near-source
    saturation, geometric spreading, anelastic attenuation, and Vs30 site scaling.
    Returns (median_sa_g, total_aleatory_sigma_ln).
    """
    h_sat = 7.5
    r_eff = np.sqrt(r_rup_km ** 2 + h_sat ** 2)
    # Near-source hinge boost for R_rup < 15 km
    near_hinge = np.maximum(0.0, (15.0 - r_rup_km) / 15.0)

    ln_sa = (
        +0.35
        + 1.08 * (mw - 5.0)
        - 0.08 * np.maximum(0.0, mw - 6.5) ** 2
        - 1.18 * np.log(r_eff)
        - 0.0045 * r_eff
        + 0.18 * near_hinge
        - 0.32 * np.log(vs30_ms / 760.0)
        + epistemic_shift
    )
    sigma_ln = 0.62
    return np.exp(ln_sa), sigma_ln


def compute_hazard_and_disagg(
    sources: List[SeismicSource],
    im_levels: np.ndarray,
    vs30_ms: float = 400.0,
    epistemic_shift: float = 0.0,
    trunc_sigma: float = 3.0,
    disagg_im: float | None = None,
) -> Dict[str, object]:
    """
    Compute annual exceedance rates lambda(IM > im) via Cornell-McGuire PSHA.
    Optionally returns 2D (Mw, R) disaggregation at `disagg_im`.
    """
    m_grid = np.arange(4.6, 7.6, 0.2)
    r_edges = np.array([0.0, 15.0, 30.0, 50.0, 75.0, 105.0])
    m_edges = np.array([4.5, 5.1, 5.7, 6.3, 6.9, 7.6])

    total_rate = np.zeros_like(im_levels, dtype=np.float64)
    disagg_grid = np.zeros((len(m_edges) - 1, len(r_edges) - 1), dtype=np.float64)

    for src in sources:
        valid_m = (m_grid >= src.m_min) & (m_grid <= src.m_max)
        m_vals = m_grid[valid_m]
        p_m = truncated_gr_pmf(m_vals, src.m_min, src.m_max, src.b_value)

        # Broadcast over (M, R)
        M2, R2 = np.meshgrid(m_vals, src.r_values_km, indexing="ij")
        W2 = np.outer(p_m, src.r_weights)
        med, sig = gmpe_sa_median_sigma(M2, R2, vs30_ms=vs30_ms, epistemic_shift=epistemic_shift)
        ln_med = np.log(med)

        # Truncated normal survival probability P(IM > im | M, R)
        p_trunc_tail = norm.sf(trunc_sigma)
        for idx, im in enumerate(im_levels):
            z = (np.log(im) - ln_med) / sig
            p_exc = np.where(
                z >= trunc_sigma,
                0.0,
                np.clip((norm.sf(z) - p_trunc_tail) / (1.0 - 2.0 * p_trunc_tail), 0.0, 1.0),
            )
            total_rate[idx] += src.nu_min * float(np.sum(W2 * p_exc))

        if disagg_im is not None:
            z_d = (np.log(disagg_im) - ln_med) / sig
            p_exc_d = np.where(
                z_d >= trunc_sigma,
                0.0,
                np.clip((norm.sf(z_d) - p_trunc_tail) / (1.0 - 2.0 * p_trunc_tail), 0.0, 1.0),
            )
            contrib = src.nu_min * W2 * p_exc_d
            for i in range(M2.shape[0]):
                mi = int(np.searchsorted(m_edges, M2[i, 0], side="right") - 1)
                mi = min(max(mi, 0), len(m_edges) - 2)
                for j in range(M2.shape[1]):
                    rj = int(np.searchsorted(r_edges, R2[i, j], side="right") - 1)
                    rj = min(max(rj, 0), len(r_edges) - 2)
                    disagg_grid[mi, rj] += contrib[i, j]

    if disagg_im is not None and disagg_grid.sum() > 0:
        disagg_grid = 100.0 * disagg_grid / disagg_grid.sum()

    return {
        "im_levels": im_levels,
        "annual_rate": total_rate,
        "disagg_pct": disagg_grid,
        "m_edges": m_edges,
        "r_edges": r_edges,
    }


def interpolate_im_for_return_period(
    im_levels: np.ndarray, annual_rate: np.ndarray, return_period_yr: float
) -> float:
    """Log-log interpolate IM corresponding to a target return period (1 / T_R)."""
    target_rate = 1.0 / return_period_yr
    mask = annual_rate > 0
    ln_r = np.log(annual_rate[mask])[::-1]
    ln_im = np.log(im_levels[mask])[::-1]
    return float(np.exp(np.interp(np.log(target_rate), ln_r, ln_im)))


def default_sources() -> List[SeismicSource]:
    """Build a representative two-source model (near-field fault + background zone)."""
    r_fault = np.linspace(8.0, 32.0, 13)
    w_fault = np.ones_like(r_fault) / len(r_fault)

    r_bg = np.linspace(6.0, 96.0, 19)
    # Area of concentric annulus scales linearly with radius R
    w_bg = r_bg / np.sum(r_bg)

    return [
        SeismicSource("Active Near-Field Fault", nu_min=0.045, m_min=5.0, m_max=7.4, b_value=0.85, r_values_km=r_fault, r_weights=w_fault),
        SeismicSource("Background Areal Source", nu_min=0.140, m_min=4.5, m_max=6.6, b_value=0.95, r_values_km=r_bg, r_weights=w_bg),
    ]


def run_logic_tree_psha(vs30_ms: float = 400.0) -> Dict[str, object]:
    """Run a 3-branch epistemic logic tree and compute mean hazard + 475-yr disaggregation."""
    sources = default_sources()
    im_levels = np.geomspace(0.02, 2.50, 60)
    branches = [
        ("Lower GMPE (-0.20 ln)",  -0.20, 0.25),
        ("Central GMPE (0.00 ln)",  0.00, 0.50),
        ("Upper GMPE (+0.20 ln)",  +0.20, 0.25),
    ]

    branch_results = {}
    mean_rate = np.zeros_like(im_levels)
    for label, shift, weight in branches:
        res = compute_hazard_and_disagg(sources, im_levels, vs30_ms=vs30_ms, epistemic_shift=shift)
        branch_results[label] = {"rate": res["annual_rate"], "weight": weight}
        mean_rate += weight * res["annual_rate"]

    sa_475 = interpolate_im_for_return_period(im_levels, mean_rate, 475.0)
    sa_2475 = interpolate_im_for_return_period(im_levels, mean_rate, 2475.0)

    # Disaggregation on central branch at mean 475-year IM
    disagg = compute_hazard_and_disagg(sources, im_levels, vs30_ms=vs30_ms, epistemic_shift=0.0, disagg_im=sa_475)

    return {
        "im_levels": im_levels,
        "mean_rate": mean_rate,
        "branches": branch_results,
        "sa_475_g": sa_475,
        "sa_2475_g": sa_2475,
        "disagg_pct": disagg["disagg_pct"],
        "m_edges": disagg["m_edges"],
        "r_edges": disagg["r_edges"],
    }
