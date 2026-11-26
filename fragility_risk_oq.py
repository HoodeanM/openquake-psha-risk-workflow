"""
MLE Lognormal Fragility Fitting, OpenQuake NRML/XML Export & Risk Convolution.

Implements:
    - Maximum Likelihood Estimation (Baker, 2015) for lognormal fragility curves
    - OpenQuake Engine NRML 0.5 XML serialization for fragility & vulnerability models
    - Hazard-fragility risk convolution for annual damage exceedance rates & EALR
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Tuple
import xml.etree.ElementTree as ET
from xml.dom import minidom
import numpy as np
from scipy.optimize import minimize
from scipy.stats import norm


@dataclass
class FragilityParams:
    """Lognormal fragility parameters for a single damage state."""
    damage_state: str
    median_g: float   # Median capacity theta (g)
    beta: float       # Log-standard deviation beta
    loss_ratio: float # Mean damage-to-loss ratio for this state


def fit_fragility_mle(im_obs: np.ndarray, n_trials: np.ndarray, n_exceed: np.ndarray) -> Tuple[float, float]:
    """
    Fit lognormal fragility parameters (median theta, dispersion beta) via
    binomial Maximum Likelihood Estimation (Baker, 2015).
    """
    ln_im = np.log(im_obs)

    def neg_log_lik(params: np.ndarray) -> float:
        ln_theta, ln_beta = params
        beta = np.exp(ln_beta)
        p = np.clip(norm.cdf((ln_im - ln_theta) / beta), 1e-12, 1.0 - 1e-12)
        return -float(np.sum(n_exceed * np.log(p) + (n_trials - n_exceed) * np.log(1.0 - p)))

    res = minimize(neg_log_lik, x0=np.array([np.log(0.4), np.log(0.4)]), method="Nelder-Mead")
    theta = float(np.exp(res.x[0]))
    beta = float(np.exp(res.x[1]))
    return theta, beta


def build_benchmark_fragility_suite(seed: int = 2026) -> Tuple[List[FragilityParams], Dict[str, Tuple[np.ndarray, np.ndarray]]]:
    """
    Generate realistic multi-stripe analysis observations for a mid-rise RC
    frame/bridge pier archetype and fit 4 lognormal damage-state fragility curves.
    """
    rng = np.random.default_rng(seed)
    stripes_g = np.array([0.08, 0.15, 0.25, 0.35, 0.50, 0.70, 0.95, 1.25, 1.60])
    n_per_stripe = np.full_like(stripes_g, 40, dtype=int)

    true_specs = [
        ("Slight",    0.18, 0.42, 0.05),
        ("Moderate",  0.34, 0.44, 0.20),
        ("Extensive", 0.58, 0.46, 0.55),
        ("Complete",  0.92, 0.48, 1.00),
    ]

    fitted: List[FragilityParams] = []
    empirical: Dict[str, Tuple[np.ndarray, np.ndarray]] = {}
    for ds, th_true, b_true, lr in true_specs:
        p_true = norm.cdf((np.log(stripes_g) - np.log(th_true)) / b_true)
        exceed = rng.binomial(n_per_stripe, p_true)
        th_hat, b_hat = fit_fragility_mle(stripes_g, n_per_stripe, exceed)
        fitted.append(FragilityParams(ds, th_hat, b_hat, lr))
        empirical[ds] = (stripes_g, exceed / n_per_stripe)

    return fitted, empirical


def convolve_hazard_and_fragility(
    im_levels: np.ndarray,
    annual_rate: np.ndarray,
    fragilities: List[FragilityParams],
) -> Dict[str, object]:
    """
    Integrate P(DS >= k | IM) * |d(lambda)/d(IM)| d(IM) to obtain annual
    exceedance rates for each damage state and Expected Annual Loss Ratio (EALR).
    """
    # Hazard rate derivative |d(lambda)/d(IM)| via finite differences
    d_lambda = np.abs(np.diff(annual_rate))
    im_mid = np.sqrt(im_levels[:-1] * im_levels[1:])

    ds_rates: Dict[str, float] = {}
    p_exceed_matrix = []
    for fp in fragilities:
        p_exc = norm.cdf((np.log(im_mid) - np.log(fp.median_g)) / fp.beta)
        p_exceed_matrix.append(p_exc)
        ds_rates[fp.damage_state] = float(np.sum(p_exc * d_lambda))

    # Exclusive damage-state probabilities P(DS = k | IM)
    p_exceed_matrix = np.array(p_exceed_matrix)
    p_exact = np.zeros_like(p_exceed_matrix)
    for k in range(len(fragilities) - 1):
        p_exact[k] = np.maximum(0.0, p_exceed_matrix[k] - p_exceed_matrix[k + 1])
    p_exact[-1] = p_exceed_matrix[-1]

    ealr_by_ds: Dict[str, float] = {}
    for k, fp in enumerate(fragilities):
        ealr_by_ds[fp.damage_state] = float(fp.loss_ratio * np.sum(p_exact[k] * d_lambda))

    total_ealr = float(sum(ealr_by_ds.values()))
    return {
        "ds_annual_rates": ds_rates,
        "ealr_by_ds": ealr_by_ds,
        "total_ealr_pct": 100.0 * total_ealr,
    }


def _pretty_xml(elem: ET.Element) -> str:
    raw = ET.tostring(elem, encoding="utf-8")
    return minidom.parseString(raw).toprettyxml(indent="  ")


def export_openquake_fragility_nrml(
    fragilities: List[FragilityParams],
    out_path: str,
    taxonomy: str = "CR/LFM/H:4",
    imt: str = "SA(0.5)",
) -> None:
    """Export fitted lognormal fragility curves to OpenQuake Engine NRML 0.5 XML."""
    ns = "http://openquake.org/xmlns/nrml/0.5"
    root = ET.Element("nrml", xmlns=ns)
    fmodel = ET.SubElement(
        root, "fragilityModel", id="RC_Benchmark_Fragility", assetCategory="buildings", lossCategory="structural"
    )
    ET.SubElement(fmodel, "description").text = "MLE-fitted lognormal fragility model exported for OpenQuake Engine."
    ET.SubElement(fmodel, "limitStates").text = " ".join(fp.damage_state for fp in fragilities)

    ffunc = ET.SubElement(fmodel, "fragilityFunction", id=taxonomy, format="continuous", shape="logncdf")
    ET.SubElement(ffunc, "imls", imt=imt, minIML="0.02", maxIML="2.50")
    for fp in fragilities:
        ET.SubElement(
            ffunc,
            "param",
            ls=fp.damage_state,
            mean=f"{fp.median_g:.4f}",
            stddev=f"{fp.beta:.4f}",
        )

    with open(out_path, "w", encoding="utf-8") as f:
        f.write(_pretty_xml(root))


def export_openquake_vulnerability_nrml(
    fragilities: List[FragilityParams],
    im_grid: np.ndarray,
    out_path: str,
    taxonomy: str = "CR/LFM/H:4",
    imt: str = "SA(0.5)",
) -> None:
    """Export discrete mean loss-ratio vulnerability curve to OpenQuake NRML 0.5 XML."""
    ns = "http://openquake.org/xmlns/nrml/0.5"
    root = ET.Element("nrml", xmlns=ns)
    vmodel = ET.SubElement(
        root, "vulnerabilityModel", id="RC_Benchmark_Vulnerability", assetCategory="buildings", lossCategory="structural"
    )
    ET.SubElement(vmodel, "description").text = "Expected loss-ratio vulnerability function derived from MLE fragility curves."

    p_exc = np.array([norm.cdf((np.log(im_grid) - np.log(fp.median_g)) / fp.beta) for fp in fragilities])
    p_exact = np.zeros_like(p_exc)
    for k in range(len(fragilities) - 1):
        p_exact[k] = np.maximum(0.0, p_exc[k] - p_exc[k + 1])
    p_exact[-1] = p_exc[-1]

    lrs = np.array([fp.loss_ratio for fp in fragilities])[:, None]
    mean_lr = np.clip(np.sum(lrs * p_exact, axis=0), 1e-4, 0.999)
    cov_lr = np.full_like(mean_lr, 0.35)

    vfunc = ET.SubElement(vmodel, "vulnerabilityFunction", id=taxonomy, dist="LN")
    ET.SubElement(vfunc, "imls", imt=imt).text = " ".join(f"{x:.3f}" for x in im_grid)
    ET.SubElement(vfunc, "meanLRs").text = " ".join(f"{x:.4f}" for x in mean_lr)
    ET.SubElement(vfunc, "covLRs").text = " ".join(f"{x:.2f}" for x in cov_lr)

    with open(out_path, "w", encoding="utf-8") as f:
        f.write(_pretty_xml(root))
