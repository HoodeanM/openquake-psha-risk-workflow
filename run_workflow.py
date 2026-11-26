"""
End-to-End Seismic Hazard (PSHA) -> Fragility (MLE) -> OpenQuake Risk Workflow.

Executes the 3-branch logic-tree PSHA, fits 4 damage-state fragility curves,
exports OpenQuake NRML 0.5 XML models, computes annual damage exceedance rates
and Expected Annual Loss Ratio (EALR), and saves two summary figures.
"""

from __future__ import annotations

import os
import numpy as np
from scipy.stats import norm
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from psha_gmpe import run_logic_tree_psha
from fragility_risk_oq import (
    build_benchmark_fragility_suite,
    convolve_hazard_and_fragility,
    export_openquake_fragility_nrml,
    export_openquake_vulnerability_nrml,
)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
RESULTS_DIR = os.path.join(BASE_DIR, "results")
os.makedirs(RESULTS_DIR, exist_ok=True)


def plot_hazard_and_disagg(psha: dict) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.3), dpi=200)

    im = psha["im_levels"]
    # Panel A: Hazard Curves
    branch_styles = [("--", "#7F8C8D"), (":", "#2E8B57"), ("-.", "#C0504D")]
    for (label, binfo), (ls, col) in zip(psha["branches"].items(), branch_styles):
        axes[0].loglog(im, binfo["rate"], linestyle=ls, color=col, linewidth=1.4, alpha=0.85, label=label)
    axes[0].loglog(im, psha["mean_rate"], color="#1F497D", linewidth=2.4, label="Logic-Tree Mean")

    for tr, sa_val, col in [(475, psha["sa_475_g"], "#D35400"), (2475, psha["sa_2475_g"], "#8E44AD")]:
        axes[0].axhline(1.0 / tr, color=col, linestyle=":", linewidth=1.0, alpha=0.7)
        axes[0].scatter([sa_val], [1.0 / tr], color=col, s=42, zorder=5)
        axes[0].annotate(
            f"{tr}-yr: {sa_val:.2f} g",
            xy=(sa_val, 1.0 / tr),
            xytext=(8, 4),
            textcoords="offset points",
            fontsize=8.5,
            fontweight="bold",
            color=col,
        )

    axes[0].set_xlim(0.03, 2.0)
    axes[0].set_ylim(1e-4, 2e-1)
    axes[0].set_title("PSHA Hazard Curves — $S_a(0.5\\,\\mathrm{s})$ ($V_{s30}=400\\,\\mathrm{m/s}$)", fontsize=10.5, fontweight="bold")
    axes[0].set_xlabel("Spectral Acceleration $S_a(0.5\\,\\mathrm{s})$ (g)", fontsize=10)
    axes[0].set_ylabel("Annual Rate of Exceedance $\\lambda$ (1/yr)", fontsize=10)
    axes[0].legend(frameon=False, fontsize=8.3, loc="lower left")
    axes[0].grid(True, which="both", linestyle="--", alpha=0.3)
    axes[0].spines["top"].set_visible(False)
    axes[0].spines["right"].set_visible(False)

    # Panel B: 2D M-R Disaggregation Heatmap at 475-yr return period
    grid = psha["disagg_pct"]
    m_edges = psha["m_edges"]
    r_edges = psha["r_edges"]
    im_plot = axes[1].imshow(grid, origin="lower", cmap="YlGnBu", aspect="auto")
    for i in range(grid.shape[0]):
        for j in range(grid.shape[1]):
            if grid[i, j] >= 0.5:
                txt_col = "white" if grid[i, j] > 0.55 * grid.max() else "black"
                axes[1].text(j, i, f"{grid[i, j]:.1f}%", ha="center", va="center", fontsize=8.5, color=txt_col, fontweight="bold")

    axes[1].set_xticks(range(len(r_edges) - 1))
    axes[1].set_xticklabels([f"{int(r_edges[j])}–{int(r_edges[j+1])}" for j in range(len(r_edges) - 1)], fontsize=9)
    axes[1].set_yticks(range(len(m_edges) - 1))
    axes[1].set_yticklabels([f"{m_edges[i]:.1f}–{m_edges[i+1]:.1f}" for i in range(len(m_edges) - 1)], fontsize=9)
    axes[1].set_title(f"475-Year Disaggregation ($S_a = {psha['sa_475_g']:.2f}\\,\\mathrm{{g}}$)", fontsize=10.5, fontweight="bold")
    axes[1].set_xlabel("Rupture Distance $R_{rup}$ (km)", fontsize=10)
    axes[1].set_ylabel("Moment Magnitude $M_w$", fontsize=10)
    cbar = fig.colorbar(im_plot, ax=axes[1], fraction=0.046, pad=0.04)
    cbar.set_label("Hazard Contribution (%)", fontsize=9)

    plt.tight_layout()
    out_path = os.path.join(RESULTS_DIR, "psha_hazard_and_disagg.png")
    plt.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved: {out_path}")


def plot_fragility_and_risk(fragilities: list, empirical: dict, risk: dict) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.3), dpi=200)
    im_plot = np.linspace(0.01, 1.80, 200)
    colors = ["#2E8B57", "#F39C12", "#D35400", "#C0392B"]

    # Panel A: MLE Fragility Curves + empirical points
    for fp, col in zip(fragilities, colors):
        p = norm.cdf((np.log(im_plot) - np.log(fp.median_g)) / fp.beta)
        axes[0].plot(im_plot, p, color=col, linewidth=2.1, label=f"{fp.damage_state} ($\\theta$={fp.median_g:.2f}g, $\\beta$={fp.beta:.2f})")
        x_emp, y_emp = empirical[fp.damage_state]
        axes[0].scatter(x_emp, y_emp, color=col, s=20, alpha=0.65)

    axes[0].set_title("MLE-Fitted Lognormal Fragility Curves", fontsize=10.5, fontweight="bold")
    axes[0].set_xlabel("Spectral Acceleration $S_a(0.5\\,\\mathrm{s})$ (g)", fontsize=10)
    axes[0].set_ylabel("Exceedance Probability $P(DS \\geq k \\mid S_a)$", fontsize=10)
    axes[0].set_ylim(-0.02, 1.05)
    axes[0].legend(frameon=False, fontsize=8.3, loc="lower right")
    axes[0].grid(True, linestyle="--", alpha=0.35)
    axes[0].spines["top"].set_visible(False)
    axes[0].spines["right"].set_visible(False)

    # Panel B: Annual Damage Exceedance Rates & EALR breakdown
    ds_names = [fp.damage_state for fp in fragilities]
    rates = [risk["ds_annual_rates"][ds] * 1e3 for ds in ds_names]  # per 1,000 yr
    ealr_c = [risk["ealr_by_ds"][ds] * 100.0 for ds in ds_names]    # % of replacement value

    x = np.arange(len(ds_names))
    w = 0.36
    ax_l = axes[1]
    ax_r = ax_l.twinx()
    b1 = ax_l.bar(x - w / 2, rates, width=w, color="#1F497D", label="Annual Rate $\\lambda_{DS}$ ($\\times 10^{-3}$ /yr)")
    b2 = ax_r.bar(x + w / 2, ealr_c, width=w, color="#C0504D", label="EALR Contribution (% /yr)")
    for bar in b1:
        h = bar.get_height()
        ax_l.annotate(f"{h:.2f}", (bar.get_x() + bar.get_width() / 2, h), xytext=(0, 3), textcoords="offset points", ha="center", fontsize=8, color="#1F497D")
    for bar in b2:
        h = bar.get_height()
        ax_r.annotate(f"{h:.3f}%", (bar.get_x() + bar.get_width() / 2, h), xytext=(0, 3), textcoords="offset points", ha="center", fontsize=8, color="#C0504D")

    ax_l.set_xticks(x)
    ax_l.set_xticklabels(ds_names, fontsize=9.5)
    ax_l.set_title(f"Convolved Seismic Risk (Total EALR = {risk['total_ealr_pct']:.3f}% /yr)", fontsize=10.5, fontweight="bold")
    ax_l.set_ylabel("Annual Exceedance Rate $\\lambda_{DS}$ ($\\times 10^{-3}$ /yr)", color="#1F497D", fontsize=9.5)
    ax_r.set_ylabel("EALR Contribution (% /yr)", color="#C0504D", fontsize=9.5)
    ax_l.grid(True, axis="y", linestyle="--", alpha=0.35)
    ax_l.spines["top"].set_visible(False)
    ax_r.spines["top"].set_visible(False)
    ax_l.set_ylim(0, max(rates) * 1.25)
    ax_r.set_ylim(0, max(ealr_c) * 1.35)
    ax_l.legend([b1, b2], ["Annual Rate $\\lambda_{DS}$ ($\\times 10^{-3}$ /yr)", "EALR Contribution (% /yr)"], frameon=False, fontsize=8.3, loc="upper right")

    plt.tight_layout()
    out_path = os.path.join(RESULTS_DIR, "fragility_and_risk.png")
    plt.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved: {out_path}")


if __name__ == "__main__":
    psha = run_logic_tree_psha(vs30_ms=400.0)
    print(f"PSHA Mean Sa(0.5s) -> 475-yr: {psha['sa_475_g']:.3f} g | 2,475-yr: {psha['sa_2475_g']:.3f} g")

    fragilities, empirical = build_benchmark_fragility_suite(seed=2026)
    for fp in fragilities:
        print(f"  Fragility {fp.damage_state:10s}: theta={fp.median_g:.3f} g, beta={fp.beta:.3f}")

    risk = convolve_hazard_and_fragility(psha["im_levels"], psha["mean_rate"], fragilities)
    print(f"Convolved Total EALR: {risk['total_ealr_pct']:.4f}% / yr")

    frag_xml = os.path.join(RESULTS_DIR, "fragility_model_nrml.xml")
    vuln_xml = os.path.join(RESULTS_DIR, "vulnerability_model_nrml.xml")
    export_openquake_fragility_nrml(fragilities, frag_xml)
    export_openquake_vulnerability_nrml(fragilities, np.linspace(0.05, 1.80, 18), vuln_xml)
    print(f"Exported OpenQuake NRML XML -> {frag_xml}, {vuln_xml}")

    plot_hazard_and_disagg(psha)
    plot_fragility_and_risk(fragilities, empirical, risk)
