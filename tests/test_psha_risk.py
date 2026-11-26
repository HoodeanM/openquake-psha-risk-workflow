"""Unit tests for PSHA integration, MLE fragility fitting, OpenQuake NRML export, and risk convolution."""

import os
import tempfile
import xml.etree.ElementTree as ET
import numpy as np

from psha_gmpe import run_logic_tree_psha
from fragility_risk_oq import (
    build_benchmark_fragility_suite,
    convolve_hazard_and_fragility,
    export_openquake_fragility_nrml,
    export_openquake_vulnerability_nrml,
)


def test_psha_monotonic_and_positive_return_periods():
    psha = run_logic_tree_psha(vs30_ms=400.0)
    rates = psha["mean_rate"]
    assert np.all(np.diff(rates) <= 1e-12)
    assert psha["sa_2475_g"] > psha["sa_475_g"] > 0.05
    assert abs(psha["disagg_pct"].sum() - 100.0) < 1e-6


def test_fragility_risk_and_nrml_xml_export():
    psha = run_logic_tree_psha(vs30_ms=400.0)
    fragilities, _ = build_benchmark_fragility_suite(seed=2026)
    medians = [fp.median_g for fp in fragilities]
    assert medians == sorted(medians)

    risk = convolve_hazard_and_fragility(psha["im_levels"], psha["mean_rate"], fragilities)
    assert risk["total_ealr_pct"] > 0.0

    with tempfile.TemporaryDirectory() as tmp:
        f_xml = os.path.join(tmp, "frag.xml")
        v_xml = os.path.join(tmp, "vuln.xml")
        export_openquake_fragility_nrml(fragilities, f_xml)
        export_openquake_vulnerability_nrml(fragilities, np.linspace(0.05, 1.5, 10), v_xml)
        assert ET.parse(f_xml).getroot().tag.endswith("nrml")
        assert ET.parse(v_xml).getroot().tag.endswith("nrml")
