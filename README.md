# OpenQuake-Compatible PSHA, Fragility & Seismic Risk Workflow (Python)

A transparent, reproducible Python workflow connecting **Probabilistic Seismic Hazard Analysis (PSHA)**, **Maximum Likelihood Estimation (MLE) lognormal fragility fitting**, **OpenQuake Engine NRML 0.5 XML export**, and **hazard-to-risk loss convolution**.

## Modules

1. **`psha_gmpe.py` — Cornell–McGuire PSHA & Disaggregation:**
   * Integrates doubly truncated Gutenberg–Richter recurrence across a near-field fault and background areal source zone.
   * Evaluates a shallow-crustal GMPE with near-source distance saturation, $V_{s30}$ site amplification, $3\sigma$ aleatory truncation, and a 3-branch epistemic logic tree.
   * Computes 475-year and 2,475-year ground-motion intensities and 2D $M_w$–$R_{rup}$ hazard disaggregation.
2. **`fragility_risk_oq.py` — MLE Fragility, OpenQuake NRML Export & Risk Integration:**
   * Fits lognormal fragility curves ($\theta, \beta$) for four damage states (`Slight`, `Moderate`, `Extensive`, `Complete`) via binomial MLE (Baker, 2015).
   * Exports ready-to-use **OpenQuake Engine NRML 0.5 XML** files (`results/fragility_model_nrml.xml` and `results/vulnerability_model_nrml.xml`).
   * Convolves the mean hazard curve with fragility functions to compute annual damage-state exceedance rates ($\lambda_{DS}$) and Expected Annual Loss Ratio (EALR).

## Results

### Logic-Tree PSHA Hazard Curves & 475-Year $M_w$–$R_{rup}$ Disaggregation
![PSHA Hazard and Disaggregation](results/psha_hazard_and_disagg.png)

### MLE Fragility Curves & Convolved Annual Seismic Risk (EALR)
![Fragility and Risk](results/fragility_and_risk.png)

## Quick Start

```bash
pip install -r requirements.txt
python run_workflow.py
pytest -v
```

## References

1. Cornell, C. A. (1968). *Engineering seismic risk analysis*. Bulletin of the Seismological Society of America, 58(5), 1583–1606.
2. Baker, J. W. (2015). *Efficient analytical fragility function fitting using dynamic structural analysis*. Earthquake Spectra, 31(1), 579–599.
3. Pagani, M., et al. (2014). *OpenQuake Engine: An open hazard (and risk) software for the Global Earthquake Model*. Seismological Research Letters, 85(3), 692–702.
