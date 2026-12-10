# Player Survival Analysis & Uplift-Gated LTV Lab

[![CI](https://github.com/Shemal2203/player-survival-ltv-lab/actions/workflows/ci.yml/badge.svg)](https://github.com/Shemal2203/player-survival-ltv-lab/actions/workflows/ci.yml)
[![Live Web Lab](https://img.shields.io/badge/Live%20Web%20Lab-shemal2203.github.io-38D39F?style=flat-square)](https://shemal2203.github.io/player-survival-ltv-lab/)
![Python 3.12](https://img.shields.io/badge/Python-3.12%20Stdlib-306998?style=flat-square&logo=python&logoColor=white)
![Cox PH + Kaplan-Meier](https://img.shields.io/badge/Survival-Kaplan--Meier%20%2B%20Cox%20PH-176A73?style=flat-square)
![License MIT](https://img.shields.io/badge/License-MIT-E5B45B?style=flat-square)

> **Live Interactive Browser Lab:** [**Launch Player Survival & Churn LTV Optimizer →**](https://shemal2203.github.io/player-survival-ltv-lab/) *(Kaplan-Meier curves, Cox hazard ratios & uplift-gated policy frontier hosted on GitHub Pages)*

> **Retention Economics Principle:** *Chasing the highest-risk churn alerts wastes promotional capital on bonus-hunters whose retention barely moves. Offers should only trigger when expected incremental retained Cash LTV clears offer cost.*

Pure-Python 3.12 **survival analysis & LTV uplift engine** implementing exact **Kaplan-Meier product-limit survival curves** with **Greenwood 95% confidence bounds**, two-sample **Mantel-Cox Log-Rank tests**, full **Cox Proportional Hazards partial-likelihood Newton-Raphson estimation** (`fit_cox_ph`), **Harrell's C-index**, and **180-day discounted Cash LTV uplift optimization**.

<p align="center">
  <a href="https://shemal2203.github.io/player-survival-ltv-lab/">
    <img src="./assets/survival_ltv_analysis.svg" alt="Kaplan-Meier Survival Curves and Uplift LTV Frontier" width="100%" />
  </a>
</p>

## Pipeline Architecture

```mermaid
flowchart LR
    COH["1,200 Right-Censored Players (4 Segments · 180d Horizon)"] --> KM["Kaplan-Meier & Greenwood 95% CI + Mantel-Cox Log-Rank"]
    COH --> COX["Cox PH Partial Likelihood Newton-Raphson (5 Covariates + H0)"]
    COX --> LTV["180d Discounted LTV · Expected Uplift Net of Offer Cost"]
    LTV --> POL["Uplift-Gated Policy vs. Blanket Top-Risk Churn Targeting"]
```

## Benchmark Results (Seed `2203`, `1,200` Players, `180d` Horizon)

Generated directly from [`scripts/generate_assets.py`](scripts/generate_assets.py) (`$25` offer cost, `30%` hazard reduction, `25%` coverage cap = `300` players, `12%` annual discount):

- **Cox Proportional Hazards Concordance:** **C-Index = `0.7698`** (converged in **5 Newton-Raphson iterations**, log-likelihood `-5171.926`).
- **Mantel-Cox Log-Rank Test (`VIP High-Roller` vs. `Bonus-Hunter Promo`):** $\chi^2 = \mathbf{339.26}$, $p = 9.25 \times 10^{-76}$.

### Cohort Survival & Uplift Policy Comparison (`25%` Target Coverage = `$7,500` Budget)

| Policy | Targeted Cohort Mix | Offer Budget | Gross Inc LTV | Net Inc LTV | 180d Retention ROI |
| :--- | :--- | ---: | ---: | ---: | ---: |
| **Blanket Top-Risk Churn Targeting** | `192` Bonus-Hunter · `108` Casual | $7,500.00 | $10,383.70 | $2,883.70 | **+38.4%** *(negative `<20%` cap)* |
| **Dr.D Hazard-Uplift Policy** | `189` Core Multi-Channel · `111` VIP | $7,500.00 | **$124,831.93** | **$117,331.93** | **+1,564.4%** (**+1,526.0 pts**) |

### Segment Survival Summary (Kaplan-Meier + Greenwood CI)

| Segment | Players | Censored % | Median Survival | D30 Retention | D90 Retention | D180 Retention | Avg 180d Base LTV |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **VIP High-Roller** | 144 | 81.9% | >180 days | 97.2% | 88.2% | 81.6% | $13,298.88 |
| **Core Multi-Channel** | 408 | 49.0% | 157 days | 87.0% | 66.7% | 42.4% | $3,755.69 |
| **Casual Weekend** | 456 | 7.2% | 37 days | 55.7% | 19.1% | 4.2% | $709.04 |
| **Bonus-Hunter Promo** | 192 | 0.0% | 9 days | 10.4% | 0.0% | 0.0% | $72.50 |

## Quick Start (Zero External Dependencies)

```bash
git clone https://github.com/Shemal2203/player-survival-ltv-lab.git
cd player-survival-ltv-lab

# 1. Run all 18 survival, Cox PH, and LTV policy tests
PYTHONPATH=src python3 -m unittest discover -s tests -v

# 2. Emit full JSON survival & retention frontier evaluation
PYTHONPATH=src python3 -m survival_ltv.ltv_policy

# 3. Regenerate the Kaplan-Meier & Uplift Frontier SVG chart
PYTHONPATH=src python3 scripts/generate_assets.py
```

---
Built by **Dr. Shemal Dave, PhD, PMP** · [Dr.D Intelligence](https://dr-danalytics.com/intelligence) · [Interactive Decision Suite Hub](https://shemal2203.github.io/)
