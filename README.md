<h1 align="center">⚡ VoltPrice</h1>
<p align="center"><b>Dynamic pricing engine for an EV fast-charging network</b><br>
elasticity → causal impact of pricing policies → constrained price optimisation → price-integrity controls</p>

<p align="center"><img src="docs/img/dashboard.png" width="900" alt="VoltPrice dashboard"></p>

> **Interactive dashboard:** open `docs/index.html` in any browser (self-contained, works offline).
> Data are **synthetic with known ground truth**, so every estimate is validated against the truth.

## Headline results
| | |
|---|---|
| Margin uplift of robust prices (backtest under the true demand curve) | **+4.7 %** (≈ €2.7k/day on a €57k/day base) |
| Same optimiser fed with the *naive* elasticity | +2.8 %, and 42 % of price points lose margin |
| Causal 95 % intervals containing the true elasticity | **3 / 3** |
| Billing / display anomalies caught | 658 / 658 (1 false positive) |

## 1 · Why a naive elasticity is wrong
Surge pricing raises prices when demand is high, so a log-log regression on observed prices is biased toward zero.
The staggered rollout of pricing policies (3 cohorts vs. never-treated stations) identifies the real elasticity.

<p align="center"><img src="docs/img/elasticity.png" width="640"></p>

## 2 · What each price policy really did
Difference-in-differences against never-treated stations, ±28 days around go-live, cluster-bootstrap CIs.
A +10 % price move cost −18.9 % sessions and −10.1 % net revenue but **raised margin +11.6 %**.

<p align="center"><img src="docs/img/event_study.png" width="640"></p>

## 3 · Optimiser and simulator
Per station × time band: maximise net margin under move bounds (−15 % / +20 %), a margin floor and a congestion cap.
The *robust* variant maximises the worst-case uplift over the elasticity's 95 % interval.

<p align="center"><img src="docs/img/map.png" width="470"> <img src="docs/img/simulator.png" width="470"></p>

## 4 · Does it pay off? (backtest on the known truth)
<p align="center"><img src="docs/img/backtest.png" width="640"></p>

## 5 · Price integrity
Three SQL controls on every station × day × band: **reconciliation** (invoice vs. displayed price), **peer outlier**
(vs. same country / power class / band / day), **spike** (one-day jump that reverses). Flagged displayed prices are
repaired before modelling, so bad prices never reach the demand model.

## Pipeline & stack
```
simulate ─▶ SQL integrity gate ─▶ clean panel ─▶ elasticity ─▶ policy impact (DiD) ─▶ optimiser ─▶ backtest ─▶ dashboard
 (DuckDB)    sql/01                sql/02        src/causal.py   src/causal.py        src/optimize.py
```
Python (pandas, NumPy, SciPy) · SQL on DuckDB · R cross-check (`r/crosscheck.R`, fixest, reads CSV exports) · Plotly dashboard.

## Run it
```bash
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python run_all.py                                      # ~3 s; writes data/, docs/index.html, docs/img/
Rscript r/crosscheck.R                                 # optional, needs the R package fixest
```
## R cross-check
`Rscript r/crosscheck.R` (fixest, TWFE-IV) reproduces the naive estimates exactly and lands close to the stacked-DiD
causal estimates:

 50 kW  naive -1.64 | IV -1.92 (se 0.86)
150 kW  naive -1.12 | IV -2.24 (se 0.24)
300 kW  naive -0.63 | IV -1.62 (se 0.22)
## R Econometric Validation

![R Elasticity Comparison]( <img width="583" height="697" alt="image" src="https://github.com/user-attachments/assets/a3b6cff8-3e11-4ef9-ac6c-935e27da74a1" />



## Honest caveats
- Simulated data: open data have no price experiments. Real data would bring weaker instruments, spillovers and seasonality.
- Injected anomalies are blunt (×10, ÷10, ×1.6, VAT missing, stale tariff), so 100 % recall is optimistic.
- Robust prices still lose margin on ~20 % of price points; the 50 kW class has the widest interval.
- The bootstrap reuses never-treated controls across cohort stacks.
- `r/crosscheck.R` uses a staggered TWFE-IV, so its numbers will differ somewhat from the stacked-DiD Python ones.
