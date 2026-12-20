"""Price optimisation per station x time band.

Maximise net margin  m(p) = Q0 * (p/p0)^eps * kwh * (p/vat - cost)
subject to business constraints:
    +-15%/+20% move bounds vs. current price, margin floor (p/vat >= 1.05*cost),
    congestion cap (expected sessions <= 90% of band capacity).
'Robust' variant maximises the WORST-CASE margin uplift over the 95% CI of the
estimated elasticity - recommendations don't depend on a lucky point estimate.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar

DOWN, UP, CAP_UTIL = 0.85, 1.20, 0.90


def margin(p, q0, p0, eps, kwh, vat, cost, cap=None):
    q = q0 * (p / p0) ** eps
    if cap is not None:
        q = np.minimum(q, cap)
    return q * kwh * (p / vat - cost)


def bounds(r, eps):
    lo, hi = DOWN * r.p0, UP * r.p0
    lo = max(lo, 1.05 * r.cost * r.vat)
    if r.q0 > CAP_UTIL * r.cap_band:                     # congested: price must clear the queue
        lo = max(lo, r.p0 * (CAP_UTIL * r.cap_band / r.q0) ** (1 / eps))
    return lo, max(lo, hi)


def solve(r, epss):
    """Max-min margin uplift over elasticity scenarios `epss` (len 1 => nominal)."""
    lo, hi = bounds(r, max(epss))        # least elastic scenario gives the tightest congestion floor
    if hi - lo < 1e-9:
        return lo
    base = [margin(r.p0, r.q0, r.p0, e, r.kwh_per_session, r.vat, r.cost) for e in epss]
    f = lambda p: -min(margin(p, r.q0, r.p0, e, r.kwh_per_session, r.vat, r.cost) - b for e, b in zip(epss, base))
    grid = np.linspace(lo, hi, 121)
    p_best = grid[np.argmin([f(p) for p in grid])]
    i = np.searchsorted(grid, p_best)
    res = minimize_scalar(f, bounds=(grid[max(i - 1, 0)], grid[min(i + 1, len(grid) - 1)]), method="bounded")
    return float(res.x) if res.fun <= f(p_best) else float(p_best)


def run(con, elast: pd.DataFrame, truth_eps: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    inp = con.sql("SELECT * FROM pricing_inputs").df()
    te = con.sql("SELECT station_id, eps_true FROM truth_stations").df()
    inp = inp.merge(te, on="station_id")
    e = elast.set_index("power_kw")
    out = []
    for r in inp.itertuples():
        x = e.loc[r.power_kw]
        out.append(dict(
            p_robust=solve(r, [x.causal_lo, x.causal, x.causal_hi]),
            p_nominal=solve(r, [x.causal]),
            p_naive=solve(r, [x.naive]),
            p_oracle=solve(r, [r.eps_true])))
    rec = pd.concat([inp, pd.DataFrame(out)], axis=1)

    # ---- backtest against the KNOWN true elasticity (possible only because data are synthetic)
    def true_margin(p):
        return margin(p, rec.q0, rec.p0, rec.eps_true, rec.kwh_per_session, rec.vat, rec.cost, rec.cap_band)

    base = true_margin(rec.p0)
    summary = {"baseline_margin_eur_day": float(base.sum())}
    for k in ["robust", "nominal", "naive", "oracle"]:
        rec[f"uplift_{k}"] = true_margin(rec[f"p_{k}"]) - base
        rec[f"chg_{k}"] = 100 * (rec[f"p_{k}"] / rec.p0 - 1)
        summary[f"uplift_{k}_eur_day"] = float(rec[f"uplift_{k}"].sum())
        summary[f"uplift_{k}_pct"] = float(100 * rec[f"uplift_{k}"].sum() / base.sum())
    summary["pct_rows_right_direction_robust"] = float(
        100 * (np.sign(rec.chg_robust) == np.sign(rec.chg_oracle)).mean())
    summary["pct_rows_hurt_robust"] = float(100 * (rec.uplift_robust < -1e-9).mean())
    summary["pct_rows_hurt_naive"] = float(100 * (rec.uplift_naive < -1e-9).mean())
    return rec, summary
