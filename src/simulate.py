"""Synthetic pan-European fast-charging market with KNOWN ground truth.

Why synthetic: open datasets contain station metadata and occupancy, but no
price experiments. Here the true price elasticity of every station is known,
so every estimator in the pipeline can be validated against the truth.

Realistic traps deliberately built in:
  * Demand-driven surge pricing: displayed price moves with demand shocks, so a
    naive log-log regression is biased toward zero (endogeneity).
  * Staggered pricing-policy rollout (3 cohorts + never-treated stations): the
    source of causal identification.
  * Capacity congestion at hot stations in the evening band.
  * Injected price-integrity anomalies (labelled in a separate truth table).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

COUNTRY = {
    "FR": dict(n=55, lat=(43.0, 50.5), lon=(-1.5, 6.5), price=0.47, cost=0.27, vat=1.20, emult=1.00),
    "DE": dict(n=40, lat=(47.8, 53.8), lon=(6.5, 13.5), price=0.59, cost=0.34, vat=1.19, emult=0.90),
    "ES": dict(n=30, lat=(37.5, 43.3), lon=(-5.5, 2.5), price=0.45, cost=0.24, vat=1.21, emult=1.15),
    "IT": dict(n=25, lat=(40.0, 45.5), lon=(8.0, 14.0), price=0.55, cost=0.31, vat=1.22, emult=1.00),
}
# eps = true own-price elasticity of sessions (station level, incl. competition)
POWER = {
    50: dict(eps=-3.2, kwh=22.0, ports=4, prem=0.00, popf=1.0),
    150: dict(eps=-2.4, kwh=33.0, ports=6, prem=0.04, popf=1.3),
    300: dict(eps=-1.8, kwh=42.0, ports=8, prem=0.08, popf=1.6),
}
BAND_NAMES = ["night 00-06", "morning 06-12", "afternoon 12-18", "evening 18-24"]
BAND_SHARE = np.array([0.08, 0.30, 0.32, 0.30])
BAND_PRICE_MULT = np.array([0.92, 1.00, 1.00, 1.08])
COHORTS = {  # cohort -> (effective date, price change)
    1: ("2026-02-09", +0.06),
    2: ("2026-03-02", +0.10),
    3: ("2026-03-23", -0.05),
}
SHOCK_SD = 0.15      # demand shock sd (station x day x band)
SURGE_KAPPA = 0.15   # operator's dynamic price reacts to the demand shock
ANOMALY_RATE = 0.004


def simulate(seed: int = 7, start: str = "2026-01-05", n_days: int = 119):
    rng = np.random.default_rng(seed)

    # ---- stations -------------------------------------------------------
    rows = []
    for ctry, cfg in COUNTRY.items():
        for _ in range(cfg["n"]):
            power = int(rng.choice([50, 150, 300], p=[0.35, 0.40, 0.25]))
            P = POWER[power]
            pop = 45 * P["popf"] * np.exp(rng.normal(0, 0.45))
            if rng.random() < 0.08:  # hot station -> congestion in peak bands
                pop *= 2.5
            rows.append(dict(
                country=ctry,
                lat=rng.uniform(*cfg["lat"]), lon=rng.uniform(*cfg["lon"]),
                power_kw=power, ports=P["ports"],
                cap_band=P["ports"] * 6 / 0.8,                      # sessions per 6h band
                avg_kwh=P["kwh"], pop=pop,
                base_price=cfg["price"] * (1 + P["prem"]) * np.exp(rng.normal(0, 0.09)),  # incl. VAT
                cost=cfg["cost"] * np.exp(rng.normal(0, 0.08)),     # net EUR/kWh
                vat=cfg["vat"],
                eps_true=P["eps"] * cfg["emult"],
            ))
    st = pd.DataFrame(rows)
    st.insert(0, "station_id", [f"ST{i:03d}" for i in range(len(st))])
    S = len(st)

    coh = rng.choice([0, 1, 2, 3], size=S, p=[0.30, 0.23, 0.23, 0.24])
    st["cohort"] = coh
    st["policy_date"] = [COHORTS[c][0] if c else None for c in coh]
    st["policy_pct"] = [COHORTS[c][1] if c else 0.0 for c in coh]

    dates = pd.date_range(start, periods=n_days)
    T = len(dates)
    post = np.zeros((S, T), bool)
    for c, (d, _) in COHORTS.items():
        post[coh == c, :] = (dates >= pd.Timestamp(d))[None, :]

    # ---- demand & prices -----------------------------------------------
    shock = rng.normal(0, SHOCK_SD, (S, T, 4))
    dow = np.where(dates.dayofweek == 5, 0.95, np.where(dates.dayofweek == 6, 0.85, 1.0))
    trend = 1 + 0.0006 * np.arange(T)
    dshock = np.exp(rng.normal(0, 0.04, T))
    ref = st.base_price.values[:, None, None] * BAND_PRICE_MULT[None, None, :]
    pct = st.policy_pct.values[:, None] * post                       # (S,T)
    price = ref * (1 + pct)[:, :, None] * np.exp(SURGE_KAPPA * shock)  # displayed (unrounded)
    eps = st.eps_true.values[:, None, None]
    lam = (st["pop"].values[:, None, None] * BAND_SHARE[None, None, :]
           * (dow * trend * dshock)[None, :, None] * np.exp(shock) * (price / ref) ** eps)
    sessions = np.minimum(rng.poisson(lam), st.cap_band.values[:, None, None].astype(int))
    kwh = sessions * st.avg_kwh.values[:, None, None] * np.clip(
        rng.normal(1, 0.10 / np.sqrt(np.maximum(sessions, 1))), 0.5, 1.5)

    displayed = np.round(price, 3)
    charged = displayed.copy()
    anomaly = np.full((S, T, 4), "", dtype=object)

    # ---- injected integrity anomalies ----------------------------------
    hit = rng.random((S, T, 4)) < ANOMALY_RATE
    kind = rng.choice(["charged_vat_missing", "charged_unit_x10", "display_decimal_shift", "display_fat_finger"],
                      size=(S, T, 4), p=[0.30, 0.15, 0.25, 0.30])
    vat = st.vat.values[:, None, None] * np.ones((S, T, 4))
    m = hit & (kind == "charged_vat_missing"); charged[m] = (displayed / vat)[m]; anomaly[m] = "charged_vat_missing"
    m = hit & (kind == "charged_unit_x10"); charged[m] = displayed[m] * 10; anomaly[m] = "charged_unit_x10"
    m = hit & (kind == "display_decimal_shift")
    flip = rng.random((S, T, 4)) < 0.5
    displayed[m & flip] *= 10; displayed[m & ~flip] /= 10; anomaly[m] = "display_decimal_shift"
    m = hit & (kind == "display_fat_finger")
    displayed[m] *= np.where(rng.random(m.sum()) < 0.5, 1.6, 0.6); anomaly[m] = "display_fat_finger"
    # stale tariff: billing keeps the pre-policy price for 12 days after go-live
    treated_idx = np.flatnonzero(coh > 0)
    for i in rng.choice(treated_idx, size=8, replace=False):
        d0 = int(np.searchsorted(dates, pd.Timestamp(COHORTS[coh[i]][0])))
        sl = slice(d0, min(d0 + 12, T))
        charged[i, sl, :] = displayed[i, sl, :] / (1 + st.policy_pct.values[i])
        anomaly[i, sl, :] = "stale_tariff"

    # ---- long tables -----------------------------------------------------
    ii, tt, bb = np.meshgrid(np.arange(S), np.arange(T), np.arange(4), indexing="ij")
    flat = lambda a: np.asarray(a).reshape(-1)
    daily = pd.DataFrame(dict(
        station_id=st.station_id.values[flat(ii)], date=dates[flat(tt)], band=flat(bb),
        sessions=flat(sessions), kwh=np.round(flat(kwh), 2),
        price_displayed=np.round(flat(displayed), 4), price_charged=np.round(flat(charged), 4)))
    truth_anom = daily.assign(anomaly_type=flat(anomaly))
    truth_anom = truth_anom.loc[truth_anom.anomaly_type != "", ["station_id", "date", "band", "anomaly_type"]]
    policy = st.loc[st.cohort > 0, ["station_id", "cohort", "policy_date", "policy_pct"]].rename(
        columns={"policy_date": "effective_date", "policy_pct": "pct_change"})
    policy["effective_date"] = pd.to_datetime(policy.effective_date)

    stations = st.drop(columns=["eps_true", "pop"])
    truth_stations = st[["station_id", "eps_true", "pop"]]
    return stations, daily, policy, truth_stations, truth_anom
