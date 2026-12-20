"""Elasticity & policy-impact measurement.

Identification: the staggered price-policy rollout is used as an instrument for
price (stacked difference-in-differences against never-treated stations,
two-way demeaned == TWFE on a balanced panel by Frisch-Waugh-Lovell).
    elasticity = DiD(log sessions) / DiD(log price)       (just-identified IV / Wald-DiD)
The naive benchmark is a log-log TWFE regression on observed prices, which
suffers from surge-pricing endogeneity.
Uncertainty: station-level cluster bootstrap.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

PRE, POST = 28, 28
N_BOOT = 300


def twfe(M: np.ndarray) -> np.ndarray:
    return M - M.mean(1, keepdims=True) - M.mean(0, keepdims=True) + M.mean()


def load_panel(con):
    st = con.sql("SELECT * FROM stations ORDER BY station_id").df()
    sd = con.sql("SELECT * FROM station_day").df()
    pol = con.sql("SELECT DISTINCT cohort, effective_date, pct_change FROM policy_changes ORDER BY cohort").df()
    dates = np.sort(sd["date"].unique())

    def piv(col):
        return sd.pivot(index="station_id", columns="date", values=col).reindex(st.station_id)[dates].values

    P = dict(sessions=piv("sessions"), price=piv("price_clean"), revenue=piv("revenue_net"), margin=piv("margin"))
    return st, pd.DatetimeIndex(dates), pol, P


class Stacks:
    """Cohort-by-cohort 2x2 stacks: treated cohort vs never-treated, +-28 days around go-live."""

    def __init__(self, st, dates, pol, P, mask=None):
        mask = np.ones(len(st), bool) if mask is None else mask
        self.items = []
        for _, r in pol.iterrows():
            t0 = int(np.searchsorted(dates, pd.Timestamp(r.effective_date)))
            sl = slice(t0 - PRE, t0 + POST)
            treat = (st.cohort.values == r.cohort) & mask
            ctrl = (st.cohort.values == 0) & mask
            u = treat | ctrl
            self.items.append(dict(
                cohort=int(r.cohort), pct=float(r["pct_change"]),
                treat=treat[u], post=(np.arange(sl.start, sl.stop) >= t0),
                **{k: v[u][:, sl] for k, v in P.items()}))

    @staticmethod
    def _resample(it, rng):
        if rng is None:
            return it
        t, c = np.flatnonzero(it["treat"]), np.flatnonzero(~it["treat"])
        idx = np.concatenate([rng.choice(t, len(t)), rng.choice(c, len(c))])
        unit_keys = {"treat", "sessions", "price", "revenue", "margin"}
        return {k: (v[idx] if k in unit_keys else v) for k, v in it.items()}

    def _num(self, it, y, x=None):
        """return sum(D*y), sum(D*x), sum(D*D) for a stack"""
        D = twfe(np.outer(it["treat"], it["post"]).astype(float))
        yy = twfe(y(it))
        return (D * yy).sum(), ((D * twfe(x(it))).sum() if x else 0.0), (D * D).sum()

    def elasticity(self, rng=None):
        a = b = 0.0
        for it0 in self.items:
            it = self._resample(it0, rng)
            n, d, _ = self._num(it, lambda i: np.log(i["sessions"]), lambda i: np.log(i["price"]))
            a, b = a + n, b + d
        return a / b

    def pass_through(self):
        n = d = 0.0
        for it in self.items:
            _, x, dd = self._num(it, lambda i: np.log(i["sessions"]), lambda i: np.log(i["price"]))
            n, d = n + x, d + dd
        return n / d

    def did(self, cohort, outcome, rng=None):
        it = self._resample([i for i in self.items if i["cohort"] == cohort][0], rng)
        n, _, d = self._num(it, outcome)
        return n / d


def naive_elasticity(st, P, mask, rng=None):
    idx = np.flatnonzero(mask)
    if rng is not None:
        idx = rng.choice(idx, len(idx))
    Q, Pr = twfe(np.log(P["sessions"][idx])), twfe(np.log(P["price"][idx]))
    return (Q * Pr).sum() / (Pr * Pr).sum()


def ci(fn, rng, n=N_BOOT):
    draws = np.array([fn(rng) for _ in range(n)])
    return float(np.percentile(draws, 2.5)), float(np.percentile(draws, 97.5)), float(draws.std())


def estimate_elasticities(st, dates, pol, P, truth, seed=11):
    rng = np.random.default_rng(seed)
    out = []
    for pw in sorted(st.power_kw.unique()):
        mask = st.power_kw.values == pw
        S = Stacks(st, dates, pol, P, mask)
        lo, hi, se = ci(lambda r: S.elasticity(r), rng)
        nl, nh, _ = ci(lambda r: naive_elasticity(st, P, mask, r), rng)
        out.append(dict(
            segment=f"{pw} kW", power_kw=int(pw), n_stations=int(mask.sum()),
            causal=float(S.elasticity()), causal_lo=lo, causal_hi=hi, causal_se=se,
            naive=float(naive_elasticity(st, P, mask)), naive_lo=nl, naive_hi=nh,
            truth=float(truth.loc[truth.station_id.isin(st.station_id[mask]), "eps_true"].mean()),
            pass_through=float(S.pass_through())))
    return pd.DataFrame(out)


def policy_impact(st, dates, pol, P, seed=12):
    """Impact of each rolled-out policy on volume, revenue and margin (DiD + bootstrap CI)."""
    rng = np.random.default_rng(seed)
    S = Stacks(st, dates, pol, P)
    rows = []
    for it in S.items:
        c = it["cohort"]
        pre_margin = it["margin"][it["treat"]][:, : PRE].mean()
        for name, fn, scale in [
            ("sessions", lambda i: np.log(i["sessions"]), "log"),
            ("revenue", lambda i: np.log(i["revenue"]), "log"),
            ("margin", lambda i: i["margin"], "level"),
        ]:
            b = S.did(c, fn)
            lo, hi, _ = ci(lambda r: S.did(c, fn, r), rng, 200)
            f = (lambda x: 100 * (np.exp(x) - 1)) if scale == "log" else (lambda x: 100 * x / pre_margin)
            rows.append(dict(cohort=c, price_change_pct=100 * it["pct"], outcome=name,
                             effect_pct=float(f(b)), lo=float(f(lo)), hi=float(f(hi))))
    return pd.DataFrame(rows)


def event_study(st, dates, pol, P, k_min=-21, k_max=27):
    """Treated-minus-control difference in log sessions by day relative to go-live."""
    out = {}
    for _, r in pol.iterrows():
        t0 = int(np.searchsorted(dates, pd.Timestamp(r.effective_date)))
        ks = np.arange(k_min, k_max + 1)
        cols = t0 + ks
        Y = np.log(P["sessions"])[:, cols]
        Y = Y - Y[:, ks < 0].mean(1, keepdims=True)
        t, c = st.cohort.values == r.cohort, st.cohort.values == 0
        d = Y[t].mean(0) - Y[c].mean(0)
        se = np.sqrt(Y[t].var(0, ddof=1) / t.sum() + Y[c].var(0, ddof=1) / c.sum())
        out[int(r.cohort)] = dict(k=ks.tolist(), est=d.tolist(), lo=(d - 1.96 * se).tolist(),
                                  hi=(d + 1.96 * se).tolist(), pct=float(r["pct_change"]))
    return out
