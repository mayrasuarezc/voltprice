"""VoltPrice end-to-end pipeline:  simulate -> SQL integrity gate -> clean panel -> elasticity
-> causal policy impact -> price optimisation -> backtest -> results.json -> dashboard."""
from __future__ import annotations

import json
import pathlib
import sys
import time

import duckdb
import numpy as np

ROOT = pathlib.Path(__file__).parent
sys.path.insert(0, str(ROOT / "src"))
import causal, integrity, optimize, simulate  # noqa: E402

(ROOT / "data").mkdir(exist_ok=True)
(ROOT / "docs").mkdir(exist_ok=True)
t0 = time.time()
log = lambda m: print(f"[{time.time() - t0:5.1f}s] {m}", flush=True)

# 1 ── data ------------------------------------------------------------------
db = ROOT / "data" / "voltprice.duckdb"
db.unlink(missing_ok=True)
con = duckdb.connect(str(db))
stations, daily, policy, truth_st, truth_an = simulate.simulate()
for name, df in dict(stations=stations, daily_band=daily, policy_changes=policy,
                     truth_stations=truth_st, truth_anomalies=truth_an).items():
    con.register("_t", df)
    con.execute(f"CREATE TABLE {name} AS SELECT * FROM _t")
    con.unregister("_t")
log(f"simulated {len(stations)} stations, {len(daily):,} station-day-band rows")

# 2 ── SQL: integrity gate, clean panel, optimiser inputs ----------------------
for f in sorted((ROOT / "sql").glob("*.sql")):
    con.execute(f.read_text())
    log(f"ran {f.name}")
for t in ("station_day", "stations", "policy_changes"):   # CSV exports for the R cross-check
    con.execute(f"COPY {t} TO 'data/{t}.csv' (HEADER)")
integ = integrity.evaluate(con)
log(f"integrity: precision {integ['precision']:.2f}, recall {integ['recall']:.2f}")

# 3 ── econometrics -------------------------------------------------------------
st, dates, pol, P = causal.load_panel(con)
truth = con.sql("SELECT * FROM truth_stations").df()
elast = causal.estimate_elasticities(st, dates, pol, P, truth)
log("elasticities:\n" + elast[["segment", "causal", "causal_lo", "causal_hi", "naive", "truth"]].round(2).to_string(index=False))
impact = causal.policy_impact(st, dates, pol, P)
log("policy impact:\n" + impact.round(1).to_string(index=False))
events = causal.event_study(st, dates, pol, P)

# 4 ── optimisation + backtest vs ground truth -------------------------------------
rec, summ = optimize.run(con, elast, truth)
log("backtest (EUR/day margin uplift under TRUE elasticity): " + json.dumps(
    {k: round(v, 1) for k, v in summ.items()}))
rec.to_csv(ROOT / "data" / "recommended_prices.csv", index=False)

# 5 ── results.json for the dashboard ----------------------------------------------
agg = rec.assign(rev=lambda d: d.q0 * d.kwh_per_session * d.p0)
groups = []
for (ctry, pw), g in rec.groupby(["country", "power_kw"]):
    w = g.q0 * g.kwh_per_session
    e = elast.set_index("power_kw").loc[pw]
    groups.append(dict(country=ctry, power=int(pw), q0=float(g.q0.sum()), kwh=float(w.sum() / g.q0.sum()),
                       p0=float((g.p0 * w).sum() / w.sum()), vat=float(g.vat.mean()),
                       cost=float((g.cost * w).sum() / w.sum()),
                       eps=float(e.causal), eps_lo=float(e.causal_lo), eps_hi=float(e.causal_hi),
                       eps_truth=float(truth.merge(st[["station_id", "country", "power_kw"]]).query(
                           "country == @ctry and power_kw == @pw").eps_true.mean())))
by_station = rec.groupby("station_id").apply(
    lambda g: dict(country=g.country.iloc[0], power=int(g.power_kw.iloc[0]), lat=float(g.lat.iloc[0]),
                   lon=float(g.lon.iloc[0]), sessions=float(g.q0.sum()),
                   chg=float((g.chg_robust * g.q0).sum() / g.q0.sum()),
                   uplift=float(g.uplift_robust.sum())), include_groups=False)
results = dict(
    meta=dict(n_stations=int(len(st)), n_rows=int(len(daily)), days=int(len(dates)),
              countries=sorted(st.country.unique().tolist())),
    elasticity=elast.to_dict("records"), impact=impact.to_dict("records"), events=events,
    integrity=integ, backtest=summ, groups=groups,
    stations=[dict(id=i, **v) for i, v in by_station.items()])
(ROOT / "data" / "results.json").write_text(json.dumps(results, default=float))
log("results.json written")

import dashboard, figures  # noqa: E402
figures.build(results, ROOT / "docs" / "img")
log("figures -> docs/img")
dashboard.build(results, ROOT / "docs" / "index.html")
log("dashboard built -> docs/index.html")
