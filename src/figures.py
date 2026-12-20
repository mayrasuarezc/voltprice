"""Static figures for the README (PNG, dark theme matching the dashboard)."""
from __future__ import annotations

import pathlib

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

BG, CARD, GRID, TX = "#0a0f1c", "#121a2e", "#1f2a45", "#e6edf7"
G, P, A, R = "#2de2a6", "#8b7cff", "#ffb454", "#ff6b81"
plt.rcParams.update({"figure.facecolor": CARD, "axes.facecolor": CARD, "savefig.facecolor": CARD,
                     "axes.edgecolor": GRID, "axes.labelcolor": TX, "text.color": TX, "xtick.color": "#8a97b2",
                     "ytick.color": "#8a97b2", "axes.grid": True, "grid.color": GRID, "font.size": 11,
                     "axes.spines.top": False, "axes.spines.right": False})


def build(res, out: pathlib.Path):
    out.mkdir(parents=True, exist_ok=True)
    E, B, ev, S = res["elasticity"], res["backtest"], res["events"], res["stations"]

    # 1 elasticity forest
    fig, ax = plt.subplots(figsize=(7, 3.8))
    for i, e in enumerate(E):
        ax.errorbar(e["naive"], i + .22, xerr=[[e["naive"] - e["naive_lo"]], [e["naive_hi"] - e["naive"]]], fmt="o", color=R, capsize=3,
                    label="Naive log-log OLS" if i == 0 else None)
        ax.errorbar(e["causal"], i - .22, xerr=[[e["causal"] - e["causal_lo"]], [e["causal_hi"] - e["causal"]]], fmt="o", color=G, capsize=3,
                    label="Causal (policy-rollout IV-DiD)" if i == 0 else None)
        ax.plot(e["truth"], i, "D", color=A, ms=9, label="True elasticity" if i == 0 else None)
    ax.set_yticks(range(len(E)), [e["segment"] for e in E]); ax.set_xlabel("price elasticity of sessions")
    ax.set_title("Naive regression is biased toward zero; causal design recovers the truth", fontsize=11)
    ax.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=3, fontsize=8.5)
    fig.tight_layout(); fig.savefig(out / "elasticity.png", dpi=160); plt.close(fig)

    # 2 event study
    fig, ax = plt.subplots(figsize=(7, 3.8))
    for (c, e), col in zip(ev.items(), [G, P, A]):
        k = np.array(e["k"]); f = lambda v: 100 * (np.exp(np.array(v)) - 1)
        ax.fill_between(k, f(e["lo"]), f(e["hi"]), color=col, alpha=.12)
        ax.plot(k, f(e["est"]), color=col, lw=2, label=f"cohort {c}: price {100 * e['pct']:+.0f}%")
    ax.axvline(0, color=TX, ls="--", lw=1); ax.set_xlabel("days from price change"); ax.set_ylabel("sessions vs. never-treated (%)")
    ax.set_title("Event study: volume reacts the day the price changes", fontsize=11); ax.legend(frameon=False, fontsize=9)
    fig.tight_layout(); fig.savefig(out / "event_study.png", dpi=160); plt.close(fig)

    # 3 backtest
    labs = ["Status quo", "Naive ε", "Causal (point)", "Causal (robust)", "Oracle (true ε)"]
    vals = [0, B["uplift_naive_eur_day"], B["uplift_nominal_eur_day"], B["uplift_robust_eur_day"], B["uplift_oracle_eur_day"]]
    fig, ax = plt.subplots(figsize=(7, 3.8))
    bars = ax.bar(labs, vals, color=["#34436b", R, P, G, A])
    for b, v in zip(bars, vals):
        ax.text(b.get_x() + b.get_width() / 2, v + 60, f"+{v:,.0f}", ha="center", fontsize=9)
    ax.set_ylabel("margin uplift (€/day)"); ax.set_title("Backtest under the TRUE demand curve", fontsize=11)
    plt.setp(ax.get_xticklabels(), rotation=15); ax.grid(axis="x", visible=False)
    fig.tight_layout(); fig.savefig(out / "backtest.png", dpi=160); plt.close(fig)

    # 4 simulator curves (all groups)
    Gs = res["groups"]; d = np.linspace(-.2, .2, 81)

    def curve(key):
        q0 = sum(g["q0"] for g in Gs); r0 = sum(g["q0"] * g["kwh"] * g["p0"] / g["vat"] for g in Gs)
        m0 = sum(g["q0"] * g["kwh"] * (g["p0"] / g["vat"] - g["cost"]) for g in Gs)
        q = r = m = 0
        for g in Gs:
            Q = g["q0"] * (1 + d) ** g[key]; pr = g["p0"] * (1 + d)
            q = q + Q; r = r + Q * g["kwh"] * pr / g["vat"]; m = m + Q * g["kwh"] * (pr / g["vat"] - g["cost"])
        return 100 * (q / q0 - 1), 100 * (r / r0 - 1), 100 * (m / m0 - 1)

    q, r, m = curve("eps"); m_lo, m_hi = curve("eps_lo")[2], curve("eps_hi")[2]
    fig, ax = plt.subplots(figsize=(7, 3.8))
    ax.fill_between(100 * d, np.minimum(m_lo, m_hi), np.maximum(m_lo, m_hi), color=G, alpha=.15)
    ax.plot(100 * d, m, color=G, lw=2.5, label="Margin"); ax.plot(100 * d, r, color=P, lw=2, label="Net revenue")
    ax.plot(100 * d, q, color=A, lw=2, ls=":", label="Sessions"); ax.axhline(0, color=TX, lw=.6)
    ax.set_xlabel("network-wide price change (%)"); ax.set_ylabel("change vs. today (%)")
    ax.set_title("Price simulator (shaded: 95% elasticity interval on margin)", fontsize=11); ax.legend(frameon=False, fontsize=9)
    fig.tight_layout(); fig.savefig(out / "simulator.png", dpi=160); plt.close(fig)

    # 5 map
    fig, ax = plt.subplots(figsize=(6.4, 5.2))
    sc = ax.scatter([s["lon"] for s in S], [s["lat"] for s in S], c=[s["chg"] for s in S],
                    s=[20 + 6 * s["sessions"] ** .5 * 3 for s in S], cmap="PiYG", vmin=-20, vmax=20, edgecolor=BG, lw=.5)
    ax.set_aspect(1.4); ax.set_xlabel("longitude"); ax.set_ylabel("latitude")
    fig.colorbar(sc, label="recommended price change (%)", shrink=.8)
    ax.set_title("Recommended price move per station", fontsize=11)
    fig.tight_layout(); fig.savefig(out / "map.png", dpi=160); plt.close(fig)
