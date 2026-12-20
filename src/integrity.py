"""Evaluate the price-integrity controls against the injected (hidden) anomaly labels."""
from __future__ import annotations

import pandas as pd

TYPES = ["charged_vat_missing", "charged_unit_x10", "stale_tariff", "display_decimal_shift", "display_fat_finger"]


def evaluate(con) -> dict:
    df = con.sql("""
        SELECT f.*, coalesce(t.anomaly_type, '') AS truth,
               d.kwh * (d.price_displayed - d.price_charged) / s.vat AS leak_net
        FROM integrity_flags f
        JOIN daily_band d USING (station_id, date, band)
        JOIN stations s USING (station_id)
        LEFT JOIN truth_anomalies t USING (station_id, date, band)""").df()
    df["flagged"] = df.recon_flag | df.peer_flag | df.spike_flag
    df["is_anom"] = df.truth != ""
    tp = int((df.flagged & df.is_anom).sum()); fp = int((df.flagged & ~df.is_anom).sum())
    fn = int((~df.flagged & df.is_anom).sum())
    rows = []
    for t in TYPES:
        s = df[df.truth == t]
        rows.append(dict(type=t, n=int(len(s)), recall=float(s.flagged.mean()) if len(s) else None,
                         recon=float(s.recon_flag.mean()) if len(s) else None,
                         peer=float(s.peer_flag.mean()) if len(s) else None,
                         spike=float(s.spike_flag.mean()) if len(s) else None))
    undercharge = df.loc[df.recon_flag & ~df.display_untrusted & (df.leak_net > 0), "leak_net"].sum()
    return dict(
        rows=len(df), anomalies=int(df.is_anom.sum()), flagged=int(df.flagged.sum()),
        precision=tp / max(tp + fp, 1), recall=tp / max(tp + fn, 1), false_positives=fp,
        by_type=rows, revenue_leak_net_eur=float(undercharge))
