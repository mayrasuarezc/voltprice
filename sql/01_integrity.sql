-- Price-integrity gate: three independent controls on every station x day x band.
--   recon : price charged on the invoice differs from the price displayed to the driver
--   peer  : displayed price is an extreme outlier vs. peers (same country, power class, band, day)
--   spike : one-day jump that reverses the next day (typo / decimal shift)
CREATE OR REPLACE TABLE integrity_flags AS
WITH base AS (
    SELECT d.*, s.country, s.power_kw,
           quantile_cont(d.price_displayed, 0.5) OVER (PARTITION BY s.country, s.power_kw, d.band, d.date) AS peer_med,
           lag(d.price_displayed)  OVER w AS prev_p,
           lead(d.price_displayed) OVER w AS next_p
    FROM daily_band d JOIN stations s USING (station_id)
    WINDOW w AS (PARTITION BY d.station_id, d.band ORDER BY d.date)
)
SELECT station_id, date, band,
       abs(ln(price_charged / price_displayed)) > 0.01                       AS recon_flag,
       abs(ln(price_displayed / peer_med)) > 0.7                             AS peer_flag,
       coalesce((ln(price_displayed / prev_p) >  0.25 AND ln(price_displayed / next_p) >  0.25)
             OR (ln(price_displayed / prev_p) < -0.25 AND ln(price_displayed / next_p) < -0.25), false) AS spike_flag,
       -- the *displayed* price is untrustworthy for modelling when peer or spike fire
       (abs(ln(price_displayed / peer_med)) > 0.7)
         OR coalesce((ln(price_displayed / prev_p) >  0.25 AND ln(price_displayed / next_p) >  0.25)
                  OR (ln(price_displayed / prev_p) < -0.25 AND ln(price_displayed / next_p) < -0.25), false) AS display_untrusted
FROM base;
