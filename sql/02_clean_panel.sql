-- Repair untrusted displayed prices (carry the last trusted price forward), then
-- aggregate to a balanced station x day panel used by the econometrics.
CREATE OR REPLACE TABLE band_clean AS
SELECT d.station_id, d.date, d.band, d.sessions, d.kwh, d.price_displayed, d.price_charged,
       coalesce(
         last_value(CASE WHEN f.display_untrusted THEN NULL ELSE d.price_displayed END IGNORE NULLS)
           OVER (PARTITION BY d.station_id, d.band ORDER BY d.date ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW),
         quantile_cont(d.price_displayed, 0.5) OVER (PARTITION BY d.station_id, d.band)
       ) AS price_clean
FROM daily_band d JOIN integrity_flags f USING (station_id, date, band);

CREATE OR REPLACE TABLE station_day AS
SELECT b.station_id, b.date,
       sum(b.sessions)                                   AS sessions,
       sum(b.kwh)                                        AS kwh,
       sum(b.price_clean * b.sessions) / sum(b.sessions) AS price_clean,
       sum(b.kwh * b.price_charged / s.vat)              AS revenue_net,
       sum(b.kwh * (b.price_charged / s.vat - s.cost))   AS margin
FROM band_clean b JOIN stations s USING (station_id)
GROUP BY ALL
HAVING sum(b.sessions) > 0;
