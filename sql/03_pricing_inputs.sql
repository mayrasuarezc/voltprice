-- Inputs of the price optimiser: trailing-28-day demand and current clean price per station x band.
CREATE OR REPLACE TABLE pricing_inputs AS
WITH last_day AS (SELECT max(date) AS d FROM band_clean)
SELECT b.station_id, b.band, s.country, s.power_kw, s.lat, s.lon, s.vat, s.cost, s.cap_band,
       sum(b.sessions) FILTER (WHERE b.date > d - INTERVAL 28 DAY) / 28.0                  AS q0,
       sum(b.kwh)      FILTER (WHERE b.date > d - INTERVAL 28 DAY)
         / nullif(sum(b.sessions) FILTER (WHERE b.date > d - INTERVAL 28 DAY), 0)           AS kwh_per_session,
       avg(b.price_clean) FILTER (WHERE b.date > d - INTERVAL 7 DAY)                        AS p0
FROM band_clean b JOIN stations s USING (station_id), last_day
GROUP BY ALL
HAVING q0 > 0;
