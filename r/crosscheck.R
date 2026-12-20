# Independent R cross-check of the Python elasticity estimates (fixest).
# Run from the project root AFTER `python run_all.py`:   Rscript r/crosscheck.R
# install.packages("fixest")   # only package needed
# NOTE: written but not executed by the author's build environment (R was not installed there).
suppressMessages(library(fixest))
sd  <- read.csv("data/station_day.csv")
st  <- read.csv("data/stations.csv")
pol <- unique(read.csv("data/policy_changes.csv")[, c("cohort", "effective_date")])
d <- merge(sd, st[, c("station_id", "power_kw", "cohort")], by = "station_id")
d <- merge(d, pol, by = "cohort", all.x = TRUE)
d$date <- as.Date(d$date); d$effective_date <- as.Date(d$effective_date)
d$treated_post <- as.integer(!is.na(d$effective_date) & d$date >= d$effective_date)
d$lq <- log(d$sessions); d$lp <- log(d$price_clean)

for (pw in sort(unique(d$power_kw))) {
  s <- d[d$power_kw == pw, ]
  naive <- feols(lq ~ lp | station_id + date, s, cluster = ~station_id)
  # policy go-live dummy as instrument for log price (staggered TWFE; Python uses clean stacked 2x2 DiD)
  iv <- feols(lq ~ 1 | station_id + date | lp ~ treated_post, s, cluster = ~station_id)
  cat(sprintf("%3d kW  naive %.2f | IV %.2f (se %.2f)\n", pw, coef(naive)["lp"], coef(iv)["fit_lp"], se(iv)["fit_lp"]))
}
