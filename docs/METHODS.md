# Methods note

This note records what the code computes, with the constants it uses and
where they live. Results are in the README.

## 1. Data

`data.SERIES` defines the three daily series read at each site:

| Name | USGS parameter | Statistic | Unit |
|---|---|---|---|
| `do_min` | 00300 | 00002, daily minimum | mg/L |
| `temp` | 00010 | 00003, daily mean | deg C |
| `flow` | 00060 | 00003, daily mean | cubic feet per second |

`data.long_records` keeps sites whose daily-minimum oxygen record spans at
least 8 years, was active on or after 2024-01-01, and whose station number
has at most 10 digits (stream gauges). `data.clean` removes oxygen outside
0 to 25 mg/L, temperature outside -1 to 45 deg C, and negative flow.
Records are placed on a continuous daily calendar from 2008-01-01, with
missing days as NaN.

## 2. Oxygen saturation

`features.oxygen_saturation` is the Benson and Krause (1984) equation for
fresh water at one atmosphere, with T in kelvin:

    ln C* = -139.34411 + 1.575701e5/T - 6.642308e7/T^2
            + 1.243800e10/T^3 - 8.621949e11/T^4

The **deficit** is C* minus the measured daily minimum. No correction is
made for elevation or salinity.

## 3. Features

`features.build` creates one row per day on which today's minimum and the
target both exist. All inputs use data up to and including the issue day:

- oxygen: today's minimum; lags of 1, 2, 3 and 6 days; 7-day mean and
  minimum; 30-day mean and standard deviation; 1- and 3-day change;
- temperature: today's mean; 1- and 3-day change; 7-day mean; saturation;
  deficit and its 7-day mean;
- streamflow as log(1 + flow): today's value; 1- and 3-day change; departure
  from the 30-day mean;
- season: sine and cosine of the day of year.

The target is the daily minimum `horizon` days later. `features.HORIZONS` =
(1, 3, 7). `features.latest` builds the same row for the most recent day
with a reading, for live use.

## 4. Baselines

- **Persistence**: the forecast equals today's minimum.
- **Climatology** (`models.Climatology`): the site's mean for each day of
  the year over the training period, smoothed with a centred 31-day circular
  window.
- **Damped anomaly** (`models.DampedAnomaly`): with a(t) the departure from
  climatology on day t,

      forecast(t + h) = climatology(t + h) + phi * a(t)

  where phi is the least-squares slope through the origin of a(t + h) on
  a(t) in the training data. At a site with no climatology it returns
  persistence.

## 5. Model

`models.Forecaster` fits scikit-learn's `HistGradientBoostingRegressor` to
the change, target minus today's minimum, and adds today's minimum back,
clipping at zero. Settings: 300 iterations, learning rate 0.06, 31 leaves,
at least 200 samples per leaf, L2 regularisation 1.0, fixed seed. One model
is fitted per horizon on all training sites together. Site identity is not
an input.

## 6. Prediction intervals

Split conformal prediction. With r_1 <= ... <= r_n the sorted absolute
errors on the calibration set, the half-width for coverage c is

    w = r_k,   k = ceil((n + 1) * c)

(`Forecaster.half_width`), and the interval is the forecast plus or minus w,
with the lower end clipped at zero. The width is the same for every
forecast at a given horizon.

`Forecaster.probability_low` converts the same error distribution into a
chance of falling below a threshold: with margin m = forecast - threshold and
q the share of calibration errors at least |m|, the chance is q/2 when
m >= 0 and 1 - q/2 otherwise. This treats errors as symmetric.

## 7. Scoring

`evaluate.py`:

- mean absolute error, and skill = 1 - MAE / MAE of a reference forecast;
- alarm scores: a forecast below `LOW_OXYGEN` = 5.0 mg/L is an alarm for an
  observed minimum below it; recall and precision follow;
- onset recall: among days at or above the threshold today, the share of
  those that fall below it on the target day and are flagged, with the alarm
  level set at the quantile of the score among days that stay safe which
  gives the stated false-alarm rate (5%);
- interval coverage.

Input importance in `experiments/run_all.py` shuffles one group of features
across rows and records the increase in error.

## 8. Experimental design

Sites are split at random (seed 0) into 80% known and 20% unseen. Training
uses known sites with targets before 2021-01-01; calibration uses known
sites in 2021; testing uses 2022 onward at both groups. A site needs at
least 1,500 days of oxygen data to be included.

## 9. Assumptions and failure modes

- Conformal coverage holds only if test errors resemble calibration errors.
  Measured coverage is two to three points below nominal.
- A constant interval width is too wide on calm days and too narrow on
  volatile ones.
- The onset alarm level is set on the test period.
- No weather forecast is used.
- Sensor fouling and drift are not detected.
- Where flow is not recorded the flow features are missing; the tree model
  handles missing values but learns nothing from flow at those sites.
