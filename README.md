# Dissolved oxygen early warning

[![tests](../../actions/workflows/tests.yml/badge.svg)](../../actions/workflows/tests.yml)

A machine-learning model that forecasts the daily minimum dissolved oxygen in
a stream one, three and seven days ahead, from the readings a monitoring
station already transmits. Each forecast comes with a calibrated interval and
the chance of falling below 5 mg/L, the level at which fish and other
aquatic life come under stress.

The model is trained on U.S. Geological Survey sensor records and scored
against the forecasts a practitioner would use without it. Where it does not
beat them, this page says so.

## Method

- **Data.** Daily minimum dissolved oxygen, daily mean water temperature and
  daily mean streamflow from USGS continuous monitoring stations. The daily
  minimum is the value that matters: oxygen falls overnight, and a stream
  with a healthy daily mean can still suffocate fish before dawn.
- **Inputs.** Only what is known on the day the forecast is issued: the last
  week and month of oxygen readings, water temperature and its recent
  change, the oxygen the water could hold at that temperature (saturation,
  from the Benson and Krause equation) and how far the stream is below it,
  streamflow and its recent change, and the time of year. A test checks that
  changing future values leaves the inputs untouched.
- **Model.** Gradient-boosted regression trees, one model per horizon,
  trained on all sites together. The model predicts the change from today's
  value, so it starts from persistence and learns corrections. It is given no
  site identity, which is what lets it forecast at a station it has never
  seen.
- **Baselines.**
  - *Persistence*: the minimum in a few days equals today's.
  - *Climatology*: the site's usual value for that time of year.
  - *Damped anomaly*: today's departure from the usual value, shrunk toward
    zero as the horizon grows. This is the classical statistical forecast
    and the one that matters. It needs years of history at the site.
- **Intervals.** Split conformal prediction: the model's errors in a held-out
  calibration year set the interval width, with no assumption about their
  distribution.

### How it is tested

Sites are split once, at random, into 83 known sites and 20 unseen sites.

| | Known sites | Unseen sites |
|---|---|---|
| Training, through 2020 | used | never used |
| Calibration, 2021 | used | never used |
| Test, 2022–2025 | scored | scored |

So every score below is on years the model has not seen, and the unseen-site
scores are on stations that contributed nothing to it.

## Results

The 109 longest-running stream records in the USGS archive were downloaded;
103 have at least 1,500 days of oxygen data since 2008 and are used:
582,000 site-days, of which 9.9% are below 5 mg/L. Reproduce with
`python experiments/fetch.py` then `python experiments/run_all.py`.

![Forecast skill](docs/figures/forecast_skill.png)

### Forecast error

Mean absolute error in mg/L, 2022–2025.

| Known sites (83) | 1 day | 3 days | 7 days |
|---|---|---|---|
| Persistence | 0.271 | 0.492 | 0.660 |
| Climatology | 0.687 | 0.685 | 0.684 |
| Damped anomaly | 0.275 | 0.466 | 0.570 |
| **Machine learning** | **0.249** | **0.443** | 0.571 |
| Error removed, against persistence | 7.9% | 10.0% | 13.5% |
| Error removed, against damped anomaly | 9.4% | 4.9% | −0.2% |
| Sites where the model beats persistence | 82% | 90% | 96% |

| Unseen sites (20) | 1 day | 3 days | 7 days |
|---|---|---|---|
| Persistence | 0.267 | 0.519 | 0.707 |
| **Machine learning** | **0.244** | **0.467** | **0.616** |
| Error removed, against persistence | 8.7% | 10.0% | 12.8% |
| Sites where the model beats persistence | 70% | 85% | 90% |

- **The gain is real and modest:** 8 to 14% less error than persistence.
- **At seven days the model only ties the classical forecast.** At a station
  with years of history, the damped-anomaly forecast is as accurate at a
  week's range as the model. The model's advantage over it is at one to three
  days.
- **The model works as well at stations it has never seen.** Skill at unseen
  sites matches skill at known ones. The classical forecast cannot be made
  there at all, because it needs the site's own history. This is the model's
  practical use: a newly installed sensor gets a working forecast from its
  first month.

### Intervals

| Nominal 90% interval | 1 day | 3 days | 7 days |
|---|---|---|---|
| Half-width (mg/L) | ±0.51 | ±0.92 | ±1.19 |
| Actual coverage, known sites | 88.3% | 88.2% | 88.4% |
| Actual coverage, unseen sites | 88.6% | 87.3% | 86.8% |

Coverage is two to three points short of nominal: errors in 2022–2025 ran
slightly larger than in the 2021 calibration year.

### Early warning

Most low-oxygen days follow a low-oxygen day, so "alarm if today is below 5"
is hard to beat and the model does not beat it by much: at three days it
catches 79% of low days with 82% of alarms correct, against 79% and 79% for
persistence.

The harder and more useful case is the **onset**: oxygen is acceptable today
and will be below 5 mg/L on the target day. Persistence cannot see one coming.
With the alarm level set so that 5% of days that stay safe raise an alarm:

| New episodes caught | 1 day | 3 days | 7 days |
|---|---|---|---|
| Machine learning, known sites | 78% | 72% | 64% |
| Damped anomaly, known sites | 74% | 66% | 61% |
| Machine learning, unseen sites | 86% | 76% | 73% |
| Ranking by today's reading, unseen sites | 86% | 67% | 55% |

At three days the model catches about three quarters of new episodes, at a
cost of roughly four alarms for each one caught. The margin over the simple
alternative is a few points at known sites and widens with the horizon at
unseen ones.

### What the model relies on

Shuffling one group of inputs at a time and measuring the added error
(mg/L, known sites):

| Inputs shuffled | 1 day | 3 days | 7 days |
|---|---|---|---|
| Recent oxygen readings | +2.69 | +2.47 | +2.32 |
| Temperature and saturation | +0.06 | +0.06 | +0.06 |
| Season | +0.01 | +0.04 | +0.13 |
| Streamflow | +0.01 | +0.02 | +0.02 |

The forecast is overwhelmingly a statement about the recent oxygen record.
Temperature and flow contribute little once that is known, and the time of
year matters more the further ahead the forecast looks.

## Use

```bash
pip install -e ".[dev]"
pytest

python experiments/fetch.py           # site records (see the note on rate limits below)
doforecast train                      # fit and save the three models
doforecast forecast USGS-02167716     # latest readings -> outlook
```

```python
from doforecast import features, models

table = features.build_many(records, horizon=3)      # records: {site: daily DataFrame}
forecaster = models.Forecaster(horizon=3).fit(training, calibration)
forecaster.predict(rows)
forecaster.interval(rows, coverage=0.9)
forecaster.probability_low(rows, threshold=5.0)
```

The USGS water data API limits callers without a key to a few hundred
requests an hour. When that allowance is used up, the downloader carries on
through the older NWIS service, which serves the same values more slowly.

## Limitations

- **No weather forecast is used.** The model sees only what the sensors have
  already recorded. A heat wave or a storm arriving tomorrow is invisible to
  it, which is the main reason skill is modest. Adding forecast air
  temperature and rainfall is the obvious next step.
- **Sharp swings are smoothed.** The example panel shows the forecast
  following the level of a volatile stream while missing its day-to-day
  spikes.
- **Not a representative sample.** These are the longest-running USGS oxygen
  records, and over a third of them are in Michigan and South Carolina.
  Unseen sites are unseen stations of the same kind, not a different kind of
  river.
- **Sensor faults pass through.** Readings outside physical limits are
  removed, but fouling and drift are not detected, and a faulty reading
  becomes a faulty forecast.
- **The alarm level was set on the test period** so that each method is
  compared at the same false-alarm rate. An operational level would be set in
  advance and would give somewhat different numbers.
- **One threshold.** 5 mg/L is a common criterion, but standards vary by
  state and by the species a water body is meant to support.
- **Not used operationally.** This is a research implementation and has not
  been run in a live monitoring system.

## Data source and method references

- U.S. Geological Survey. Water Data APIs and National Water Information
  System. <https://api.waterdata.usgs.gov>
- Benson, B. B., & Krause, D. (1984). The concentration and isotopic
  fractionation of oxygen dissolved in freshwater and seawater in equilibrium
  with the atmosphere. *Limnology and Oceanography*, 29, 620–632.
- Ke, G., et al. (2017). LightGBM: A highly efficient gradient boosting
  decision tree. *Advances in Neural Information Processing Systems*, 30.
  (the histogram method implemented in scikit-learn)
- Vovk, V., Gammerman, A., & Shafer, G. (2005). *Algorithmic Learning in a
  Random World*. Springer. (conformal prediction)

This project is not affiliated with or endorsed by the U.S. Geological Survey.

## Background

The tool is an implementation of the AI-integrated monitoring approach
described in:

> Rahaman, T. (2025). Smart Environmental Monitoring Systems for Air and Water
> Quality Management. *American Journal of Advanced Technology and Engineering
> Solutions*, 1(01), 1–19. https://doi.org/10.63125/a08zay47

## More

- [Methods note](docs/METHODS.md)
- [Runnable example](examples/quickstart.py)
- [Changelog](CHANGELOG.md)

## License

MIT. See [LICENSE](LICENSE).
