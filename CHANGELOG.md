# Changelog

All notable changes to this project are recorded here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/).

## [Unreleased]

### Added

- `examples/quickstart.py`: a runnable example that needs no downloads.
- `tests/test_examples.py`: runs the example as part of the test suite.
- `docs/METHODS.md`: methods note with formulas, constants and assumptions.
- This changelog.

## [0.1.0] - 2026-12-20

Initial release.

### Added

- USGS daily dissolved-oxygen, temperature and streamflow loader with rate-limit handling and a fallback service (`data.py`).
- Leak-free feature construction, including oxygen saturation from temperature (`features.py`).
- Gradient-boosted forecaster with split conformal intervals and low-oxygen probability; persistence, climatology and damped-anomaly baselines (`models.py`).
- Error, skill, alarm and onset scoring (`evaluate.py`).
- Command line interface (`doforecast train`, `doforecast forecast`).
- Evaluation on 103 stations, at known and unseen sites, with figure and result file.
- Test suite and continuous integration on Python 3.10 and 3.12.
