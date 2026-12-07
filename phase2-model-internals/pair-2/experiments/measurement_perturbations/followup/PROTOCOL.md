# Held-out INCA evaluation protocol

The follow-up uses an earlier two-year INCA-v1 window at the same 378 Austrian
15 km grid points. The acquired hours run from 2023-09-01 00:00 UTC through
2025-08-31 23:00 UTC. The previous weather period starts 2025-10-01 at 00:00
UTC. The 721-hour gap separates every held-out input and verification window
from the previous weather record. The follow-up keeps the checkpoint, 1 h
sampling, 672 h input and 64 h forecast horizon. [GeoSphere INCA-v1 API](https://data.hub.geosphere.at/en/dataset/inca-v1-1h-1km/resource/inca-v1-1h-1km-api-timeseries)

The existing event builder identifies front systems using historical INCA
temperature, pressure and precipitation. An ordinary candidate has its
24 scored hours inside one UTC week and outside ±36 h of every labeled
national front peak. The ordinary pool samples 12 points per permissible
origin. Pre-front candidates start 6 h before their point's local passage.
Both cohorts need the complete age-1 patch, two observed interior readings
with matching neighborhoods, and a complete 24-hour target. The original
development scales, calipers and station residual reference are fixed.

Select one case from each eligible ordinary week and front system. Process
blocks chronologically and, with seed 438671, sample uniformly among
candidates whose first-day targets do not overlap an earlier selection in
that cohort. Archive the selected case, controls, doses and candidate counts
before inference. The published quartile draw policy supplies each selected
start with four magnitudes from the same development residual distribution.
Apply both signs to both positions of each pair.

The primary output is the edge-minus-interior contrast aggregated over
leads +1 through +24 for q50 movement, MAE, nine-quantile pinball loss and the
calibration gap. Use the paired percentile interval from 4,000 block bootstrap
replicates with seed 1907. The bootstrap unit is the UTC week for ordinary
weather and the labeled system before fronts. Pool the quantile hit rates
before calculating the calibration gap within each replicate. Assess the
movement contrast against zero and the six verification score intervals
against the previously frozen practical margins.

| Verification score | Symmetric practical margin |
| --- | ---: |
| MAE | 0.0218136 °C |
| Pinball loss | 0.00868219 °C |
| Calibration gap | 0.01 probability |

This protocol specifies cohort-level, first-day comparisons. The additional
years sample the same region and data product. Each resampling block supplies
one matched location and origin.

## Frozen sample

The downloaded grid contains 6,631,632 rows for the 378 locations and 17,544
hours. One of the 39 labeled fronts had too little preceding history for any
start at its local passages. Its national peak was 2023-09-18 at 22:00 UTC.
Every block in the remaining candidate pool supplied a case.

| Cohort | Candidate starts | Eligible starts | Selected cases | Blocks |
| --- | ---: | ---: | ---: | ---: |
| Ordinary | 136,968 | 133,048 | 100 | 100 weeks |
| Pre-front | 10,630 | 10,420 | 38 | 38 systems |

All 138 selected starts have two distinct observed interior matches, a
complete age-1 patch and a complete first-day target. Their first-day
verification windows are disjoint. The archive identifies the exact cases
and data inputs by SHA-256. [Frozen cases](cases.csv) ·
[Eligibility counts](eligibility.csv) · [Acquisition inputs](inputs.json) ·
[Scoring protocol](freeze.json)

## Reproduce the freeze

Run from the repository root using the existing weather acquisition
environment with requests, xarray, NumPy, pandas and pyarrow. The acquisition
stores API CSVs by point batch and uses the existing event builder. The
previous measurement design and reference residuals must be available
locally. Each freeze records the weather, reference, source and case hashes.

```bash
pair=phase2-model-internals/pair-2
export PYTHONPATH="$pair${PYTHONPATH:+:$PYTHONPATH}"
runner=phase2_pair2.measurement_perturbations.prepare_measurement_followup
python -m "$runner" acquire
python -m "$runner" freeze
```
