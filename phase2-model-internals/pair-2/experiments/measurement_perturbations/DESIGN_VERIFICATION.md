# Measurement design verification

The frozen design regenerated from the local station and INCA inputs. The
regenerated `design.json` and all eight tables matched the originals byte for
byte. The design ID is
`00f8e6383b0233eaf26f49dbc663071227b56036b652f12768b9f1ecd412ef85`.
The original design tables live under `data/tirex2-measurement-perturbations`.
`cases.csv` records exact point IDs and hourly origin indices. `pairs.csv` and
`draws.csv` record the controls and doses keyed by case ID. The design JSON
records the input and table SHA-256 hashes. [Published manifest](summary.json)

To reproduce the design from the repository root, use an environment with
NumPy, pandas, pyarrow, xarray and a NetCDF backend. The regeneration used
Python 3.14.10, NumPy 2.5.4, pandas 3.1.0, pyarrow 26.0.0, xarray 2026.9.0
and netCDF4 1.7.5. This step uses the local caches under
`data/austria_15km`, `data/austria_5km` and `data/tirex2-measurement-reference`.

```bash
scratch=$(mktemp -d)
pair=phase2-model-internals/pair-2
export PYTHONPATH="$pair${PYTHONPATH:+:$PYTHONPATH}"
runner=phase2_pair2.measurement_perturbations.run_measurement_perturbations
frozen=data/tirex2-measurement-perturbations
python -m "$runner" prepare --out "$scratch"
for path in "$scratch"/*; do
  cmp "$path" "$frozen/${path##*/}" || exit 1
done
```

## Station residuals and doses

An independent join of the cached station observations, quality archive, INCA
terrain grid and 5 km INCA series reproduced every reference row and residual.
The ten weeks were derived from the 40 development origin times. The join used
the exact top of the UTC hour and the station and substation IDs. All 23,520
station hours passed the quality checks. The flags present were 11 (3 rows),
12 (23,424), 21 (1) and 22 (92). The accepted set also permits flags 10 and 20.
There were zero ambiguous station hours, revised or out-of-range values, or
missing INCA values. The nearest eligible sampled INCA cells matched the saved
geometry assignments in both filters.

The residual starts with INCA temperature minus station temperature.
Development-only median offsets are removed in sequence by station, then
station and season, then station, season and mean solar hour. The required
minimum counts are 24, 24 and 5, respectively. All 35,280 rows across the two
filters matched the archived residuals. The same 70 development dates contribute
to both filters.

| Geometry limits | Stations | Station hours | Maximum distance / elevation difference | Exact zero residuals | Nonzero positive share | Signed q05 / q95 (°C) | Absolute q50 / q90 (°C) |
| --- | ---: | ---: | --- | ---: | ---: | --- | --- |
| 4 km / 250 m | 14 | 23,520 | 3.972 km / 230.1 m | 718 (3.05%) | 49.996% | −0.940 / +1.060 | 0.210 / 1.000 |
| 2.5 km / 125 m | 7 | 11,760 | 2.405 km / 100.2 m | 364 (3.10%) | 50.000% | −0.780 / +0.930 | 0.130 / 0.841 |

The primary absolute-tail ratio is 1.128 and the nonzero positive share is
within 0.0044 percentage points of 50%. Both pass the frozen symmetry rule
(tail ratio at most 1.25 and positive share within 10 percentage points).
Four independently seeded percentile draws per case, one per quartile,
reproduced both sets of magnitudes, including 69 exact-zero draws among the
2,400 evaluation draws in each filter. Each selected magnitude supplies both
signs to both positions for each pair. The two filters share the percentile
draws. The reference measures station–analysis disagreement, which can include
terrain and representativeness differences. [Reference support](reference_filters.csv)

The frozen tighter-filter draws are available for all 600 evaluation starts.
The 600 published forecast archives contain primary-filter perturbations.
A tighter-filter inference and score comparison requires using the archived
`tight_dose_1` through `tight_dose_4` values on those starts.

## Matched controls and raw edits

The independent check enumerated all ordered pairs of distinct candidate lags
from the raw INCA histories. It reproduced the pilot-fitted feature scales and
calipers and every chosen pair. The same-solar-hour controls were fixed at lags
57 and 58, 24 hours earlier than their respective edges. Both observations and
their five-hour neighborhoods were available in every evaluation case.

The balance columns give mean absolute differences of interior minus edge
across the available pairs. Each supported start supplies two pairs.

| Cohort | Interior controls | Supported starts | Temperature (°C) | Five-hour slope (°C/h) | Detrended variability (°C) | Solar offset (h) | Lag offset (h) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Ordinary | Matched, lags 37–60 | 300 | 1.820 | 0.370 | 0.096 | 3.520 | 9.817 |
| Ordinary | Nearby, lags 37–42 | 270 | 2.343 | 0.558 | 0.119 | 4.494 | 4.494 |
| Ordinary | Same solar hour | 300 | 2.511 | 0.402 | 0.205 | 0.000 | 24.000 |
| Pre-front | Matched, lags 37–60 | 300 | 2.420 | 0.431 | 0.113 | 3.265 | 13.052 |
| Pre-front | Nearby, lags 37–42 | 248 | 3.364 | 0.764 | 0.167 | 4.544 | 4.544 |
| Pre-front | Same solar hour | 300 | 2.656 | 0.445 | 0.245 | 0.000 | 24.000 |

Nearby controls reduce lag separation and lose 30 ordinary and 52 pre-front
starts. Same-solar-hour controls preserve sample support and exact local time
with wider differences in temperature and local variability. Primary matched
interior temperatures average 0.158 °C warmer than the edge in ordinary
weather and 0.505 °C warmer before fronts. [Full matching balance](matching_balance.csv)

The stored histories, 64-lead targets, assigned lags and draw magnitudes matched
their frozen sources in all 600 evaluation archives. Reapplying the single-hour
edit helper with these histories and doses reproduced every saved applied
delta for all available control variants. Across the 54,976 role and dose
combinations, 53,148 changed exactly one observed value at the designated lag.
There were 1,584 intentional zero-error combinations, whose forecasts equaled
the corresponding original, and 244 nonzero doses that rounded to zero at
float32 precision. The missing-value masks were preserved. The maximum absolute
rounding difference between the requested and applied error was
0.00000191 °C. These input-level checks use no new model forecasts.
[Raw edit implementation](../../phase2_pair2/measurement_perturbations/measurement_perturbation_inference.py)

## Case eligibility and dependence

The candidates were regenerated from the unchanged weather records. The
ordinary pool has 57,264 candidates, 55,625 feasible starts, and 15,619
feasible starts with the full history embargo. The front pool has 2,601
candidates from eight systems, with 2,517 feasible and 331 feasible under
the embargo. The failure categories can overlap. The original INCA data
have all first-day verification and both edge readings for the candidates
in these two pools. Of the ordinary candidates, 643 lack two matches and
1,008 have an origin gap below 64 hours. Of the front candidates, 61 lack
two matches. All 600 selected cases have complete observed first-day targets,
verified directly against the INCA cache. The ordinary verification windows
remain inside their respective UTC weeks and strictly outside ±36 hours of
every labeled national front peak. [Candidate counts](eligibility.csv)

The front audit was cross-checked from the national cold-front peaks and
the earliest local onset at each grid point in the half-open peak ±12-hour
window. All 300 selected pre-front starts are six hours before their respective
local onsets. Eight labeled systems were eligible before matching and all
eight supplied selected cases. The other eight exclusions follow the frozen
rule order.

| Excluded peak (UTC) | Local passages | Source check |
| --- | ---: | --- |
| 2025-10-04 23:00 | 268 | The derived start indices run from 82 to 100. The first possible start with a 672-hour history is index 672. |
| 2026-04-10 03:00 | 257 | A development front |
| 2026-06-02 21:00 | 350 | Touches the development week beginning June 1. The nearest development origin gap is 38 h. |
| 2026-06-04 22:00 | 362 | A development front |
| 2026-08-28 22:00 | 315 | A development front |
| 2026-09-05 03:00 | 358 | Touches the development week beginning August 31. The nearest development origin gap is 4 h. |
| 2026-09-14 03:00 | 213 | Touches the development week beginning September 14. The nearest development origin gap is 16 h. |
| 2026-09-16 23:00 | 268 | A development front |

The 64-hour gap rule applies after the development-week rule. The three
excluded systems that touch development weeks also have a gap below 64 hours.
[Published front audit](front_audit.csv)

| Cohort | Full 672 h embargo (starts) | Temporal history overlap (starts) | Maximum overlap (h) | Minimum origin gap (h) | Same-point history overlap (starts) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Ordinary | 80 | 220 | 605 | 67 | 4 |
| Pre-front | 38 | 262 | 586 | 86 | 9 |

Temporal overlap counts shared timestamps with any development history; the
same-point counts require the same INCA grid point. A full embargo would leave
10 of the sampled ordinary weeks and one of the sampled fronts in the selected
sample. The 28-day sensitivity aligns ordinary weeks to Monday-starting blocks
and assigns each front system intact using its national peak. Independent
assignment reproduced all 13 ordinary and six pre-front blocks, with zero
ordinary verification windows crossing those boundaries.

At 28-day weighting, the edge-minus-interior movement is +0.00720 °C
(paired 95% interval +0.00635 to +0.00815) in ordinary weather and +0.00844 °C
(+0.00681 to +0.01041) before fronts. All six practical score intervals
remain within their frozen margins. The eight leave-one-front-out **point
estimates** range from +0.00780 to +0.00886 °C for movement. Each uses seven
fronts, with 262 or 263 starts. [Sensitivity estimates](sensitivity.csv)

## Tighter geometry inference

The same 600 evaluation starts were rerun with the frozen tighter-reference doses. The first-day edge-minus-interior movement was +0.00583 °C [0.00521, 0.00647] in ordinary weather and +0.00662 °C [0.00560, 0.00787] before fronts. All six accuracy and calibration intervals remained within the original practical margins. The tighter reference has seven stations and 11,760 station-hours. [Scores](tight_reference_primary.csv) · [Case diagnostics](tight_reference_diagnostics.csv)
