# Independent measurement score verification

The standalone NumPy and pandas checker reads the frozen cases and forecast archives directly. Run it from the repository root with the INCA cache at `data/austria_15km` and the frozen study at `data/tirex2-measurement-perturbations`. [Independent scorer](../../phase2_pair2/measurement_perturbations/verify_measurement_scores.py) · [Pinned Phase II environment](../../README.md#reproduce-the-run)

```bash
PYTHONPATH=phase2-model-internals/pair-2 python -m phase2_pair2.measurement_perturbations.verify_measurement_scores
```

The script checked each archive identity against the evaluation protocol and case ID. All 600 archives matched the raw INCA targets at all 64 leads by point ID and UTC timestamp, including the complete first 24 leads used for the primary scores. It reproduced the published scores, 95% interval endpoints and replay contrasts within an absolute tolerance of 10⁻⁷. The per-lead plot cells matched within 3 × 10⁻⁷ °C, allowing for the original scorer's float32 rounding on per-lead pinball differences. [Published protocol and checksums](summary.json)

## Scoring and practical margins

The checker averages the two pairs, four magnitudes, both signs and leads +1–24 within each start, then averages starts within each weather block. It draws 4,000 paired block resamples with seed 1907, giving every ordinary week or front system equal weight within its cohort. Each draw uses the same block counts for the original, edge and interior forecasts. The calibration gap is the mean absolute deviation of the nine pooled strict hit rates from their nominal probabilities. The rates are pooled separately for each arm within every draw, then the gaps are subtracted.

The score checks agreed on inclusive q10–q90 coverage and strict `observation < forecast quantile` hits. There were no exact q10 or q90 boundary ties in the scored original, edge or interior forecasts. In a separate two-observation check, values exactly on q10 and q90 both counted as covered and each was excluded from its own quantile hit.

The MAE and pinball margins are 1% of their respective block-weighted scores on the 40 development original forecasts, spanning 12 cohort-specific blocks. The calibration margin is fixed at 1 percentage point. All six primary score intervals fit inside these margins. Both movement intervals sit above zero. Values are edge minus matched interior for +1–24. [Primary estimates and intervals](primary.csv)

| Metric | Ordinary, 300 starts / 38 weeks | Pre-front, 300 starts / 8 systems | Practical margin |
| --- | ---: | ---: | ---: |
| Absolute q50 movement (°C) | +0.007077 [0.006362, 0.007821] | +0.008420 [0.007126, 0.009923] | |
| Median MAE (°C) | +0.000425 [−0.000392, 0.001222] | −0.000671 [−0.002165, 0.000895] | ±0.021814 °C |
| Pinball loss (°C) | +0.000162 [−0.000126, 0.000456] | −0.000585 [−0.001347, 0.000192] | ±0.008682 °C |
| Calibration gap (pp) | −0.01260 [−0.03204, 0.01954] | −0.00894 [−0.01837, 0.00115] | ±1 pp |

Original q10–q90 coverage was 79.991% in ordinary weather and 49.405% pre-front, against the nominal 80%. In pre-front weather, 47.730% of observations fell below the original q10. The edge-minus-interior coverage difference was +0.0836 pp [0.0346, 0.1307] ordinary and +0.0951 pp [0.0476, 0.1418] pre-front. The small position effect and the large absolute shortfall in pre-front coverage describe different comparisons. [Interval metrics](interval_metrics.csv) · [Quantile reliability](reliability.csv)

## Forecast examples and full slot sweep

The displayed cases are closest to their cohort median case-level pinball contrast across all paired edits. Each plotted pair uses the positive second-stratum dose at lag 33 and its matched interior lag. The first-day q50 movement and pinball scores below are for that single displayed edit in each arm. [Forecast examples](01_three_forecasts.png)

| Cohort and case ID | Origin (UTC) | Matched lag / realized error | q50 movement, edge / interior (°C) | Pinball loss, edge / interior (°C) |
| --- | --- | ---: | ---: | ---: |
| Ordinary `1499_803` | 2025-11-03 11:00 | 37 / +0.075000 °C | 0.000687 / 0.001779 | 0.452543 / 0.452723 |
| Pre-front `2551_4808` | 2026-04-19 08:00 | 53 / +0.085000 °C | 0.006819 / 0.002834 | 0.797087 / 0.797706 |

The independent reduction reproduced all 32 × 64 slot/lead cells at both doses, and the matched per-lead curves through the +32/+33 output patch transition. The sweep has one start per block, 38 ordinary and 8 pre-front. The +1–24 mean movement difference between slots 1–2 and slots 3–32 was +0.00517 °C at the typical dose and +0.01461 °C at the upper dose in ordinary weather. It was +0.00291 °C and +0.01504 °C pre-front. Both signs contribute to each mean. These are descriptive estimates with a different comparator from the matched primary score. [Slot-by-lead data](sweep.csv) · [Matched lead contrasts](matched_leads.csv)

## Dependence sensitivity

With 28-day grouping there were 13 ordinary and six pre-front blocks, each retaining the full 300 starts. Every original weather block stayed intact. The movement contrasts were +0.007202 °C [0.006352, 0.008154] and +0.008438 °C [0.006813, 0.010408], respectively. All three practical score intervals stayed within their respective margins in each cohort. The eight pre-front leave-one-system-out movement estimates ranged from +0.007804 to +0.008862 °C. These are point estimates with seven front systems retained each time. [Block sensitivity](sensitivity.csv)

## Embedding replay

The archived no-op and clean parity diagnostics were exactly zero for the 46 replay cases. Each cohort contributes one case per block. The ordinary and pre-front sham movement contrasts remained close to their paired native values. Norm equalization reduced the edge-minus-interior movement gap, and restoring the native edge norm with the interior held equalized increased the gap. The recovered share divides restored minus equalized by native minus equalized. Both differences use the same paired draws and the denominator was positive in every draw. The ratio intervals are additional 95% percentile intervals from those draws. [Replay arms](robustness.csv) · [Restored versus equalized](mechanism_recovery.csv)

| Cohort | Cases / blocks | Native (°C) | Equalized (°C) | Sham (°C) | Restored (°C) | Restored minus equalized (°C), 95% CI | Removed gap recovered, 95% CI |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Ordinary | 38 / 38 | +0.005569 | −0.002241 | +0.005922 | +0.000942 | +0.003182 [0.002650, 0.003743] | 40.75% [36.67%, 44.80%] |
| Pre-front | 8 / 8 | +0.006037 | −0.003220 | +0.006376 | +0.000227 | +0.003447 [0.002463, 0.004718] | 37.24% [27.58%, 51.76%] |
