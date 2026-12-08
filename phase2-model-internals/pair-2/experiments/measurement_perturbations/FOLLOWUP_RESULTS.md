# Held-out measurement scenarios

The evaluation covers September 2023 through August 2025 at the same 378 Austrian INCA grid points. The held-out weather record ends 721 hours before the original weather record starts. The cohort has one case per eligible ordinary week or front system, with a fully observed age-1 patch, two distinct matched interior anchors and complete verification through +24. The checkpoint, hourly sampling, 672-hour context, 64-hour horizon, 33-row CPU batch and four Torch threads match the original measurement run. [Held-out data and case protocol](followup/PROTOCOL.md) · [Frozen scenario protocol](followup/scenario_protocol.json) · [Case and dose manifest](followup/scenario_cases.csv)

Inference uses Python 3.11.18 and PyTorch 2.9.1+cpu on x86-64 with oneDNN enabled. The native context pads to 2,048 samples with a 32-sample patch. [Inference settings](followup/inference_environment.json)

## Frozen scenarios

The two edge anchors are lags 33 and 34. For each pair, the same perturbation is applied once at the edge anchor and once at its matched interior anchor, in two forecast trials. Longer offsets cover the anchor and consecutive older lags. The 12-hour comparisons require both interior anchors at lag 53 or newer so all touched observations stay within lags 33–64.

| Scenario | Raw edit | Ordinary cases / weeks | Pre-front cases / systems |
| --- | --- | ---: | ---: |
| Isolated error | Offset one observed reading using a single-hour residual magnitude | 100 / 100 | 38 / 38 |
| Missing reading | Replace one observed reading with NaN before native preprocessing | 100 / 100 | 38 / 38 |
| Three-hour error | Apply one constant offset to the anchor and two older hours | 100 / 100 | 38 / 38 |
| 12-hour persistent offset | Apply one constant offset to the anchor and 11 older hours | 76 / 76 | 22 / 22 |

The magnitude scenarios reuse each held-out case's four frozen percentile draws and apply both signs. The three-hour and 12-hour magnitudes come from the absolute mean adjusted station–grid disagreement in contiguous development windows. The reference comprises 23,296 three-hour windows and 22,288 12-hour windows. For each duration, the windows come from 14 stations and 70 unique ending dates. Their medians are 0.192 °C and 0.152 °C. These window-average values scale synthetic offsets. Station–grid disagreement also reflects siting and spatial representativeness.

The first-day edge-minus-interior contrasts use 4,000 paired block draws with seed 1907. The MAE, nine-quantile pinball and calibration margins are ±0.021814 °C, ±0.008682 °C and ±1 percentage point. Confidence intervals are marginal for each scenario and cohort.

Issuance-time analysis revisions require multiple versions of the same valid-hour analysis. The held-out cache has one historical INCA analysis series. GeoSphere separately catalogs its nowcasting resource as forecast data. Issuance revisions remain unevaluated. [GeoSphere resource catalog](https://github.com/Geosphere-Austria/dataset-api-docs/blob/main/src/user-guide/resource.md#inca-hourly)

## Reproduce the run

Acquire and freeze the held-out weather and cases first, then run the scenario stages from the repository root in the pinned CPU environment. The scenario freeze precedes inference and records eligible cases, doses, metrics, bootstrap settings and input and source hashes. Case archives are written atomically to the local held-out cache, so restarting inference resumes from the remaining cases. [Held-out data preparation](followup/PROTOCOL.md#reproduce-the-freeze) · [Scenario runner](../../phase2_pair2/measurement_perturbations/run_measurement_followup.py)

```bash
pair=phase2-model-internals/pair-2
export PYTHONPATH="$pair${PYTHONPATH:+:$PYTHONPATH}"
runner=phase2_pair2.measurement_perturbations.run_measurement_followup
python -m "$runner" freeze
python -m "$runner" infer
python -m "$runner" score
```

## Held-out results

The table gives the edge-minus-interior change in absolute median movement over leads +1–24, in °C, with paired 95% block intervals. One case represents each week or front system.

| Scenario | Ordinary | Pre-front |
| --- | --- | --- |
| Isolated error | +0.00847 [0.00667, 0.01069] | +0.00801 [0.00543, 0.01129] |
| Missing reading | +0.02704 [0.01748, 0.03710] | +0.01527 [0.00129, 0.02791] |
| Three-hour error | +0.00514 [0.00349, 0.00696] | +0.00670 [0.00179, 0.01248] |
| 12-hour offset | +0.00650 [0.00226, 0.01228] | +0.00229 [−0.00087, 0.00551] |

The isolated-error result retains a positive movement contrast in both cohorts. All 24 accuracy and calibration intervals fit inside the frozen margins except the ordinary missing-reading MAE interval, which reaches +0.02202 °C against the +0.02181 °C margin and is unresolved. The 12-hour pre-front movement interval includes zero. These are marginal scenario intervals, with no adjustment for multiple comparisons. The native differencing branch remained unchanged on all selected edits. [All scores](followup/primary.csv) · [Diagnostics](followup/diagnostics.csv) · [Archive checksums](followup/summary.json)
