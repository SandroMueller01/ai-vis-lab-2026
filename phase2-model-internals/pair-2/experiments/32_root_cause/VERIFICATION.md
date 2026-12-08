# TiRex-2 historical and root-cause verification

## Original Phase I occlusion

Experiment 10 selected 40 ordinary starts from Experiment 2 and 40 six-hours-before-drop starts from Experiment 3. The second group was drawn from cases whose observed temperature dropped by at least 2 °C after the local onset. It used seed 0, a 672-hour univariate history, interior interpolation limited to three hours, and a 24-hour q50 forecast. The requested batch size was 128. Each case had 673 rows in order, starting with the original history and followed by one NaN at lag 1 through lag 672. A lag that was already missing stays missing. The expected NPZ effect axes are `[80 cases, 672 lags, 24 leads]` with absolute median change in °C. [Original notebook](../../../../phase1-model-behavior/pair-1/experiments/exp10_where_tirex_looks.ipynb)

The original `exp2_forecasts_50x48.npz`, `exp3_forecasts_30perfront.npz`, and `exp10_occlusion_40x2.npz` were absent from the documented location, the local data tree, and other accessible work directories checked for the exact names. The results directory has no tracked archive history. The public release lists weather tables and event labels. The saved group counts are 40 and 40. The original `point_id`, `start`, `group`, effect shape, checkpoint hash, source commit, and runtime could not be verified against a case-level archive. [Documented Phase I release contents](https://github.com/SandroMueller01/ai-vis-lab-2026/releases/tag/data-austria-15km)

Running just the selection code on the available INCA records reproduced all 48 displayed Experiment 2 starts and the 2,400 candidate count. It also reproduced Experiment 3's 16 accepted regional fronts, 5,672 station passages, and 450 selected starts across 15 fronts. Of the 450 starts, 269 pass Experiment 10's two-degree filter. The seed-0 selection from these reconstructed lists yields two groups of 40. The reconstructed CSV ordered as `group,point_id,start`, with ordinary rows before cold-front rows and UTC starts, has SHA-256 `0d9bcc6e0fb29f6db2668e8f7c978a95b09dbc111c1bf02692b829475ce243f0`. The absent archive leaves the historical effect-to-row join unverified. [Experiment 2 selection](../../../../phase1-model-behavior/pair-1/experiments/exp2_history_length.ipynb) · [Experiment 3 selection](../../../../phase1-model-behavior/pair-1/experiments/exp3_front_tells.ipynb)

The saved Plotly matrices support an aggregate check. Decoding the two last-week heatmaps and averaging each row across leads reproduced the first seven rows of the corresponding day-folded matrices exactly. The 28-day matrices give last-day and last-week shares of 12.31% and 34.70% for ordinary weather and 11.11% and 35.14% for cold fronts. These round to the displayed 12%/35% and 11%/35%. [Last-week display](../../../../phase1-model-behavior/pair-1/experiments/figures/exp10/exp10_lag_vs_forecast_hour.html) · [28-day display](../../../../phase1-model-behavior/pair-1/experiments/figures/exp10/exp10_days_folded.html)

Experiment 10 now resolves paths from the repository and accepts `TIREX_PHASE1_RESULTS` for a mounted archive. The cached path checks all three identity arrays in order and verifies the effect shape before plotting. A fresh run uses Phase I's `tirex-2==0.3.1` with a SHA-256-verified legacy snapshot and records its environment, file hashes, and row order in the result. The ordered-cache and mismatch paths passed with fixtures. The pinned checkpoint loaded on the local Phase I environment (Python 3.14.10, Torch 2.14.1+cpu) and forecast both an original synthetic history and its lag-33 occlusion. [Phase I dependency file](../../../../requirements.txt)

## Phase II historical replacements and patch alignment

The 80 replacement cases are identified by `case_id`, `point_id`, UTC `origin`, and `exp10` in the historical mask table. Each recorded origin matches its raw INCA hour. All 40 ordinary starts also match the saved Phase I grid forecasts by run index, point index, UTC origin, and tag. All 40 pre-front starts are six hours before the recorded station passage. Each Phase II pilot archive's interpolated history matches the raw-grid reconstruction. Its cached native, mask, and centered-probe q50 forecasts match the corresponding root-cause historical arrays exactly. These starts supply the historical comparison. [Replacement identities and results](historical_mask_metrics.csv) · [Design](design.json)

| Phase II replacement cohort | Cases | Last-day mask share | Last-week mask share | Mean per-case patch ratio after excluding lags 1–24 | Ratios above 1 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Ordinary | 40 | 11.87% | 35.35% | 1.868× | 40 |
| Pre-front | 40 | 10.88% | 33.95% | 2.142× | 38 |

Mask shares sum absolute `q50(masked) − q50(original)` over the indicated lags and all 24 leads, divided by the equivalent total over 672 lags. The ratio uses the two newest slot means divided by the mean over all 32 slot means after omitting the most recent 24 raw hours. The pilot saves the mask and temperature arms in increasing lag order, at up to 32 histories per forecast batch, with the nominal clean reference obtained separately. [Pilot intervention code](../../phase2_pair2/pilot/pilot_experiments.py) · [Saliency atlas](01_hourly_saliency.png)

Running an indexed ramp through the pinned tokenizer reproduced the archived mapping exactly at 672, 673, and 1,680 raw hours. The model pads histories on the left to 2,048 samples and includes 320 future placeholders. The input patches stay aligned to the last observed hour. At one-hour cadence a 32-sample patch spans 32 hourly readings. Slots are counted newest first. The model's value columns run oldest first and use zero-based indices. [Native coordinate trace](../../phase2_pair2/_32_root_cause/core.py) · [Smoke results](smoke.json)

| Input lag | Source token | Patch age | Slot | Value column |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 63 | 0 | 1 | 31 |
| 32 | 63 | 0 | 32 | 0 |
| 33 | 62 | 1 | 1 | 31 |
| 34 | 62 | 1 | 2 | 30 |
| 64 | 62 | 1 | 32 | 0 |
| 65 | 61 | 2 | 1 | 31 |

The last observed timestamp is one hour before the origin. Input lag `k` is origin minus `k` hours. Lead `+j` is origin plus `j−1` hours. Output receiver 63 covers +1 through +32 with channels 1 through 32. Receiver 64 begins at +33 with channel 1.

In the 80 replacements, shifting observed inputs by ±0.25 °C also gives an age-1 edge preference when comparing with the next four older slots and with the same UTC hour one day earlier at the same grid point. Averages below equally weight cases, then slots and leads +1 to +24. The outcome is the absolute q50 half-difference between warming and cooling. The UTC comparison is a same-solar-hour proxy at fixed longitude.

| Cohort | Edge lags 33–34 (°C) | Nearby lags 35–38 (°C) | Previous-day lags 57–58 (°C) |
| --- | ---: | ---: | ---: |
| Ordinary | 0.00992 | 0.00614 | 0.00394 |
| Pre-front | 0.01182 | 0.00611 | 0.00340 |

Across complete older patches, the centered ±0.25 °C response gives newest-two to patch-mean ratios of 2.115× and 2.204× in ordinary and pre-front starts. At ±1 °C the ratios are 1.724× and 1.829×. These descriptive contrasts use the replacement sample and its fixed doses. The measurement evaluation uses a separate matched comparison with station–grid disagreement draws.

In the two independent daily-cycle phases, the localized probe peaked at slot 1 at each tested cadence of 0.5, 1, and 2 hours per sample. Patch duration varied from 16 to 64 hours. Tapered daily probes peaked at slot 1 or 2 where available. Localized probes in the cooling and warming histories had positive newest-two excess and interior maxima. The residual-only eight-slot shifts moved peaks 1 and 2 to slots 9 and 10 in the two discovery examples, with signed shift correlations 0.988 and 0.978. Nonlinear-only shifts kept the native peak positions. In the held-out weather fits, mean localized-probe squared error across the 12 blocks was 0.00001119 °C² for the added 24-sample term and 0.00001134 °C² for the added 32-sample term. The synthetic and intervention results directly support sample-position dependence under their tested conditions. [Cadence](synthetic_cadence_metrics.csv) · [Shift controls](embedding_detail_controls.csv) · [Weather-phase validation](phase_validation.csv)

## Embedding confirmation and recurrent controls

The frozen confirmation set contains 40 distinct starts outside the replacement sample, with 20 ordinary starts in eight weeks and 20 pre-front starts in four front systems. The selected archive's ID, UTC origin, point, block, cohort, and interpolated input history matched the frozen records for each case. The replay used the levels branch in all 40 cases. The confirmation origins are 86–296 hours from the nearest discovery origin, leaving 376–586 hours of time overlap in their 672-hour histories. [Confirmation identities and overlap](case_split.csv) · [Block design](design.json)

The archive stores −0.125 and +0.125 scaled-input probes in sign order, then newest-first slots 1–32. Each permitted native batch contains at most 32 rows. Replay rows are ordered by the intervention, sign, and slot at their first use, with identical edits shared and untouched rows retained from native. The clean activation and presence flags stay fixed in these edits on the first older token. To reproduce the primary statistic, compute `(q50(plus) − q50(minus))/2` before taking absolute values, average within each slot over leads +1 to +24, and subtract the 32-slot mean from the mean of slots 1–2. The reduction relative to the interior shuffle is the within-case sham excess minus the intervention excess. Average cases within each block, weight blocks equally, and draw 5,000 block bootstrap replicates using seed 1907. The 95% interval uses the 2.5th and 97.5th percentiles. The independent computation reproduced estimates and interval endpoints to the published precision. [Replay code](../../phase2_pair2/_32_root_cause/embedding.py) · [Paired block estimates](embedding_block_estimates.csv)

| Quantity | Ordinary (20 cases, 8 weeks) | Pre-front (20 cases, 4 systems) |
| --- | ---: | ---: |
| Native excess (°C) | 0.01506 | 0.01124 |
| Interior sham excess (°C) | 0.01506 | 0.01124 |
| Equalized excess (°C) | −0.00271 | −0.00297 |
| Restored excess (°C) | 0.01535 | 0.01151 |
| Equalization reduction versus sham (°C), 95% interval | 0.01777 [0.01249, 0.02388] | 0.01421 [0.01107, 0.01735] |
| Same reduction, 28-day 95% interval | [0.01209, 0.02512] (7 blocks) | [0.01059, 0.01735] (3 blocks) |
| All-slot mean absolute response after equalization (°C) | 0.01810 | 0.01749 |
| All-slot response retained after equalization | 92.35% | 93.51% |
| Residual-only swap reduction versus sham (°C), 95% interval | 0.01561 [0.00923, 0.02270] | 0.00995 [−0.00302, 0.02184] |
| Nonlinear-only swap reduction versus sham (°C), 95% interval | 0.00288 [0.00119, 0.00486] | 0.00196 [0.00059, 0.00283] |

The archived matched-batch native activation replacements give exact age-1 q50 replay parity on the tested sign and slot checks. Four higher-coverage confirmation archives also store additive replay errors. Their maximum was 0.000011 °C over the first day and 0.000205 °C over 64 leads. Restoring the two newest norms increased excess relative to equalization by 0.01806 °C in ordinary weather and 0.01448 °C before fronts. The confirmed norm intervention and its sham support a contribution from input embedding gain. The residual-only swap provides stronger evidence in ordinary weather, with a pre-front interval that spans zero. [Embedding diagnostics](embedding_diagnostics.csv) · [Intervention figure](03_embedding_interventions.png)

The separate recurrent replays use 12 starts, one from each held-out block. Removal of the leading selected head (mLSTM layer 10, head 2, zero-based) changed native excess from 0.00910 to 0.00610 °C in ordinary weather and from 0.00780 to 0.00997 °C before fronts. Versus matched sham removal, the 95% effect intervals were [−0.04042, 0.00554] and [−0.05028, 0.13417] °C. The archives support transport through the tested head, with head dominance unresolved. [Frozen ranking](transport_plan.json) · [Recurrent contrasts](transport_block_estimates.csv)

## Runtime and source identities

The root-cause run used the pinned TiRex-2 source commit `9e9d19a1767845e986a084924ddb64eb1aa1c49a` and checkpoint revision `30788a311699acba7e6393ad9700ea7b7cb9bb2d`. The local replay environment was Python 3.11.18 and Torch 2.9.1+cpu. The archived root-cause runs used the eager CPU backend, one Torch thread for the 40 primary confirmation starts, a 672-hour history, a 64-lead horizon, and batches of at most 32. The cached 24-lead historical pilot preflight used two Torch threads and the same source and checkpoint pins. Command, SHA-256, runtime, thread count, and source/checkpoint revisions are available for each of the 219 root-cause NPZs. All 219 checksums matched. Regenerating the root-cause report in a temporary directory reproduced all 28 runner-generated artifacts byte for byte. [Archive inventory](archive_inventory.csv) · [Runtime settings](benchmark.json) · [Report runner](../../phase2_pair2/_32_root_cause/report.py)

| Local source or manifest | SHA-256 |
| --- | --- |
| Phase II checkpoint `config.json` | `e591152ebc5bd7245b5258cd26a52b57c1f6cfe60d6743111856ab0b12f7425e` |
| Phase II checkpoint `model.safetensors` | `17760e4eee4c14e0d8bad8b9d9ce6f5076aaeeb9d956a88b8e95cf1493a1c176` |
| Phase I fresh-run checkpoint `model-config.yaml` | `cddbe6d0be4919cb7b0cad747fb19a295264e129d1c0790cf62133b4cb5da727` |
| Phase I fresh-run checkpoint `model.ckpt` | `184b160ffbe4c01a26beeba14015ff3507c7497e1f3577114187bbc1d19fcac1` |
| `data/austria_15km/grid_long.parquet` | `7c0475f4f8d963db8dd5891f5e800e4b616bbc9731734fe83dea49671c11ce8c` |
| `data/austria_15km/points_with_labels.csv` | `0402a76e79f1525deff8e1b797958b0ee27a797a7ef09f630fc695e346757c86` |
| `data/austria_15km/tirex2_forecasts.npz` | `758e94b9808d465764cdbd432d11b761e663921fdc579c0574550a6b505c8dba` |
| `data/austria_15km/events.parquet` | `26d1dfb20abb0435823318f2b5a4e97c4f7989cd5b9e823cb03e9d4f0046d674` |
| `data/austria_15km/fronts.csv` | `8c2f3cefabaecefa7209ba1c3b95cc7e5b5b24a6f8c00f17d115fb2d843ce259` |
| `data/austria_5km/grid_long.parquet` | `66bc04ae4782ea4978bd2dcabe939415211bd7c7ae6847f7ae010c8cb91ad232` |
| `data/austria_5km/points_with_labels.csv` | `db21537f04e6201fe511530594cfe69984194bbe94188f3af000f1d402745743` |
| `data/tirex2-phase2/cases.csv` | `a74606867a0800e9b800e9af502292cda8dbdc27ea9b4607f5b4b93cfee33e20` |
| `data/tirex2-phase2/design.npz` | `cfeb59e3c75549b8e8075156d152b9690ae4c09ca6174870324cdc62abf1f39e` |
| `data/tirex2-phase2/phase1_case_join.csv` | `64a90c673bb3975e5fe81817467df93040215f4adbd235a0edc990b979d75fcb` |
| `data/tirex2-32-hour/split.csv` | `69789a5e972c747a8d8f67f8491a64f50639e9b028ee26e50a87e1c830b1e30c` |
| `data/tirex2-32-hour/design.json` | `ef31f609125dc6428e911f78fa0539b3d6e9bd7b41f1b2f1000e9268ad63766d` |
| `data/tirex2-32-hour/transport_plan.json` | `7286bcc1c53b0e3752123a74bb690072f5981015a827fa387213f2e33a1ef68e` |
