# Independent audit of time splits and forecast inputs

## Cohort and calendar cuts

I reproduced the historical 15 km cohort from the saved starts and counted 9,289 front starts and 85,013 quiet starts. Development contains 4,701 front starts and 45,141 quiet starts across 18 targets. The two historical archives each include 31 targets, 13 of which the development fit reserves.

| Boundary | Issue gap (h) | Verification to next input gap (h) |
| --- | ---: | ---: |
| 2022–23 to development | 744 | 48 |
| Development to 2025–26 | 1,464 | 768 |
| Minimum across 26 development folds | 726 | 30 |

I used inclusive forecast limits through issue +23 h and the 673 h input envelope from the one-hour latency check. I found zero shared weather IDs across adjacent archives and between training and validation in the development folds. The fallback 72 h bins can divide a weather system at the bin edge. These archives have prior use.

I checked that each eligible row's array index resolves to its stored issue time, with no gaps in the hourly array. I drew 8,192 starts each from the three 15 km archives with seed 20261207 and checked all 1,337 Vienna 5 km starts. The vectorized onset function recovered the stored labels from observed temperatures in all checked windows. It matched the scalar function on the first 512 checked windows per archive.

I joined the 9,289 native front forecasts to the cohort by start ID. The 679 starts shared with the prior model replay had the same predicted onsets and miss classes. Across the 24 leads, the maximum absolute difference in q50 was 0.0098 °C in 2022–23 and 0.0062 °C in 2025–26.

I found 13 system-ID disagreements across the 1,337 paired Vienna issue times before harmonization, including 3 of 63 pairs with fronts at both resolutions. The grid runner assigns both resolutions the 15 km Vienna system and calendar block at each issue.

## Issue-time inputs and masks

I checked the saved latest observation and source timestamps across all eligible, verifiable starts. The last observation equals issue −1 h. Every source timestamp agrees with its saved offset and precedes issue. Day-shifted sources end by issue −25 h.

The target-only and past-covariate calls receive history ending at issue −1 h. The runner reads the following 24 observations for scoring. The past-only pair keeps the target and source row fixed while replacing the source's final 64 h under a shared finite mask. The runner checks raw target equality, prepared finite masks and the realized differencing branch before sharing the shifted arm's scaling state. It repeats the forecast contrast under native scaling.

The pulse donor code masks any source slot at or after issue. In the matched timing comparison, the fitted time, diagnostic center and both offsets use the same donor samples. The fitted clock comes from the development probe. The diagnostic center uses verification onset for fronts and the fitted clock for quiet starts. The common support can depend on verified timing, so the fitted arm in this comparison is also retrospective. At a lead-1 onset the common mask can retain only offsets +3 and +4 before excluding missing donor readings.

The issuance-only pulse uses the fitted clock and the donor readings available at that clock. I checked a synthetic case in which five readings supported the issuance pulse and none supported the matched timing comparison. The input generator returned both issuance arms. Their input tensors stayed identical as I varied verification onset through leads 1, 3, 6 and 12, changed the label to quiet and raised post-issue temperatures by 1,000 °C. In a separate check, changing post-issue temperatures with labels and clocks fixed left both past-only inputs and all matched pulse inputs unchanged.

## Frozen historical sample

I reconstructed the population and draw totals for the 138 strata in 2022–23 and the 125 strata in 2025–26. All start IDs are unique. Each archive sample contains 482 fronts and 188 quiet starts across 31 targets. I checked every inclusion probability against draws divided by stratum size and every final weight against target weight divided by that probability. The 13 reserved target IDs and the historical system IDs are absent from development.

| Sample | Starts | Weather groups | Effective weather groups |
| --- | ---: | ---: | ---: |
| Fronts | 964 | 249 | 167.5 |
| Quiet | 376 | 211 | 162.9 |
| Fronts in reserved target blocks | 416 | 188 | 131.4 |
| Fronts without a visible cue | 302 | 173 | 123.8 |
| Fronts without an accepted fitted rule | 898 | 246 | 163.3 |

I computed effective group counts as squared total weight divided by the sum of squared group weights. The largest group accounts for 1.66% of front weight. The native outcome defines a stratum in historical replication. It does not enter the forecast or the edit.

I rebuilt each supported raw input from its target, donor and clock indices. The 2022–23 and 2025–26 samples contain 372 and 379 supported front past pairs and 326 and 332 supported front pulse pairs. Both past arms use the same finite mask and pre-edit history. Every retained pulse tensor agrees with the reconstructed donor reads and forecast slots, and its known covariate history equals target history. The common pulse mask retains the clock-center slot for 210 and 219 of those supported front starts.

I ran the pinned checkpoint on two synthetic starts and compared the batch and scalar paths for the center, reverse blocking and prefix replacement arms. The maximum q50 difference was 0.0025 °C. In the batch, replacing each intact arm's reverse prefix with its paired donor's saved prefix reproduced the donor q50 within 0.0015 °C. The two reverse-blocked arms differed by at most 0.000002 °C.

## Historical evaluation wave

I reproduced both 192-start orders from the archive-specific seeded permutations in the [confirmation freeze](confirmation.json). Each start in the 670-row archive sample has a conditional wave probability of 192/670. I passed mock forecasts through the score loader and checked that it multiplied the original inclusion probabilities by 192/670 and divided the original model weights by that factor. I used the sample metadata and mock forecasts for these checks.

| Archive | Class | Starts | Weather groups | Effective weather groups |
| --- | --- | ---: | ---: | ---: |
| 2022–23 | Front | 147 | 89 | 57.9 |
| 2022–23 | Quiet | 45 | 37 | 31.8 |
| 2025–26 | Front | 137 | 73 | 51.4 |
| 2025–26 | Quiet | 55 | 43 | 33.7 |

I rebuilt pulse eligibility from raw inputs for the 384 starts. The 2022–23 wave has 135 starts with both forms of support and the 2025–26 wave has 136. The remaining starts have neither, so the issuance-only support rule adds no starts in this wave. I checked the arm names and start IDs in 132 completed rows and found no arm omissions.

See the [grid replay protocol](protocol.md) for the frozen inputs and outcome definitions and the [generalization protocol](../generalization/protocol.md) for the eligibility and system grouping rules.
