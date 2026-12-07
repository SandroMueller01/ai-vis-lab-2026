# Upwind mechanism follow-up

## Predictions before the first batch

1. A single receiver edit could miss cold influence that travels through several layers or cancels across paths. Swapping the entire target-query attention output should reproduce the native cue contrast. Swapping one layer group or token group could uncover cooling masked by another group. If every partial swap stays small, the tested groups account for little of the warm error.
2. The checkpoint routes a covariate with any observed future values through its reverse recurrent cell. We will force that route on a past-only cue without changing any input value or mask. We will also mute the reverse cell while retaining the learned forward/reverse combination. A larger aligned-minus-shifted effect under the forced route would implicate routing. A gain that persists when we mute the reverse cell would implicate the combination or its downstream use.
3. In a synthetic control, we will repeat the same source-to-target delay across history. At the final event, we will supply identical observed histories, vary where the last cue appears relative to issuance, and compare the two routes. If the checkpoint responds once the signal enters an observed future slot, we will move an issuance-only estimate of the cue into future slots and test the timed forecast, the route block, and non-front controls.

We will use the three 15 km discovery systems and the two Vienna pilots to develop the tests. The already inspected March–April and 2023–25 systems can measure transfer of a fixed design. We will label any use of them as archive replay. We retain the +0.20 °C onset-window minimum and report the seven-hour onset MAE and signed q50 changes.

## Predictions before the timing test

An observed upstream trajectory can occupy target-relative future slots without reading future weather. We will advect each node's departure from the preceding day onto the target clock and add it to the target's preceding-day trajectory. We will estimate lag from the observed wind or from each case's older history. Both paired arms will use the same local context, known-row history and forecast mask. The sham will move the spatial departure back one day. We expect a timed decrease if TiRex-2 uses the resulting forecast cue and that cue predicts the local front.

We will freeze scaling in the route block so future values cannot affect the forecast through fitted row statistics. We expect future-only differences to disappear when we disable reverse recurrence. A retrospective lag based on the verified arrival and an observed future target row will measure route capacity. Their scores will stay separate from the issuance-only comparison.

## Predictions before the reverse-state edit

With two synthetic histories at a 24-hour source lead, finite zero future slots increased paired cooling by 0.399 °C. Forcing the reverse cell on the original missing slots increased paired cooling by less. We will fix all scaler statistics and swap only the inputs that the reverse cell reads before the forecast receiver. Swapping the per-arm future prefixes should reproduce any effect from finite placeholders. If the same neutral-sham prefix in both arms restores the cue response, shared future context can prime the reverse state without carrying a new cue. We will check the swap in both directions and test a different set of synthetic backgrounds.

## Forecast baseline before the fresh replay

The first known-row proxy changed the forecast even when its spatial pulse was empty. Across the three discovery fronts, retrospective timing beat the shifted proxy but lost to native TiRex-2 on onset MAE. To test the spatial increment on the original baseline, we will add the q50 difference between the pulse and no-pulse runs to native q50. This leaves an abstention equal to native q50. We expect a better timed forecast if the pulse contributes independent information. We will report the raw known-row forecasts alongside this additive control and hold the timing method fixed on the June 2022–August 2023 archive.

## Forecasting skill check after the fresh clock replay

The network clock abstained on all four fresh systems. We will fit two fixed ridge forecasts on the 2023–25 archive and test them on the reused June 2022–August 2023 cases. One model uses local history and UTC time. The other adds past upwind observations. We predict that an informative precursor will improve the seven-hour error in the spatial forecast. The shifted-day upstream rows, native TiRex-2 and the same known-future layout with only the local ridge forecast will serve as controls. This check can distinguish weak predictability in the observed inputs from failure of the checkpoint to use a useful future representation. We will report it as a secondary analysis of the fresh archive.

## Donor check on the reused fresh cases

The plane forecast fell outside the tested window or lacked support for three fronts. In the fourth, it forecast hour +7 for an onset at +6, but the original upwind observation fell 33 hours from the fitted arrival at that station. We will test a different donor from the fitted cluster. This check can show whether the station choice caused the usable clock to abstain. It uses the same four cases again, so it remains exploratory.

## Results and scope

The whole-target attention swap reproduced the paired native forecast across all seven pilot and discovery cases. Across the three 15 km discovery fronts, adding the projected edges together changed cooling by −0.012 °C on average. No group recovered a large effect.

The retrospective observed pulse changed cooling by +2.15 °C in discovery. Blocking reverse recurrence at fixed scaling erased the paired forecast difference. Swapping the future inputs to the reverse cells reproduced the pulse response, with parts carried by each of the three layer groups. For neutral placeholders, full prefix swaps also reproduced the donor forecast on the four fresh weather systems. A shared neutral-sham prefix increased the synthetic response by +0.146 °C across eight new seeds. The corresponding fresh weather interaction was −0.078 °C.

In the fresh archive the onset-aligned pulse increased cooling by +1.51 °C [0.33, 3.38] and reduced onset MAE by 1.52 °C [−3.34, +0.03]. The same waveform placed earlier or later gave worse onset MAE. Retrospective placement induced +1.98 °C of cooling on the four non-front controls. The frozen issuance clock supplied no in-window pulses. An exploratory donor from the fitted cluster was available in one case. It improved onset MAE by 0.92 °C against native and worsened it by 0.86 °C against the shifted-day pulse. The supervised spatial ridge increased onset MAE by +0.12 °C over the local ridge. The reverse route can use a timed cue. These tests leave the translation from a past upstream observation to a useful local forecast cue unresolved.
