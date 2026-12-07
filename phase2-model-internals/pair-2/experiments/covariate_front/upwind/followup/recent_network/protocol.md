# Recent cooling across the upwind network

We will compare a fitted single station, a station that confirmed in the last six observed hours, and agreement among three such stations separated by at least 35 km. Each station must have cooled at least 2 °C over three hours and confirmed an anomalous drop. Its fitted arrival time must agree within three hours. We will also refit using only recent crossings. We expect agreement to remove alerts caused by an older cooling episode. An abstention gives no change to the forecast.

We will replay the original long-lead station starts and add a start three hours before the verified local onset. Verification uses the event time to choose the short-lead diagnostic. The fit receives only observations dated before issuance. The non-front controls use the same hour of day shifts and a fixed pseudo-onset. We keep the three-hour timing tolerance. We count a drop of at least 0.20 °C in any seven-hour mean q50 relative to native TiRex-2 on the non-front controls.

Vienna uses two retrospective origins per event, three and nine hours before the local anomaly confirms. Nearby and distant station detections can be compared on the same clock. Non-front Vienna starts come from the same UTC hours in adjacent weeks.

We will fit regularized weather baselines on 2023–25 and evaluate on the separate 2022–23 archive and the eight Vienna events. Feature groups add observed upwind temperature, P0 changes and wind vectors in turn. We will compare arrival MAE and front-event probability. The feature test can establish incremental weather information. It does not show that the checkpoint reads that information in a native covariate row. Both historical archives have prior use.

## Vienna weather replay

The archive classifier improved long-lead discrimination when we supplied P0. We will now keep the frozen TiRex-2 target context and compare Vienna's local past-only pressure tendency and wind against the same channels with their latest 24 hours shifted back one day. Wind uses speed and the two vector components. The paired inputs share finite support. This tests whether the checkpoint turns recent weather information into a timed forecast change.

The strict archive non-front filter returned no matching Vienna controls in the first week sample. The Vienna replay now uses adjacent weeks out to four weeks, requires no confirmed 2 °C raw fall with an anomalous drop in the forecast, and caps observed cooling at the pseudo-onset. Those are quiet forecast windows under that rule. They can share synoptic systems with the Vienna fronts.

## Results

In the two 15 km archives, agreement reduced false cooling from 9/206 to 2/206. Timely forecasts fell from 9/82 to 6/82 at the three-hour origin and from 4/73 to 3/73 at the original longer origin. Keeping the same single-station pulse and changing only the agreement gate gave the same alert counts. The reduction came from abstention. The median agreed source-to-target gap was 5.5–7 hours for the three-hour starts and 11–12 hours for the long starts, depending on archive. These are retimings of labeled cases and share weather systems.

In Vienna, agreement timed zero of eight fronts at the three-hour origin and one of eight at the nine-hour origin. Both long-origin false coolings survived agreement in the four quiet windows. Vienna uses the verified anomaly anchors, including starts with earlier local anomalies. Its quiet windows use the relaxed local control screen described above.

Vienna's long-origin P0 tendency fell 1.10 hPa over three hours on front starts and rose 1.52 hPa on the quiet starts, by median. P0 improved event Brier from 0.198 to 0.151 (paired change −0.047 [−0.076, −0.015]). Local pressure gave most of that gain. The 2022–23 archive gave a smaller gain with an interval spanning zero. Wind speed and direction changes gave mixed increments over the thermal predictors, which already use wind to pick the upwind sector. The P0 gate removed one of the two Vienna long-lead false coolings and retained the false cooling in the 2022–23 long controls. TiRex-2's native past-only P0 row changed Vienna long-lead onset MAE by −0.055 °C [−0.146, +0.019] against shifted pressure. The model evidence supports at most a small effect under this encoding.

Calibration held out 12-week issue blocks with a 96-hour embargo. I changed the held-out verification clocks and confirmed that every predicted probability and arrival stayed identical.
