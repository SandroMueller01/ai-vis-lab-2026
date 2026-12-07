# Upwind experiments

## Predictions before discovery

1. Restoring the cue-only projected edge should restore the paired forecast response in the 27-row Vienna layouts if variable competition explains the loss. Native-value mass restoration and fixed-weight value replacement separate weight from value effects. A small recovered forecast response would leave most of the warm error unexplained.
2. With the cue alone, an observed cooling contrast should reach the target through at least one source or receiver edge. If the receiver dominates, replacing its projected contribution should move onset-window cooling more than an equal-norm edit two tokens earlier. If source transfer dominates, earlier cuts and target recurrence should account for the response. A post-onset target donor and a delayed spatial copy check that a small real-weather effect isn't a dead output path.
3. Before ranking sites, score mean q50 at event hours −6 through −1 minus mean q50 at 0 through +6. Also score the first seven post-onset hours by MAE and signed q50 change. Use +0.20 °C as the minimum cooling-score gain, with a decrease in post-onset q50, improved MAE and a smaller absolute pre-onset shift than the post-onset change.
4. Use new cuts on June–July 15 km systems and the two Vienna pilots to discover a site. Reserve March–April 15 km systems for a frozen replay. All these systems have appeared in earlier work. Use a temporal embargo on full raw support, including Vienna, and match non-front controls inside the same partition.

## Timing and receiver test

The raw upwind rows increased blocked ridge MAE. We inspected cue age, distance, amplitude and coverage, then fitted a travel-time multiplier on the four discovery front starts. Travel alignment gave a small replay gain across three systems. The past-only synthetic copies changed cooling by under 0.10 °C in either direction. A known-future control established that the forecast can respond to a continuous covariate. The comparison used in the notebook is in `spatial_controls.csv`. The exploratory `synthetic_forecasts.csv` uses an earlier continuous-cue design.

We froze layer 8, token 63 before opening the historical spatial cohort. Its discovery projection was small and negative. The archived test asks whether the matched edge amplification produces a useful positive effect despite that pilot result. For the responsive known-future control, we predict that swapping the same receiver edge will account for part of its cooling if this cut lies on its main route. A small or reversed effect would place the control's larger response elsewhere in the checkpoint.

## Archive result

The 23-system receiver test gave +0.000275 °C cooling [−0.006725, +0.006304] and −0.002889 °C onset MAE [−0.010631, +0.005398]. The largest case gain was +0.030 °C. Removing the same observed edge difference changed cooling by −0.000212 °C on average. The matched off-route and non-front interventions also produced changes near zero. Resampling nine disjoint groups of overlapping raw windows gave a similar cooling interval.

In Vienna, the background rows cut attention mass and absolute cue contribution at layer 0. The keys and values retained their paired differences there. Restoring the cue-only edge moved the forecast gap in opposite directions in the two pilots. We discarded uniform suppression of the forecast response by western rows as an explanation for these cases.

In the 2,048-hour known-future positive control, the active cue lowered mean q50 by 6.47 °C. Swapping the layer-8 receiver edge back to its neutral-future value reduced the control's cooling score by 1.09 °C. The cut can carry a cooling response under that input design. The observed receiver edge accounts for essentially none of the missed cooling in the archived past-only cases. Stage replacements across the three discovery systems and the synthetic lag grid gave no stronger real-weather candidate to freeze on this archive.
