# Phase I findings and Phase II questions

Phase I examined TiRex-2 as a black box on hourly Austrian temperature forecasts. Across the experiments, the clearest pattern is that forecasts smooth abrupt and extreme temperature changes.

## Main findings

- **Forecast skill declines with lead time.** Across 336 forecast starts, TiRex-2 improved on the “same as yesterday” baseline by about 25% at 12 hours, but only 5% at 24 hours. Forecasts more than 2 °C from the observed value increased from 22% through 12 hours to 41% at hours 13–24.
- **Cold fronts are a major failure case.** TiRex-2 captures only about one fifth of the temperature drop and mainly reacts once cooling has begun. Three hours after passage it is about 5.3 °C too warm; its 10–90% interval covers only 32% of front cases, compared with 81% in normal weather.
- **Large temperature changes are damped in both directions.** In a systematic 15 km analysis, 7,890 strong-cooling forecasts averaged −7.09 °C observed change versus −0.92 °C predicted; 4,398 strong-warming forecasts averaged +6.52 °C observed versus +0.98 °C predicted. The resulting errors skew too warm during strong cooling and too cold during strong warming. Still, TiRex-2 beat last-value persistence in both strong-change groups (MAE 6.18 vs 7.09 °C for cooling; 5.54 vs 6.52 °C for warming); persistence was slightly better in stable conditions (0.92 vs 1.12 °C). The cooling bias appeared on all 32 dates with strong-cooling cases, although dates and locations are not independent weather events.
- **Past covariates have not shown a reliable benefit.** Local weather variables and neighbouring stations did not improve the tested front forecasts. Exploratory examples on the 5 km grid likewise showed no visible improvement from same-station or western-station covariates, but were not a systematic covariate test. Separate synthetic tests showed a strong response to *future* covariates, whose values are unavailable in real forecasting.
- **The history-use result is surprising.** The hours that influence forecasts show a repeated pattern about every **32 hours**. The measured importance ratio was 2.0 and above 1 in 97% of cases. This points to a strong structure in how the model uses its input history, not simply an effect of giving it more history. Longer histories and time inputs otherwise had little effect in the tested experiments. After a front has been observed, the model tends to retain the colder state.

## Phase II questions

Use internal states and gates to investigate these behaviors:

1. **Why are large changes damped?** What distinguishes strong cooling and warming from stable conditions, and which parts of the input history drive the forecast?
2. **Does internal uncertainty track event risk?** Why do forecast intervals cover normal weather reasonably well but miss most front cases?
3. **What produces the 32-hour history pattern?** Identify the lags and internal components behind it, why it emerges, and whether it is stable across seasons and locations.
4. **Getting spatial signal into the signal — feature engineering:** Could covariates built from *past* observations at upwind stations—such as wind-aligned station selection, spatial temperature gradients, or lagged upstream changes—help predict a cold front? Test whether useful spatial information is present but not expressed in the covariate format used so far.

We treat these as hypotheses for deeper analysis. The strong-change groups were assigned from the observed 24-hour outcome and overlapping forecasts share weather systems.
