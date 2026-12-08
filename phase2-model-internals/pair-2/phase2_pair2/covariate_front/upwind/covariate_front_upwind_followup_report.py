"""Write the reader notebook around the reverse route and the timed pulse test."""

import json

import pandas as pd

from phase2_pair2.covariate_front.covariate_front_weather import cluster_stats

from .covariate_front_upwind_followup_figures import figures


def metric(estimates, variant, contrast, measure, cohort="front"):
    values = estimates.query(
        "variant == @variant and contrast == @contrast and metric == @measure and cohort == @cohort"
    )
    return values.iloc[0] if not values.empty else None


def interval(row, digits=2):
    if row is None:
        return "unavailable"
    mean = f"{row['mean']:+.{digits}f}"
    if pd.isna(row.lower95):
        return mean
    return f"{mean} [{row.lower95:+.{digits}f}, {row.upper95:+.{digits}f}]"


def station_update(out, markdown):
    results = out / "station_selection"
    if not (results / "effects.csv").exists() or not (results / "in_window/effects.csv").exists():
        return []
    primary = pd.read_csv(results / "effects.csv")
    stress = pd.read_csv(results / "in_window/effects.csv")
    vienna = pd.read_csv(results / "vienna_arrivals.csv").query("role == 'Issuance-time upwind'")
    closest = vienna.sort_values("dist_km").drop_duplicates("rank")
    fitted = primary.query("kind == 'front' and method == 'fitted'")
    found = fitted[fitted.issued]
    timely = fitted[fitted.on_time]
    earliest = primary.query("kind == 'front' and method == 'earliest_network'")
    recent = primary.query("kind == 'front' and method == 'recent_network'")
    controls = primary.query("kind == 'nonfront' and method == 'fitted'")
    pulse_controls = stress.query("kind == 'nonfront' and method == 'fitted'")
    stress_false = pulse_controls.any_seven_hour_q50_drop_c.ge(.20).sum()
    gap = found.observed_gap_h
    before = -found.cue_h
    earliest_gap = fitted.original_gap_h.median()
    pilots = vienna.query("rank in [3, 7] and confirmed_at_issue and observed_3h_fall_c >= 7")
    lead = pilots.same_day_anomaly_gap_h
    fall = pilots.observed_3h_fall_c
    return [markdown(f"""
**Station choice.** With the same station network, the fitted donor landed within three hours on
{len(timely)}/{len(fitted)} front starts ({timely.system.nunique()} systems), the earliest hit on
{int(earliest.on_time.sum())}, and the latest on {int(recent.on_time.sum())}. Fitted donors confirmed
{before.min():.0f}–{before.max():.0f} hours before issuance and {gap.min():.0f}–{gap.max():.0f} hours before
local onset. The original earliest cue led by a median of {earliest_gap:.0f} hours. The fitted rule abstained on
all {len(controls)} non-front starts. Fitting only future arrivals lowered seven-hour mean q50 by at least
0.20 °C in {int(stress_false)}/{len(pulse_controls)} non-front starts.
[Station-selection replay](upwind/followup/station_selection/effects.csv) · [Forecast-window check](upwind/followup/station_selection/in_window/effects.csv)

**Vienna.** The nearest selected upwind station led the local anomaly by a median of
{closest.same_day_anomaly_gap_h.median():.1f} hours across eight events. Three pilot cues fell
{fall.min():.1f}–{fall.max():.1f} °C over three hours, {lead.min():.0f}–{lead.max():.0f} hours before Vienna's
anomaly confirmed. Vienna had already cooled by 5.1 °C in the last six observed hours in rank 3.
[Vienna station timings](upwind/followup/station_selection/vienna_arrivals.csv)
""")]


def recent_update(out, markdown):
    results = out / "recent_network"
    if not (results / "feature_estimates.csv").exists() or not (results / "vienna_past_weather_estimates.csv").exists():
        return []
    clocks = pd.read_csv(results / "clocks.csv")
    archived = clocks[clocks.archive.ne("Vienna")]
    quiet = archived[archived.kind.eq("nonfront")].groupby("method").false_cooling.agg(["sum", "size"])
    timing = archived[archived.kind.eq("front")].groupby("method").timely.agg(["sum", "size"])
    vienna = clocks.query("archive == 'Vienna' and method == 'agreement'")
    local = vienna[vienna.kind.eq("front")].groupby("lead_group").timely.agg(["sum", "size"])
    quiet_vienna = vienna.query("kind == 'nonfront' and lead_group == 'long'")
    probe = pd.read_csv(results / "feature_estimates.csv").query(
        "archive == 'Vienna' and lead_group == 'long'"
    ).set_index("arm")
    control_gate = pd.read_csv(results / "feature_gate.csv").query(
        "archive == 'Vienna' and lead_group == 'long' and kind == 'nonfront' "
        "and method == 'agreement' and gate == 'thermal_P0'"
    ).iloc[0]
    signals = pd.read_csv(results / "feature_signals.csv").query(
        "archive == 'Vienna' and lead_group == 'long'"
    ).set_index("kind")
    native = pd.read_csv(results / "vienna_past_weather_estimates.csv").query(
        "arm == 'P0' and lead_group == 'long' and kind == 'front' and metric == 'onset_mae_vs_shifted_c'"
    ).iloc[0]
    return [markdown(f"""
**Recent agreement.** Requiring three separated stations reduced false cooling from
{quiet.loc['single', 'sum']}/{quiet.loc['single', 'size']} to {quiet.loc['agreement', 'sum']}/{quiet.loc['agreement', 'size']}
on archived non-front starts. Timely front alerts fell from {timing.loc['single', 'sum']}/{timing.loc['single', 'size']}
to {timing.loc['agreement', 'sum']}/{timing.loc['agreement', 'size']}. In Vienna, agreement timed
{local.loc['short', 'sum']}/{local.loc['short', 'size']} fronts from three hours out and
{local.loc['long', 'sum']}/{local.loc['long', 'size']} from nine hours out. It still cooled
{int(quiet_vienna.false_cooling.sum())}/{len(quiet_vienna)} nine-hour control windows. These starts use retrospective event clocks.
[Recent-network replay](upwind/followup/recent_network/clock_estimates.csv)

**Pressure and wind.** At Vienna's nine-hour origin, median local P0 changed by
{signals.loc['front', 'P0_P0_change_3h']:+.1f} hPa over three hours on fronts and
{signals.loc['nonfront', 'P0_P0_change_3h']:+.1f} hPa on quiet windows. Adding P0 improved event Brier score
from {probe.loc['thermal', 'brier']:.3f} to {probe.loc['thermal_P0', 'brier']:.3f}. Adding wind alone gave
{probe.loc['thermal_wind', 'brier']:.3f}. The P0 gate left {int(control_gate.gated_false_cooling)} of
{int(control_gate.before_false_cooling)} false cooling cases. Past-only P0 changed TiRex-2 onset MAE by
{interval(native)} °C versus shifted pressure. P0 helped identify fronts in this small sample.
[Feature comparisons](upwind/followup/recent_network/feature_estimates.csv) · [Native weather replay](upwind/followup/recent_network/vienna_past_weather_estimates.csv)
""")]


def read(base, markdown, code, image, setup):
    out = base / "upwind/followup"
    case_id = figures(out)
    estimates = pd.read_csv(out / "timing_fresh_estimates.csv")
    archived = pd.read_csv(out / "timing_historical_estimates.csv")
    ridge_replay = pd.read_csv(out / "ridge_fresh_summary.csv")
    alternative_donor = pd.read_csv(out / "coherent_donor_forecasts.csv").set_index("arm")
    effects = pd.read_csv(out / "timing_fresh_effects.csv")
    fresh = pd.read_csv(out / "fresh_cases.csv")
    main_case = fresh[fresh.case_id.eq(case_id)].iloc[0]
    frozen = pd.read_csv(base / "upwind/historical_estimates.csv")
    old_edit = frozen.query("metric == 'delta_cooling_c' and arm == 'rescue' and cluster == 'system' and cohort == 'front'").iloc[0]
    p = "plane_anchored"
    v = "oracle_clock_anchored"
    n = "relative_to_native"
    cm = "cooling_c"
    em = "onset_mae_c"
    pm = "post_q50_c"
    plane = metric(estimates, p, n, cm)
    plane_mae = metric(estimates, p, n, em)
    wind_cooling = metric(estimates, "wind_anchored", n, cm)
    wind_mae = metric(estimates, "wind_anchored", n, em)
    exact = metric(estimates, v, n, cm)
    exact_mae = metric(estimates, v, n, em)
    exact_post = metric(estimates, v, n, pm)
    exact_pre = metric(estimates, v, n, "pre_q50_c")
    group_values = effects.query("variant == @v and contrast == @n and cohort == 'front'").merge(
        fresh[["case_id", "support_first", "support_last"]], on="case_id"
    ).sort_values("support_first")
    first = pd.to_datetime(group_values.support_first, utc=True)
    last = pd.to_datetime(group_values.support_last, utc=True)
    window_group = first.gt(last.cummax().shift()).cumsum()
    sensitivity = pd.Series(cluster_stats(group_values.cooling_c, window_group))
    oracle_control = metric(estimates, v, n, cm, "control")
    plane_control = metric(estimates, p, n, cm, "control")
    plane_control_mae = metric(estimates, p, n, em, "control")
    early = metric(estimates, v, "same_pulse_vs_early", cm)
    late = metric(estimates, v, "same_pulse_vs_late", cm)
    early_mae = metric(estimates, v, "same_pulse_vs_early", em)
    late_mae = metric(estimates, v, "same_pulse_vs_late", em)
    historic_exact = metric(archived, v, n, cm)
    historic_mae = metric(archived, v, n, em)
    plane_paired = metric(estimates, p, "paired", cm)
    oracle_count = int(exact.n_blocks)
    early_forecasts = pd.read_csv(out / "distributed_discovery.csv").query("cohort == 'front'")
    inputs = early_forecasts[early_forecasts.variant.eq("distributed")].pivot(index="case_id", columns="arm",
                                                                              values="cooling_c")
    all_edges = early_forecasts[early_forecasts.arm.eq("edge_add") & early_forecasts.variant.eq("all_projected_edges")]
    edges = all_edges.cooling_c - all_edges.case_id.map(inputs.aligned)
    replayed = early_forecasts[(early_forecasts.arm == "recovery") & early_forecasts.variant.eq(
        "all_target_output"
    )].set_index("case_id").cooling_c
    native_gap = inputs.aligned - inputs.shifted
    assert (replayed == inputs.aligned.reindex(replayed.index)).all()
    pulse = pd.read_csv(out / "boundary_pulse_discovery.csv").query("cohort == 'front'")
    pulse_gap = pulse.query("variant == 'native'").pivot(index="case_id", columns="arm", values="cooling_c")
    reverse_effect = pulse_gap.aligned - pulse_gap.shifted
    muted = pulse.query("variant == 'reverse_blocked'").pivot(index="case_id", columns="arm", values="cooling_c")
    blocked = muted.aligned - muted.shifted
    prefix = pulse.query("variant == 'prefix_all' and arm == 'recovery'")
    assert (prefix.cooling_c == prefix.case_id.map(pulse_gap.aligned)).all()
    segments = {}
    for part in ("first", "early", "middle", "late"):
        sub = pulse[
            pulse.variant.eq(f"prefix_{part}") & pulse.arm.eq("recovery")
        ]
        segments[part] = (sub.cooling_c - sub.case_id.map(pulse_gap.shifted)).mean()
    synthetic = pd.read_csv(out / "boundary_synthetic_replay_effects.csv").pivot(
        index="case_id", columns="variant", values="cooling_c"
    )
    fresh_route = pd.read_csv(out / "boundary_fresh_interactions.csv")
    fresh_route = fresh_route.query(
        "cohort == 'front' and metric == 'cooling_c' and variant == 'common_neutral_into_missing' "
        "and reference == 'missing'"
    ).iloc[0]
    route_forecasts = pd.read_csv(out / "boundary_fresh.csv")
    route_parity = route_forecasts.parity_max_abs_c.max()
    main_plane = effects.query("variant == @p and contrast == @n and cohort == 'front'")
    issued = main_plane.timed_proxy_hours.gt(0)
    n_plane = int(issued.sum())
    plane_error = main_plane.loc[issued, "anchor_error"].abs().median()
    plane_text = (f"The issuance-only clock placed a pulse in {n_plane} of {oracle_count} systems. Its median "
                  f"absolute timing error among those cases was {plane_error:.1f} hours."
                  if n_plane else "The issuance-only clock placed no pulses within the forecast window.")
    control_text = (
        f"On {int(oracle_control.n_blocks)} matched non-front controls, retrospective placement changed cooling by "
        f"{interval(oracle_control)} °C. The issuance-only clock changed cooling by {interval(plane_control)} °C "
        f"and onset-window MAE by {interval(plane_control_mae)} °C."
        if oracle_control is not None else "The fresh selection yielded no paired non-front controls."
    )
    ridge = json.loads((base / "upwind/travel_ridge.json").read_text())
    ridge_gain = ridge_replay[
        ridge_replay.scope.eq("matched_front") & ridge_replay.contrast.eq("spatial_ridge – local_ridge")
        & ridge_replay.metric.eq("mae_onset_c")
    ].iloc[0]
    ridge_routed = ridge_replay[
        ridge_replay.scope.eq("front") & ridge_replay.contrast.eq("routed_ridge – native")
        & ridge_replay.metric.eq("onset_mae_c")
    ].iloc[0]
    legacy = pd.read_csv(base / "upwind/vienna_reproduction.csv")
    pilot = legacy[legacy.layer.eq(0)].pivot(index="rank", columns="arm", values="cooling_attention_mass_aligned")
    return [
        markdown(f"""
# Why a past upwind cue rarely cools TiRex-2’s forecast

**The frozen checkpoint gave the observed past-only signal little influence across the full target-attention path.**
It responded to a pulse derived from observed upwind temperature when we placed it on the forecast clock.
In discovery, that response traveled through the covariate's reverse recurrence. The timing control exposed
a capacity to cool and a risk of cooling on non-front days.

Across **{oracle_count} fresh weather systems**, adding the pulse at the verified onset changed cooling by
**{interval(exact)} °C** and seven-hour onset MAE by **{interval(exact_mae)} °C** relative to the native forecast.
This timing control uses the realized local onset. The issuance-only clock changed cooling by
**{interval(plane)} °C** and onset MAE by **{interval(plane_mae)} °C**. Intervals use weather-system resampling.
[Frozen timing protocol](upwind/followup/timing_protocol.json) · [Fresh paired estimates](upwind/followup/timing_fresh_estimates.csv)
"""),
        setup,
        markdown(f"""
## A real precursor and an uncertain clock

Phase I's 15 km temperature-only replay captured 21.1% of the observed drop in 269 eligible station starts.
In the original northwest rings, local cooling was already visible in 255 of 288 starts with an early upstream
signal. In Vienna ranks 3 and 7, cooling was visible upwind before the local crossing. Adding 27 western rows
reduced the layer-0 upwind attention mass from {pilot.cooling_alone.mean():.3f} to
{pilot.plus_western_weather.mean():.3f}. Restoring that edge produced small forecast changes with opposite signs in
the two pilots.

For each comparison we fixed the target's 672-hour context and first forecast hour. We chose the upstream row
from wind, distance, coverage, and cooling observed by issuance. We marked arrival at the second consecutive
hour with a trailing three-hour anomaly at or below −2 °C. We used the realized local crossing to define the
scoring windows. The fresh June 2022–August 2023 archive shares no dates with discovery or either previous replay
archive. We used one station start nearest median cue amplitude per qualifying system.
[Phase I replay](../../../../phase1-model-behavior/pair-1/experiments/exp3_front_tells.ipynb) · [Fresh case selection](upwind/followup/fresh_cases.csv)
"""),
        image("upwind/followup/01_observed_lead.png", "Upwind and downwind stations with observed lead and local onset"),
        markdown(f"""
**Figure 1.** The lower median fresh case by retrospective onset-MAE change is {case_id}. Its observed upwind
crossing occurred {abs(int(main_case.cue_arrival))} hours before the first forecast hour. The local crossing
occurred {int(main_case.onset)} hours after it. {plane_text} An older blocked ridge test gained
{ridge['mean']:.2f} °C MAE from travel alignment across three systems. The fresh test fixes the same model while
testing a stronger network arrival clock.
"""),
        *station_update(out, markdown),
        *recent_update(out, markdown),
        markdown(f"""
## Where the forecast loses the cue

We swapped the target's entire attention output at every token in all 12 layers. The shifted run then reproduced
the aligned forecast exactly across all seven discovery and pilot cases. Averaged over the three 15 km discovery
fronts, the native aligned-minus-shifted cooling response was {native_gap.mean():+.3f} °C. Adding projected upwind
contributions across the same route changed cooling by {edges.mean():+.3f} °C. Earlier-token, receiver-token and
layer-group swaps gave small changes. The first experiment's layer-8 receiver edit averaged
{interval(old_edit, 4)} °C across 23 archives.

Forward temporal mixing processes the history in chronological order. A covariate with observed future slots
also passes through the reverse cell, which reaches the forecast receiver after reading those future tokens.
We forced this route on the original past-only values and masks. With scaling held fixed, the largest change from
neutral placeholders came from the reverse cell's future prefix. Swapping the entire per-arm prefix reproduced
the donor forecast in both directions. Copying one neutral-sham prefix into both arms tested a common state without
adding a new observation.
"""),
        image("upwind/followup/02_reverse_route.png", "Distributed target attention, backwards state prefix, and restoration of the real timed pulse"),
        markdown(f"""
**Figure 2.** In eight new synthetic histories, the shared neutral future prefix changed the aligned-minus-shifted
cooling response by {(synthetic.common_neutral_into_missing - synthetic.missing).mean():+.3f} °C. The fresh
weather interaction was {interval(fresh_route, 3)} °C. Full prefix swaps matched the donor forecast to
{route_parity:.1e} °C across the fresh cases. This isolates a state-dependent sensitivity to the cue.

For the retrospective real pulse, blocking reverse recurrence at fixed scaling reduced a {reverse_effect.mean():+.2f} °C
discovery cooling response to {blocked.abs().max():.1e} °C. Restoring future inputs in layers 0–3, 4–7, and 8–11
recovered {segments['early']:+.2f}, {segments['middle']:+.2f}, and {segments['late']:+.2f} °C, respectively.
Layer 0 alone recovered {segments['first']:+.3f} °C. Each group carried part of the observed response.
[Distributed swaps](upwind/followup/distributed_discovery.csv) · [Reverse route tests](upwind/followup/boundary_pulse_discovery.csv)
"""),
        markdown("""
## Timed cooling and forecast error

We copied the upstream node's observed temperature departures into a future covariate on the target clock. A
previous-day copy served as the sham. For the timing control, we placed the same pulse samples six hours early,
at the verified onset, or six hours late. We held the scaler and the covariate's past fixed. To keep the baseline
forecast, we added the median difference between the pulse and no-pulse layouts to native q50. The resulting
median is an experimental intervention.

The issuance-only clock fits passage times from a network of nearby upwind nodes. It abstains for poor spatial
agreement and supplies no correction when the estimated pulse falls outside the forecast window. We scored
mean q50 at event hours −6 through −1 minus mean q50 at 0 through +6, and median forecast MAE at 0 through +6.
"""),
        image("upwind/followup/03_timed_forecasts.png", "Fresh forecasts for the same pulse at different times and system-level effects"),
        markdown(f"""
**Figure 3.** Placing the pulse at the verified onset changed the cooling score by {interval(early)} °C relative
to the early pulse and {interval(late)} °C relative to the late pulse. The corresponding onset-MAE changes were
{interval(early_mae)} °C and {interval(late_mae)} °C. Compared with native TiRex-2, the pre-window and post-window
q50 shifts were {interval(exact_pre)} °C and {interval(exact_post)} °C. The dashed marker at +0.20 °C is the
frozen minimum. We place non-front markers on the matched front's date. {control_text}

The issuance-only aligned-minus-shifted contrast was {interval(plane_paired)} °C. In the 23-system repeat on
2023–25 weather, the retrospective pulse changed cooling by {interval(historic_exact)} °C and onset MAE by
{interval(historic_mae)} °C versus native TiRex-2. Grouping fresh cases into {int(sensitivity.n_blocks)} sets of
overlapping raw windows gave {interval(sensitivity)} °C for the retrospective cooling change. Fresh leave-one-system-out
means ranged from {exact.loo_low:+.2f} to {exact.loo_high:+.2f} °C.
[Per-case lead forecasts](upwind/followup/timing_fresh.csv) · [Archive replay](upwind/followup/timing_historical_estimates.csv)
"""),
        markdown(f"""
The wind-speed clock changed cooling by {interval(wind_cooling)} °C and onset MAE by {interval(wind_mae)} °C.
The network clock missed the chosen station's arrival by 18–33 hours in three fronts and lacked support in the fourth.
Choosing a donor from the fitted cluster admitted a pulse in one of the reused fresh fronts. It changed onset MAE by
{alternative_donor.loc['aligned', 'onset_mae_c'] - alternative_donor.loc['native', 'onset_mae_c']:+.2f} °C versus
native and {alternative_donor.loc['aligned', 'onset_mae_c'] - alternative_donor.loc['shifted', 'onset_mae_c']:+.2f} °C
versus the shifted-day pulse.

In a secondary skill check, we trained two hourly ridge forecasts on 2023–25 weather. One used local history
and UTC time. Adding observed upwind rows changed onset MAE by {interval(ridge_gain)} °C on the four fresh
fronts. Routing the spatial ridge increment through TiRex-2's known-future path changed native onset MAE by
{interval(ridge_routed)} °C. These tests leave the usefulness of the observed precursor at issuance unresolved.
[Donor check](upwind/followup/coherent_donor_forecasts.csv) · [Supervised forecasts and controls](upwind/followup/ridge_fresh_summary.csv)
"""),
        markdown("""
## Limits and reproduction

The intervention identifies a route and a timing dependence. The checkpoint can turn a local-time spatial cue
into a forecast change through reverse recurrence. It made little use of the cue in the tested past-only layout.
A retrospective clock can also induce cooling on a non-front day. The earlier weather experiment isolates the
failure of a natural-sized receiver edit. The fresh experiment tests a forecast-time representation and its two
dependencies, the clock and the predictive content of the pulse. Cohort selection conditions on a labeled front
and a later realized local onset. This is a mechanism test on selected cases.

[Archive input hashes](upwind/followup/fresh_inputs.json) · [Experiment log](upwind/followup/log.md) · [Original experiment and figures](upwind/discovery.md)

From `phase2-model-internals/pair-2`:

```bash
export TORCHDYNAMO_DISABLE=1
python -m phase2_pair2.covariate_front.upwind.covariate_front_upwind_route distributed
python -m phase2_pair2.covariate_front.upwind.covariate_front_upwind_boundary pulse_discovery
python -m phase2_pair2.covariate_front.upwind.covariate_front_upwind_boundary synthetic_replay
python -m phase2_pair2.covariate_front.upwind.covariate_front_upwind_timing discovery
python -m phase2_pair2.covariate_front.upwind.covariate_front_upwind_timing freeze
python -m phase2_pair2.covariate_front.upwind.covariate_front_upwind_fresh_data
python -m phase2_pair2.covariate_front.upwind.covariate_front_upwind_timing historical
python -m phase2_pair2.covariate_front.upwind.covariate_front_upwind_timing fresh
python -m phase2_pair2.covariate_front.upwind.covariate_front_upwind_boundary fresh
python -m phase2_pair2.covariate_front.upwind.covariate_front_upwind_ridge
python -m phase2_pair2.covariate_front.upwind.covariate_front_upwind_donor
python -m phase2_pair2.covariate_front.upwind.covariate_front_upwind_selection
python -m phase2_pair2.covariate_front.upwind.covariate_front_upwind_selection --in-window
python -m phase2_pair2.covariate_front.upwind.covariate_front_upwind_vienna_leads
python -m phase2_pair2.covariate_front.upwind.covariate_front_upwind_recent
python -m phase2_pair2.covariate_front.upwind.covariate_front_upwind_weather_features
python -m phase2_pair2.covariate_front.upwind.covariate_front_upwind_vienna_weather
python -m phase2_pair2.covariate_front.upwind.covariate_front_upwind_followup_figures
python -m phase2_pair2.covariate_front.covariate_front_report
```
"""),
        code("""
f = pd.read_csv(ASSETS / "upwind/followup/timing_fresh_estimates.csv")
display(f.query("variant in ['oracle_clock_anchored', 'plane_anchored'] and contrast == 'relative_to_native' "
                "and metric in ['cooling_c', 'onset_mae_c']")[[
    'variant', 'cohort', 'metric', 'mean', 'lower95', 'upper95', 'n_blocks'
]].round(3))
""")
    ]
