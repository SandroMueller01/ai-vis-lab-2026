"""Put weather observed at issuance onto the target clock and test its route."""

import argparse
from hashlib import file_digest
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from phase2_pair2.covariate_front.covariate_front_weather import Weather15, cluster_stats
from phase2_pair2.covariate_front.trace.covariate_front_trace import HORIZON, array, forward_levels, preflight
from phase2_pair2.covariate_front.trace.covariate_front_trace_run import CHECKPOINT, ROOT, series
from phase2_pair2.pilot.pilot_experiments import CHECKPOINT_SHA256, Model
from phase2_pair2.pilot.run_phase2_pilot import write_json

from .covariate_front_upwind import OUT, grid_sample, record
from .covariate_front_upwind_cases import CONTEXT, SpatialCases
from .covariate_front_upwind_hooks import scale_state
from .covariate_front_upwind_route import FOLLOWUP, route

SHIFTS = range(4, 37, 2)


def lags_from_history(spatial, issue, target, upstream):
    """Align departures using observations that predate the final cue window."""
    hours = np.arange(issue - CONTEXT + 60, issue - 48)
    temp = spatial.temp
    local = temp[hours, target] - temp[hours-24, target]
    shifts, scores = [], []
    for node in upstream:
        scores_for_node = []
        for lag in SHIFTS:
            past = temp[hours-lag, node] - temp[hours-lag-24, node]
            good = np.isfinite(local) & np.isfinite(past)
            if good.sum() < 60 or min(local[good].std(), past[good].std()) < 1e-4:
                scores_for_node.append(-1)
            else:
                scores_for_node.append(float(np.corrcoef(local[good], past[good])[0, 1]))
        match = int(np.argmax(scores_for_node))
        shifts.append(SHIFTS[match])
        scores.append(max(0.1, scores_for_node[match]))
    return np.asarray(shifts), np.asarray(scores)


def cue_forecast(spatial, row, strategy):
    j, c = row.o, row.col
    upstream = np.array([int(value) for value in row.up.split()])
    speed = max(row.wind_speed, 0.5)
    distances = spatial.distance[c, upstream]
    path_weights = np.ones(len(upstream))
    if strategy == "wind":
        travel = distances / (3.6 * speed) * 3.5316512165822362
        lags = np.clip(np.round(travel), 4, 36).astype(int)
    elif strategy == "history":
        lags, path_weights = lags_from_history(spatial, j, c, upstream)
    elif strategy == "oracle_clock":
        # Read the realized onset for a retrospective timing control only.
        lags = np.full(len(upstream), int(row.onset - row.cue_arrival))
        path_weights = np.where(upstream == row.selected_up, 1., 0.)
    else:
        raise ValueError(f"Unknown strategy {strategy}")
    hour = np.arange(HORIZON)
    src = j + hour[:, None] - lags
    np.testing.assert_array_less(src[src < j], j)
    # Index capped hours before the array read so no branch sees post-issuance inputs.
    observed = src < j
    observed_hour = np.minimum(src, j - 1)
    temp = spatial.temp
    now = temp[observed_hour, upstream] - temp[observed_hour-24, upstream]
    prior = temp[observed_hour-24, upstream] - temp[observed_hour-48, upstream]
    common = observed & np.isfinite(now) & np.isfinite(prior) & (path_weights > 0)
    weights = common * path_weights
    # Taper long trajectory extrapolations where fewer observed stations contribute.
    denom = path_weights.sum()
    follow = (np.where(common, now, 0) * weights).sum(axis=1) / denom
    shifted = (np.where(common, prior, 0) * weights).sum(axis=1) / denom

    prev_day = temp[j-24:j, c]
    drift = np.nanmedian(temp[j-12:j, c] - temp[j-36:j-24, c])
    if not np.isfinite(drift):
        drift = 0.0
    local = prev_day + drift
    return local, follow, shifted, common.sum(axis=1), lags


def cue_input(target, future):
    return target, None, np.concatenate((target, future.astype(np.float32)))[None]


@torch.no_grad()
def replay(model, inputs, *, reverse=True, fixed_state=None):
    with route(model, "neutral_known" if reverse else "known_forward"):
        fc, branch = forward_levels(model.net, series(inputs), fixed_state=fixed_state)
    return array(fc), branch


def run_case(model, spatial, row, *, discovery):
    sample = grid_sample(spatial, row)
    native, diff = replay(model, (sample.target, None, None))
    result = [record(sample, "target_only", native, variant="reference", diff=diff)]
    for strategy in ("wind", "history", "oracle_clock"):
        local, spatial_signal, shifted_signal, counts, lags = cue_forecast(spatial, row, strategy)
        actual = cue_input(sample.target, local + spatial_signal)
        control = cue_input(sample.target, local + shifted_signal)
        no_spatial = cue_input(sample.target, local)
        fixed, _ = scale_state(model, control)
        metadata = {"lag_h": " ".join(map(str, lags)), "available_proxy_hours": int((counts > 0).sum()),
                    **{f"proxy_{i+1}": value for i, value in enumerate(actual[2][0, -HORIZON:])},
                    **{f"sham_proxy_{i+1}": value for i, value in enumerate(control[2][0, -HORIZON:])}}
        comparisons = [
            ("aligned", actual, True, None), ("shifted", control, True, None), ("no_spatial", no_spatial, True, None),
        ]
        if discovery:
            comparisons.extend([
                ("fixed_aligned", actual, True, fixed), ("fixed_shifted", control, True, fixed),
                ("blocked_aligned", actual, False, fixed), ("blocked_shifted", control, False, fixed),
            ])
        outcomes = {}
        for arm, inputs, reverses, state in comparisons:
            result_fc, branch = replay(model, inputs, reverse=reverses, fixed_state=state)
            outcomes[arm] = result_fc
            result.append(record(sample, arm, result_fc, variant=strategy, diff=branch, **metadata))
        if discovery:
            np.testing.assert_allclose(outcomes["blocked_aligned"], outcomes["blocked_shifted"], atol=1e-5, rtol=0)
        if strategy == "oracle_clock" and discovery and row.cohort == "front":
            delayed = np.r_[shifted_signal[:8], spatial_signal[:-8]]
            late, branch = replay(model, cue_input(sample.target, local + delayed), fixed_state=fixed)
            result.append(record(sample, "delayed_8h", late, variant=strategy, diff=branch, **metadata))
    if discovery and row.cohort == "front":
        oracle, branch = replay(model, cue_input(sample.target, sample.truth))
        result.append(record(sample, "oracle", oracle, variant="observed_future_target", diff=branch))
    return result


def summarize(table):
    measures = ("cooling_c", "onset_mae_c", "pre_q50_c", "post_q50_c")
    records, summaries = [], []
    for (case_id, system, cohort), case in table.groupby(["case_id", "system", "cohort"]):
        baseline = case[case.arm.eq("target_only")].iloc[0]
        for variant, group in case[case.variant.ne("reference")].groupby("variant"):
            by_arm = group.set_index("arm")
            comparisons = [
                ("paired", "aligned", "shifted"), ("relative_to_local", "aligned", "no_spatial"),
                ("relative_to_tirex", "aligned", "target_only"), ("fixed", "fixed_aligned", "fixed_shifted"),
                ("reverse_blocked", "blocked_aligned", "blocked_shifted"),
                ("later_proxy", "delayed_8h", "fixed_aligned"), ("target_oracle", "oracle", "target_only"),
            ]
            for name, a, b in comparisons:
                if a not in by_arm.index or (b not in by_arm.index and b != "target_only"):
                    continue
                contrast = by_arm.loc[a]
                sham = baseline if b == "target_only" else by_arm.loc[b]
                records.append({"case_id": case_id, "system": system, "cohort": cohort, "variant": variant,
                                "contrast": name, **{key: contrast[key] - sham[key] for key in measures}})
    values = pd.DataFrame(records)
    for (variant, contrast, cohort), pairs in values.groupby(["variant", "contrast", "cohort"]):
        for metric in measures:
            summaries.append({"variant": variant, "contrast": contrast, "cohort": cohort, "metric": metric,
                              **cluster_stats(pairs[metric], pairs.system)})
    return values, pd.DataFrame(summaries)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scope", choices=["discovery", "frozen_replay", "historical"], default="discovery")
    parser.add_argument("--checkpoint", type=Path, default=CHECKPOINT)
    parser.add_argument("--out", type=Path, default=FOLLOWUP)
    parser.add_argument("--threads", type=int, default=2)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(args.threads)
    model = Model(args.checkpoint, 4)
    if args.scope == "historical":
        from .covariate_front_upwind_history import HISTORY, WIND

        weather = Weather15(HISTORY, external_wind=WIND)
        cases = pd.read_csv(OUT / "historical_cases.csv")
    else:
        weather = Weather15(ROOT / "data/austria_15km")
        cases = pd.read_csv(OUT / "trace_cases.csv")
    spatial = SpatialCases(weather)
    records, qa = [], {}
    discovery = args.scope == "discovery"
    path = args.out / f"transport_{args.scope}"
    for row in cases[cases.split.eq(args.scope)].itertuples(index=False):
        print(f"Transport: {row.case_id}", flush=True)
        records.extend(run_case(model, spatial, row, discovery=discovery))
        if not qa:
            sample = grid_sample(spatial, row)
            base, advect, _, _, _ = cue_forecast(spatial, row, "wind")
            qa = preflight(model, series(cue_input(sample.target, base + advect)))
        pd.DataFrame(records).to_csv(path.with_suffix(".csv"), index=False)
    effects, estimates = summarize(pd.DataFrame(records))
    effects.to_csv(path.with_name(path.name + "_effects.csv"), index=False)
    estimates.to_csv(path.with_name(path.name + "_estimates.csv"), index=False)
    with Path(__file__).open("rb") as stream:
        digest = file_digest(stream, "sha256").hexdigest()
    write_json(path.with_name(path.name + "_settings.json"),
               {"model": model.settings(), "checkpoint": CHECKPOINT_SHA256, "code_sha256": digest, "preflight": qa})


if __name__ == "__main__":
    main()
