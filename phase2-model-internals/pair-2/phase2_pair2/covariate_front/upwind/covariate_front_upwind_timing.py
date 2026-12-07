"""Test whether time placement of an observed upstream pulse limits TiRex-2."""

import argparse
import json
from hashlib import file_digest
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from phase2_pair2.covariate_front.covariate_front_vienna import separation
from phase2_pair2.covariate_front.covariate_front_weather import Weather15, cluster_stats
from phase2_pair2.covariate_front.trace.covariate_front_trace import HORIZON, Q50, preflight
from phase2_pair2.covariate_front.trace.covariate_front_trace_run import CHECKPOINT, ROOT, series
from phase2_pair2.pilot.pilot_experiments import CHECKPOINT_SHA256, Model
from phase2_pair2.pilot.run_phase2_pilot import write_json
from phase2_pair2.source_provenance import source_digest

from .covariate_front_upwind import OUT, grid_sample, record
from .covariate_front_upwind_cases import SpatialCases, pick
from .covariate_front_upwind_fresh_data import FRESH
from .covariate_front_upwind_hooks import scale_state
from .covariate_front_upwind_route import FOLLOWUP
from .covariate_front_upwind_transport import cue_input, lags_from_history, replay

SPEEDS = np.array([6, 9, 13, 18, 24, 32, 42, 55, 72])
INTERCEPTS = np.arange(-12, 29)
OFFSETS = np.arange(-3, 5)
STRATEGIES = ("wind", "history", "plane", "oracle_clock", "oracle_early", "oracle_late")


def arrival_plane(spatial, row):
    """Fit a constant-speed front to confirmed arrivals before issuance."""
    col, issue = row.col, row.o
    distance = spatial.distance[col]
    angle = separation(spatial.bearing[col], row.wind_from)
    radius = np.flatnonzero((distance >= 25) & (distance <= 240) & (angle <= 60))
    projection = distance * np.cos(np.deg2rad(angle))
    observed = spatial.anomaly[issue-37:issue, radius]
    raw = spatial.change[issue-36:issue, radius]
    crossings = ((observed[:-1] <= -2) & (observed[1:] <= -2) & (raw <= -2))
    tile = np.arange(-36, 0)
    # Restrict fitting to stations with enough pre-issuance observations.
    enough = np.mean(np.isfinite(observed), axis=0) >= 0.9
    model = INTERCEPTS[:, None, None] - projection[radius] / SPEEDS[:, None]
    difference = np.abs(model[..., None] - tile)
    nearest = np.where(crossings.T, difference, np.inf).min(axis=-1)
    predicted_observed = enough & (model >= -36) & (model <= -1)
    hit = predicted_observed & (nearest <= 3)
    count = hit.sum(axis=-1)
    total = predicted_observed.sum(axis=-1)
    lo = np.where(hit, projection[radius], np.inf).min(axis=-1)
    hi = np.where(hit, projection[radius], -np.inf).max(axis=-1)
    support = (count >= 6) & (hi - lo >= 35) & (total > 0)
    match = np.where(hit, 1 - nearest / 6, 0).sum(axis=-1)
    agreement = (match - 0.2 * (total - count)) / np.maximum(total, 1)
    score = np.where(support, agreement * np.minimum(1, count/10), -np.inf)
    best = np.unravel_index(score.argmax(), score.shape)
    if not np.isfinite(score[best]) or score[best] < 0.15:
        return None, 0, np.nan, np.nan
    speed = SPEEDS[best[1]]
    intercept = int(INTERCEPTS[best[0]])
    source_error = abs(intercept - projection[row.selected_up] / speed - row.cue_arrival)
    return intercept, int(count[best]), float(speed), float(source_error)


def pulse_data(spatial, row):
    source, issue, target = row.selected_up, row.o, row.col
    src = issue + int(row.cue_arrival) + OFFSETS
    available = src < issue
    src = np.minimum(src, issue - 1)
    temp = spatial.temp
    current = temp[src, source] - temp[src - 24, source]
    control = temp[src - 24, source] - temp[src - 48, source]
    common = np.isfinite(current) & np.isfinite(control) & available
    local = temp[issue-24:issue, target].copy()
    drift = np.nanmedian(temp[issue-12:issue, target] - temp[issue-36:issue-24, target])
    if np.isfinite(drift):
        local += drift
    return local, np.where(common, current, 0), np.where(common, control, 0), common


def clock_positions(spatial, row):
    lag_history, _ = lags_from_history(spatial, row.o, row.col, [row.selected_up])
    lag_wind = np.clip(np.round(row.distance_km / (3.6 * row.wind_speed) * 3.5316512165822362), 4, 36)
    intercept, support, speed, error = arrival_plane(spatial, row)
    reliable = intercept is not None and error <= 8
    for name, anchor in (
        ("wind", row.cue_arrival + lag_wind), ("history", row.cue_arrival + lag_history.item()),
        ("plane", intercept if reliable else None), ("oracle_clock", row.onset),
        ("oracle_early", row.onset - 6), ("oracle_late", row.onset + 6),
    ):
        yield name, int(anchor) if anchor is not None else None, support, speed, error


def embed(local, pulse, anchor, common):
    trajectory = local.copy()
    if anchor is not None:
        dst = anchor + OFFSETS
        valid = common & (dst >= 0) & (dst < HORIZON)
        where = dst[valid]
        trajectory[where] += pulse[valid]
    return trajectory


def forecasts(model, spatial, row, layouts):
    sample = grid_sample(spatial, row)
    native, branch = replay(model, (sample.target, None, None))
    result = [record(sample, "native", native, variant="reference", diff=branch)]
    local, act, muted, avail = pulse_data(spatial, row)
    positions = [item for item in clock_positions(spatial, row) if item[0] in layouts]
    fixed, _ = scale_state(model, cue_input(sample.target, local))
    local_only, diff = replay(model, cue_input(sample.target, local), fixed_state=fixed)
    result.append(record(sample, "local", local_only, variant="reference", diff=diff))
    continuous = {item[0]: item[1] for item in positions}
    oracle_support = avail.copy()
    # Restrict the three retrospective clocks to exactly the same pulse samples.
    for name in ("oracle_clock", "oracle_early", "oracle_late"):
        if name in continuous:
            t = continuous[name] + OFFSETS
            oracle_support &= (t >= 0) & (t < HORIZON)
    for strategy, hour, support, speed, error in positions:
        use = oracle_support if strategy.startswith("oracle") else avail
        for arm, pulse in zip(("aligned", "shifted"), (act, muted), strict=True):
            future = embed(local, pulse, hour, use)
            fc, branch = replay(model, cue_input(sample.target, future), fixed_state=fixed)
            result.append(record(sample, arm, fc, variant=strategy, diff=branch, pulse_anchor=hour,
                                 plane_stations=support, plane_speed=speed, plane_source_error=error,
                                 dose_l2=float(np.linalg.norm(pulse[use])),
                                 forecast_mask=int((use & (hour + OFFSETS >= 0) & (hour + OFFSETS < HORIZON)).sum())
                                 if hour is not None else 0,
                                 **{f"proxy_{i+1}": value for i, value in enumerate(future)}))
            anchored = native.copy()
            anchored[Q50] += fc[Q50] - local_only[Q50]
            row_out = {**result[-1], **record(sample, arm, anchored, variant=strategy + "_anchored", diff=branch)}
            result.append(row_out)
    return result


def estimate(table):
    measures = ("cooling_c", "onset_mae_c", "pre_q50_c", "post_q50_c")
    records, summaries = [], []
    leads = [f"lead_{h}" for h in range(1, 25)]
    for (case_id, system, cohort), case in table.groupby(["case_id", "system", "cohort"]):
        ref = case[case.variant.eq("reference")].set_index("arm")
        for (strategy, arm), sub in case[case.variant.ne("reference")].groupby(["variant", "arm"]):
            if arm != "aligned":
                continue
            active = sub.iloc[0]
            sham = case[case.variant.eq(strategy) & case.arm.eq("shifted")].iloc[0]
            contrasts = [("relative_to_native", ref.loc["native"]), ("paired", sham)]
            if not strategy.endswith("_anchored"):
                contrasts.append(("relative_to_local", ref.loc["local"]))
            anchored = "_anchored" if strategy.endswith("_anchored") else ""
            if strategy == "oracle_clock" + anchored:
                for offset in ("early", "late"):
                    name = f"oracle_{offset}{anchored}"
                    alternative = case[case.variant.eq(name) & case.arm.eq("aligned")]
                    contrasts.append((f"same_pulse_vs_{offset}", alternative.iloc[0]))
            for label, base in contrasts:
                d = active[leads].to_numpy(dtype=float) - base[leads].to_numpy(dtype=float)
                records.append({"case_id": case_id, "system": system, "cohort": cohort, "variant": strategy,
                                "contrast": label, "pulse_anchor": active.pulse_anchor,
                                "anchor_error": active.pulse_anchor - active.onset_index,
                                "signal_min_hour": int(np.argmin(d)), "timed_proxy_hours": active.forecast_mask,
                                **{name: active[name] - base[name] for name in measures}})
    effects = pd.DataFrame(records)
    for (variant, contrast, cohort), subset in effects.groupby(["variant", "contrast", "cohort"]):
        for metric in measures:
            summaries.append({"variant": variant, "contrast": contrast, "cohort": cohort, "metric": metric,
                              **cluster_stats(subset[metric], subset.system)})
    return effects, pd.DataFrame(summaries)


def sha(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def freeze(out):
    manifest = OUT / "trace_cases.csv"
    scope = {
        "discovery_manifest": sha(manifest),
        "code_sha256": {name: source_digest(name) for name in (
            Path(__file__).name, "covariate_front_upwind_transport.py",
            "covariate_front_upwind_route.py", "covariate_front_upwind_cases.py",
        )},
        "checkpoint": CHECKPOINT_SHA256,
        "archive": "GeoSphere INCA, 15 km, June 2022 through August 2023; all 672-hour histories in archive",
        "primary_issuance_test": "plane-timed aligned observed pulse versus shifted-day pulse, all eligible front "
                                 "systems, one median-cue-amplitude case per system, including abstentions. "
                                 "Primary forecast uses native q50 plus the known-row increment relative to the "
                                 "same layout without a pulse.",
        "primary_diagnostic": "oracle-clock aligned observed pulse versus the same samples of the same pulse "
                              "positioned six hours earlier or later; onset used only for this diagnostic",
        "minimum_cooling_c": 0.20, "controls": "paired same history, fixed scaling, local-only and target-only, "
                                             "plus non-front case for matched systems when available",
        "criterion": "positive cooling interval and leave-one-system-out, improved post-onset MAE and lower post-onset "
                     "q50; absolute pre-window change smaller than post; compare local-only and non-front contrasts",
    }
    destination = out / "timing_protocol.json"
    if destination.exists() and json.loads(destination.read_text()) != scope:
        raise ValueError(f"{destination} differs from the frozen timing protocol")
    write_json(destination, scope)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("scope", choices=["discovery", "frozen_replay", "historical", "freeze", "fresh"])
    parser.add_argument("--out", type=Path, default=FOLLOWUP)
    parser.add_argument("--checkpoint", type=Path, default=CHECKPOINT)
    parser.add_argument("--threads", type=int, default=2)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    if args.scope == "freeze":
        freeze(args.out)
        return
    scope = args.scope
    if scope == "fresh":
        protocol = json.loads((args.out / "timing_protocol.json").read_text())
        for name, digest in protocol["code_sha256"].items():
            if source_digest(name) != digest:
                raise ValueError(f"Code changed after freeze: {name}")
        spatial = SpatialCases(Weather15(FRESH))
        candidates = spatial.historical().assign(split="fresh")
        cases = pick(candidates, spatial)
        candidates.to_csv(args.out / "fresh_cohort.csv", index=False)
        cases.to_csv(args.out / "fresh_cases.csv", index=False)
        write_json(args.out / "fresh_inputs.json", {
            name: sha(FRESH / name) for name in ("grid_long.parquet", "points_with_labels.csv", "events.parquet",
                                                 "fronts.csv", "inputs.json")
        })
    elif scope == "historical":
        from .covariate_front_upwind_history import HISTORY, WIND

        spatial = SpatialCases(Weather15(HISTORY, external_wind=WIND))
        cases = pd.read_csv(OUT / "historical_cases.csv")
    else:
        spatial = SpatialCases(Weather15(ROOT / "data/austria_15km"))
        cases = pd.read_csv(OUT / "trace_cases.csv")
    torch.set_num_threads(args.threads)
    model = Model(args.checkpoint, 4)
    output = args.out / f"timing_{scope}.csv"
    findings = []
    qa = {}
    for row in cases[cases.split.eq(scope)].itertuples(index=False):
        print(f"Timing {scope}: {row.case_id}", flush=True)
        if not qa:
            sample = grid_sample(spatial, row)
            base, *_ = pulse_data(spatial, row)
            qa = preflight(model, series(cue_input(sample.target, base)))
        findings.extend(forecasts(model, spatial, row, STRATEGIES))
        pd.DataFrame(findings).to_csv(output, index=False)
    effects, pooled = estimate(pd.DataFrame(findings))
    effects.to_csv(output.with_stem(output.stem + "_effects"), index=False)
    pooled.to_csv(output.with_stem(output.stem + "_estimates"), index=False)
    write_json(output.with_stem(output.stem + "_settings").with_suffix(".json"),
               {"checks": qa, "model": model.settings(), "checkpoint": CHECKPOINT_SHA256})


if __name__ == "__main__":
    main()
