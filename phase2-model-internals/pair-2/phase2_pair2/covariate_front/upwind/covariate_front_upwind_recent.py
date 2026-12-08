"""Replay recent upwind drops and test what pressure and wind add to the clock."""

import argparse
import warnings
from dataclasses import replace
from hashlib import file_digest
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import torch

from phase2_pair2.covariate_front.covariate_front_weather import Weather15, cluster_stats
from phase2_pair2.covariate_front.trace.covariate_front_trace import HORIZON, Q50
from phase2_pair2.covariate_front.trace.covariate_front_trace_run import CHECKPOINT
from phase2_pair2.pilot.pilot_experiments import CHECKPOINT_SHA256, Model
from phase2_pair2.pilot.run_phase2_pilot import write_json

from .covariate_front_upwind import OUT
from .covariate_front_upwind_cases import CONTEXT, SpatialCases, sustained
from .covariate_front_upwind_fresh_data import FRESH
from .covariate_front_upwind_history import HISTORY, WIND
from .covariate_front_upwind_hooks import scale_state
from .covariate_front_upwind_route import FOLLOWUP
from .covariate_front_upwind_selection import cohort, fit_plane, observed_network, select
from .covariate_front_upwind_timing import embed, pulse_data
from .covariate_front_upwind_transport import cue_input, replay

DESTINATION = FOLLOWUP / "recent_network"
RECENT = 6
SEPARATION_KM = 35
SUPPORT = 3
STRATEGIES = ("single", "recent_single", "agreement", "recent_refit")


def score(values, onset):
    """Keep the original pre-window wherever the forecast covers it."""
    return float(values[max(0, onset-6):onset].mean() - values[onset:onset+7].mean())


def local_wind(weather, issue, col):
    vectors = np.stack([weather.raw[field][issue-3:issue, col] for field in ("UU", "VV")])
    good = np.isfinite(vectors).all(axis=0)
    if good.sum() < 2:
        return np.nan, np.nan
    east, north = vectors[:, good].mean(axis=1)
    return float(np.degrees(np.arctan2(-east, -north)) % 360), float(np.hypot(east, north))


def archive_starts(spatial, path):
    weather = spatial.weather
    for original in cohort(spatial, path).itertuples(index=False):
        for label, h in (("long", int(original.score_onset)), ("short", 3)):
            issue = original.o + original.score_onset - h
            col = original.col
            if label == "long" and h < 7 or issue + HORIZON > len(weather.times):
                continue
            future = spatial.temp[issue:issue+HORIZON, col]
            if not np.isfinite(future).all():
                continue
            if len(sustained(spatial.anomaly[:, col], issue - 36, issue)):
                continue
            if original.kind == "nonfront" and (
                len(sustained(spatial.anomaly[:, col], issue, issue + HORIZON)) or abs(score(future, h)) > 1
            ):
                continue
            bearing, speed = local_wind(weather, issue, col)
            yield SimpleNamespace(**{
                **original._asdict(), "case_id": f"{original.case_id}:{label}", "o": issue, "issue": weather.times[issue],
                "leaf": label, "score_onset": h, "wind_from": bearing, "wind_speed": speed,
            })


def distinct_hits(spatial, network, anchor, speed):
    if anchor is None:
        return []
    expected = anchor - network.along / speed
    candidates = []
    for k in np.flatnonzero(network.covered & (expected >= -36) & (expected <= -1)):
        hits = network.times[network.hits[:, k]]
        hits = hits[(hits >= -RECENT) & (np.abs(hits - expected[k]) <= 3)]
        if len(hits):
            offset = int(hits[np.argmin(np.abs(hits - expected[k]))])
            candidates.append((abs(offset - expected[k]), -offset, int(network.nodes[k]), offset))
    kept = []
    for err, _, node, offset in sorted(candidates):
        if all(spatial.distance[node, other] >= SEPARATION_KM for other, _, _ in kept):
            kept.append((node, offset, float(err)))
    return kept


def choose(spatial, row):
    network = observed_network(spatial, row)
    anchor, count, speed = fit_plane(network, in_window=True)
    solo = select(spatial, row, network, anchor, speed, "fitted")
    recent = distinct_hits(spatial, network, anchor, speed)
    hypotheses = {
        "single": (anchor, [solo] if solo else []),
        "recent_single": (anchor, recent[:1]),
        "agreement": (anchor, recent if len(recent) >= SUPPORT else []),
    }
    reduced = replace(network, hits=network.hits & (network.times[:, None] >= -RECENT))
    alternate, _, alt_speed = fit_plane(reduced, in_window=True)
    agree = distinct_hits(spatial, reduced, alternate, alt_speed)
    hypotheses["recent_refit"] = alternate, agree if len(agree) >= SUPPORT else []
    return hypotheses, network, (anchor, count, speed, len(recent))


def pulse(spatial, row, anchor, donors):
    if not donors:
        return None
    local, aligned, shifted, masks = None, [], [], []
    for node, offset, _ in donors:
        local, true, sham, common = pulse_data(
            spatial, SimpleNamespace(o=row.o, col=row.col, selected_up=node, cue_arrival=offset)
        )
        aligned.append(np.where(common, true, np.nan))
        shifted.append(np.where(common, sham, np.nan))
        masks.append(common)
    minimum = 1 if len(donors) == 1 else 2
    coverage = np.sum(masks, axis=0) >= minimum
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", "All-NaN slice encountered", RuntimeWarning)
        true = np.nanmedian(aligned, axis=0)
        sham = np.nanmedian(shifted, axis=0)
    if not np.any(coverage & ((anchor + np.arange(-3, 5)) >= 0)):
        return None
    return local, embed(local, true, anchor, coverage), embed(local, sham, anchor, coverage)


def replay_offsets(model, spatial, row, hypotheses):
    inputs = {method: pulse(spatial, row, anchor, donors) for method, (anchor, donors) in hypotheses.items()}
    offsets = {method: (0., 0., 0., 0.) for method in hypotheses}
    ready = {method: data for method, data in inputs.items() if data is not None}
    if not ready:
        return offsets, []
    target = spatial.temp[row.o-CONTEXT:row.o, row.col]
    observed = spatial.temp[row.o:row.o+HORIZON, row.col]
    assert len(target) == CONTEXT
    baseline, _ = replay(model, (target, None, None))
    native = baseline[Q50]
    local = next(iter(ready.values()))[0]
    copy = cue_input(target, local)
    fixed, _ = scale_state(model, copy)
    empty, _ = replay(model, copy, fixed_state=fixed)
    h = int(row.score_onset)
    error = lambda values: float(np.abs(values[h:h+7] - observed[h:h+7]).mean())
    trajectories = [{"case_id": row.case_id, "method": "native", "arm": "native",
                     **dict(zip((f"lead_{k+1}" for k in range(HORIZON)), native, strict=True))}]
    cached = {}
    for method, (_, true, sham) in ready.items():
        curves = []
        for label, feature in (("active", true), ("shifted", sham)):
            key = feature.tobytes()
            if key not in cached:
                fc, _ = replay(model, cue_input(target, feature), fixed_state=fixed)
                cached[key] = native + (fc[Q50] - empty[Q50])
            corrected = cached[key]
            curves.append(corrected)
            trajectories.append({"case_id": row.case_id, "method": method, "arm": label,
                                 **dict(zip((f"lead_{k+1}" for k in range(HORIZON)), corrected, strict=True))})
        active, shifted = curves
        drop = -min(np.convolve(active - native, np.ones(7)/7, mode="valid"))
        offsets[method] = score(active, h) - score(native, h), error(active)-error(native), error(active)-error(shifted), drop
    return offsets, trajectories


def run_cases(model, datasets, output, *, retain_archives=False):
    from .covariate_front_upwind_weather_features import features

    clocks, forecast_curves, predictors = [], [], []
    if retain_archives:
        for records, file in ((clocks, "clocks.csv"), (forecast_curves, "forecasts.csv"),
                              (predictors, "weather_inputs.csv")):
            records.extend(pd.read_csv(output / file).query("archive != 'Vienna'").to_dict("records"))
    for archive, starts in datasets:
        for i, (spatial, row) in enumerate(starts):
            hypotheses, network, plane = choose(spatial, row)
            predictors.append({"archive": archive, "case_id": row.case_id, "system": row.system, "kind": row.kind,
                               "lead_group": row.leaf, "local_clock_h": row.score_onset, "issue": row.issue,
                               **features(spatial, row, network, plane)})
            stats, trajectories = replay_offsets(model, spatial, row, hypotheses)
            for method, (anchor, donors) in hypotheses.items():
                issued = pulse(spatial, row, anchor, donors) is not None
                change, error, sham, drop = stats[method]
                error_h = anchor-row.score_onset if issued and row.kind == "front" else np.nan
                clocks.append({
                    "archive": archive, "case_id": row.case_id, "system": row.system, "block": row.block_id,
                    "kind": row.kind, "lead_group": row.leaf, "issue": row.issue, "local_clock_h": row.score_onset,
                    "clock_h": anchor, "method": method, "issued": issued, "timely": bool(abs(error_h) <= 3),
                    "arrival_error_h": error_h, "n_donors": len(donors),
                    "station_ids": " ".join(str(spatial.weather.points.index[node]) for node, _, _ in donors),
                    "donor_clock_h": " ".join(str(h) for _, h, _ in donors),
                    "donor_gap_h": np.median([row.score_onset-h for _, h, _ in donors]) if issued else np.nan,
                    "cooling_gain_c": change, "onset_mae_delta_c": error, "onset_mae_vs_shifted_c": sham,
                    "any_7h_q50_drop_c": drop, "false_cooling": row.kind == "nonfront" and drop >= 0.20,
                })
            forecast_curves.extend({"archive": archive, **r} for r in trajectories)
            if i % 50 == 0:
                print(f"{archive}: {i+1} starts", flush=True)
        pd.DataFrame(clocks).to_csv(output / "clocks.csv", index=False)
        pd.DataFrame(forecast_curves).to_csv(output / "forecasts.csv", index=False)
        pd.DataFrame(predictors).to_csv(output / "weather_inputs.csv", index=False)
    return pd.DataFrame(clocks)


def summarize(table):
    rows = []
    grouped = table.groupby(["archive", "lead_group", "kind", "method"])
    for key, frame in grouped:
        alerts = frame[frame.issued]
        timing = frame[frame.timely]
        for metric in ("issued", "timely", "false_cooling", "cooling_gain_c", "onset_mae_delta_c", "arrival_error_h"):
            values = frame[metric].abs() if metric == "arrival_error_h" else frame[metric]
            rows.append({**dict(zip(grouped.keys, key, strict=True)), "metric": metric,
                         "eligible": len(frame), "alerts": len(alerts), "hits": len(timing),
                         "systems_with_hit": timing.system.nunique(),
                         **cluster_stats(values.to_numpy(dtype=float), frame.block)})
    return pd.DataFrame(rows)


def archived(directory, path, *, wind=None):
    """Load each date range only while using its station starts."""
    grid = SpatialCases(Weather15(directory, external_wind=wind))
    for row in archive_starts(grid, path):
        yield grid, row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=DESTINATION)
    parser.add_argument("--checkpoint", type=Path, default=CHECKPOINT)
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--vienna-only", action="store_true", help="Refresh Vienna rows in an existing archive run")
    opts = parser.parse_args()
    opts.out.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(opts.threads)
    model = Model(opts.checkpoint, 4)
    from .covariate_front_upwind_recent_vienna import vienna_starts

    data = (
        ("2023–25", archived(HISTORY, OUT / "historical_cohort.csv", wind=WIND)),
        ("2022–23", archived(FRESH, FOLLOWUP / "fresh_cohort.csv")),
        ("Vienna", vienna_starts()),
    )
    clocks = run_cases(model, data[-1:] if opts.vienna_only else data, opts.out, retain_archives=opts.vienna_only)
    summarize(clocks).to_csv(opts.out / "clock_estimates.csv", index=False)
    with Path(__file__).open("rb") as stream:
        checksum = file_digest(stream, "sha256").hexdigest()
    write_json(opts.out / "settings.json", {"model": model.settings(), "checkpoint": CHECKPOINT_SHA256,
                                            "code_sha256": checksum, "recent_hours": RECENT,
                                            "separation_km": SEPARATION_KM, "minimum_stations": SUPPORT})


if __name__ == "__main__":
    main()
