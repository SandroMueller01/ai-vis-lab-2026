"""Compare earliest and fitted-front station selection using information known at issuance."""

import argparse
from dataclasses import dataclass
from hashlib import file_digest
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import torch

from phase2_pair2.covariate_front.covariate_front_vienna import separation
from phase2_pair2.covariate_front.covariate_front_weather import Weather15, cluster_stats, cooling
from phase2_pair2.covariate_front.trace.covariate_front_trace import HORIZON, Q50
from phase2_pair2.covariate_front.trace.covariate_front_trace_run import CHECKPOINT
from phase2_pair2.pilot.pilot_experiments import CHECKPOINT_SHA256, Model
from phase2_pair2.pilot.run_phase2_pilot import write_json

from .covariate_front_upwind import OUT, Sample, record
from .covariate_front_upwind_cases import CONTEXT, SpatialCases, sustained
from .covariate_front_upwind_fresh_data import FRESH
from .covariate_front_upwind_history import HISTORY, WIND
from .covariate_front_upwind_hooks import scale_state
from .covariate_front_upwind_route import FOLLOWUP
from .covariate_front_upwind_timing import INTERCEPTS, OFFSETS, SPEEDS, arrival_plane, embed, pulse_data
from .covariate_front_upwind_transport import cue_input, replay

DESTINATION = FOLLOWUP / "station_selection"
METHODS = ("earliest", "earliest_network", "recent_network", "fitted_original", "fitted")
FALSE_COOLING = 0.20


@dataclass
class Network:
    nodes: np.ndarray
    along: np.ndarray
    hits: np.ndarray
    slopes: np.ndarray
    covered: np.ndarray
    times: np.ndarray


def observed_network(spatial, row):
    distance = spatial.distance[row.col]
    angle = separation(spatial.bearing[row.col], row.wind_from)
    radius = np.flatnonzero((distance >= 25) & (distance <= 240) & (angle <= 60))
    past = spatial.anomaly[row.o-37:row.o, radius]
    raw = spatial.change[row.o-36:row.o, radius]
    hits = (past[:-1] <= -2) & (past[1:] <= -2) & (raw <= -2)
    return Network(radius, distance[radius] * np.cos(np.deg2rad(angle[radius])), hits, raw,
                   np.mean(np.isfinite(past), axis=0) >= 0.9, np.arange(-36, 0))


def fit_plane(network, use=None, *, in_window=False):
    """Match the prior front fit without allocating a dense time-distance tensor."""
    if use is None:
        use = np.ones(len(network.nodes), dtype=bool)
    if use.sum() < 6:
        return None, 0, np.nan
    along = network.along[use]
    predicted = INTERCEPTS[:, None, None] - along / SPEEDS[:, None]
    nearest = np.full(predicted.shape, np.inf)
    for k, times in enumerate(network.hits[:, use].T):
        observed = network.times[times]
        if len(observed):
            nearest[:, :, k] = np.abs(predicted[:, :, k, None] - observed).min(axis=-1)
    available = network.covered[use] & (predicted >= -36) & (predicted <= -1)
    good = available & (nearest <= 3)
    count, total = good.sum(-1), available.sum(-1)
    spread = np.where(good, along, -np.inf).max(-1) - np.where(good, along, np.inf).min(-1)
    match = np.where(good, 1 - nearest / 6, 0).sum(axis=-1)
    agreement = (match - 0.2 * (total - count)) / np.maximum(total, 1)
    score = np.where((count >= 6) & (spread >= 35), agreement * np.minimum(1, count/10), -np.inf)
    if in_window:
        score[(INTERCEPTS < 0) | (INTERCEPTS > 17)] = -np.inf
    i, j = np.unravel_index(score.argmax(), score.shape)
    if score[i, j] < 0.15:
        return None, 0, np.nan
    return int(INTERCEPTS[i]), int(count[i, j]), float(SPEEDS[j])


def select(spatial, row, network, anchor, speed, method):
    if anchor is None or not 0 <= anchor <= 17:
        return None
    if method == "earliest":
        if not np.isfinite(row.cue_arrival):
            return None
        node, offset = int(row.selected_up), int(row.cue_arrival)
        distance = spatial.distance[row.col, node]
        angle = separation(spatial.bearing[row.col, node], row.wind_from)
        error = abs(anchor - distance*np.cos(np.deg2rad(angle))/speed - offset)
        return (node, offset, float(error)) if error <= 8 else None
    expected = anchor - network.along / speed
    candidates = []
    allowed = set(map(int, row.up.split())) if method == "fitted_original" else set(network.nodes)
    for k, predicted in enumerate(expected):
        node = int(network.nodes[k])
        if node not in allowed or not network.covered[k]:
            continue
        for sign in np.flatnonzero(network.hits[:, k]):
            offset = int(network.times[sign])
            error = abs(offset-predicted)
            if method in ("earliest_network", "recent_network") or (-36 <= predicted <= -1 and error <= 3):
                candidates.append((error, -abs(network.slopes[sign, k]), node, offset))
    if not candidates:
        return None
    if method in ("earliest_network", "recent_network"):
        sign = 1 if method == "earliest_network" else -1
        error, _, node, offset = min(candidates, key=lambda item: (sign*item[3], item[1], item[2]))
        if not -36 <= expected[np.searchsorted(network.nodes, node)] <= -1:
            return None
    else:
        error, _, node, offset = min(candidates)
    return (node, offset, float(error)) if error <= 3 else None


def cohort(spatial, manifest):
    frame = pd.read_csv(manifest)
    qualified = []
    for row in frame.itertuples(index=False):
        if not row.local_prefront:
            continue
        if row.manifest_cohort == "front":
            if 6 <= row.onset <= 17 and row.observed_cooling_c >= 1:
                qualified.append({**row._asdict(), "kind": "front", "score_onset": row.onset,
                                  "block_id": row.system})
            continue
        if row.onset >= 0 or len(sustained(spatial.anomaly[:, row.col], row.o - 36, row.o + HORIZON)):
            continue
        truth = spatial.temp[row.o:row.o+HORIZON, row.col]
        if abs(cooling(truth, 9)) <= 1:
            issue = pd.Timestamp(row.issue)
            block = (issue - pd.Timestamp("2022-01-03", tz="UTC")).days // 42
            qualified.append({**row._asdict(), "kind": "nonfront", "score_onset": 8, "block_id": f"week-group-{block}"})
    return pd.DataFrame(qualified)


def measure(spatial, row, network, anchor, size, speed, method, *, in_window=False):
    chosen = select(spatial, row, network, anchor, speed, method)
    result = {"case_id": row.case_id, "archive": row.archive, "kind": row.kind, "system": row.system,
              "block_id": row.block_id, "issue": row.issue, "method": method, "raw_clock_h": anchor,
              "fitted_stations": size, "speed_kmh": speed, "local_clock_h": row.score_onset,
              "original_cue_h": row.cue_arrival,
              "original_gap_h": row.score_onset-row.cue_arrival if row.kind == "front" else np.nan,
              "original_slope_c": row.cue_amplitude_c, "issued": False}
    if chosen is None:
        return result
    node, offset, error = chosen
    donor = SimpleNamespace(**{**row._asdict(), "selected_up": node, "cue_arrival": offset})
    local, _, _, common = pulse_data(spatial, donor)
    dst = anchor + OFFSETS
    support = common & np.isfinite(local[dst.clip(0, HORIZON-1)]) & (dst >= 0) & (dst < HORIZON)
    if not support.any():
        return result
    other = spatial.distance[node, network.nodes] > 30
    ref_anchor, _, _ = fit_plane(network, other, in_window=in_window)
    result.update({
        "issued": True, "clock_h": anchor, "point_id": int(spatial.weather.points.index[node]), "node": node,
        "cue_h": offset, "slope_c": float(-spatial.change[row.o + offset, node]),
        "departure_c": float(spatial.anomaly[row.o + offset, node]), "in_fit_error_h": error,
        "distance_km": float(spatial.distance[row.col, node]), "pulse_hours": int(support.sum()),
        "timing_error_h": anchor-row.score_onset if row.kind == "front" else np.nan,
        "observed_gap_h": row.score_onset-offset if row.kind == "front" else np.nan,
        "held_area_clock_h": ref_anchor,
    })
    return result


def decode(model, spatial, row, metadata):
    j, c = row.o, row.col
    dst_clock = int(row.score_onset)
    target = spatial.temp[j-CONTEXT:j, c]
    truth = spatial.temp[j:j+HORIZON, c]
    sample = Sample(row.case_id, row.system, row.kind, dst_clock, truth, target, np.empty((0, 0)), np.empty((0, 0)))
    native, branch = replay(model, (target, None, None))
    output = [record(sample, "native", native, variant="reference", diff=branch)]
    cached = {}
    fixed = reference = None
    for m in metadata:
        donor = SimpleNamespace(**{**row._asdict(), "selected_up": m["node"], "cue_arrival": m["cue_h"]})
        local, pulse, sham, common = pulse_data(spatial, donor)
        if fixed is None:
            inputs = cue_input(sample.target, local)
            fixed, _ = scale_state(model, inputs)
            reference, _ = replay(model, inputs, fixed_state=fixed)
        for arm, vector in (("aligned", pulse), ("shifted", sham)):
            key = (m["node"], m["cue_h"], m["clock_h"], arm)
            if key not in cached:
                future = embed(local, vector, m["clock_h"], common)
                cached[key] = replay(model, cue_input(sample.target, future), fixed_state=fixed)
            predicted, branch = cached[key]
            adjusted = native.copy()
            adjusted[Q50] += predicted[Q50] - reference[Q50]
            delta = adjusted[Q50] - native[Q50]
            strongest = min(np.mean(delta[k:k+7]) for k in range(HORIZON-6))
            largest_cooling = max(cooling(delta, h+1) for h in range(6, 18))
            output.append(record(sample, arm, adjusted, variant=m["method"], diff=branch,
                                 any_seven_hour_cooling_c=float(-strongest), max_window_cooling_c=float(largest_cooling)))
    return output


def summarizes(timing, forecast):
    forecast = pd.DataFrame(forecast)
    native = forecast[forecast.arm.eq("native")].set_index(["archive", "case_id"])
    alternatives = forecast[forecast.arm.eq("aligned")].set_index(["archive", "case_id", "variant"])
    shifted = forecast[forecast.arm.eq("shifted")].set_index(["archive", "case_id", "variant"])
    values = []
    for row in timing.itertuples(index=False):
        key = (row.archive, row.case_id)
        contrast = (*key, row.method)
        if row.issued:
            a, b = alternatives.loc[contrast], native.loc[key]
            true_cooling = float(a.cooling_c - b.cooling_c)
            error = float(a.onset_mae_c - b.onset_mae_c)
            paired = float(a.onset_mae_c - shifted.loc[contrast].onset_mae_c)
            biggest = float(a.max_window_cooling_c)
            decrease = float(a.any_seven_hour_cooling_c)
        else:
            true_cooling, error, paired, biggest, decrease = (0.,)*5
        values.append({**row._asdict(), "on_time": bool(row.issued and abs(row.timing_error_h) <= 3),
                       "cooling_gain_c": true_cooling, "onset_mae_delta_c": error,
                       "onset_mae_vs_shifted_c": paired, "any_cooling_gain_c": biggest,
                       "any_seven_hour_q50_drop_c": decrease,
                       "false_cooling": row.kind == "nonfront" and true_cooling >= FALSE_COOLING,
                       "false_cooling_any_window": row.kind == "nonfront" and biggest >= FALSE_COOLING})
    effects = pd.DataFrame(values)
    summaries = []
    for (archive, kind, method), group in effects.groupby(["archive", "kind", "method"]):
        alerts = group[group.issued]
        for metric in ("issued", "on_time", "false_cooling", "false_cooling_any_window", "cooling_gain_c",
                       "onset_mae_delta_c", "onset_mae_vs_shifted_c", "timing_error_h"):
            values = group[metric].abs() if metric == "timing_error_h" else group[metric]
            summaries.append({"archive": archive, "kind": kind, "method": method,
                              "metric": "absolute_timing_error_h" if metric == "timing_error_h" else metric,
                              "eligible": len(group), "alerts": len(alerts), "hits": int(group.on_time.sum()),
                              **cluster_stats(values.to_numpy(dtype=float), group.block_id)})
    return effects, pd.DataFrame(summaries)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--checkpoint", type=Path, default=CHECKPOINT)
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--in-window", action="store_true", help="Fit only fronts due within the forecast window")
    args = parser.parse_args()
    if args.out is None:
        args.out = DESTINATION / "in_window" if args.in_window else DESTINATION
    args.out.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(args.threads)
    model = Model(args.checkpoint, 4)
    timing, forecasts = [], []
    for archive, directory, source, wind in (
        ("2023–25", HISTORY, OUT / "historical_cohort.csv", WIND),
        ("2022–23", FRESH, FOLLOWUP / "fresh_cohort.csv", None),
    ):
        spatial = SpatialCases(Weather15(directory, external_wind=wind))
        qualified = cohort(spatial, source).assign(archive=archive)
        print(f"{archive}: {qualified.kind.value_counts().to_dict()}", flush=True)
        for i, row in enumerate(qualified.itertuples(index=False)):
            network = observed_network(spatial, row)
            anchor, size, speed = fit_plane(network, in_window=args.in_window)
            if not args.in_window and i % 67 == 0:
                reference = arrival_plane(spatial, row)[:3]
                assert (anchor, size) == reference[:2]
                if anchor is not None:
                    assert speed == reference[2]
            results = [measure(spatial, row, network, anchor, size, speed, method, in_window=args.in_window)
                       for method in METHODS]
            timing.extend(results)
            ready = [result for result in results if result["issued"]]
            if ready:
                forecasts.extend({"archive": archive, **r} for r in decode(model, spatial, row, ready))
                print(f"{archive} {row.case_id} {row.kind}: {[r['method'] for r in ready]}", flush=True)
        pd.DataFrame(timing).to_csv(args.out / "clocks.csv", index=False)
        pd.DataFrame(forecasts).to_csv(args.out / "forecasts.csv", index=False)
    effects, statistics = summarizes(pd.DataFrame(timing), forecasts)
    effects.to_csv(args.out / "effects.csv", index=False)
    statistics.to_csv(args.out / "estimates.csv", index=False)
    with Path(__file__).open("rb") as stream:
        checksum = file_digest(stream, "sha256").hexdigest()
    write_json(args.out / "settings.json", {"checkpoint": CHECKPOINT_SHA256, "model": model.settings(),
                                            "code_sha256": checksum, "timely_tolerance_h": 3,
                                            "fit_in_forecast_window": args.in_window,
                                            "false_cooling_threshold_c": FALSE_COOLING})


if __name__ == "__main__":
    main()
