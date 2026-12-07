"""Replay Vienna's eight Phase I cold drops and audit the spatial cues."""

import argparse
import json
import os
import re
from hashlib import sha256
from pathlib import Path
from time import perf_counter
from unittest.mock import patch

os.environ["TORCHDYNAMO_DISABLE"] = "1"

import numpy as np
import pandas as pd
import torch

from phase2_pair2.paths import EXPERIMENTS
from phase2_pair2.pilot.pilot_cases import ROOT, timestamps
from phase2_pair2.pilot.pilot_experiments import CHECKPOINT_SHA256, Model
from phase2_pair2.pilot.run_phase2_pilot import save, write_json
from phase2_pair2.pilot.tirex2_internal_maps import CHECKPOINT_REVISION

BASE = EXPERIMENTS / "covariate_front"
TARGET = 2798
WEST = (2126, 2822, 2724)
WEATHER = ("RH2M", "TD2M", "UU", "VV", "P0", "GL", "RR", "wind_speed", "wind_dir")
HISTORIES = (672, 2048)
HORIZON = 24
LAGS = range(0, 25, 3)
CLOCK = np.arange(-36, 24)
PHASE1_NAME = "phase1-model-behavior/pair-2/Phase1_Pair2_Findings.ipynb"
RINGS = ((40, 120), (120, 240))
RING_BEARING = (290, 20)
EARLY_CROSSING_C = -2.0
REPLAY_ARMS = ("temperature", "local_weather", "west_weather")
LAG_ARMS = {0: "upwind_cooling", 24: "shifted_upwind_cooling",
            **{lag: f"lag_{lag:02d}h" for lag in LAGS[1:-1]}}
BASE_CHECKPOINT = Path.home() / ".cache/huggingface/hub/models--NX-AI--TiRex-2/snapshots" / CHECKPOINT_REVISION
PROTOCOL = {
    "source": PHASE1_NAME,
    "target_point": TARGET,
    "west_points_in_phase1": list(WEST),
    "history_hours": list(HISTORIES),
    "first_forecast_hour_before_drop_24h_minimum": 12,
    "onset_rule": "First 3-hour cooling departure vs same hour yesterday <= -2 C, sustained at next hour, in drop minimum -30 to +3 h.",
    "wind_rule": "Three observed hourly wind vectors ending at the last observation; grid candidate distance >= 15 km; within 45 degrees of the mean wind-from bearing.",
    "matching_rule": "Greedy in ascending distance of the original western points; prioritize complete coverage, nearest distance, then angular proximity. Downwind balances coverage and distance.",
    "confirm_spatial_contrast": "Upwind trailing 3 h cooling vs matched downwind cooling, 2048 h; MAE and signed drop-hour error. Show all cases and condition separately on observed upwind cooling.",
    "smallest_meaningful_mae_change_c": 0.25,
    "lag_selection": "Lowest discovery MAE over 0, 3, ..., 24 h at fixed 2048 h by equal case weight; shift covariate history into later hours with NaN left padding.",
}


def point_data(grid, points, variables):
    frame = pd.read_parquet(
        grid / "grid_long.parquet",
        columns=["time", "point_id", *variables],
        filters=[("point_id", "in", list(points))],
    )
    frame["time"] = timestamps(frame.time)
    return {
        int(point): part.groupby("time")[list(variables)].mean().sort_index().asfreq("h")
        for point, part in frame.groupby("point_id")
    }


def phase1_drops(temperature):
    """Match A2's hit grouping on the 24-hour temperature change."""
    change = temperature.diff(24)
    hits = change[change <= -8]
    groups = hits.index.to_series().diff().gt(pd.Timedelta(hours=6)).cumsum().to_numpy()
    drops = [(values.idxmin(), values.min()) for _, values in hits.groupby(groups)]
    return pd.DataFrame(drops, columns=["drop_time", "drop24_c"]).sort_values("drop24_c").head(8)


def bearing_geometry(points, target):
    delta = (points[["x", "y"]] - points.loc[target, ["x", "y"]]) / 1000
    return pd.DataFrame({
        "distance": np.hypot(delta.x, delta.y),
        "bearing": np.degrees(np.arctan2(delta.x, delta.y)) % 360,
    }, index=points.index)


def separation(a, b):
    return abs((a - b + 180) % 360 - 180)


def selection_candidates(geometry, direction, radius):
    angle = separation(geometry.bearing, direction)
    valid = (angle <= 45) & (geometry.distance >= 15)
    score = abs(geometry.distance - radius) + 0.25 * angle
    return score.loc[valid].nsmallest(8).index.tolist()


def match_points(geometry, temperature, candidates, start, reference, direction):
    """A fixed-size upwind set and a distance/coverage-matched downwind set."""
    stop = start - pd.Timedelta(hours=1)
    left = start - pd.Timedelta(hours=max(HISTORIES) + 27)
    coverage = {p: float(temperature[p].loc[left:stop].notna().mean())
                for side in candidates for bucket in side for p in bucket if p in temperature}
    ups, downs = [], []
    for radius, up, down in zip(reference, *candidates):
        angular_error = lambda p, origin: separation(geometry.loc[p, "bearing"], origin)
        up_options = [p for p in up if p in coverage and p not in ups]
        a = min(up_options, key=lambda p: (
            coverage[p] < 0.98, abs(geometry.loc[p, "distance"] - radius)
            + 0.25 * angular_error(p, direction), p,
        ))
        down_options = [p for p in down if p in coverage and p not in downs]
        b = min(down_options, key=lambda p: (
            abs(coverage[p] - coverage[a]) > 0.02,
            abs(geometry.loc[p, "distance"] - geometry.loc[a, "distance"])
            + 0.25 * angular_error(p, (direction + 180) % 360), p,
        ))
        ups.append(int(a))
        downs.append(int(b))
    return ups, downs, coverage


def arrival(temperature, drop_time):
    anomaly = temperature.diff(3) - temperature.diff(3).shift(24)
    window = anomaly.loc[drop_time - pd.Timedelta(hours=30):drop_time + pd.Timedelta(hours=4)]
    early = window.le(EARLY_CROSSING_C)
    hit = window.index[(early & early.shift(-1, fill_value=False)).to_numpy()]
    return hit[0] if len(hit) else pd.NaT


def forecast_origin(drop):
    # The original notebook's "start" is the first forecast hour.
    return drop - pd.Timedelta(hours=12)


def classify_systems(drops, manifest):
    front = manifest.loc[manifest.cohort.eq("front"), ["system", "split"]].drop_duplicates()
    if front.system.duplicated().any():
        raise ValueError("A weather system occurs in multiple splits")
    times = pd.to_datetime(front.system, utc=True, format="mixed")
    assignments = []
    for drop in drops:
        hours = (times - drop).abs() / pd.Timedelta(hours=1)
        if hours.min() <= 48:
            entry = front.loc[hours.idxmin()]
            assignments.append((entry.system, entry.split))
        else:
            assignments.append((f"Vienna {drop.date()}", "unmatched"))
    return assignments


def normalized(values):
    values = np.asarray(values, dtype="float32")
    scale = values.std(axis=-1, keepdims=True)
    return (values - values.mean(axis=-1, keepdims=True)) / np.where(scale > 1e-6, scale, 1.0)


class Vienna:
    """Load both grids while retaining each original preprocessing convention."""

    def __init__(self, grid, grid15):
        self.points = pd.read_csv(grid / "points_with_labels.csv").set_index("point_id")
        self.geometry = bearing_geometry(self.points, TARGET)
        self.fixed = point_data(grid, [TARGET, *WEST], ["T2M", *WEATHER])
        self.temperature = self.fixed[TARGET].T2M
        self.drops = phase1_drops(self.temperature).reset_index(drop=True)
        self.direction = {}
        self.candidates = {}
        self.reference = sorted(self.geometry.loc[list(WEST), "distance"])
        for drop in self.drops.drop_time:
            start = forecast_origin(drop)
            wind = self.fixed[TARGET].loc[start - pd.Timedelta(hours=3):start - pd.Timedelta(hours=1)]
            direction = float(np.degrees(np.arctan2(-wind.UU.mean(), -wind.VV.mean())) % 360)
            self.direction[drop] = direction
            self.candidates[drop] = [[selection_candidates(self.geometry, azimuth, radius)
                                      for radius in self.reference]
                                     for azimuth in (direction, (direction + 180) % 360)]
        candidates = sorted({point for sides in self.candidates.values()
                             for side in sides for region in side for point in region})
        self.neighbors = point_data(grid, candidates, ["T2M"])
        self.neighbor_t = {p: part.T2M for p, part in self.neighbors.items()}
        self.matches = {drop: match_points(self.geometry, self.neighbor_t, pairs,
                                           forecast_origin(drop), self.reference, self.direction[drop])
                        for drop, pairs in self.candidates.items()}
        up_points = sorted({p for up, _, _ in self.matches.values() for p in up})
        self.upwind_weather = point_data(grid, up_points, WEATHER)
        self.rings, self.source15 = self.northwest_rings(grid15)
        self.local_bundle = self.fixed[TARGET][list(WEATHER)].interpolate(limit=3, limit_area="inside")
        # Legacy pivot orders each variable first, then western point ID.
        self.west_bundle = pd.concat(
            [self.fixed[p][variable] for variable in sorted(WEATHER) for p in sorted(WEST)], axis=1
        ).interpolate(limit=3, limit_area="inside")

    def northwest_rings(self, grid):
        points = pd.read_csv(grid / "points_with_labels.csv").set_index("point_id")
        origin = self.points.loc[TARGET, ["x", "y"]].astype(float)
        closest = int(((points.x - origin.x) ** 2 + (points.y - origin.y) ** 2).idxmin())
        geometry = bearing_geometry(points, closest)
        nw = (geometry.bearing >= RING_BEARING[0]) | (geometry.bearing <= RING_BEARING[1])
        rings = [geometry.index[nw & geometry.distance.ge(low) & geometry.distance.lt(high)].tolist()
                 for low, high in RINGS]
        raw = point_data(grid, sorted({p for ring in rings for p in ring}), ["T2M"])
        filled = pd.DataFrame({p: part.T2M.ffill(limit=3) for p, part in raw.items()})
        return pd.concat([filled[ring].diff(3).mean(axis=1) for ring in rings], axis=1).fillna(0), {
            "origin_15km": closest, "points_per_ring": list(map(len, rings)),
        }

    def inputs(self, drop, history, *, controls, fit_lags=False, chosen_lag=None):
        start = forecast_origin(drop)
        index = pd.date_range(end=start - pd.Timedelta(hours=1), periods=history, freq="h")
        target = self.temperature.reindex(index).to_numpy(np.float32, copy=True)
        result = {
            "temperature": None,
            "local_weather": normalized(self.local_bundle.reindex(index).to_numpy().T),
            "west_weather": normalized(self.west_bundle.reindex(index).to_numpy().T),
        }
        if not controls:
            return target, result

        up, down, _ = self.matches[drop]
        group_t = {
            "west": pd.DataFrame({p: self.fixed[p].T2M for p in sorted(WEST)}),
            "upwind": pd.DataFrame({p: self.neighbor_t[p] for p in up}),
            "downwind": pd.DataFrame({p: self.neighbor_t[p] for p in down}),
        }

        def safe(frame, *, diff=0, lag=0):
            frame = frame.ffill(limit=3)
            if diff:
                frame = frame.diff(diff)
            return frame.shift(lag).reindex(index).to_numpy(dtype=np.float32, copy=True).T

        up_bundle = pd.concat(
            [self.upwind_weather[p][variable] for variable in sorted(WEATHER) for p in up], axis=1
        )
        result["upwind_weather"] = safe(up_bundle)
        for label in ("west", "upwind"):
            result[f"{label}_temperature"] = safe(group_t[label])
            result[f"{label}_cooling"] = safe(group_t[label], diff=3)
            # Match both the weather values and the row count in these contrasts.
            if label == "west":
                west_raw = pd.concat(
                    [self.fixed[p][v] for v in sorted(WEATHER) for p in sorted(WEST)], axis=1
                )
                weather = safe(west_raw)
            else:
                weather = result["upwind_weather"]
            result[f"{label}_weather_plus_cooling"] = np.concatenate((weather, result[f"{label}_cooling"]))
            result[f"{label}_weather_plus_sham"] = np.concatenate((weather, safe(group_t[label], diff=3, lag=24)))
        result["downwind_cooling"] = safe(group_t["downwind"], diff=3)
        result["shifted_upwind_cooling"] = safe(group_t["upwind"], diff=3, lag=24)
        result["nw_rings_15km"] = safe(self.rings)
        result["shifted_nw_rings_15km"] = safe(self.rings, lag=24)
        if history == max(HISTORIES):
            lags = LAGS[1:-1] if fit_lags else [chosen_lag] if chosen_lag in LAGS[1:-1] else []
            for lag in lags:
                result[LAG_ARMS[lag]] = safe(group_t["upwind"], diff=3, lag=lag)
        return target, result

    def diagnostics(self):
        points, curves, notes = [], [], []
        for rank, (drop, change) in enumerate(self.drops.itertuples(index=False, name=None), start=1):
            start = forecast_origin(drop)
            last_seen = start - pd.Timedelta(hours=1)
            up, down, coverage = self.matches[drop]
            local_onset = arrival(self.temperature, drop)
            at_drop = self.fixed[TARGET].loc[drop, "wind_dir"]
            clock = pd.date_range(start=drop + pd.Timedelta(hours=int(CLOCK[0])), periods=len(CLOCK), freq="h")
            any_upwind = False
            for role, point_ids in (("Vienna", [TARGET]), ("Fixed western", WEST),
                                    ("Issuance-time upwind", up), ("Matched downwind", down)):
                for p in point_ids:
                    temporary = self.fixed[p].T2M if p in self.fixed else self.neighbor_t[p]
                    crossing = arrival(temporary, drop)
                    early = pd.notna(crossing) and crossing <= last_seen
                    any_upwind |= role == "Issuance-time upwind" and early
                    distance, bearing = self.geometry.loc[p, ["distance", "bearing"]]
                    along = distance * np.cos(np.radians(bearing - self.direction[drop]))
                    points.append({
                        "rank": rank, "role": role, "point_id": p,
                        "longitude": self.points.loc[p, "lon"], "latitude": self.points.loc[p, "lat"],
                        "distance_km": distance, "bearing_deg": bearing, "along_wind_km": along,
                        "coverage": coverage.get(p, float(temporary.loc[
                            start - pd.Timedelta(hours=max(HISTORIES) + 27):last_seen
                        ].notna().mean())),
                        "arrival": crossing,
                        "arrival_relative_h": (crossing - drop) / pd.Timedelta(hours=1),
                        "arrival_observed_at_issuance": early,
                        "arrival_to_local_h": (local_onset - crossing) / pd.Timedelta(hours=1),
                    })
                    curves.extend({
                        "rank": rank, "role": role, "point_id": p, "relative_hour": hour, "temperature_c": value,
                    } for hour, value in zip(CLOCK, temporary.reindex(clock)))
            notes.append({
                "rank": rank, "drop_time": drop, "first_forecast_hour": start, "last_observation": last_seen,
                "reported_24h_drop_c": change, "wind_from_at_issuance_deg": self.direction[drop],
                "wind_from_at_reported_drop_deg": at_drop, "local_arrival": local_onset,
                "local_cooling_observed": pd.notna(local_onset) and local_onset <= last_seen,
                "upwind_cooling_observed": any_upwind,
            })
        return pd.DataFrame(notes), pd.DataFrame(points), pd.DataFrame(curves)


def cache_key(model, target, rows):
    digest = sha256(repr(model.settings()).encode())
    digest.update(target.tobytes())
    for arm, cov in rows.items():
        digest.update(arm.encode())
        if cov is not None:
            digest.update(np.asarray(cov.shape, dtype=np.int64).tobytes())
            digest.update(cov.tobytes())
    return digest.hexdigest()


def forecasts(model, cache, target, rows):
    key = cache_key(model, target, rows)
    file = cache / f"{key}.npz"
    if file.exists():
        with np.load(file) as arrays:
            return arrays["predictions"], arrays["diff"], arrays["seconds"].item()

    predictions = []
    diff = []
    begin = perf_counter()
    transform = model.net.postprocessor.transform_input

    def capture(*args, **kwargs):
        batch, context, options = transform(*args, **kwargs)
        diff.extend(mask[0] for mask in options["diff_masks"])
        return batch, context, options

    with patch.object(model.net.postprocessor, "transform_input", capture):
        # The public batcher packs variates, so keep the wide arms in separate calls.
        for cov in rows.values():
            result = model.wrapper.forecast(
                [model.series(target, cov)], prediction_length=HORIZON,
                output_type="numpy", batch_size=model.batch_size,
            )
            predictions.append(result[0][0])
    predictions = np.asarray(predictions)
    diff = np.asarray(diff, dtype=bool)
    seconds = perf_counter() - begin
    save(file, predictions=predictions, diff=diff, seconds=seconds)
    return predictions, diff, seconds


def saved_phase1_scores():
    notebook = json.loads((ROOT / PHASE1_NAME).read_text())
    pattern = r"Cold drop (\d+) of .*?24h MAE (\d+\.\d+) deg C.*?truth\) (-?\d+\.\d+) deg C"
    arms = {(672, "temperature"): 13, (672, "local_weather"): 16, (2048, "west_weather"): 20}
    return pd.DataFrame([
        {"history_h": history, "arm": arm, "rank": int(rank),
         "phase1_mae_c": float(mae), "phase1_signed_at_drop_c": float(error)}
        for (history, arm), cell in arms.items()
        for rank, mae, error in re.findall(pattern, "".join(
            "".join(output.get("text", [])) for output in notebook["cells"][cell]["outputs"]
        ))
    ])


def freeze_lag(scores, cases, destination):
    discovery = pd.DataFrame(scores).merge(cases[["rank", "system", "split"]], on="rank")
    discovery = discovery[discovery.split.eq("discovery") & discovery.history_h.eq(max(HISTORIES))
                          & discovery.arm.isin(LAG_ARMS.values())]
    means = discovery.groupby("arm").mae_c.mean()
    if len(means) != len(LAG_ARMS):
        raise ValueError("Lag selection requires all discovery arms")
    chosen = means.idxmin()
    lag = next(k for k, v in LAG_ARMS.items() if v == chosen)
    record = {
        "chosen_arm": chosen, "lag_hours": lag, "discovery_mean_mae_c": means.to_dict(),
        "discovery_systems": sorted(discovery.system.unique()),
    }
    if destination.exists() and json.loads(destination.read_text()) != record:
        raise ValueError("Lag selection differs from the frozen copy. Use a fresh output directory.")
    write_json(destination, record)
    return lag


def run(args):
    torch.set_num_threads(args.threads)
    args.out.mkdir(parents=True, exist_ok=True)
    protocol_path = args.out / "protocol.json"
    if protocol_path.exists():
        if json.loads(protocol_path.read_text()) != PROTOCOL:
            raise ValueError("The Vienna protocol differs from the frozen copy. Use a fresh output directory.")
    else:
        write_json(protocol_path, PROTOCOL)
    vienna = Vienna(args.grid, args.grid15)
    cases, sites, observed = vienna.diagnostics()
    if args.replay_only:
        cases["system"], cases["split"] = "", "replay"
    else:
        cases[["system", "split"]] = classify_systems(cases.drop_time, pd.read_csv(args.weather_manifest))
    cases.to_csv(args.out / "cases.csv", index=False)
    sites.to_csv(args.out / "sites.csv", index=False)
    observed.to_csv(args.out / "observed.csv", index=False)
    model = Model(args.checkpoint, batch_size=32)
    write_json(args.out / "settings.json", {**model.settings(), **vienna.source15,
               "checkpoint_sha256": CHECKPOINT_SHA256, "python_torch_threads": args.threads})
    quantiles = [0, 4, 8]
    scores, forecast_rows = [], []
    eligible = cases if args.rank is None else cases[cases["rank"].eq(args.rank)]
    lag = None
    for case in eligible.sort_values("split", key=lambda split: split.map(
        {"discovery": 0, "confirmation": 1, "unmatched": 2, "replay": 3}
    ), kind="stable").itertuples(index=False):
        if case.split == "confirmation" and lag is None and args.rank is None:
            lag = freeze_lag(scores, cases, args.out / "lag_selection.json")
        truth_index = pd.date_range(start=case.first_forecast_hour, periods=HORIZON, freq="h")
        truth = vienna.temperature.reindex(truth_index).to_numpy()
        if not np.isfinite(truth).all():
            raise ValueError(f"Incomplete Vienna evaluation trajectory for case {case.rank}")
        for history in HISTORIES:
            target, rows = vienna.inputs(case.drop_time, history, controls=not args.replay_only,
                                         fit_lags=case.split == "discovery", chosen_lag=lag)
            predictions, diff, seconds = forecasts(model, args.cache, target, rows)
            print(f"Vienna case {case.rank} | {history} h | {len(rows)} forecasts | {seconds:.2f} s", flush=True)
            for i, arm in enumerate(rows):
                q10, median, q90 = predictions[i, quantiles]
                errors = median - truth
                scores.append({
                    "rank": case.rank, "history_h": history, "arm": arm, "differenced": diff[i],
                    "mae_c": abs(errors).mean(), "signed_at_drop_c": errors[12],
                    "drop_width_c": q90[12] - q10[12],
                    "context_coverage": float(np.isfinite(target).mean()),
                    "covariate_rows": len(rows[arm]) if rows[arm] is not None else 0,
                    "covariate_coverage": float(np.isfinite(rows[arm]).mean()) if rows[arm] is not None else np.nan,
                })
                forecast_rows.extend({"rank": case.rank, "history_h": history, "arm": arm,
                                      "lead": lead, "truth_c": y, "q10_c": l, "q50_c": m, "q90_c": h}
                                     for lead, (y, l, m, h) in enumerate(zip(truth, q10, median, q90), 1))
    scores = pd.DataFrame(scores).merge(saved_phase1_scores(), how="left")
    scores.to_csv(args.out / "scores.csv", index=False)
    pd.DataFrame(forecast_rows).to_csv(args.out / "forecasts.csv", index=False)
    if not args.replay_only and args.rank is None:
        relevant = scores.merge(cases[["rank", "system", "split", "upwind_cooling_observed"]], on="rank")
        relevant.loc[relevant.history_h.eq(max(HISTORIES))
                     & relevant.arm.isin((LAG_ARMS[lag], "upwind_cooling"))
                     & relevant.split.eq("confirmation")].to_csv(args.out / "confirmation_lag.csv", index=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--grid", type=Path, default=ROOT / "data/austria_5km")
    parser.add_argument("--grid15", type=Path, default=ROOT / "data/austria_15km")
    parser.add_argument("--weather-manifest", type=Path, default=BASE / "weather/manifest.csv")
    parser.add_argument("--checkpoint", type=Path, default=BASE_CHECKPOINT)
    parser.add_argument("--out", type=Path, default=BASE / "vienna")
    parser.add_argument("--cache", type=Path, default=ROOT / "data/tirex2-covariate-front/vienna")
    parser.add_argument("--rank", type=int, choices=range(1, 9))
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--replay-only", action="store_true")
    run(parser.parse_args())


if __name__ == "__main__":
    main()
