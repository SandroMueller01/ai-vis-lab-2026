"""Reproduce the 15 km front replay and audit the cues available at issuance."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd

from phase2_pair2.paths import EXPERIMENTS, ROOT

ARTIFACTS = EXPERIMENTS / "covariate_front/weather"
CONTEXT, HORIZON, BEFORE = 1680, 24, 6
SETUPS = ("A", "B", "C", "D", "E", "F", "G", "U", "GU", "Ua")
FIELDS = ("T2M", "P0", "RH2M", "UU", "VV")
RINGS = ((40, 120), (120, 240))
HOLDOUT = pd.Timestamp("2026-08-17", tz="UTC")
SEED = 2607
POSITIVE_EFFECT_C = 0.25
REPLAY_PROTOCOL = 1


def utc(values):
    return pd.to_datetime(values, utc=True, format="mixed")


def trailing_change(values, hours=3):
    change = np.full_like(values, np.nan)
    change[hours:] = values[hours:] - values[:-hours]
    return change


def mean_by_month_hour(values, times):
    return pd.DataFrame(values).groupby([times.month, times.hour]).transform("mean").to_numpy(np.float32)


def standardize(past, replace_missing=False):
    if replace_missing:
        past = np.nan_to_num(past)
    return (past - np.nanmean(past, axis=1, keepdims=True)) / np.maximum(np.nanstd(past, axis=1, keepdims=True), 1e-3)


class Weather15:
    """Raw weather, Phase I transforms, and parallel issuance-safe inputs."""

    def __init__(self, data, *, external_wind=None):
        data = Path(data)
        bundled = FIELDS if external_wind is None else ("T2M", "P0")
        frame = pd.read_parquet(data / "grid_long.parquet", columns=["point_id", "time", *bundled])
        wind = None
        if external_wind is not None:
            files = sorted(Path(external_wind).glob("wind_*.parquet"))
            if not files:
                raise ValueError(f"No historical wind shards at {external_wind}")
            wind = pd.concat(map(pd.read_parquet, files), ignore_index=True)
        self.raw, self.legacy, self.safe = {}, {}, {}
        points = pd.read_csv(data / "points_with_labels.csv").set_index("point_id")
        fields = bundled if wind is None else (*bundled, "UU", "VV")
        for field in fields:
            source = wind if field not in bundled else frame
            wide = source.pivot(index="time", columns="point_id", values=field)
            if field not in bundled and (
                not utc(wide.index).equals(self.times) or not wide.columns.equals(self.points.index)
            ):
                raise ValueError("Historical wind and temperature grids differ")
            self.times = utc(wide.index)
            self.points = points.loc[wide.columns]
            divisor = 100 if field == "P0" else 1
            self.raw[field] = wide.to_numpy(np.float32) / divisor
            self.legacy[field] = wide.interpolate(limit=3, limit_area="inside").to_numpy(np.float32) / divisor
            self.safe[field] = wide.ffill(limit=3).to_numpy(np.float32) / divisor
        tick = np.diff(self.times.as_unit("ns").asi8)
        if not np.all(tick == 3_600_000_000_000):
            raise ValueError("The study expects a continuous hourly weather grid")
        self.columns = {point_id: index for index, point_id in enumerate(self.points.index)}
        self.peaks, self.passages = self.local_passages(data)
        self.flags = self.make_flags()
        self.change = {field: trailing_change(values) for field, values in self.legacy.items()}
        self.safe_change = {field: trailing_change(values) for field, values in self.safe.items()}
        xy = self.points[["x", "y"]].to_numpy() / 1000
        dx, dy = (xy[None] - xy[:, None]).transpose(2, 0, 1)
        distance = np.hypot(dx, dy)
        bearing = np.degrees(np.arctan2(dx, dy)) % 360
        northwest = (bearing >= 290) | (bearing <= 20)
        self.neighbours = [
            [np.flatnonzero(row) for row in (northwest & (distance >= lo) & (distance < hi))] for lo, hi in RINGS
        ]
        self.ring_n = np.array([[len(js) for js in ring] for ring in self.neighbours])
        self.up = self.aggregate(self.change["T2M"], legacy=True)
        anomaly = self.change["T2M"] - mean_by_month_hour(self.change["T2M"], self.times)
        self.up_anomaly = self.aggregate(anomaly, legacy=True)
        self.safe_up = self.aggregate(self.safe_change["T2M"])
        self.raw_up = self.aggregate(trailing_change(self.raw["T2M"]))

    def local_passages(self, directory):
        front = pd.read_csv(directory / "fronts.csv")
        peaks = utc(front.loc[front.cold_front, "peak_time"])
        events = pd.read_parquet(directory / "events.parquet")
        onset = (
            events.loc[events.kind.eq("cold_front")]
            .groupby("episode")
            .agg(point_id=("point_id", "first"), label=("time", "min"))
        )
        onset["label"] = utc(onset.label)
        temperature = self.legacy["T2M"]
        forward = np.full_like(temperature, np.nan)
        forward[:-3] = temperature[3:] - temperature[:-3]
        anomaly = forward - mean_by_month_hour(forward, self.times)
        rows = []
        for peak in peaks:
            local = (
                onset.loc[onset.label.ge(peak - pd.Timedelta(hours=12)) & onset.label.lt(peak + pd.Timedelta(hours=12))]
                .groupby("point_id")
                .label.min()
            )
            for point_id, label in local.items():
                t = self.times.get_loc(label)
                hours = np.arange(max(t - 12, 0), min(t + 13, len(self.times) - 3))
                changes = anomaly[hours, self.columns[point_id]]
                if np.isfinite(changes).any():
                    j = hours[np.nanargmin(changes)]
                    rows.append((peak, point_id, label, t, j))
        return pd.DatetimeIndex(peaks), pd.DataFrame(
            rows, columns=["system", "point_id", "label", "label_idx", "onset_idx"]
        )

    def make_flags(self):
        flags = {s: np.zeros_like(self.raw["T2M"]) for s in ("B", "E", "F")}
        for row in self.passages.itertuples(index=False):
            j = row.onset_idx
            col = self.columns[row.point_id]
            if j >= 12:
                flags["B"][j - 12, col] = 1
            flags["E"][j : j + 3, col] = 1
            flags["F"][max(j - 12, 0) : j, col] = 1
        return flags

    def aggregate(self, changes, *, legacy=False):
        result = np.full((len(RINGS), *changes.shape), np.nan, np.float32)
        for r, ring in enumerate(self.neighbours):
            for col, js in enumerate(ring):
                if len(js):
                    values = changes[:, js]
                    if legacy:
                        result[r, :, col] = values.mean(axis=1)
                    else:
                        count = np.isfinite(values).sum(axis=1)
                        np.divide(np.nansum(values, axis=1), count, out=result[r, :, col], where=count > 0)
        return np.nan_to_num(result) if legacy else result

    def history(self, row, setup="A", safe=False, *, context=CONTEXT, upstream_anomaly=None):
        """Return native target, past-only rows and complete future-known rows."""
        c = self.columns[row.point_id]
        j = row.o
        history = slice(j - context, j)
        full = slice(j - context, j + HORIZON)
        values = self.safe if safe else self.legacy
        changes = self.safe_change if safe else self.change
        target = values["T2M"][history, c]
        past, future = None, None
        if setup == "B":
            past = self.flags["B"][history, c][None]
        elif setup == "C":
            count = max(int(self.flags["B"][history, c].sum()), 1)
            past = np.zeros((1, context), np.float32)
            past[0, np.random.default_rng(row.legacy_index).choice(context, count, replace=False)] = 1
        elif setup == "D":
            past = standardize(np.stack([values[field][history, c] for field in FIELDS[1:]]))
        elif setup == "P":
            past = values["P0"][history, c][None]
        elif setup in ("E", "F", "F_off"):
            future = self.flags[setup.removesuffix("_off")][full, c][None].copy()
            if setup == "F_off":
                current = row.onset_idx - 12 - (j - context)
                future[:, max(current, 0) : max(current + 12, 0)] = 0
        elif setup in ("G", "U", "GU", "Ua", "U_shift"):
            channels = []
            if "G" in setup:
                channels.extend(changes[field][history, c] for field in FIELDS[1:])
            if "U" in setup:
                upstream = self.safe_up if safe else self.up
                if setup == "Ua":
                    if safe and upstream_anomaly is None:
                        raise ValueError("An issuance-safe Ua setup requires a training-only climatology")
                    upstream = upstream_anomaly if safe else self.up_anomaly
                ring_history = upstream[:, history, c]
                if setup == "U_shift":
                    older_start = j - context - HORIZON
                    ring_history = upstream[:, max(older_start, 0) : j - HORIZON, c]
                    if older_start < 0:
                        ring_history = np.pad(ring_history, ((0, 0), (-older_start, 0)), constant_values=np.nan)
                    # Preserve the availability mask, matching shared observed hours.
                    ring_history = np.where(np.isfinite(upstream[:, history, c]), ring_history, np.nan)
                channels.extend(ring_history)
            past = standardize(np.stack(channels), replace_missing=not safe)
        elif setup != "A":
            raise ValueError(f"Unknown forecast setup {setup!r}")
        return target, past, future

    def truth(self, row, *, safe=False):
        values = self.raw if safe else self.legacy
        return values["T2M"][row.o : row.o + HORIZON, self.columns[row.point_id]]


def season(time):
    return (time.month % 12) // 3


def cooling(values, onset_lead=7):
    """Temperature before onset minus temperature from onset through +6 h."""
    start = onset_lead - 1
    if start < 6 or start + 7 > values.shape[-1]:
        return np.full(values.shape[:-1], np.nan)
    return values[..., start - 6 : start].mean(axis=-1) - values[..., start : start + 7].mean(axis=-1)


def candidate_fronts(weather, saved=None):
    rows = []
    rng = np.random.default_rng(0)
    for _, system in weather.passages.groupby("system"):
        possible = system.loc[
            (system.onset_idx >= CONTEXT + BEFORE) & (system.onset_idx <= len(weather.times) - HORIZON + BEFORE)
        ]
        rows.append(possible.iloc[rng.permutation(len(possible))[:30]])
    cases = pd.concat(rows, ignore_index=True)
    cases["o"] = cases.onset_idx - BEFORE
    if saved is not None:
        with np.load(saved) as record:
            original = pd.DataFrame(
                {
                    "point_id": record["point_id"],
                    "system": utc(record["front"]),
                    "o": weather.times.get_indexer(utc(record["start"])),
                }
            )
        cases = original.assign(onset_idx=original.o + BEFORE).merge(
            weather.passages, on=["point_id", "system", "onset_idx"], how="left", validate="one_to_one"
        )
        if cases.label_idx.isna().any():
            raise ValueError("Saved Phase I keys do not match the reconstructed local drop anchors")
    cases["legacy_index"] = np.arange(len(cases))
    return cases.assign(cohort="front", matched_front="")


def matched_controls(weather, fronts):
    """Match one candidate of each type per station, season, UTC hour and split."""
    rng = np.random.default_rng(SEED)
    times = weather.times
    positions = np.arange(CONTEXT, len(times) - HORIZON)
    outside = np.ones(len(times), dtype=bool)
    position_all = np.arange(len(times))
    for peak in weather.peaks:
        outside &= np.abs(position_all - times.get_loc(peak)) > 36
    future_side = times >= HOLDOUT
    groups = {}
    for key in set(zip(season(times), times.hour, future_side)):
        q, hour, confirmation = key
        groups[key] = positions[
            outside[positions]
            & (season(times)[positions] == q)
            & (times.hour[positions] == hour)
            & (future_side[positions] == confirmation)
        ]

    rows = []
    used = set()
    for front in fronts.itertuples(index=False):
        time = times[front.o]
        candidates = groups[season(time), time.hour, front.system >= HOLDOUT]
        c = weather.columns[front.point_id]
        raw_temp = weather.raw["T2M"][:, c]
        pressure = weather.safe["P0"][:, c]
        spans = raw_temp[candidates[:, None] + np.arange(HORIZON)]
        actual = spans[:, BEFORE] - spans[:, BEFORE : BEFORE + 7].min(axis=1)
        pressure_fall = pressure[candidates - 1] - pressure[candidates - 13]
        full = np.isfinite(spans).all(axis=1)
        stable = full & (np.abs(spans[:, -1] - raw_temp[candidates - 1]) < 2) & (actual < 2)
        hard = full & (pressure_fall <= -3) & (actual < 2)
        for name, valid in (("pressure_fall", hard), ("stable", stable), ("ordinary", full)):
            for o in rng.permutation(candidates[valid]):
                key = (front.point_id, o)
                if key in used:
                    continue
                used.add(key)
                rows.append(
                    {
                        "point_id": front.point_id,
                        "o": o,
                        "onset_idx": o + BEFORE,
                        "label_idx": -1,
                        "label": pd.NaT,
                        "system": pd.NaT,
                        "legacy_index": -1,
                        "cohort": name,
                        "matched_front": f"{front.point_id}_{front.o}",
                    }
                )
                break
    return pd.DataFrame(rows)


def make_manifest(weather, saved=None):
    fronts = candidate_fronts(weather, saved)
    cases = pd.concat([fronts, matched_controls(weather, fronts)], ignore_index=True)
    cases["case_id"] = cases.point_id.astype(str) + "_" + cases.o.astype(str)
    if not cases.case_id.is_unique:
        raise ValueError("Station and issuance unexpectedly duplicate within the manifest")
    cases["system"], cases["label"] = utc(cases.system), utc(cases.label)
    cases["issue_time"] = weather.times[cases.o]
    cases["last_observed_time"] = weather.times[cases.o - 1]
    cases["onset"] = weather.times[cases.onset_idx]
    split_date = cases.system.where(cases.system.notna(), cases.issue_time)
    cases["split"] = np.where(split_date >= HOLDOUT, "confirmation", "discovery")
    # Calendar weeks organize controls and weather systems in the same dependence clusters.
    cases["block"] = split_date.dt.tz_localize(None).dt.to_period("W-SUN").astype(str)
    p = cases.point_id.map(weather.columns).to_numpy()
    o = cases.o.to_numpy()
    raw = weather.raw["T2M"][o[:, None] + np.arange(HORIZON), p[:, None]]
    truth = weather.legacy["T2M"][o[:, None] + np.arange(HORIZON), p[:, None]]
    cases["drop_c"] = truth[:, BEFORE] - truth[:, BEFORE : BEFORE + 7].min(axis=1)
    cases["eligible"] = cases.cohort.eq("front") & cases.drop_c.ge(2)
    cases["observed_cooling_c"] = cooling(raw)
    cases["n_near"], cases["n_far"] = weather.ring_n[:, p]
    recent = weather.raw_up[:, o[:, None] - np.arange(1, 7), p[:, None]]
    covered = np.isfinite(recent)
    cases["ring_hours_near"], cases["ring_hours_far"] = covered.sum(axis=2)
    cases["early_upstream"] = (recent <= -2).any(axis=(0, 2))
    cases["cooling_already_visible"] = (weather.safe_change["T2M"][o[:, None] - np.arange(1, 7), p[:, None]] <= -2).any(
        axis=1
    )
    pressure = weather.safe["P0"]
    cases["pressure_change_12h_at_issuance_hpa"] = pressure[o - 1, p] - pressure[o - 13, p]
    cases["warning_pairs"] = [
        int(((past >= row.o - CONTEXT + 12) & (past + 6 < row.o)).sum())
        for row in cases.itertuples(index=False)
        for past in [weather.passages.loc[weather.passages.point_id.eq(row.point_id), "onset_idx"].to_numpy()]
    ]
    cases["newest_warning_slot"] = (12 - BEFORE - 1) % 32 + 1
    return cases


def cache_archive(path, **arrays):
    # A worker interrupted during compression leaves the prior complete archive intact.
    temporary = path.with_suffix(f".{os.getpid()}.npz")
    np.savez_compressed(temporary, **arrays)
    os.replace(temporary, path)


def verify_manifest(out, cases):
    manifest = out / "manifest.csv"
    contents = cases.to_csv(index=False).encode()
    if manifest.exists() and manifest.read_bytes() != contents:
        raise ValueError(f"{manifest} differs from the frozen design; use a new output directory")
    if not manifest.exists():
        manifest.write_bytes(contents)
    return hashlib.sha256(contents).hexdigest()


def validate_forecast_archive(path, run_id, case_ids, settings):
    with np.load(path) as cached:
        if cached["run_id"].item() != run_id or not np.array_equal(cached["case_id"], case_ids):
            raise ValueError(f"{path} contains a different replay protocol or case list")
        if cached["settings"].item() != json.dumps(settings, sort_keys=True):
            raise ValueError(f"{path} contains different model or batching settings")


def replay_frames(cases):
    front = cases.loc[cases.cohort.eq("front")]
    eligible = front.loc[front.eligible]
    controls = cases.loc[cases.cohort.ne("front")].groupby(["cohort", "split", "block"], group_keys=False).head(2)
    # Extra matched interventions use up to six eligible stations per system, alternating
    # systems and early-upstream strata before thinning by a seeded station permutation.
    matched = front.loc[front.eligible].sample(frac=1, random_state=SEED)
    ranked = matched.groupby(["system", "early_upstream"], sort=False).cumcount()
    matched = matched.loc[ranked.sort_values(kind="stable").index].groupby("system").head(6).sort_index()
    label = matched.assign(o=matched.label_idx - BEFORE, onset_idx=matched.label_idx)
    label = label.loc[label.o.ge(CONTEXT)]
    frames = {setup: (front, setup) for setup in SETUPS}
    frames.update({setup: (matched, setup) for setup in ("P", "F_off", "U_shift")})
    frames.update({f"{setup}_label": (label, setup) for setup in ("A", "D", "F", "U")})
    frames.update(
        {f"A_offset{offset}": (eligible.assign(o=eligible.onset_idx + offset), "A") for offset in (0, 3, 6, 12)}
    )
    frames.update({f"{setup}_controls": (controls, setup) for setup in ("A", "B", "D", "F", "U", "P", "U_shift")})
    return frames


def forecast_archive(model, weather, key, setup, frame, out, run_id, settings, shard_size):
    """Run one setup in resumable batches and write forecasts in manifest order."""
    rows = list(frame.itertuples(index=False))
    run_dir = out / "shards" / key
    run_dir.mkdir(parents=True, exist_ok=True)
    for begin in range(0, len(rows), shard_size):
        batch = rows[begin : begin + shard_size]
        path = run_dir / f"{begin:05d}.npz"
        case_ids = np.array([r.case_id for r in batch])
        if path.exists():
            validate_forecast_archive(path, run_id, case_ids, settings)
            continue
        start = perf_counter()
        samples = [model.series(*weather.history(row, setup)) for row in batch]
        predictions, diff = model.forecast(samples, quantiles=slice(None))
        truth = np.stack([weather.truth(row) for row in batch])
        raw_truth = np.stack([weather.truth(row, safe=True) for row in batch])
        cache_archive(
            path,
            run_id=run_id,
            settings=json.dumps(settings, sort_keys=True),
            case_id=case_ids,
            o=np.array([r.o for r in batch]),
            onset_idx=np.array([r.onset_idx for r in batch]),
            forecast=predictions,
            truth=truth,
            raw_truth=raw_truth,
            diff=diff,
            seconds=perf_counter() - start,
        )
        print(f"{key:12s} {begin + len(batch):4d}/{len(rows)}  {perf_counter() - start:.2f} s", flush=True)


def collect_replay(out, frame, key):
    keys = ("case_id", "o", "onset_idx", "forecast", "truth", "raw_truth", "diff")
    columns = {name: [] for name in keys}
    seconds = 0.0
    for path in sorted((out / "shards" / key).glob("*.npz")):
        if not path.stem.isdecimal():
            continue
        with np.load(path) as record:
            seconds += record["seconds"].item()
            for name in keys:
                columns[name].append(record[name])
    if not columns["case_id"]:
        return None
    arrays = {name: np.concatenate(parts) for name, parts in columns.items()}
    if not np.array_equal(arrays["case_id"], frame.case_id.to_numpy()):
        return None
    return arrays, seconds


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weather", type=Path, default=ROOT / "data/austria_15km")
    parser.add_argument("--out", type=Path, default=ARTIFACTS)
    parser.add_argument("--saved", type=Path, help="Optional original Exp 3 forecasts NPZ for its case-key order")
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--summarize", action="store_true", help="Audit precursors and summarize completed replays")
    parser.add_argument("--forecast", nargs="+", help="Replay setup keys, or 'legacy' / 'all'")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--shard-size", type=int, default=60)
    parser.add_argument("--torch-threads", type=int, default=2)
    args = parser.parse_args()
    if min(args.batch_size, args.shard_size, args.torch_threads) < 1:
        parser.error("Batch size, shard size and torch threads must be positive")
    args.out.mkdir(parents=True, exist_ok=True)
    weather = Weather15(args.weather)
    cases = make_manifest(weather, args.saved)
    manifest_hash = verify_manifest(args.out, cases)
    run_id = f"{REPLAY_PROTOCOL}:{manifest_hash}"
    if args.forecast:
        if args.checkpoint is None:
            parser.error("--forecast requires --checkpoint")
        os.environ.setdefault("TORCHDYNAMO_DISABLE", "1")
        import torch

        from phase2_pair2.pilot.pilot_experiments import CHECKPOINT_SHA256, Model

        torch.set_num_threads(args.torch_threads)
        model = Model(args.checkpoint, args.batch_size)
        settings = model.settings() | {
            "checkpoint_sha256": CHECKPOINT_SHA256,
            "context_hours": CONTEXT,
            "forecast_hours": HORIZON,
            "shard_size": args.shard_size,
        }
        frames = replay_frames(cases)
        keys = frames if args.forecast == ["all"] else SETUPS if args.forecast == ["legacy"] else args.forecast
        for key in keys:
            frame, setup = frames[key]
            forecast_archive(model, weather, key, setup, frame, args.out, run_id, settings, args.shard_size)
    if args.summarize or not args.forecast:
        audit_features(weather, cases, args.out)
        write_trajectories(weather, cases, args.out)
        write_original_notebook_metrics(args.out)
        summarize_replay(weather, cases, args.out)
        write_protocol(weather, cases, args.out, manifest_hash, args.saved, args.weather)


def historical_climatology(values, times, train_before):
    """Use only earlier training observations of the same station and UTC hour."""
    training = times < train_before

    def before_group(key):
        result = np.full_like(values, np.nan)
        for group in np.unique(key):
            rows = np.flatnonzero(key == group)
            train_rows = rows[training[rows]]
            prior = values[train_rows]
            counts = np.vstack([np.zeros((1, values.shape[1])), np.cumsum(np.isfinite(prior), axis=0)])
            sums = np.vstack([np.zeros((1, values.shape[1])), np.cumsum(np.nan_to_num(prior), axis=0)])
            last = np.searchsorted(train_rows, rows)
            result_group = np.full((len(rows), values.shape[1]), np.nan, dtype=values.dtype)
            np.divide(sums[last], counts[last], out=result_group, where=counts[last] > 0)
            result[rows] = result_group
        return result

    hourly = before_group(times.hour.to_numpy())
    month_hour = before_group(times.month.to_numpy() * 24 + times.hour.to_numpy())
    return np.where(np.isfinite(month_hour), month_hour, hourly)


def min_with_missing(values, axis):
    minimum = np.where(np.isfinite(values), values, np.inf).min(axis=axis)
    return np.where(np.isfinite(minimum), minimum, np.nan)


def cue_features(weather, cases, safe):
    values = weather.safe if safe else weather.legacy
    p = cases.point_id.map(weather.columns).to_numpy()
    o = cases.o.to_numpy()
    t = values["T2M"]
    pressure = values["P0"]
    hours = utc(cases.issue_time).dt.hour.to_numpy() * (2 * np.pi / 24)
    baseline = np.column_stack(
        [np.sin(hours), np.cos(hours), t[o - 1, p], *[t[o - 1, p] - t[o - 1 - lag, p] for lag in (3, 6, 12)]]
    )
    pressure_level = pressure[o - 1, p][:, None]
    pressure_change = np.column_stack([pressure[o - 1, p] - pressure[o - 1 - lag, p] for lag in (3, 6, 12, 24)])
    if safe:
        upstream = weather.safe_up
        change = weather.safe_change["T2M"]
        climatology = historical_climatology(change, weather.times, HOLDOUT)
        unusual = weather.aggregate(change - climatology)
    else:
        upstream, unusual = weather.up, weather.up_anomaly
    recent_o = o[:, None] - np.arange(1, 7)
    upstream_recent = upstream[:, recent_o, p[:, None]]
    unusual_recent = unusual[:, recent_o, p[:, None]]
    raw_ring = np.column_stack([upstream_recent[..., 0].T, min_with_missing(upstream_recent, axis=2).T])
    anomaly_ring = np.column_stack([unusual_recent[..., 0].T, min_with_missing(unusual_recent, axis=2).T])
    coverage = np.column_stack([cases.n_near.gt(0), cases.n_far.gt(0), cases.ring_hours_near, cases.ring_hours_far])
    oracle = weather.flags["B"][o - 6, p][:, None]
    return baseline, {
        "baseline": None,
        "pressure_level": pressure_level,
        "pressure_change": pressure_change,
        "pressure_level_and_change": np.column_stack([pressure_level, pressure_change]),
        "upstream_coverage": coverage,
        "upstream_with_coverage": np.column_stack([raw_ring, coverage]),
        "upstream_anomaly_with_coverage": np.column_stack([anomaly_ring, coverage]),
        "oracle_12h": oracle,
    }


def ridge_predictions(x, y, train, test, *, classification, l2=0.01):
    """Fit the same fixed ridge and ridge-logistic probe for every cue."""
    train_values = x[train]
    observed = np.isfinite(train_values)
    count = observed.sum(axis=0)
    mean = np.nansum(train_values, axis=0) / np.maximum(count, 1)
    scale = np.sqrt(np.nansum((train_values - mean) ** 2, axis=0) / np.maximum(count, 1))
    normalized = (x - mean) / np.maximum(scale, 1e-4)
    normalized = np.nan_to_num(normalized, nan=0.0)
    features = np.column_stack([np.ones(len(x)), normalized])
    fit = features[train]
    response = y[train]
    regularizer = np.diag([0, *np.full(fit.shape[1] - 1, l2 * len(fit))])
    if classification:
        beta = np.zeros(fit.shape[1])
        for _ in range(50):
            prob = 1 / (1 + np.exp(-np.clip(fit @ beta, -30, 30)))
            weights = prob * (1 - prob)
            gradient = fit.T @ (prob - response) + regularizer @ beta
            hessian = (fit.T * weights) @ fit + regularizer
            step = np.linalg.solve(hessian, gradient)
            beta -= step
            if np.linalg.norm(step) < 1e-8:
                break
        return 1 / (1 + np.exp(-np.clip(features[test] @ beta, -30, 30)))
    beta = np.linalg.solve(fit.T @ fit + regularizer, fit.T @ response)
    return features[test] @ beta


def cluster_stats(values, blocks):
    """Case-weighted estimates with an interval and leave-one-block-out bounds."""
    valid = np.isfinite(values)
    totals = pd.DataFrame({"value": np.asarray(values)[valid], "block": np.asarray(blocks)[valid]}).groupby("block")
    summed = totals.value.sum().to_numpy()
    count = totals.value.count().to_numpy()
    nblocks = len(count)
    if nblocks < 2:
        return {
            "mean": np.mean(summed / count) if nblocks else np.nan,
            "lower95": np.nan,
            "upper95": np.nan,
            "loo_low": np.nan,
            "loo_high": np.nan,
            "n": int(count.sum()),
            "n_blocks": nblocks,
        }
    draws = np.random.default_rng(SEED).integers(nblocks, size=(4000, nblocks))
    reps = summed[draws].sum(axis=1) / count[draws].sum(axis=1)
    low, high = np.quantile(reps, [0.025, 0.975])
    loo = (summed.sum() - summed) / (count.sum() - count)
    return {
        "mean": summed.sum() / count.sum(),
        "lower95": low,
        "upper95": high,
        "loo_low": loo.min(),
        "loo_high": loo.max(),
        "n": int(count.sum()),
        "n_blocks": nblocks,
    }


def audit_features(weather, cases, out):
    """A fixed temporal holdout with matched ordinary cases and hard negatives."""
    have_cooling = cases.observed_cooling_c.notna().to_numpy()
    discovery = cases.split.eq("discovery").to_numpy()
    label = cases.cohort.eq("front").to_numpy().astype(float)
    outcomes = {"Brier": label, "MAE_C": cases.observed_cooling_c.to_numpy()}
    summaries = []
    example_losses = []
    for safe in (False, True):
        base, cues = cue_features(weather, cases, safe)
        for metric, y in outcomes.items():
            classification = metric == "Brier"
            train = discovery & (True if classification else have_cooling)
            test = ~discovery & (True if classification else have_cooling)
            actual = y[test]
            tested_cases = cases.loc[test, ["case_id", "block", "cohort"]]
            groups = {
                "all": np.ones(test.sum(), dtype=bool),
                "ordinary": tested_cases.cohort.isin(("front", "ordinary")).to_numpy(),
                "stable": tested_cases.cohort.isin(("front", "stable")).to_numpy(),
                "hard_negative": tested_cases.cohort.isin(("front", "pressure_fall")).to_numpy(),
            }
            baseline_loss = None
            for name, cue in cues.items():
                features = base if cue is None else np.column_stack([base, cue])
                pred = ridge_predictions(features, y, train, test, classification=classification)
                loss = (pred - actual) ** 2 if classification else np.abs(pred - actual)
                if baseline_loss is None:
                    baseline_loss = loss.copy()
                example_losses.append(
                    tested_cases.assign(
                        safe=safe,
                        metric=metric,
                        cue=name,
                        observed=actual,
                        prediction=pred,
                        baseline_loss=baseline_loss,
                        loss=loss,
                    )
                )
                for cohort, mask in groups.items():
                    within = tested_cases.loc[mask]
                    delta = baseline_loss[mask] - loss[mask]
                    row = cluster_stats(delta, within.block.to_numpy())
                    row.update(
                        safe=safe,
                        metric=metric,
                        cue=name,
                        cohort=cohort,
                        train_n=int(train.sum()),
                        baseline_loss=baseline_loss[mask].mean(),
                        loss=loss[mask].mean(),
                    )
                    summaries.append(row)
    summary = pd.DataFrame(summaries)
    summary.to_csv(out / "precursor_skill.csv", index=False)
    pd.concat(example_losses, ignore_index=True).to_csv(out / "precursor_predictions.csv", index=False)
    return summary


def write_trajectories(weather, cases, out):
    hours = np.arange(-48, 31)
    positions = cases.onset_idx.to_numpy()[:, None] + hours
    valid = (positions >= 0) & (positions < len(weather.times))
    t = np.clip(positions, 0, len(weather.times) - 1)
    x = cases.point_id.map(weather.columns).to_numpy()[:, None]

    def at_event(values):
        return np.where(valid, values[t, x], np.nan)

    cache_archive(
        out / "trajectories.npz",
        case_id=cases.case_id.to_numpy(dtype=str),
        event_hour=hours,
        temp=at_event(weather.raw["T2M"]),
        pressure_hpa=at_event(weather.raw["P0"]),
        near_c3=at_event(weather.raw_up[0]),
        far_c3=at_event(weather.raw_up[1]),
        **{f"flag_{setup}": at_event(flags) for setup, flags in weather.flags.items()},
    )


def event_scores(record):
    forecast, truth = record["forecast"], record["truth"]
    q10, med, q90 = (forecast[:, index] for index in (0, 4, 8))
    offsets = record["o"] - record["onset_idx"]
    cooling_estimate = np.array([cooling(q, 1 - int(offset)) for q, offset in zip(med, offsets)])
    actual_cooling = np.array([cooling(y, 1 - int(offset)) for y, offset in zip(truth, offsets)])
    error = med - truth
    relative = offsets[:, None] + np.arange(HORIZON)
    observed = (relative >= 0) & (relative <= 6)
    count = observed.sum(axis=1)
    onset_error = np.divide(
        np.where(observed, error, 0).sum(axis=1), count, out=np.full(len(error), np.nan), where=count > 0
    )
    onset_median = np.full(len(error), np.nan)
    onset_median[count > 0] = np.nanmedian(np.where(observed[count > 0], error[count > 0], np.nan), axis=1)
    capture = np.full(len(error), np.nan)
    prefront = offsets == -BEFORE
    actual = truth[prefront, BEFORE] - truth[prefront, BEFORE : BEFORE + 7].min(axis=1)
    predicted = med[prefront, BEFORE] - med[prefront, BEFORE : BEFORE + 7].min(axis=1)
    capture[prefront] = 100 * np.clip(predicted / np.where(actual >= 2, actual, np.nan), 0, 1)
    return {
        "cooling_c": cooling_estimate,
        "true_cooling_c": actual_cooling,
        "drop_capture_pct": capture,
        "mae_c": np.nanmean(np.abs(error), axis=1),
        "onset_error_c": onset_error,
        "onset_median_error_c": onset_median,
        "q10_mean_c": q10.mean(axis=1),
        "q50_mean_c": med.mean(axis=1),
        "q90_mean_c": q90.mean(axis=1),
        "width_c": (q90 - q10).mean(axis=1),
    }


def summarize_replay(weather, cases, out):
    stats = []
    systems = []
    all_cases = []
    leads = []
    regular_forecasts = {}
    total_seconds = {}
    frames = replay_frames(cases)
    records = {
        key: replay for key, (frame, _) in frames.items() if (replay := collect_replay(out, frame, key)) is not None
    }
    for key, (record, seconds) in records.items():
        total_seconds[key] = seconds
        frame, _ = frames[key]
        frame = frame.reset_index(drop=True)
        scores = event_scores(record)
        actual_visible = weather.safe_change["T2M"][
            record["o"][:, None] - np.arange(1, 7), frame.point_id.map(weather.columns).to_numpy()[:, None]
        ]
        names = [key]
        if key in ("F_off", "U_shift", "U_shift_controls"):
            primary = {"F_off": "F", "U_shift": "U", "U_shift_controls": "U_controls"}[key]
            if primary in records:
                names.append(f"{primary}_vs_{key}")
        for name in names:
            if "_vs_" in name:
                baseline = name.split("_vs_", 1)[0]
            elif "_label" in key:
                baseline = "A_label"
            elif "_controls" in key:
                baseline = "A_controls"
            elif key.startswith("A_offset"):
                baseline = key
            else:
                baseline = "A"
                if key in SETUPS:
                    regular_forecasts[key] = record["forecast"]
            if baseline not in records:
                continue
            reference = records[baseline][0]
            matched = pd.Index(reference["case_id"]).get_indexer(record["case_id"])
            if (matched < 0).any():
                raise ValueError(f"{key} has cases absent from {baseline}")
            reference = {field: values[matched] for field, values in reference.items()}
            base = event_scores(reference)
            if "_vs_" in name:
                # The matched sham determines the subset and the true cue is the numerator.
                compared, reference = reference, record
                absolute, before = base, scores
                named_baseline = key
            else:
                compared, absolute, before = record, scores, base
                named_baseline = baseline
            effects = {f"delta_{metric}": values - before[metric] for metric, values in absolute.items()}
            changes = compared["forecast"] - reference["forecast"]
            hourly = {
                "delta_q10_c": changes[:, 0],
                "delta_q50_c": changes[:, 4],
                "delta_q90_c": changes[:, 8],
                "delta_width_c": changes[:, 8] - changes[:, 0],
            }
            metrics = frame.assign(
                replay_o=record["o"],
                replay_onset=record["onset_idx"],
                forecast_offset=record["o"] - record["onset_idx"],
                diff=compared["diff"],
                diff_changed=(compared["diff"] != reference["diff"]),
                quantile_crossing_fraction=(np.diff(compared["forecast"], axis=1) < 0).any(axis=1).mean(axis=1),
                cooling_visible=(actual_visible <= -2).any(axis=1),
                setup=name,
                reference=named_baseline,
                **absolute,
                **effects,
                abs_hourly_delta_q50_c=np.abs(changes[:, 4]).mean(axis=1),
            )
            if key.endswith("_label"):
                metrics["anchor"] = "label"
            elif key.endswith("_controls"):
                metrics["anchor"] = "matched_pseudo_onset"
            else:
                metrics["anchor"] = "local_drop"
            all_cases.append(metrics)
            data = (
                list(scores) + list(effects) + ["abs_hourly_delta_q50_c", "diff_changed", "quantile_crossing_fraction"]
            )
            groups = {
                **{f"cohort:{cohort}": metrics.cohort.eq(cohort) for cohort in metrics.cohort.unique()},
            }
            if metrics.cohort.eq("front").all():
                groups.update(
                    {
                        "eligible": metrics.eligible,
                        "both_rings": metrics.n_near.gt(0) & metrics.n_far.gt(0),
                        "no_near_ring": metrics.n_near.eq(0),
                        "early_upstream": metrics.early_upstream,
                        "no_early_upstream": ~metrics.early_upstream,
                        "upstream_before_local": metrics.early_upstream & ~metrics.cooling_already_visible,
                        **{
                            f"warning_pairs:{n}": metrics.warning_pairs.eq(n)
                            for n in sorted(metrics.warning_pairs.unique())
                        },
                    }
                )
            partitions = {"all": np.ones(len(metrics), dtype=bool)}
            partitions.update({split: metrics.split.eq(split) for split in metrics.split.unique()})
            for group, group_mask in groups.items():
                for partition, split_mask in partitions.items():
                    mask = group_mask & split_mask
                    selected = metrics.loc[mask]
                    if selected.empty:
                        continue
                    clusters = selected.system if selected.system.notna().all() else selected.block
                    row = {
                        "setup": name,
                        "reference": named_baseline,
                        "cohort": group,
                        "split": partition,
                        "n": len(selected),
                        "n_stations": selected.point_id.nunique(),
                        "n_systems": selected.system.nunique(),
                        "n_blocks": clusters.nunique(),
                    }
                    row.update({metric: selected[metric].mean() for metric in data})
                    for metric in ("delta_cooling_c", "delta_mae_c", "delta_width_c"):
                        summaries = cluster_stats(selected[metric].to_numpy(), clusters.to_numpy())
                        row.update({f"{metric}_{field}": estimate for field, estimate in summaries.items()})
                    stats.append(row)
                    if group in ("cohort:front", "eligible"):
                        for metric, responses in hourly.items():
                            for lead in range(HORIZON):
                                estimate = cluster_stats(responses[mask, lead], clusters.to_numpy())
                                leads.append(
                                    dict(
                                        estimate,
                                        setup=name,
                                        split=partition,
                                        cohort=group,
                                        metric=metric,
                                        lead=lead + 1,
                                    )
                                )
            for (split, system), runs in metrics.loc[metrics.system.notna()].groupby(["split", "system"]):
                systems.append(
                    dict(
                        setup=name,
                        reference=named_baseline,
                        split=split,
                        system=system,
                        n=len(runs),
                        n_eligible=int(runs.eligible.sum()),
                        **{metric: runs[metric].mean() for metric in data},
                    )
                )
    if stats:
        pd.DataFrame(stats).to_csv(out / "replay_summary.csv", index=False)
        pd.DataFrame(systems).to_csv(out / "replay_by_system.csv", index=False)
        by_case = pd.concat(all_cases, ignore_index=True)
        by_case.to_csv(out / "replay_by_case.csv", index=False)
        pd.DataFrame(leads).to_csv(out / "replay_hourly.csv", index=False)
        summarize_alignment(by_case, out)
    if regular_forecasts:
        regular_forecasts["case_id"] = records["A"][0]["case_id"]
        regular_forecasts["truth"] = records["A"][0]["truth"]
        regular_forecasts["raw_truth"] = records["A"][0]["raw_truth"]
        regular_forecasts["lead"] = np.arange(1, HORIZON + 1)
        regular_forecasts["quantile"] = np.arange(0.1, 1, 0.1)
        cache_archive(out / "forecasts.npz", **regular_forecasts)
    (out / "replay_status.json").write_text(json.dumps({"completed_keys_seconds": total_seconds}, indent=2) + "\n")


def summarize_alignment(by_case, out):
    """Compare local-onset and label alignment on identical station/system IDs."""
    label = by_case.loc[by_case.anchor.eq("label")]
    summaries = []
    for key in ("A", "D", "F", "U"):
        at_label = label.loc[label.setup.eq(f"{key}_label")]
        if at_label.empty:
            continue
        at_onset = by_case.loc[by_case.setup.eq(key) & by_case.case_id.isin(at_label.case_id)]
        if len(at_onset) != len(at_label):
            continue
        for anchor, scores in (("local onset", at_onset), ("original passage label", at_label)):
            split_masks = {"all": np.ones(len(scores), dtype=bool)}
            split_masks.update({split: scores.split.eq(split) for split in scores.split.unique()})
            for split, mask in split_masks.items():
                sample = scores.loc[mask]
                interval = cluster_stats(sample.delta_cooling_c.to_numpy(), sample.system.to_numpy())
                summaries.append(
                    {
                        "anchor": anchor,
                        "setup": key,
                        "split": split,
                        "n": len(sample),
                        "n_systems": sample.system.nunique(),
                        "n_drop_capture_eligible": sample.drop_capture_pct.count(),
                        "drop_capture_pct": sample.drop_capture_pct.mean(),
                        "mae_c": sample.mae_c.mean(),
                        "cooling_delta_c": interval["mean"],
                        "lower95": interval["lower95"],
                        "upper95": interval["upper95"],
                    }
                )
    if summaries:
        pd.DataFrame(summaries).to_csv(out / "alignment_comparison.csv", index=False)


def write_original_notebook_metrics(out):
    filenames = {"Exp 3": "exp3_front_tells.ipynb", "Exp 4": "exp4_changes_upstream.ipynb"}
    directory = ROOT / "phase1-model-behavior/pair-1/experiments"
    rows = []
    for exp, filename in filenames.items():
        notebook = json.loads((directory / filename).read_text())
        for index, cell in enumerate(notebook["cells"]):
            for entry in cell.get("outputs", []):
                html = "".join(entry.get("data", {}).get("text/html", []))
                if "drop captured, mean (%)" not in html:
                    continue
                table = html.split("<tbody>")[1].split("</tbody>")[0]
                for tr in re.findall(r"<tr>(.*?)</tr>", table, re.DOTALL):
                    fields = re.findall(r"<td>(.*?)</td>", tr, re.DOTALL)
                    setup = fields[0].split(":")[0]
                    rows.append(
                        {
                            "experiment": exp,
                            "setup": setup,
                            "source_cell_zero_based": index,
                            "drop_capture_pct": float(fields[1]),
                            "mae_c": float(fields[3]),
                            "drop_capture_near_ring_pct": float(fields[2]) if exp == "Exp 4" else np.nan,
                            "source_notebook": filename,
                        }
                    )
    pd.DataFrame(rows).to_csv(out / "original_notebook_metrics.csv", index=False)


def write_protocol(weather, cases, out, manifest_hash, saved, weather_directory):
    fronts = cases.loc[cases.cohort.eq("front")].copy()
    ends = fronts.o.to_numpy()
    overlap = (np.abs(ends[:, None] - ends) < CONTEXT) & (fronts.split.to_numpy()[:, None] != fronts.split.to_numpy())
    typical = fronts.loc[fronts.eligible & fronts.n_near.gt(0) & fronts.n_far.gt(0)].copy()
    typical["deviation"] = (typical.drop_c - fronts.loc[fronts.eligible, "drop_c"].median()).abs()
    typical = typical.sort_values(["deviation", "case_id"]).iloc[0].case_id
    opposing = (
        fronts.loc[fronts.eligible & ~fronts.early_upstream]
        .sort_values(["pressure_change_12h_at_issuance_hpa", "case_id"], ascending=[False, True])
        .iloc[0]
        .case_id
    )
    provenance = {}
    for filename in ("grid_long.parquet", "points_with_labels.csv", "events.parquet", "fronts.csv"):
        with (weather_directory / filename).open("rb") as file:
            provenance[filename] = hashlib.file_digest(file, "sha256").hexdigest()
    p_front = fronts.point_id.map(weather.columns).to_numpy()[:, None]
    observed_hours = ends[:, None] - np.arange(1, 4)
    local_recent_complete = {
        field: int(np.isfinite(weather.raw[field][observed_hours, p_front]).all(axis=1).sum())
        for field in ("T2M", "P0")
    }
    protocol = {
        "manifest_sha256": manifest_hash,
        "weather_input_sha256": provenance,
        "case_source": f"Exp 3 case keys verified against {saved}"
        if saved
        else "Regenerated in legacy order from the Phase I notebooks, INCA grid, events.parquet and fronts.csv",
        "original_saved_forecasts": "Exp 3 and Exp 4 NPZ archives absent locally; saved aggregate notebook outputs available",
        "replay_cases": len(fronts),
        "drop_capture_eligible": int(fronts.eligible.sum()),
        "replay_systems": int(fronts.system.nunique()),
        "front_cases_with_last_three_observed_hours_complete": local_recent_complete,
        "confirmation_first_utc_calendar_block": HOLDOUT.isoformat(),
        "max_exact_history_overlap_across_splits_hours": int(CONTEXT - np.abs(ends[:, None] - ends)[overlap].min())
        if overlap.any()
        else 0,
        "cross_split_overlapping_context_pairs": int(np.triu(overlap).sum()),
        "cross_split_same_station_overlap_pairs": int(
            np.triu(overlap & (fronts.point_id.to_numpy()[:, None] == fronts.point_id.to_numpy())).sum()
        ),
        "preceding_context_hours": CONTEXT,
        "forecast_leads": "+1 to +24",
        "clock": "o is lead +1, last observation at o-1, local onset at o+6 in the legacy replay",
        "comparison_floor_abs_c": POSITIVE_EFFECT_C,
        "primary_cooling_score": "mean leads 1–6 minus mean leads 7–13, same onset-relative target windows when forecastable",
        "primary_forecast_contrasts": ["D vs A", "F vs F_off", "U vs U_shift"],
        "additional_forecast_contrast": "P vs A with one physical-unit pressure row",
        "probe_scope": "Matched retrospective sample. Brier and magnitude MAE compare encodings on the same holdout.",
        "primary_probe_contrasts": [
            "pressure tendency",
            "upstream with coverage",
            "12-hour oracle",
            "versus local baseline",
        ],
        "matched_forecast_subset": "Up to six eligible rows per system, alternating early-upstream strata where available",
        "intervals": "95% percentile bootstrap over weather systems or UTC weeks, with leave-one-cluster-out bounds",
        "inference_scope": "The cue-isolated controls use the frozen matched subset. Subgroup/lead scans are exploratory.",
        "near_far_geometric_coverage_km": RINGS,
        "early_upstream_definition": "At least one available raw NW-ring mean <= -2 C over 3 h in the last six past hours",
        "hard_negative_definition": "At least 3 hPa fall over prior 12 h, <2 C local drop from pseudo-onset to +6 h, outside a labelled system",
        "stable_definition": "Within 2 C across 24 h, <2 C local drop from pseudo-onset to +6 h, outside a labelled system",
        "ordinary_definition": "Forecast outside ±36 h of an accepted system with complete raw forecast truth",
        "matching": "Same point, season, first forecast UTC hour and discovery/confirmation partition. No control start reused.",
        "typical_case_id": typical,
        "typical_case_rule": "Eligible with two rings and closest realized drop to eligible median, tie by case ID",
        "opposing_case_id": opposing,
        "opposing_case_rule": "Eligible without observed upstream cooling and the strongest antecedent pressure rise, tie by case ID",
        "seed": SEED,
    }
    (out / "protocol.json").write_text(json.dumps(protocol, indent=2) + "\n")
    stats = cases.groupby(["split", "cohort"], as_index=False).agg(
        n=("case_id", "size"),
        n_stations=("point_id", "nunique"),
        systems=("system", "nunique"),
        calendar_blocks=("block", "nunique"),
        eligible=("eligible", "sum"),
        early_upstream=("early_upstream", "sum"),
        geometric_near=("n_near", lambda n: n.gt(0).sum()),
        median_pressure_delta_hpa=("pressure_change_12h_at_issuance_hpa", "median"),
    )
    stats.to_csv(out / "coverage.csv", index=False)
    p = cases.point_id.map(weather.columns).to_numpy()
    j = cases.onset_idx.to_numpy()
    pressure = weather.raw["P0"]
    pressure_stat = cases.assign(
        pressure_change_full_hpa=pressure[j, p] - pressure[j - 24, p],
        pressure_change_visible_hpa=pressure[j - 7, p] - pressure[j - 24, p],
        pressure_change_after_issuance_hpa=pressure[j, p] - pressure[j - 7, p],
    )
    pressure_stat.groupby(["split", "cohort"])[
        ["pressure_change_full_hpa", "pressure_change_visible_hpa", "pressure_change_after_issuance_hpa"]
    ].median().to_csv(out / "pressure_visibility.csv")


if __name__ == "__main__":
    main()
