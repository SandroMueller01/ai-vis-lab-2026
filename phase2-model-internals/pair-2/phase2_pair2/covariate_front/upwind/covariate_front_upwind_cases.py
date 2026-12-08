"""Select issuance-safe spatial contrasts and fit blocked ridge baselines."""

from itertools import product

import numpy as np
import pandas as pd

from phase2_pair2.covariate_front.covariate_front_vienna import separation
from phase2_pair2.covariate_front.covariate_front_weather import (
    HORIZON,
    candidate_fronts,
    cluster_stats,
    cooling,
    matched_controls,
    ridge_predictions,
    trailing_change,
    utc,
)
from phase2_pair2.covariate_front.trace.covariate_front_trace_run import MANIFEST
from phase2_pair2.covariate_front.trace.covariate_front_trace_vienna import common_support

CONTEXT = 672
SHIFT = 24
CONTRAST_HOURS = 48
ARRIVAL_C = -2.0
COVERAGE = 0.95
RADII = (45, 90, 135)
BEFORE = 6


def support(issue):
    # Include the 24-hour anomaly, the 3-hour trailing change, and observed outcomes.
    return issue - CONTEXT - 27, issue + HORIZON - 1


def held_apart(issue, opposite):
    left, right = support(np.asarray(opposite, dtype=int))
    a, b = support(issue)
    return not np.any((a <= right) & (b >= left))


def partition(system):
    if system.month in (3, 4):
        return "frozen_replay"
    if system.month in (6, 7):
        return "discovery"
    return "outside"


def sustained(change, start, stop):
    """Return crossings at the second hour, when the duration is observable."""
    yes = change[start - 1 : stop] <= ARRIVAL_C
    return np.flatnonzero(yes[:-1] & yes[1:]) + start


class SpatialCases:
    def __init__(self, weather):
        self.weather = weather
        self.temp = weather.raw["T2M"]
        self.change = trailing_change(self.temp)
        self.anomaly = self.change.copy()
        self.anomaly[SHIFT:] -= self.change[:-SHIFT]
        self.anomaly[:SHIFT] = np.nan
        xy = weather.points[["x", "y"]].to_numpy() / 1000
        dx, dy = (xy[None] - xy[:, None]).transpose(2, 0, 1)
        self.distance = np.hypot(dx, dy)
        self.bearing = np.degrees(np.arctan2(dx, dy)) % 360

    def stations(self, col, issue):
        wind = np.array([self.weather.raw[key][issue-3:issue, col] for key in ("UU", "VV")])
        observed = np.isfinite(wind).all(axis=0)
        if observed.sum() < 2:
            return None
        u, v = wind[:, observed].mean(axis=1)
        if np.hypot(u, v) < 0.5:
            return None
        bearing = np.degrees(np.arctan2(-u, -v)) % 360
        dist = self.distance[col]
        cov = np.isfinite(self.change[issue-CONTEXT:issue]).mean(axis=0)
        recent = np.isfinite(self.change[issue-CONTRAST_HOURS-SHIFT:issue]).mean(axis=0)
        looks = separation(self.bearing[col], bearing)
        covered = (cov >= COVERAGE) & (recent >= 0.90) & (dist >= 25) & (dist <= 180)
        ups = np.flatnonzero(covered & (looks <= 45))
        downs = np.flatnonzero(covered & (looks >= 135))
        if min(len(ups), len(downs)) < len(RADII):
            return None
        up, down = [], []
        for radius in RADII:
            a = min((i for i in ups if i not in up), key=lambda i: (abs(dist[i] - radius) + 0.25 * looks[i], i))
            b = min((i for i in downs if i not in down),
                    key=lambda i: (abs(dist[i] - dist[a]) + 100 * abs(cov[i] - cov[a])
                                   + 0.25 * (180 - looks[i]), i))
            up.append(a)
            down.append(b)
        return bearing, np.hypot(u, v), up, down, cov

    def describe(self, row, split, anchor, opposite):
        issue = row.o
        if issue < CONTEXT + 27 or issue + HORIZON > len(self.temp) or not held_apart(issue, opposite):
            return None
        col = self.weather.columns[row.point_id]
        location = self.stations(col, issue)
        local = self.temp[issue-CONTEXT:issue, col]
        truth = self.temp[issue:issue+HORIZON, col]
        if location is None or np.isfinite(local).mean() < COVERAGE or not np.isfinite(truth).all():
            return None
        bearing, speed, up, down, cov = location
        # The target uses the same raw history in every arm.
        observed = sustained(self.anomaly[:, col], issue - 36, issue)
        future = sustained(self.anomaly[:, col], issue, issue + HORIZON)
        native = self.change[issue-12:issue, up]
        earlier = self.change[issue-36:issue-24, up]
        arrivals = []
        for i, index in enumerate(up):
            arrival = sustained(self.anomaly[:, index], issue - 36, issue)
            for hit in arrival:
                # The recent input and the shifted control must observe the crossing.
                if (self.change[hit, index] <= ARRIVAL_C
                        and np.isfinite(self.change[hit-SHIFT, index])):
                    arrivals.append((int(hit), i))
        cue_arrival, selected = min(arrivals, default=(-1, 0))
        onset = int(future[0] - issue) if len(future) else -1
        score = float(cooling(truth, onset + 1)) if onset >= 0 else np.nan
        enough = BEFORE <= onset <= HORIZON - 7 and score >= 1.0
        prefront = not len(observed)
        cohort = "front" if row.cohort == "front" and enough and prefront and arrivals else "other"
        if row.cohort != "front" and prefront and arrivals and not len(future):
            cohort = "control"
        idx = up[selected]
        amplitude = -float(self.change[cue_arrival, idx]) if arrivals else np.nan
        up_hours = np.isfinite(native).sum()
        return {
            "case_id": row.case_id, "matched_front": row.matched_front, "point_id": row.point_id, "col": col,
            "system": anchor, "split": split, "manifest_cohort": row.cohort, "cohort": cohort, "o": issue,
            "issue": self.weather.times[issue], "support_first": self.weather.times[support(issue)[0]],
            "support_last": self.weather.times[support(issue)[1]], "onset": onset, "cue_arrival": cue_arrival - issue
            if arrivals else np.nan, "local_prefront": prefront, "observed_cooling_c": score,
            "up": " ".join(map(str, up)), "down": " ".join(map(str, down)), "selected_up": idx,
            "coverage": float(cov[up].mean()), "down_coverage": float(cov[down].mean()), "wind_from": bearing,
            "down_distance_gap_km": float(np.max(np.abs(self.distance[col, up] - self.distance[col, down]))),
            "down_coverage_gap": float(np.max(np.abs(cov[up] - cov[down]))),
            "wind_speed": speed, "distance_km": self.distance[col, idx],
            "wind_error_deg": separation(self.bearing[col, idx], bearing), "cue_amplitude_c": amplitude,
            "up_recent_coverage": up_hours / native.size,
            "up_min": -float(np.nanmin(native)), "shifted_min": -float(np.nanmin(earlier)),
            "northwest_min": -float(np.nanmin(self.weather.raw_up[:, issue-12:issue, col]))
            if np.isfinite(self.weather.raw_up[:, issue-12:issue, col]).any() else np.nan,
        }

    def scan(self, pilots, manifest=MANIFEST):
        original = pd.read_csv(manifest)
        fronts = original[original.cohort.eq("front")].copy()
        fronts["system"] = utc(fronts.system)
        fronts["new_split"] = fronts.system.map(partition)
        linked = fronts.set_index("case_id")[["system", "new_split"]]
        pilot_issues = list(self.weather.times.get_indexer(utc(pilots.first_forecast_hour)))
        discovery = fronts.loc[fronts.new_split.eq("discovery"), "o"].tolist() + pilot_issues
        replay = fronts.loc[fronts.new_split.eq("frozen_replay"), "o"].tolist()
        opposites = {"discovery": replay, "frozen_replay": discovery}
        rows = []
        for row in original.itertuples(index=False):
            pair = row.case_id if row.cohort == "front" else row.matched_front
            system, split = linked.loc[pair]
            if split in opposites:
                item = self.describe(row, split, system, opposites[split])
                if item is not None:
                    rows.append(item)
        frame = pd.DataFrame(rows)
        # Controls can lie far from their linked event. Purge any overlap between
        # retained controls across partitions or between a control and the opposite pilots.
        control_issues = {split: frame.loc[frame.split.eq(split) & ~frame.manifest_cohort.eq("front"), "o"]
                          for split in opposites}
        clashes = [
            row.manifest_cohort != "front" and not held_apart(
                row.o, control_issues["discovery" if row.split == "frozen_replay" else "frozen_replay"]
            ) for row in frame.itertuples(index=False)
        ]
        return frame.loc[~np.asarray(clashes)].reset_index(drop=True)

    def historical(self):
        fronts = candidate_fronts(self.weather)
        controls = matched_controls(self.weather, fronts)
        rows = pd.concat([fronts, controls], ignore_index=True)
        rows["case_id"] = "history_" + rows.point_id.astype(str) + "_" + rows.o.astype(str)
        systems = fronts.set_index(fronts.point_id.astype(str) + "_" + fronts.o.astype(str)).system
        selected = []
        for row in rows.itertuples(index=False):
            anchor = row.system if row.cohort == "front" else systems.loc[row.matched_front]
            selected.append(self.describe(row, "historical", anchor, []))
        return pd.DataFrame([row for row in selected if row is not None])

    def inputs(self, row):
        j, c = row.o, row.col
        up = list(map(int, row.up.split()))
        down = list(map(int, row.down.split()))
        recent = slice(j - CONTRAST_HOURS, j)
        earlier = slice(j - CONTRAST_HOURS - SHIFT, j - SHIFT)
        native = self.change[j-CONTEXT:j, up].T.copy()
        downwind = self.change[j-CONTEXT:j, down].T.copy()
        raw = self.change[recent, up].T
        sham = self.change[earlier, up].T
        native[:, -CONTRAST_HOURS:], shifted = common_support(raw, sham)
        control = native.copy()
        control[:, -CONTRAST_HOURS:] = shifted
        # Keep the identical pre-issuance target history and first forecast hour.
        target = self.temp[j-CONTEXT:j, c]
        return target, native, control, downwind


def pick(frame, spatial):
    """Pick a median-amplitude station per system and one matched non-front per front."""
    representatives = []
    remaining = set(frame.loc[frame.cohort.eq("control"), "case_id"])
    for (_, _), subset in frame[frame.cohort.eq("front")].groupby(["split", "system"]):
        center = subset.cue_amplitude_c.median()
        row = subset.assign(error=(subset.cue_amplitude_c - center).abs()).sort_values(
            ["error", "point_id", "o"]).iloc[0].copy()
        representatives.append(row)
        ci = frame[frame.case_id.isin(remaining) & frame.split.eq(row.split) & frame.system.eq(row.system)
                   & frame.cohort.eq("control")].copy()
        if ci.empty:
            continue
        truth = np.stack([spatial.temp[j:j+HORIZON, c] for j, c in zip(ci.o, ci.col, strict=True)])
        ci["control_cooling"] = cooling(truth, int(row.onset) + 1)
        ci = ci[ci.control_cooling.abs().le(1)]
        if ci.empty:
            continue
        ci["error"] = ((ci.cue_amplitude_c - row.cue_amplitude_c).abs()
                       + (ci.cue_arrival - row.cue_arrival).abs() / 12
                       + (ci.distance_km - row.distance_km).abs() / 100
                       + (ci.coverage - row.coverage).abs() * 5)
        control = ci.sort_values(["error", "point_id", "o"]).iloc[0].copy()
        control["onset"] = row.onset
        control["observed_cooling_c"] = control.control_cooling
        control["matched_front"] = row.case_id
        representatives.append(control)
        remaining.remove(control.case_id)
    return pd.DataFrame(representatives)


def ridge(spatial, frame):
    """Score issuance +6…+12 against issuance 0…+5 for every eligible start."""
    more = frame.copy().reset_index(drop=True)
    truth, local, cue = [], [], []
    for row in more.itertuples(index=False):
        j, c = row.o, row.col
        target, actual, sham, down = spatial.inputs(row)
        truth.append(float(cooling(spatial.temp[j:j+HORIZON, c])))
        hour = spatial.weather.times[j].hour * 2 * np.pi / 24
        past = target[-48:]
        local.append([np.sin(hour), np.cos(hour), *past[[-1, -4, -7, -13, -25, -48]],
                      np.nanmin(past), np.nanmax(past)])
        amp = lambda rows: np.concatenate([np.nanmean(rows[:, -h:], axis=1) for h in (3, 6, 12)])
        cue.append([amp(rows) for rows in (actual, sham, down)])
    y, x, z = np.asarray(truth), np.asarray(local), np.asarray(cue)
    more["outcome"] = y
    columns = {"local": x, **{
        name: np.column_stack([x, z[:, i]]) for i, name in enumerate(("upwind", "shifted", "downwind"))
    }, "northwest": np.column_stack([x, more.northwest_min])}
    records = []
    discovery = more.split.eq("discovery").to_numpy()
    replay = more.split.eq("frozen_replay").to_numpy()
    for name, a in columns.items():
        more[name] = np.nan
        more.loc[replay, name] = ridge_predictions(a, y, discovery, replay, classification=False)
    test = more.loc[replay].copy()
    test["amplitude_stratum"] = pd.cut(test.cue_amplitude_c, [-np.inf, 3, np.inf], labels=["≤3 °C", ">3 °C"])
    test["distance_stratum"] = pd.cut(test.distance_km, [0, 75, np.inf], labels=["≤75 km", ">75 km"])
    test["age_stratum"] = pd.cut(-test.cue_arrival, [0, 12, 36], labels=["1–12 h", "13–36 h"])
    test["coverage_stratum"] = pd.cut(test.up_recent_coverage, [0, 0.98, 1], labels=["<98%", "≥98%"])
    groups = [("all", test), ("front", test[test.cohort.eq("front")])]
    for col in ("amplitude_stratum", "distance_stratum", "age_stratum", "coverage_stratum"):
        groups.extend((f"{col}: {value}", sub) for value, sub in test.groupby(col, observed=True))
    for (group, subset), name in product(groups, columns):
        if subset.empty:
            continue
        err = (subset[name] - subset.outcome).abs()
        local_error = (subset.local - subset.outcome).abs()
        records.append({"group": group, "model": name, "mae": err.mean(),
                        **cluster_stats(local_error - err, subset.system)})
    return more, pd.DataFrame(records)


def travel_ridge(spatial, frame):
    """Estimate a travel-time multiplier in discovery and test geometry-aligned features."""
    data = frame.reset_index(drop=True)
    train = data.split.eq("discovery")
    test = data.split.eq("frozen_replay")
    observed = train & data.cohort.eq("front")
    ballistic = data.distance_km / (3.6 * data.wind_speed)
    travel = (data.onset - data.cue_arrival) / ballistic
    ratio = float(np.clip(travel[observed].median(), 0.25, 4))
    shifts = np.round(ballistic * ratio).clip(3, 36).astype(int)
    raw, aligned, truth = [], [], []
    for row, lag in zip(data.itertuples(index=False), shifts, strict=True):
        target, actual, _, _ = spatial.inputs(row)
        j, c = row.o, row.col
        at_hour = spatial.weather.times[j].hour * 2 * np.pi / 24
        x = target[-48:]
        raw.append([np.sin(at_hour), np.cos(at_hour), *x[[-1, -4, -7, -13, -25, -48]],
                    np.nanmin(x), np.nanmax(x)])
        # Target-relative bins projected from hours observed by issuance.
        index = np.arange(-CONTEXT, 0) + lag
        aligned.append([float(np.nanmean(actual[:, (index >= a) & (index < b)])) if (index >= a).any()
                        else 0.0 for a, b in ((-6, 0), (0, 6), (6, 13), (13, 19))])
        truth.append(float(cooling(spatial.temp[j:j+HORIZON, c])))
    y = np.asarray(truth)
    baseline = ridge_predictions(np.asarray(raw), y, train, test, classification=False)
    informed = ridge_predictions(np.column_stack([raw, aligned]), y, train, test, classification=False)
    err = np.abs(baseline - y[test]) - np.abs(informed - y[test])
    return {"discovery_multiplier": ratio, "discovery_fronts": int(observed.sum()),
            "local_mae_c": float(np.abs(baseline - y[test]).mean()),
            "aligned_mae_c": float(np.abs(informed - y[test]).mean()),
            **cluster_stats(err, data.loc[test, "system"])}
