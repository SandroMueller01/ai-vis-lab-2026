"""Build the scheduled INCA cohort and replay the cold-front rules."""

import argparse
import json
from hashlib import file_digest
from pathlib import Path

import numpy as np
import pandas as pd

from phase2_pair2.covariate_front.covariate_front_weather import trailing_change, utc
from phase2_pair2.covariate_front.upwind.covariate_front_upwind_cases import CONTEXT
from phase2_pair2.covariate_front.upwind.covariate_front_upwind_recent import local_wind
from phase2_pair2.covariate_front.upwind.covariate_front_upwind_selection import Network, fit_plane
from phase2_pair2.paths import EXPERIMENTS, ROOT

EVIDENCE = EXPERIMENTS / "covariate_front/generalization"
OUT = ROOT / "data/tirex2-front-generalization"
DATA = ROOT / "data"
DEV = "2023-25"
REPLICATION = ("2022-23", "2025-26", "2025-26-vienna-5km")
ARCHIVES = {
    DEV: ("tirex2-measurement-followup", "tirex2-upwind-confirmation"),
    "2022-23": ("tirex2-upwind-2022-23", None),
    "2025-26": ("austria_15km", None),
    "2025-26-vienna-5km": ("austria_5km", None),
}
ISSUE_HOURS = (0, 6, 12, 18)
ALERT_HORIZON = 12
HORIZON = 24
EMBARGO = 720
SEED = 271209
BASE_TIME = pd.Timestamp("2022-05-30", tz="UTC")
HELD = {"central-north", "east-north"}
VIENNA = {15: 2740, 5: 2798}
ARMS = ("earliest", "fitted", "agreement", "static", "shifted", "matched_up", "downwind")
FIELDS = ("T2M", "P0", "UU", "VV")


def sha(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def write_json(path, value):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def frozen_design(out, evidence=EVIDENCE):
    frozen = json.loads((evidence / "freeze.json").read_text())
    if (frozen["protocol_sha256"] != sha(evidence / "protocol.md") or
            frozen["development_starts_sha256"] != sha(out / f"starts-{DEV}.parquet")):
        raise ValueError("The protocol or development cohort changed after freeze")
    return frozen


def verify_archive(frozen, archive):
    directory, _ = ARCHIVES[archive]
    for path, digest in frozen["inputs"].items():
        if Path(path).parent.name == directory and sha(DATA / path) != digest:
            raise ValueError(f"{path} changed after freeze")


def catalog(directory):
    values = utc(pd.read_csv(directory / "fronts.csv").peak_time).sort_values().drop_duplicates()
    hours = ((values - BASE_TIME) / pd.Timedelta(hours=1)).astype(int)
    return hours.to_numpy(), hours.groupby(hours.diff().gt(72).cumsum()).transform("first").to_numpy()


class Grid:
    def __init__(self, archive):
        weather, wind = ARCHIVES[archive]
        directory = DATA / weather
        points = pd.read_csv(directory / "points_with_labels.csv").set_index("point_id").sort_index()
        self.resolution = 5 if archive.endswith("5km") else 15
        self.xy = points[["x", "y"]] / 1000
        filters = None
        if self.resolution == 5:
            distance = np.linalg.norm(self.xy - self.xy.loc[VIENNA[5]], axis=1)
            filters = [("point_id", "in", list(points.index[distance <= 240]))]
        bundled = FIELDS if wind is None else FIELDS[:2]
        frame = pd.read_parquet(directory / "grid_long.parquet",
                                columns=["point_id", "time", *bundled], filters=filters)
        self.times = utc(frame.time.drop_duplicates()).sort_values()
        self.times = pd.DatetimeIndex(self.times)
        if not self.times.equals(pd.date_range(self.times[0], self.times[-1], freq="h")):
            raise ValueError(f"{archive} has a discontinuous hourly index")
        ids = np.sort(frame.point_id.unique())
        self.xy = self.xy.loc[ids].to_numpy()
        self.points = points.loc[ids]
        self.ids = self.points.index.to_numpy()
        self.cols = {point: i for i, point in enumerate(ids)}
        self.raw = {}
        for field in bundled:
            self.raw[field] = self.wide(frame, field)
        del frame
        if wind:
            shards = sorted((DATA / wind).glob("wind_*.parquet"))
            wind_frame = pd.concat(map(pd.read_parquet, shards), ignore_index=True)
            for field in FIELDS[2:]:
                self.raw[field] = self.wide(wind_frame, field)
            del wind_frame
        self.raw["P0"] /= 100
        self.temp = self.raw["T2M"]
        self.change = trailing_change(self.temp)
        self.anomaly = self.change.copy()
        self.anomaly[24:] -= self.change[:-24]
        self.anomaly[:24] = np.nan
        self.cross = crossings(self.change, self.anomaly)
        self.available = np.pad(np.cumsum(np.isfinite(self.temp), axis=0, dtype=np.int32),
                                ((1, 0), (0, 0)))
        self.peak, self.group = catalog(DATA / ("austria_15km" if self.resolution == 5 else weather))
        self.epoch = int((self.times[0] - BASE_TIME) / pd.Timedelta(hours=1))

    def wide(self, frame, field):
        wide = frame.assign(time=utc(frame.time)).pivot(index="time", columns="point_id", values=field)
        return wide.reindex(index=self.times, columns=self.ids).to_numpy(np.float32, copy=True)

    def geometry(self, col):
        delta = self.xy - self.xy[col]
        distance = np.linalg.norm(delta, axis=1)
        bearing = np.degrees(np.arctan2(delta[:, 0], delta[:, 1])) % 360
        return distance, bearing

    def system_hour(self, j):
        hour = j + self.epoch
        index = np.clip(np.searchsorted(self.peak, hour) + np.array([-1, 0]), 0, len(self.peak) - 1)
        match = index[np.argmin(abs(self.peak[index] - hour))]
        if abs(self.peak[match] - hour) <= 36:
            return int(self.group[match]), "catalog"
        return hour // 72 * 72, "calendar"


def crossings(raw, anomaly):
    confirmed = np.zeros_like(anomaly, dtype=bool)
    confirmed[1:] = (anomaly[:-1] <= -2) & (anomaly[1:] <= -2) & (raw[1:] <= -2)
    return confirmed


def episodes(cross):
    marked = np.flatnonzero(cross)
    return marked[np.diff(marked, prepend=-100) > 36]


def design(grid):
    rng = np.random.default_rng(SEED)
    pts = grid.points.reset_index()[["point_id", "x", "y", "lon", "lat"]]
    easting = np.searchsorted([300000, 480000], pts.x, side="right")
    east = np.asarray(["west", "central", "east"])[easting]
    north = np.where(pts.y >= 420000, "-north", "-south")
    pts["region"] = [a + b for a, b in zip(east, north, strict=True)]
    vienna = pts.point_id.eq(VIENNA[grid.resolution])
    sampled = [pts.loc[vienna].assign(target_weight=1., vienna=True)]
    if grid.resolution == 15:
        for _, group in pts.loc[~vienna].groupby("region", sort=True):
            ids = rng.choice(group.index, size=min(6, len(group)), replace=False)
            sampled.append(group.loc[ids].assign(target_weight=len(group)/len(ids), vienna=False))
    result = pd.concat(sampled, ignore_index=True).sort_values("point_id")
    return result.assign(spatial_held=result.region.isin(HELD),
                         target_class=np.where(result.vienna, "Vienna",
                                               np.where(result.region.isin(HELD), "held", "seen")))


def median(values):
    return float(np.median(values[np.isfinite(values)])) if np.isfinite(values).any() else np.nan


def angle_diff(bearings, direction):
    return abs((bearings - direction + 180) % 360 - 180)


def pool(grid, o, geometry, direction, *, shift=0, restricted=None):
    distances, bearings = geometry
    angles = angle_diff(bearings, direction)
    take = (distances >= 25) & (distances <= 240) & (angles <= 60)
    nodes = np.flatnonzero(take) if restricted is None else restricted
    sample = o - shift
    coverage = np.isfinite(grid.anomaly[sample-37:sample, nodes]).mean(axis=0)
    good = coverage >= .90
    nodes = nodes[good]
    return (Network(nodes, distances[nodes] * np.cos(np.deg2rad(angles[nodes])),
                    grid.cross[sample-36:sample, nodes], grid.change[sample-36:sample, nodes],
                    np.ones(len(nodes), dtype=bool), np.arange(-36, 0)),
            coverage[good])


def fit(network):
    if np.count_nonzero(network.hits.any(axis=0)) < 6:
        return None, 0, np.nan
    return fit_plane(network, in_window=True)


def donors(network, anchor, speed, xy, earliest, distances):
    if anchor is None:
        return [], None, None
    expected = anchor - network.along / speed
    hits, col = np.where(network.hits)
    off = network.times[hits]
    error = abs(off - expected[col])
    viable = (expected[col] >= -36) & (expected[col] <= -1)
    strength = -network.slopes[hits, col]
    node = network.nodes[col]
    order = np.lexsort((off, node, -strength, error))
    good = viable & (error <= 3)
    fitted = next(((int(node[k]), int(off[k]), float(error[k]))
                   for k in order if good[k]), None)
    recent = []
    for k in order[good[order] & (off[order] >= -6)]:
        idx = node[k]
        if all(np.linalg.norm(xy[idx] - xy[other]) >= 35 for other, _, _ in recent):
            recent.append((int(idx), int(off[k]), float(error[k])))
    first = None
    if earliest and len(node):
        rings = []
        for radius in (45, 90, 135):
            remaining = np.setdiff1d(network.nodes, rings)
            if len(remaining):
                rings.append(remaining[np.argmin(abs(distances[remaining] - radius))])
        valid = np.flatnonzero(np.isin(node, rings))
        if len(valid):
            k = valid[np.lexsort((node[valid], -strength[valid], off[valid]))[0]]
            if error[k] <= 8:
                first = int(node[k]), int(off[k]), float(error[k])
    return recent, fitted, first


def rule_summary(record, name, chosen, anchor, count, speed, grid, network, coverage, o, lag, *, shift=0):
    record[f"{name}_arrival"] = np.nan
    fitted = anchor is not None
    window = fitted and 1 <= anchor + lag + 1 <= ALERT_HORIZON
    recent_count = len(chosen)
    reason = "issued" if window and recent_count else "outside_window"
    if not fitted:
        reason = "no_fit" if len(network.nodes) else "no_covered_sources"
    elif not recent_count:
        reason = "no_agreement" if name == "agreement" else "no_eligible_drop"
    record[f"{name}_reason"] = reason
    record[f"{name}_fit_count"] = count
    record[f"{name}_speed_kmh"] = speed
    if chosen:
        nodes, offsets, residuals = zip(*chosen, strict=True)
        indexes = [np.flatnonzero(network.nodes == node)[0] for node in nodes]
        record[f"{name}_source_ids"] = "|".join(str(grid.ids[i]) for i in nodes)
        record[f"{name}_source_indices"] = "|".join(map(str, nodes))
        record[f"{name}_source_offsets"] = "|".join(str(v-lag-shift) for v in offsets)
        record[f"{name}_source_utc"] = "|".join(grid.times[o + v - shift].isoformat() for v in offsets)
        record[f"{name}_residuals_h"] = "|".join(f"{e:.3f}" for e in residuals)
        record[f"{name}_coverage"] = float(np.mean(coverage[indexes]))
        if window:
            record[f"{name}_arrival"] = anchor + lag + 1
            record[f"{name}_confidence"] = count + recent_count / 10 - float(np.mean(residuals)) / 10


def run_sector(record, grid, geom, o, lag, network, cov, names, *, shift=0):
    anchor, count, speed = fit(network)
    recent, fitted, early = donors(network, anchor, speed, grid.xy, "earliest" in names, geom[0])
    for name in names:
        chosen = ((recent if len(recent) >= 3 else []) if name == "agreement" else
                  [early] if name == "earliest" and early else [fitted] if name != "earliest" and fitted else [])
        rule_summary(record, name, chosen, anchor, count, speed, grid, network, cov, o, lag, shift=shift)
    return anchor, count, speed, recent


def matched_sectors(grid, geom, o, bearing, up, up_cov):
    down, down_cov = pool(grid, o, geom, bearing + 180)
    if max(up.hits.any(axis=0).sum(), down.hits.any(axis=0).sum()) < 6:
        return None
    dist, bearings = geom
    up_angle = angle_diff(bearings[up.nodes], bearing)
    down_angle = angle_diff(bearings[down.nodes], bearing + 180)
    cost = (abs(dist[up.nodes, None] - dist[down.nodes])
            + 100 * abs(up_cov[:, None] - down_cov)
            + .25 * abs(up_angle[:, None] - down_angle))
    used_up, used_down = set(), set()
    for entry in np.argsort(cost, axis=None):
        a, b = divmod(int(entry), len(down.nodes))
        if a not in used_up and b not in used_down:
            used_up.add(a)
            used_down.add(b)
            if len(used_up) >= min(len(up.nodes), len(down.nodes)):
                break
    return tuple((Network(n.nodes[ids], n.along[ids], n.hits[:, ids], n.slopes[:, ids],
                          n.covered[ids], n.times), cov[ids])
                 for n, cov, keep in ((up, up_cov, used_up), (down, down_cov, used_down))
                 for ids in [np.array(sorted(keep), dtype=int)])


def local_features(grid, col, o, issue):
    t = grid.temp[:, col]
    angle = 2*np.pi*issue.hour/24
    return {"lc_sin": np.sin(angle), "lc_cos": np.cos(angle), "lc_temp": t[o-1],
            **{f"lc_{h}h": t[o-1]-t[o-1-h] for h in (3, 6, 24)},
            "lc_anomaly": grid.anomaly[o-1, col]}


def thermal_features(record, tag, network, plane):
    anchor, count, speed, recent = plane
    h, k = np.where(network.hits[-6:])
    record.update({f"{tag}_clock": np.nan if anchor is None else anchor+1,
                   f"{tag}_fit": count, f"{tag}_speed": speed, f"{tag}_agree": len(recent),
                   f"{tag}_nodes": len(np.unique(k)), f"{tag}_recent": int(h.max())-5 if len(h) else np.nan,
                   f"{tag}_strength": median(-network.slopes[-6:][network.hits[-6:]])})


def weather_features(record, grid, col, o, nodes):
    raw = grid.raw
    p = raw["P0"]
    for h in (3, 6, 12):
        record[f"pl_{h}h"] = p[o-1, col] - p[o-1-h, col]
    for age in (0, 3, 6):
        differences = p[o-1-age, nodes] - p[o-4-age, nodes]
        record[f"pu_{age}h"] = median(differences)
    record["ps_up_minus_local"] = record["pu_0h"] - record["pl_3h"]
    record["ps_prior_up_minus_local"] = record["pu_3h"] - record["pl_3h"]
    record["ps_up_tendency"] = record["pu_0h"] - record["pu_3h"]
    wind = np.array([raw[key][o-6:o, col] for key in ("UU", "VV")])
    current = np.array([median(row[-3:]) for row in wind])
    prior = np.array([median(row[:3]) for row in wind])
    speed, previous = np.linalg.norm(current), np.linalg.norm(prior)
    record.update(wd_speed=speed, wd_east=current[0], wd_north=current[1],
                  wd_speed_change=speed-previous, wd_u_change=current[0]-prior[0],
                  wd_v_change=current[1]-prior[1])


def issuance(grid, col, j, geom, lag=0, *, controls=True):
    o = j - lag
    record = {f"{arm}_arrival": np.nan for arm in ARMS}
    record.update({f"{arm}_reason": "no_wind" for arm in ARMS})
    record["last_observed"] = grid.times[o-1]
    record["local_visible"] = bool(grid.cross[o-12:o, col].any())
    record["local_coverage"] = (grid.available[o, col]-grid.available[o-CONTEXT, col])/CONTEXT
    record["eligible"] = bool(record["local_coverage"] >= .95 and
                              grid.available[o, col]-grid.available[o-27, col] == 27)
    if not record["eligible"]:
        record.update({f"{arm}_reason": "local_coverage" for arm in ARMS})
        return record
    record.update(local_features(grid, col, o, grid.times[j]))
    bearing, speed = local_wind(grid, o, col)
    record.update(wind_from=bearing, wind_speed_ms=speed, cue_age_h=np.nan, cue_distance_km=np.nan,
                  cue_strength_c=np.nan, cue_alignment_deg=np.nan, agreement_spread_h=np.nan)
    empty = np.array([], dtype=int)
    network, cov = pool(grid, o, geom, bearing if speed >= .5 else np.nan)
    record["wind_pool_count"] = len(network.nodes)
    record["wind_pool_coverage"] = median(cov)
    if speed >= .5:
        plane = run_sector(record, grid, geom, o, lag, network, cov, ("earliest", "fitted", "agreement"))
        thermal_features(record, "tw", network, plane)
        h, k = np.where(network.hits)
        if len(h):
            node = network.nodes[k[0]]
            record.update(cue_source_id=int(grid.ids[node]), cue_age_h=36-int(h[0])+lag,
                          cue_distance_km=geom[0][node], cue_strength_c=-network.slopes[h[0], k[0]],
                          cue_alignment_deg=angle_diff(geom[1][node], bearing))
        _anchor, _, clock_speed, recent = plane
        if len(recent) >= 2:
            aligns = np.searchsorted(network.nodes, [node for node, _, _ in recent])
            estimates = np.array([offset for _, offset, _ in recent]) + network.along[aligns]/clock_speed
            record["agreement_spread_h"] = np.ptp(estimates)
    else:
        thermal_features(record, "tw", network, (None, 0, np.nan, []))
    if controls:
        static, static_cov = pool(grid, o, geom, 325)
        thermal_features(record, "ts", static,
                         run_sector(record, grid, geom, o, lag, static, static_cov, ("static",)))
        if speed >= .5:
            shifted, shifted_cov = pool(grid, o, geom, bearing, shift=24, restricted=network.nodes)
            run_sector(record, grid, geom, o, lag, shifted, shifted_cov, ("shifted",), shift=24)
            paired = matched_sectors(grid, geom, o, bearing, network, cov)
            if paired is not None:
                for arm, (matched, matched_cov) in zip(("matched_up", "downwind"), paired, strict=True):
                    run_sector(record, grid, geom, o, lag, matched, matched_cov, (arm,))
            else:
                record.update(matched_up_reason="insufficient_drops", downwind_reason="insufficient_drops")
        weather_features(record, grid, col, o, network.nodes if speed >= .5 else empty)
    return record


def scan(archive, out, *, evidence=EVIDENCE):
    if archive != DEV:
        verify_archive(frozen_design(out, evidence), archive)
    grid = Grid(archive)
    targets = design(grid)
    targets.to_csv(out / f"targets-{archive}.csv", index=False)
    js = np.flatnonzero((grid.times.hour.isin(ISSUE_HOURS)) &
                        (np.arange(len(grid.times)) >= EMBARGO) &
                        (np.arange(len(grid.times)) + HORIZON <= len(grid.times)))
    rows = []
    for target in targets.itertuples(index=False):
        if archive == DEV and target.spatial_held:
            continue
        col = grid.cols[target.point_id]
        geom = grid.geometry(col)
        onsets = episodes(grid.cross[:, col])
        for j in js:
            predictors = issuance(grid, col, j, geom)
            if predictors["eligible"]:
                delayed = issuance(grid, col, j, geom, lag=1, controls=False)
                predictors.update({f"lag1_{key}": delayed[key] for key in (
                    "eligible", "last_observed", "cue_age_h", "earliest_arrival", "fitted_arrival", "agreement_arrival"
                ) if key in delayed})
            row = {**target._asdict(), **predictors, "archive": archive,
                   "resolution_km": grid.resolution, "o": int(j), "issue": grid.times[j]}
            obs = grid.available[j+HORIZON, col] - grid.available[j, col]
            row["verifiable"] = bool(obs == HORIZON)
            idx = np.searchsorted(onsets, j)
            onset = int(onsets[idx]) if idx < len(onsets) and onsets[idx] < j+ALERT_HORIZON else j-1
            is_front = onset >= j
            row["onset"] = onset-j+1 if is_front and row["verifiable"] else np.nan
            if row["verifiable"]:
                row["kind"] = "front" if is_front else "quiet"
            anchor, label = grid.system_hour(onset if is_front else j)
            row["system"] = f"{label}_{anchor}"
            row["block"] = str(anchor // (28*24))
            row["issue_hour"] = grid.epoch + int(j)
            rows.append(row)
        print(f"{archive} point {target.point_id}: {len(rows):,} starts", flush=True)
    table = pd.DataFrame(rows)
    table["start_id"] = archive + "/" + table.point_id.astype(str) + "/" + table.issue_hour.astype(str)
    table["lead"] = pd.cut(table.onset, [0, 3, 6, 12], labels=["1–3", "4–6", "7–12"]).astype("string")
    table["transit_h"] = table.onset - 1 + table.cue_age_h
    table.to_parquet(out / f"starts-{archive}.parquet", index=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", choices=ARCHIVES)
    parser.add_argument("--out", type=Path, default=OUT)
    parser.add_argument("--evidence", type=Path, default=EVIDENCE)
    options = parser.parse_args()
    options.out.mkdir(parents=True, exist_ok=True)
    scan(options.archive, options.out, evidence=options.evidence)


if __name__ == "__main__":
    main()
