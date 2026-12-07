"""Freeze the raw-temperature TiRex-2 measurement perturbation design."""

import argparse
import hashlib
import importlib.util
import json
from pathlib import Path

import numpy as np
import pandas as pd

from phase2_pair2.paths import EXPERIMENTS
from phase2_pair2.pilot.pilot_cases import CONTEXT, ROOT, Weather
from phase2_pair2.pilot.run_phase2_pilot import DEFAULT_DATA, REVISION, atomic, write_json

SEED = 324719
HORIZON = 64
PRIMARY_HOURS = 24
EMBARGO_HOURS = CONTEXT
PILOT_SPLIT = EXPERIMENTS / "32_root_cause/case_split.csv"
REFERENCE_DIR = DEFAULT_DATA.parent / "tirex2-measurement-reference"
DEM_NAME = "INCA_v1_DEM.nc"
DEM_URL = f"https://public.hub.geosphere.at/public/resources/misc/{DEM_NAME}"
QUALITY_URL = "https://dataset.api.hub.geosphere.at/v1/station/historical/klima-v2-10min"
END_LAGS = (33, 34)
CANDIDATE_LAGS = np.arange(37, 61)
VARIANTS = {"match": CANDIDATE_LAGS, "near": np.arange(37, 43), "solar": np.array([57, 58])}
FEATURE_NAMES = ("temperature_c", "slope_c_per_hour", "variability_c", "solar_hour_h", "lag_h")
REFERENCE_FILTERS = {"primary": (4.0, 250.0), "tight": (2.5, 125.0)}
QUALITY_FLAGS = (10, 11, 12, 20, 21, 22)


def digest(path):
    with Path(path).open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def load_weather(data_dir):
    data_dir = Path(data_dir)
    files = ("grid_long.parquet", "points_with_labels.csv", "events.parquet", "fronts.csv")
    missing = [name for name in files if not (data_dir / name).is_file()]
    if missing:
        raise FileNotFoundError(f"Missing verified INCA cache files in {data_dir}: {', '.join(missing)}")
    return Weather(data_dir, data_dir / "tirex2_forecasts.npz")


def case_arrays(weather, row):
    """Origin is lead +1, and its preceding observed hour is lag 1."""
    time = int(row.o)
    column = weather.columns[row.point_id]
    if not CONTEXT <= time <= len(weather.times) - HORIZON:
        raise ValueError(f"Case {row.case_id} falls outside the cached record")
    history = weather.raw[time - CONTEXT : time, column].copy()
    target = weather.raw[time : time + HORIZON, column].copy()
    return history, target


def pilot_cases(pilot_split):
    cases = pd.read_csv(pilot_split, dtype={"case_id": str, "block": str})
    cases = cases[cases.split.eq("confirmation")].copy()
    cases["cohort"] = cases.exp10.str.replace("-", "_", regex=False)
    cases["split"] = "pilot"
    cases["origin"] = pd.to_datetime(cases.origin, utc=True)
    if len(cases) != 40 or cases.case_id.duplicated().any():
        raise ValueError("The engineering pilot requires 40 unique root-cause confirmation cases")
    return cases[["case_id", "o", "point_id", "origin", "cohort", "block", "split"]].reset_index(drop=True)


def development_weeks(pilot):
    return sorted(pilot.origin.dt.tz_localize(None).dt.to_period("W-SUN").unique())


def station_metadata():
    path = ROOT / "data_acquisition/austria_5km/build_dataset_austria.py"
    spec = importlib.util.spec_from_file_location("measurement_station_metadata", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return pd.DataFrame.from_dict(
        module.STATIONS, orient="index", columns=["name", "station_lat", "station_lon", "station_elevation_m"]
    ).rename_axis("station").reset_index()


def fetch_reference(reference_dir, pilot_split=PILOT_SPLIT):
    """Cache the GeoSphere elevation grid and the public development quality data."""
    import requests

    reference_dir = Path(reference_dir)
    reference_dir.mkdir(parents=True, exist_ok=True)
    station_ids = ",".join(map(str, sorted(station_metadata().station)))
    with requests.Session() as session:
        dem = reference_dir / DEM_NAME
        if not dem.exists():
            response = session.get(DEM_URL, timeout=60)
            response.raise_for_status()
            atomic(dem, lambda stream: stream.write(response.content))
        for week in development_weeks(pilot_cases(pilot_split)):
            path = reference_dir / f"station_quality_{week.start_time:%Y%m%d}.csv"
            if path.exists():
                continue
            response = session.get(QUALITY_URL, timeout=60, params={
                "parameters": "tl,tl_flag", "station_ids": station_ids,
                "start": week.start_time.strftime("%Y-%m-%dT%H:%M"),
                "end": week.end_time.floor("10min").strftime("%Y-%m-%dT%H:%M"), "output_format": "csv",
            })
            response.raise_for_status()
            if not response.content.startswith(b"time,station,tl,tl_flag,substation"):
                raise ValueError(f"Unexpected station response for development week {week}")
            atomic(path, lambda stream, contents=response.content: stream.write(contents))


def station_grid_map(reference_grid, dem):
    import xarray as xr

    points = pd.read_csv(reference_grid / "points_with_labels.csv")
    with xr.open_dataset(dem) as elevation:
        points["grid_elevation_m"] = elevation.ZH.sel(x=points.x.to_xarray(), y=points.y.to_xarray()).values
    tables = []
    for station in station_metadata().itertuples(index=False):
        # Great-circle distances between station coordinates and the exact
        # 1 km INCA cell centers retained in the repository's 5 km subset.
        lat1, lat2 = np.deg2rad(station.station_lat), np.deg2rad(points.lat)
        delta_lon = np.deg2rad(points.lon - station.station_lon)
        a = np.sin((lat2 - lat1) / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin(delta_lon / 2) ** 2
        distances = 2 * 6371.0088 * np.arcsin(np.sqrt(np.clip(a, 0, 1)))
        elevation_diff = points.grid_elevation_m - station.station_elevation_m
        for name, (max_km, max_m) in REFERENCE_FILTERS.items():
            eligible = points.assign(distance_km=distances, elevation_diff_m=elevation_diff)
            eligible = eligible[(distances <= max_km) & (elevation_diff.abs() <= max_m)]
            if not eligible.empty:
                point = eligible.sort_values(["distance_km", "point_id"]).iloc[0]
                tables.append({**station._asdict(), "filter": name, **point[[
                    "point_id", "lat", "lon", "grid_elevation_m", "distance_km", "elevation_diff_m"
                ]].to_dict()})
    mapping = pd.DataFrame(tables)
    if mapping.empty or set(mapping["filter"]) != set(REFERENCE_FILTERS):
        raise ValueError("Station–grid calibration needs elevation-checked cells for both distance filters")
    mapping["point_id"] = mapping.point_id.astype(int)
    return mapping.sort_values(["filter", "station"]).reset_index(drop=True)


def _reference_rows(reference_grid, reference_dir, pilot):
    weeks = development_weeks(pilot)
    quality_files = [reference_dir / f"station_quality_{week.start_time:%Y%m%d}.csv" for week in weeks]
    dem = reference_dir / DEM_NAME
    missing_files = [p for p in [dem, *quality_files] if not p.is_file()]
    if missing_files:
        raise FileNotFoundError(f"Missing reference files in {reference_dir}; run fetch-reference before prepare. "
                                f"First missing file: {missing_files[0].name}")
    raw_files = sorted((reference_grid / "raw").glob("stations_g*_*.csv"))
    if not raw_files:
        raise FileNotFoundError(f"No cached 10-minute station observations in {reference_grid / 'raw'}")
    mapping = station_grid_map(reference_grid, dem)
    valid_stations = set(mapping.station)
    keys = ["time", "station", "substation"]
    station = pd.concat([pd.read_csv(p, usecols=keys + ["tl"]) for p in raw_files], ignore_index=True)
    station["time"] = pd.to_datetime(station.time, utc=True)
    week = station.time.dt.tz_localize(None).dt.to_period("W-SUN")
    station = station[station.station.isin(valid_stations) & week.isin(weeks)].copy()
    quality = pd.concat([pd.read_csv(p, usecols=keys + ["tl", "tl_flag"]) for p in quality_files], ignore_index=True)
    quality["time"] = pd.to_datetime(quality.time, utc=True)
    for frame, name in [(station, "station cache"), (quality, "quality archive")]:
        if frame.duplicated(keys).any():
            raise ValueError(f"Unexpected duplicate station identifiers in {name}")
    # Reject hours with multiple substations, unset flags, revisions since the
    # cache was built, missing values, or temperatures beyond this site's climate.
    observations = station.merge(quality, how="left", on=keys, suffixes=("_cache", "_quality"), validate="1:1")
    top = observations[observations.time.dt.minute.eq(0)].copy()
    ambiguous = top.duplicated(["time", "station"], keep=False)
    reviewed = top.tl_flag.isin(QUALITY_FLAGS)
    unchanged = np.isclose(top.tl_cache, top.tl_quality, atol=1e-8, rtol=0)
    in_range = top.tl_cache.between(-55, 50)
    valid = ~ambiguous & reviewed & unchanged & in_range
    top = top[valid]
    grid_path = reference_grid / "grid_long.parquet"
    grid = pd.read_parquet(grid_path, columns=["point_id", "time", "T2M"], filters=[
        ("point_id", "in", sorted(set(mapping.point_id))),
    ])
    grid["time"] = pd.to_datetime(grid.time, utc=True)
    result = top.merge(mapping, on="station", validate="m:m").merge(
        grid, on=["time", "point_id"], how="left", validate="m:1"
    )
    grid_missing = int(result.T2M.isna().sum())
    result = result.dropna(subset=["T2M"]).copy()
    # The case edit represents the existing analysis minus the station reading.
    result["difference_c"] = result.T2M.astype(float) - result.tl_cache
    result["season"] = ((result.time.dt.month % 12) // 3).map({0: "DJF", 1: "MAM", 2: "JJA", 3: "SON"})
    # Mean solar time is UTC + longitude / 15 h. Full UTC hours are the
    # same solar-hour bin within a station even with fractional offsets.
    result["solar_hour"] = np.floor((result.time.dt.hour + result.station_lon / 15) % 24).astype(int)
    adjusted = []
    support = {}
    for filter_name, frame in result.groupby("filter", sort=True):
        frame = frame.copy()
        residual = frame.difference_c
        for grouping, min_n in [(["station"], 24), (["station", "season"], 24),
                                 (["station", "season", "solar_hour"], 5)]:
            grouped = residual.groupby([frame[name] for name in grouping])
            offset = grouped.transform("median").where(grouped.transform("size") >= min_n, 0)
            residual = residual - offset
            frame["offset_" + grouping[-1] + "_c"] = offset
        frame["residual_c"] = residual
        if len(residual) < 100 or frame.station.nunique() < 3:
            raise ValueError(f"Too few checked station-grid observations for {filter_name} residuals")
        absolute = np.abs(residual)
        low, high = map(float, np.quantile(residual, [0.05, 0.95]))
        support[filter_name] = {
            "observations": len(frame), "stations": int(frame.station.nunique()),
            "unique_dates": int(frame.time.dt.normalize().nunique()),
            "seasons": sorted(frame.season.unique()),
            "period_start": frame.time.min().isoformat(), "period_end": frame.time.max().isoformat(),
            "distance_km_max": float(frame.distance_km.max()),
            "absolute_elevation_difference_m_max": float(frame.elevation_diff_m.abs().max()),
            "signed_q05_q95_c": [low, high],
            "positive_fraction_excluding_ties": float((residual > 0).sum() / (residual != 0).sum()),
            "absolute_q0_q25_q50_q75_q90_q95_q100_c": np.quantile(absolute, [0, .25, .5, .75, .9, .95, 1]).tolist(),
        }
        adjusted.append(frame)
    metadata = {
        "source": "analysis-error scenarios from quality-checked station–INCA disagreements",
        "sense": "INCA T2M minus station temperature (°C)",
        "alternatives_checked": "No cached INCA vintages with distinct issue times or colocated repeat observations found.",
        "limitations": "The western and southern station sample is sparse. INCA incorporates station reports, and "
                       "disagreement includes terrain and representativeness as well as analysis error.",
        "station_dataset": "https://data.hub.geosphere.at/en/dataset/klima-v2-10min",
        "inca_dataset": "https://data.hub.geosphere.at/en/dataset/inca-v1-1h-1km",
        "orography": DEM_URL,
        "time_alignment": "Exact top of hour in UTC, using the cached 10-minute station observation at that timestamp",
        "offsets": "Sequential medians by station (minimum 24 rows), station × season (24), and "
                   "station × season × mean solar-hour bin (5). Offsets use the development weeks only.",
        "development_weeks": [str(week) for week in weeks], "reviewed_quality_flags": list(QUALITY_FLAGS),
        "quality_audit": {"eligible_station_hours_pre_qc": len(valid), "usable_station_hours": int(valid.sum()),
                          "ambiguous_station_substations": int(ambiguous.sum()),
                          "not_quality_checked_or_missing_flag": int((~reviewed).sum()),
                          "cache_value_differs_from_quality_archive_or_missing": int((~unchanged).sum()),
                          "missing_or_outside_station_temperature_range": int((~in_range).sum()),
                          "missing_grid_values": grid_missing},
        "geometry_filters_km_m": REFERENCE_FILTERS, "filter_support": support,
    }
    paths = [dem, *quality_files, *raw_files, grid_path, reference_grid / "points_with_labels.csv"]
    return pd.concat(adjusted, ignore_index=True), mapping, metadata, paths


def _temporal_features(weather, cases, lags):
    columns = cases.point_id.map(weather.columns).to_numpy()
    hours = np.arange(-2, 3)
    indices = cases.o.to_numpy()[:, None] - np.asarray(lags)
    window = weather.raw[indices[:, :, None] + hours, columns[:, None, None]].astype(float)
    temperature = window[:, :, 2]
    slope = (window @ hours) / (hours @ hours)
    variability = np.std(window - slope[:, :, None] * hours, axis=2)
    return np.stack([temperature, slope, variability], axis=-1)


def _differences(weather, cases):
    end_feature = _temporal_features(weather, cases, END_LAGS)
    control_feature = _temporal_features(weather, cases, CANDIDATE_LAGS)
    delta = control_feature[:, None] - end_feature[:, :, None]
    lag_hours = CANDIDATE_LAGS - np.array(END_LAGS)[:, None]
    # Site longitude shifts both readings by the same amount, so the cyclic
    # difference in mean solar hour equals the cyclic difference in UTC hour.
    solar_hours = np.minimum(lag_hours % 24, (-lag_hours) % 24)
    times = np.broadcast_to(np.stack([solar_hours, lag_hours], axis=-1), delta.shape[:3] + (2,))
    return np.concatenate([delta, times], axis=-1)


def _matching_rule(weather, pilot):
    absolute = np.abs(_differences(weather, pilot)[:, :, :, :3])
    scales = np.maximum(np.nanmedian(absolute, axis=(0, 1, 2)), [.25, .10, .10])
    calipers = np.maximum(np.nanquantile(absolute, .90, axis=(0, 1, 2)), [.5, .15, .15])
    return {
        "features": list(FEATURE_NAMES), "scales": [*scales.tolist(), 6., 12.],
        "calipers": [*calipers.tolist(), 8., 27.], "end_lags": list(END_LAGS),
        "candidate_lags": {key: value.tolist() for key, value in VARIANTS.items()},
        "feature_fit": "Pilot median and 90th percentile of absolute feature differences with small floors, "
                       "6-hour solar and 12-hour recency distance scales, 8-hour solar caliper.",
        "features_description": "Raw temperature, five-hour OLS slope, standard deviation after removing "
                                "the five-hour linear trend, circular mean solar-hour difference, and lag difference.",
        "assignment": "Minimize the total squared standardized distance for the two distinct controls. "
                      "Ties go to the lexicographically smallest ordered pair. The fixed 24-hour controls "
                      "need valid observations and five-hour features, with their balance reported separately.",
    }


def _controls(delta, rule):
    magnitudes = np.abs(delta)
    valid = np.isfinite(magnitudes).all(axis=-1)
    passes = valid & (magnitudes <= rule["calipers"]).all(axis=-1)
    distance = np.sum((magnitudes / rule["scales"]) ** 2, axis=-1)
    output = {}
    for variant, lags in VARIANTS.items():
        if variant == "solar":
            selected = np.broadcast_to(lags, valid.shape[:2]).copy()
            observed = valid[:, np.arange(2), np.searchsorted(CANDIDATE_LAGS, lags)]
            selected[~observed.all(axis=1)] = -1
        else:
            columns = np.searchsorted(CANDIDATE_LAGS, lags)
            cost = np.where(passes[:, :, columns], distance[:, :, columns], np.inf)
            # With two assignments, a collision on the individually best slot
            # can be resolved by comparing the two possible runners-up.
            order = np.argsort(cost, axis=-1, kind="stable")[..., :2]
            row = np.arange(len(order))
            first, second = order[:, 0, 0].copy(), order[:, 1, 0].copy()
            collide = first == second
            keep_first_cost = cost[row, 0, first] + cost[row, 1, order[:, 1, 1]]
            keep_second_cost = cost[row, 0, order[:, 0, 1]] + cost[row, 1, second]
            keep_first = (keep_first_cost < keep_second_cost) | (
                (keep_first_cost == keep_second_cost) & (first < order[:, 0, 1])
            )
            second[collide & keep_first] = order[collide & keep_first, 1, 1]
            first[collide & ~keep_first] = order[collide & ~keep_first, 0, 1]
            selected = lags[np.column_stack((first, second))]
            selected[~(np.isfinite(cost[row, 0, first]) & np.isfinite(cost[row, 1, second]))] = -1
        output[variant] = selected
    return output


def _check_cases(weather, cases, rule):
    cases = cases.copy()
    columns = cases.point_id.map(weather.columns).to_numpy()
    origins = cases.o.to_numpy()
    observed = np.isfinite(weather.raw[origins[:, None] - np.arange(33, 65), columns[:, None]])
    verifies = np.isfinite(weather.raw[origins[:, None] + np.arange(PRIMARY_HOURS), columns[:, None]]).all(axis=1)
    candidates = _controls(_differences(weather, cases), rule)
    for name, lags in candidates.items():
        for pair in range(2):
            cases[f"{name}_lag_{pair + 1}"] = lags[:, pair]
    cases["eligible_target"] = verifies
    cases["eligible_end_slots"] = observed[:, :2].all(axis=1)
    cases["eligible_full_patch"] = observed.all(axis=1)
    cases["eligible_match"] = candidates["match"][:, 0] > 0
    return cases


def _ordinary_candidates(weather, split_weeks, rng):
    o = np.arange(CONTEXT, len(weather.times) - HORIZON + 1)
    start = weather.times[o].tz_localize(None)
    end = weather.times[o + PRIMARY_HOURS - 1].tz_localize(None)
    weeks = start.to_period("W-SUN")
    # Keep a scored verification window in one week and at least 36 h away
    # from any national front peak. This also separates the weather cohorts.
    away = np.ones(len(o), dtype=bool)
    for peak in weather.peaks:
        peak = peak.tz_localize(None)
        away &= (end < peak - pd.Timedelta(hours=36)) | (start > peak + pd.Timedelta(hours=36))
    use = away & (weeks == end.to_period("W-SUN")) & ~weeks.isin(split_weeks)
    hours = o[use]
    # Retain candidate room within each allowed hour without enumerating
    # repeated grid observations millions of times.
    n = min(len(weather.point_ids), 12)
    points = np.concatenate([rng.choice(weather.point_ids, size=n, replace=False) for _ in hours])
    return pd.DataFrame({"o": np.repeat(hours, n), "point_id": points,
                         "block": np.repeat(weeks[use].astype(str), n), "cohort": "ordinary"})


def _front_candidates(weather, pilot, split_weeks):
    pilot_fronts = set(pilot.loc[pilot.cohort.eq("pre_front"), "block"])
    pilot_o = pilot.o.unique()
    front = weather.local.rename(columns={"event": "block"}).copy()
    front["o"] = front.passage - 6
    fronts_kept = []
    audit = []
    for block, whole in front.groupby("block", sort=True):
        part = whole[whole.o.between(CONTEXT, len(weather.times) - HORIZON)].copy()
        if block in pilot_fronts:
            reason = "pilot front"
        elif part.empty:
            reason = "outside complete history or prediction period"
        else:
            origins = part.o.unique()
            start = weather.times[origins].tz_localize(None).to_period("W-SUN")
            end = weather.times[origins + PRIMARY_HOURS - 1].tz_localize(None).to_period("W-SUN")
            if start.isin(split_weeks).any() or end.isin(split_weeks).any():
                reason = "straddles reserved development week"
            elif (np.abs(origins[:, None] - pilot_o).min() < HORIZON):
                reason = "64-hour forecast window overlaps pilot"
            else:
                reason = "eligible before matching"
                fronts_kept.append(part)
        audit.append({"block": block, "local_passages": len(whole), "eligibility": reason})
    if not fronts_kept:
        raise ValueError("No front systems survive the pilot verification and data-period exclusions")
    return pd.concat(fronts_kept, ignore_index=True).assign(cohort="pre_front"), audit


def _add_calendar_fields(weather, cases):
    cases = cases.copy()
    cases["origin"] = weather.times[cases.o.to_numpy()]
    cases["utc_hour"] = cases.origin.dt.hour
    cases["season"] = ((cases.origin.dt.month % 12) // 3).map({0: "DJF", 1: "MAM", 2: "JJA", 3: "SON"})
    baseline = cases.origin.where(cases.cohort.eq("ordinary"), pd.to_datetime(
        cases.block.where(cases.cohort.eq("pre_front")), utc=True,
    ))
    epoch = pd.Timestamp("1970-01-05", tz="UTC")
    block_start = epoch + pd.to_timedelta(((baseline - epoch).dt.days // 28) * 28, unit="D")
    cases["block_28d"] = block_start.dt.strftime("%Y-%m-%d")
    cases["straddles_28d"] = cases.cohort.eq("ordinary") & (
        cases.origin + pd.Timedelta(hours=PRIMARY_HOURS - 1) >= block_start + pd.Timedelta(days=28)
    )
    return cases


def _balanced_take(pool, n, rng):
    randomized = pool.iloc[rng.permutation(len(pool))].copy()
    randomized["utc_rank"] = randomized.groupby(["block", "full_history_embargo", "utc_hour"], sort=False).cumcount()
    randomized = randomized.sort_values(["full_history_embargo", "utc_rank"], ascending=[False, True], kind="stable")
    randomized["block_rank"] = randomized.groupby("block", sort=False).cumcount()
    return randomized.sort_values("block_rank", kind="stable").head(n)[pool.columns].copy()


def _evaluation_candidates(weather, pilot, rule, n, rng, *, existing_cases):
    weeks = development_weeks(pilot)
    ordinary = _ordinary_candidates(weather, weeks, rng)
    front, front_audit = _front_candidates(weather, pilot, weeks)
    # Avoid duplicating grid-point/time draws even if the labels were revised.
    cases = pd.concat([ordinary, front], ignore_index=True)
    cases["case_id"] = cases.point_id.astype(str) + "_" + cases.o.astype(str)
    if cases.case_id.duplicated().any():
        raise ValueError("An evaluation grid-point start received multiple weather block assignments")
    cases = _add_calendar_fields(weather, cases)
    cases["nearest_pilot_hours"] = np.abs(cases.o.to_numpy()[:, None] - pilot.o.unique()).min(axis=1)
    cases["overlap_hours"] = (CONTEXT - cases.nearest_pilot_hours).clip(lower=0)
    cases["full_history_embargo"] = cases.nearest_pilot_hours.ge(EMBARGO_HOURS)
    cases["split"] = "evaluation"
    cases["eligible_pilot_gap"] = cases.nearest_pilot_hours.ge(HORIZON)
    cases["passage"] = cases.passage.fillna(-1).astype(int)
    checked = _check_cases(weather, cases, rule)
    eligible = checked.eligible_pilot_gap & checked.eligible_target & checked.eligible_end_slots & checked.eligible_match
    eligible &= ~checked.case_id.isin(existing_cases)
    checked["eligible"] = eligible
    eligible_cases = checked[eligible]
    selected = pd.concat([_balanced_take(c, n, rng) for _, c in eligible_cases.groupby("cohort", sort=True)])
    if len(selected) != n * 2:
        raise ValueError(f"Requested {n} per evaluation cohort, but only found {eligible_cases.cohort.value_counts().to_dict()}")
    checked["selected"] = checked.case_id.isin(selected.case_id)
    _verify_primary_blocks(selected)
    return selected.reset_index(drop=True), checked, front_audit


def _verify_primary_blocks(cases):
    windows = cases[["o", "block"]].drop_duplicates().sort_values("o")
    starts = windows.o.to_numpy()
    blocks = windows.block.to_numpy()
    if np.any((np.diff(starts) < PRIMARY_HOURS) & (blocks[:-1] != blocks[1:])):
        raise ValueError("Primary verification windows overlap across different weather blocks")


def _empirical_quantile(values, probabilities):
    ordered = np.sort(np.asarray(values))
    return ordered[np.minimum((np.asarray(probabilities) * len(ordered)).astype(int), len(ordered) - 1)]


def _add_draws(cases, reference, seed, error_metadata):
    cases = cases.copy()
    primary = reference.loc[reference["filter"].eq("primary"), "residual_c"].to_numpy()
    tight = reference.loc[reference["filter"].eq("tight"), "residual_c"].to_numpy()
    signed_tails = error_metadata["filter_support"]["primary"]["signed_q05_q95_c"]
    positive = error_metadata["filter_support"]["primary"]["positive_fraction_excluding_ties"]
    tail_sizes = np.abs(signed_tails)
    sign_asymmetry = bool(np.max(tail_sizes) > 1.25 * np.min(tail_sizes) or abs(positive - .5) >= .10)
    probabilities = np.empty((len(cases), 4))
    for i, case_id in enumerate(cases.case_id):
        # Derive a stable per-case generator so raising the sample allocation
        # does not change doses for previously selected case IDs.
        entropy = hashlib.sha256(f"{seed}:{case_id}:dose".encode()).digest()[:8]
        rng = np.random.default_rng(int.from_bytes(entropy, "little"))
        probabilities[i] = (np.arange(4) + rng.random(4)) / 4
    primary_doses = _empirical_quantile(np.abs(primary), probabilities)
    tight_doses = _empirical_quantile(np.abs(tight), probabilities)
    signed_doses = np.full(probabilities.shape, np.nan)
    if sign_asymmetry:
        ordered = primary[np.argsort(np.abs(primary), kind="stable")]
        indices = np.minimum((probabilities * len(ordered)).astype(int), len(ordered) - 1)
        signed_doses = ordered[indices]
    for label, values in (("dose", primary_doses), ("tight_dose", tight_doses),
                          ("signed_dose", signed_doses), ("draw_percentile", probabilities)):
        for rank in range(4):
            cases[f"{label}_{rank + 1}"] = values[:, rank]
    sweep = _empirical_quantile(np.abs(primary), [.5, .9]).tolist()
    for rank, magnitude in enumerate(sweep, 1):
        cases[f"sweep_dose_{rank}"] = magnitude
    error_metadata["signed_robustness_required"] = sign_asymmetry
    error_metadata["signed_robustness_rule"] = "Absolute q05 and q95 tails differ by >25%, or nonzero positive share " \
                                               "differs from 50% by >=10 percentage points."
    return cases, sweep


def _add_subsets(cases, n_per_block, max_blocks_per_cohort, seed):
    cases = cases.copy()
    rng = np.random.default_rng(seed + 1)
    eval_cases = cases[cases.split.eq("evaluation") & cases.eligible_full_patch].copy()
    eval_cases = eval_cases.iloc[rng.permutation(len(eval_cases))]
    if max_blocks_per_cohort is not None:
        keep = (eval_cases[["cohort", "block"]].drop_duplicates()
                .groupby("cohort", sort=False).head(max_blocks_per_cohort).block)
        eval_cases = eval_cases[eval_cases.block.isin(keep)]
    selected = eval_cases.groupby(["cohort", "block"], sort=False).head(n_per_block).case_id
    cases["sweep"] = cases.case_id.isin(selected)
    cases["embedding"] = cases["sweep"].copy()
    return cases


def _pair_details(weather, cases):
    details = []
    delta = _differences(weather, cases)
    for name in VARIANTS:
        for pair, lag in enumerate(END_LAGS, 1):
            chosen = cases[f"{name}_lag_{pair}"].to_numpy()
            lookup = np.searchsorted(CANDIDATE_LAGS, chosen)
            observed_differences = delta[np.arange(len(cases)), pair - 1, lookup].copy()
            observed_differences[chosen < 0] = np.nan
            info = cases[["case_id", "split", "cohort", "block"]].assign(
                variant=name, end_slot=lag - 32, interior_slot=np.where(chosen >= 0, chosen - 32, -1),
                end_lag=lag, interior_lag=chosen,
            )
            details.append(pd.concat([info.reset_index(drop=True),
                                      pd.DataFrame(observed_differences, columns=FEATURE_NAMES)], axis=1))
    return pd.concat(details, ignore_index=True)


def _balance(details):
    rows = []
    for key, frame in details.groupby(["split", "cohort", "variant"], sort=True):
        matched = frame.interior_lag.gt(0)
        observed = frame.loc[matched, list(FEATURE_NAMES)]
        record = {**dict(zip(["split", "cohort", "variant"], key, strict=True)),
                  "pairs": int(matched.sum()), "unmatched_pairs": int((~matched).sum())}
        record.update(observed.mean().add_prefix("mean_signed_").to_dict())
        record.update(observed.abs().mean().add_prefix("mean_absolute_").to_dict())
        record.update(observed.abs().quantile(.90).add_prefix("p90_absolute_").to_dict())
        rows.append(record)
    return pd.DataFrame(rows)


def _eligibility_table(pilot, candidates):
    rows = []
    frames = pd.concat([pilot, candidates], ignore_index=True)
    for key, frame in frames.groupby(["split", "cohort", "block"], sort=True):
        record = dict(zip(["split", "cohort", "block"], key, strict=True))
        record.update(candidates=len(frame), selected=int(frame.selected.sum()),
                      no_full_primary_target=int((~frame.eligible_target).sum()),
                      no_valid_end_slots=int((~frame.eligible_end_slots).sum()),
                      no_two_caliper_matches=int((~frame.eligible_match).sum()),
                      forecast_window_overlaps_pilot=int((~frame.eligible_pilot_gap).sum()),
                      feasible_primary=int(frame.eligible.sum()),
                      feasible_full_embargo=int((frame.eligible & frame.full_history_embargo).sum()))
        rows.append(record)
    return pd.DataFrame(rows)


def _summarize_cases(cases):
    summary = {}
    for (split, cohort), frame in cases.groupby(["split", "cohort"], sort=True):
        summary.setdefault(split, {})[cohort] = {
            "cases": len(frame), "blocks": int(frame.block.nunique()), "blocks_28d": int(frame.block_28d.nunique()),
            "matched_cases": int(frame.eligible_match.sum()), "hours_of_day": int(frame.utc_hour.nunique()),
            "seasons": sorted(frame.season.unique()), "full_history_embargo_cases": int(frame.full_history_embargo.sum()),
            "history_overlap_cases": int(frame.overlap_hours.gt(0).sum()),
            "max_history_overlap_hours": int(frame.overlap_hours.max()),
            "minimum_pilot_origin_gap_hours": int(frame.nearest_pilot_hours.min()),
            "evaluation_cases_straddling_28d_blocks": int(frame.straddles_28d.sum()) if split == "evaluation" else 0,
            "sweep_cases": int(frame.sweep.sum()), "embedding_cases": int(frame.embedding.sum()),
        }
    return summary


def _frozen_id(protocol):
    fields = {key: value for key, value in protocol.items() if key != "design_id"}
    return hashlib.sha256(json.dumps(fields, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def _write_table(output_dir, name, frame):
    contents = frame.to_csv(index=False).encode()
    atomic(output_dir / name, lambda stream: stream.write(contents))
    return hashlib.sha256(contents).hexdigest()


def verify_weather(data_dir, protocol):
    """Guard inference against changing the weather inputs after protocol freeze."""
    for name, expected in protocol["weather"]["inputs_sha256"].items():
        path = Path(data_dir) / name
        if digest(path) != expected:
            raise ValueError(f"Weather input changed after the design freeze: {path}")


def read_design(output_dir):
    output_dir = Path(output_dir)
    protocol = json.loads((output_dir / "design.json").read_text())
    if protocol["design_id"] != _frozen_id(protocol):
        raise ValueError("The protocol checksum differs from the frozen design")
    for filename, signature in protocol["tables_sha256"].items():
        if digest(output_dir / filename) != signature:
            raise ValueError(f"{filename} differs from the frozen design")
    return pd.read_csv(output_dir / "cases.csv", dtype={"case_id": str, "block": str}), protocol


def prepare_design(data_dir, output_dir, pilot_split=PILOT_SPLIT, cases_per_cohort=300, subset_per_block=1, seed=SEED,
                   *, reference_dir=None, reference_grid=None, max_subset_blocks_per_cohort=None):
    """Create matching, doses, subset and audit tables without accessing any forecast scores."""
    if cases_per_cohort < 0 or subset_per_block < 0 or (max_subset_blocks_per_cohort is not None
                                                     and max_subset_blocks_per_cohort < 1):
        raise ValueError("Case and subset counts must be nonnegative and a subset block cap must be positive")
    data_dir, output_dir, pilot_split = Path(data_dir), Path(output_dir), Path(pilot_split)
    reference_dir = Path(reference_dir) if reference_dir is not None else data_dir.parent / REFERENCE_DIR.name
    reference_grid = Path(reference_grid) if reference_grid is not None else data_dir.parent / "austria_5km"
    settings = {"seed": seed, "cases_per_cohort": cases_per_cohort, "subset_per_block": subset_per_block,
                "max_subset_blocks_per_cohort": max_subset_blocks_per_cohort}
    if (output_dir / "design.json").exists():
        cases, protocol = read_design(output_dir)
        if protocol["settings"] != settings:
            raise ValueError("Design already frozen with different settings. Use a new output directory.")
        return cases, protocol

    weather = load_weather(data_dir)
    pilot = pilot_cases(pilot_split)
    if not np.all(pilot.origin.to_numpy() == weather.times[pilot.o.to_numpy()].to_numpy()):
        raise ValueError("Root-cause pilot origins do not line up with the INCA cache")
    rule = _matching_rule(weather, pilot)
    pilot = _check_cases(weather, _add_calendar_fields(weather, pilot), rule)
    pilot = pilot.assign(nearest_pilot_hours=0, overlap_hours=0, full_history_embargo=False,
                         eligible_pilot_gap=True, selected=True, passage=np.where(pilot.cohort.eq("pre_front"),
                                                                                 pilot.o + 6, -1))
    pilot["eligible"] = pilot.eligible_target & pilot.eligible_end_slots & pilot.eligible_match
    rng = np.random.default_rng(seed)
    if cases_per_cohort:
        existing_cases = set(pd.read_csv(pilot_split, usecols=["case_id"]).case_id)
        selected, candidates, front_audit = _evaluation_candidates(
            weather, pilot, rule, cases_per_cohort, rng, existing_cases=existing_cases
        )
    else:
        selected, candidates = pilot.iloc[:0], pilot.iloc[:0]
        front_audit = []
    reference, reference_map, error_metadata, reference_paths = _reference_rows(reference_grid, reference_dir, pilot)
    cases, sweep_doses = _add_draws(pd.concat([pilot, selected], ignore_index=True), reference, seed, error_metadata)
    cases = _add_subsets(cases, subset_per_block, max_subset_blocks_per_cohort, seed)
    pairs = _pair_details(weather, cases)
    dose_fields = [field for field in cases if "dose" in field or field.startswith("draw_percentile_")]
    audit_fields = ["filter", "time", "station", "substation", "point_id", "tl_flag", "tl_cache", "T2M",
                    "difference_c", "offset_station_c", "offset_season_c", "offset_solar_hour_c", "residual_c"]
    tables = {
        "cases.csv": cases, "pairs.csv": pairs, "draws.csv": cases[["case_id", "split", "cohort", *dose_fields]],
        "balance.csv": _balance(pairs), "eligibility.csv": _eligibility_table(pilot, candidates),
        "front_audit.csv": pd.DataFrame(front_audit, columns=["block", "local_passages", "eligibility"]),
        "station_grid_matches.csv": reference_map, "reference_residuals.csv": reference[audit_fields],
    }
    error_metadata["inputs_sha256"] = {str(path.relative_to(ROOT) if path.is_relative_to(ROOT) else path): digest(path)
                                      for path in reference_paths}
    protocol = {
        "schema_version": 1, "checkpoint_revision": REVISION, "settings": settings,
        "weather": {"first_hour": weather.times[0].isoformat(), "last_hour": weather.times[-1].isoformat(),
                    "points": len(weather.point_ids), "hours": len(weather.times), "labeled_fronts": len(weather.peaks),
                    "source": "GeoSphere Austria INCA-v1 hourly temperature, at 378 sampled 15 km grid points",
                    "inputs_sha256": {name: digest(data_dir / name) for name in [
                        "grid_long.parquet", "points_with_labels.csv", "events.parquet", "fronts.csv"
                    ]}},
        "pilot_split_sha256": digest(pilot_split), "case_counts": _summarize_cases(cases), "matching": rule,
        "calibration": error_metadata, "context_hours": CONTEXT, "horizon_hours": HORIZON,
        "primary_leads": list(range(1, PRIMARY_HOURS + 1)), "sweep_magnitudes_c": sweep_doses,
        "sweep_magnitude_quantiles": [.5, .9], "embedding_subset": "Same frozen block-balanced cases as the slot sweep",
        "draw_policy": "One independent uniform empirical percentile in each quartile per case, shared by both position "
                       "pairs and signs. The empirical distribution includes exact-zero residuals. "
                       "Tighter-filter sensitivity uses the same percentile draws.",
        "data_split": "All ten UTC weeks containing a pilot origin are reserved for development. Ordinary verification "
                      "is within UTC weeks and strictly outside ±36 h of any national peak. A front is represented by "
                      "starts six hours before local passage; whole systems are excluded when they touch development "
                      "weeks or a pilot 64-hour verification window. Primary targets are raw and complete. All selected "
                      "evaluation origins are at least 64 h from any pilot origin. Within each block, prefer starts "
                      "at least 672 h from all pilot origins, then balance UTC hours before repeating them.",
        "history_policy": "Raw 672 hours with native masking and padding; no interpolated historical values.",
        "resampling": {"primary": "calendar week for ordinary weather, labeled system for pre-front weather",
                       "alternative": "28-day UTC blocks from 1970-01-05; anchor intact front systems by peak. Ordinary "
                                      "UTC weeks fit inside the Monday-aligned 28-day blocks.",
                       "primary_different_block_verification_overlap_hours": 0,
                       "max_pilot_evaluation_verification_hours": HORIZON, "bootstrap_seed": seed + 2},
        "practical_bands": {"MAE": .01, "pinball": .01, "calibration_probability": .01,
                            "loss_scale": "original development loss pooled across cohorts with equal block weights"},
        "figure_selections": {"timeline": "select each cohort's case closest to its median paired pinball loss "
                                          "contrast, break ties by case_id, and display pair 1, stratum 2, positive sign",
                              "descriptive_leads": list(range(1, HORIZON + 1)),
                              "output_patch_transition": [32, 33]},
        "tables_sha256": {name: _write_table(output_dir, name, frame) for name, frame in tables.items()},
    }
    protocol["design_id"] = _frozen_id(protocol)
    write_json(output_dir / "design.json", protocol)
    return read_design(output_dir)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["fetch-reference"])
    parser.add_argument("--reference-dir", type=Path, default=REFERENCE_DIR)
    parser.add_argument("--pilot-split", type=Path, default=PILOT_SPLIT)
    options = parser.parse_args()
    fetch_reference(options.reference_dir, options.pilot_split)
