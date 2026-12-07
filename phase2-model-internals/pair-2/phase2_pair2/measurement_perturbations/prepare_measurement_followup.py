#!/usr/bin/env python3
"""Acquire and freeze a historical TiRex-2 evaluation without model forecasts."""

import argparse
import platform
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from phase2_pair2.pilot.pilot_cases import CONTEXT, ROOT
from phase2_pair2.pilot.run_phase2_pilot import DEFAULT_DATA, atomic, write_json
from phase2_pair2.source_provenance import source_digest

from .measurement_perturbation_design import (
    HORIZON,
    PRIMARY_HOURS,
    _add_calendar_fields,
    _add_draws,
    _check_cases,
    _ordinary_candidates,
    _verify_primary_blocks,
    digest,
    load_weather,
    read_design,
)
from .run_measurement_perturbations import DEFAULT_OUT, read_json

BUILDER = ROOT / "data_acquisition" / "austria_5km"
sys.path.insert(0, str(BUILDER))
from build_dataset_austria import API, CSV_LIMIT, INCA, GeoSphereClient, assign_points

START = pd.Timestamp("2023-09-01", tz="UTC")
STOP = pd.Timestamp("2025-09-01", tz="UTC")
FIELDS = ("T2M", "P0", "RR")
SEED = 438671
DEFAULT_FOLLOWUP = DEFAULT_OUT.parent / "tirex2-measurement-followup"
EVENT_BUILDER = ROOT / "data_acquisition" / "events" / "build_events.py"


def point_batches(points, hours):
    count = CSV_LIMIT // (len(FIELDS) * hours)
    return [points.iloc[i : i + count] for i in range(0, len(points), count)]


def acquire(out, point_manifest):
    points = pd.read_csv(point_manifest).sort_values("point_id")
    times = pd.date_range(START, STOP, freq="h", inclusive="left")
    client = GeoSphereClient()
    filenames = []
    raw = out / "raw"
    raw.mkdir(parents=True, exist_ok=True)
    batches = point_batches(points, len(times))
    for i, batch in enumerate(batches, 1):
        first, last = batch.point_id.iloc[[0, -1]]
        path = raw / f"inca_pts_{first:04d}_{last:04d}.csv"
        filenames.append(path)
        if path.exists():
            continue
        print(f"Downloading batch {i}/{len(batches)} ({len(batch)} points)", flush=True)
        response = client.get(f"{API}/timeseries/historical/{INCA}", {
            "parameters": ",".join(FIELDS),
            "lat_lon": [f"{p.lat},{p.lon}" for p in batch.itertuples(index=False)],
            "start": START.strftime("%Y-%m-%dT%H:%M:%SZ"),
            "end": times[-1].strftime("%Y-%m-%dT%H:%M:%SZ"),
            "output_format": "csv",
        })
        atomic(path, lambda handle, content=response.content: handle.write(content))

    grid = out / "grid_long.parquet"
    schema = pa.schema([
        ("point_id", pa.int64()), ("time", pa.timestamp("us", tz="UTC")),
        ("lat", pa.float32()), ("lon", pa.float32()),
        *[(name, pa.float32()) for name in FIELDS],
    ])
    with pq.ParquetWriter(grid.with_suffix(".tmp"), schema, compression="zstd") as writer:
        for path, batch in zip(filenames, batches, strict=True):
            assigned = assign_points(pd.read_csv(path), batch).merge(
                batch[["point_id", "lat", "lon"]], on="point_id", validate="m:1"
            ).sort_values(["point_id", "time"])
            if (
                assigned.duplicated(["point_id", "time"]).any()
                or not np.array_equal(assigned.point_id, np.repeat(batch.point_id, len(times)))
                or not np.array_equal(assigned.time.array.as_unit("us").asi8,
                                      np.tile(times.as_unit("us").asi8, len(batch)))
                or (assigned.inca_lat - assigned.lat).abs().max() > 0.0001
                or (assigned.inca_lon - assigned.lon).abs().max() > 0.0001
            ):
                raise ValueError(f"{path} does not match the requested points and hours")
            writer.write_table(pa.Table.from_pandas(
                assigned[schema.names], schema=schema, preserve_index=False,
            ))
    grid.with_suffix(".tmp").replace(grid)
    shutil.copyfile(point_manifest, out / "points_with_labels.csv")
    subprocess.run([sys.executable, str(EVENT_BUILDER), "--data", str(out)], check=True)
    write_json(out / "inputs.json", {
        "endpoint": f"{API}/timeseries/historical/{INCA}",
        "fields": list(FIELDS),
        "first_hour_utc": START.isoformat(),
        "stop_hour_exclusive_utc": STOP.isoformat(),
        "source_points_sha256": digest(point_manifest),
        "points": len(points),
        "hours_per_point": len(times),
        "prep_environment": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "pyarrow": pa.__version__,
        },
        "raw_csv_sha256": {p.name: digest(p) for p in filenames},
    })


def select_cohort(candidates, weather, rule, rng):
    if candidates.empty:
        raise ValueError("No starts are available for this cohort")
    candidates = _add_calendar_fields(weather, candidates)
    checked = pd.concat([
        _check_cases(weather, candidates.iloc[i : i + 8192], rule)
        for i in range(0, len(candidates), 8192)
    ])
    usable = checked[
        checked.eligible_end_slots & checked.eligible_full_patch
        & checked.eligible_match & checked.eligible_target
    ]
    selected = []
    audit = []
    # Process weeks or systems chronologically. Randomize candidates within a
    # block, then select the first with a disjoint first-day verification window.
    for block, whole in checked.groupby("block", sort=True):
        pool = usable.loc[usable.block.eq(block)]
        eligible_count = len(pool)
        if selected:
            previous_origins = [row.o.iloc[0] for row in selected]
            disjoint = (np.abs(pool.o.to_numpy()[:, None] - previous_origins) >= PRIMARY_HOURS).all(axis=1)
            pool = pool.loc[disjoint]
        if len(pool):
            selected.append(pool.iloc[[rng.integers(len(pool))]])
        audit.append({
            "cohort": whole.cohort.iloc[0],
            "block": block,
            "candidates": len(whole),
            "eligible_before_overlap": eligible_count,
            "eligible_after_overlap": len(pool),
            "selected": int(bool(len(pool))),
        })
    if not selected:
        raise ValueError(f"No eligible {candidates.cohort.iloc[0]} cases")
    return pd.concat(selected), pd.DataFrame(audit)


def freeze(out, previous):
    _, original_design = read_design(previous)
    protocol = read_json(previous / "protocol.json")
    engineering = read_json(previous / "engineering.json")
    if digest(previous / "cases.csv") != protocol["design_sha256"]:
        raise ValueError("The previous evaluation protocol does not identify the frozen cases")
    expected_points = original_design["weather"]["inputs_sha256"]["points_with_labels.csv"]
    if digest(out / "points_with_labels.csv") != expected_points:
        raise ValueError("The follow-up requires the same grid-point manifest as the previous evaluation")
    weather = load_weather(out)
    earliest_previous = pd.Timestamp(original_design["weather"]["first_hour"])
    if (
        not weather.times.equals(pd.date_range(START, STOP, freq="h", inclusive="left"))
        or earliest_previous - weather.times[-1] < pd.Timedelta(hours=CONTEXT)
    ):
        raise ValueError("Held-out weather must cover the prescribed dates with a full history gap")

    rng = np.random.default_rng(SEED)
    ordinary = _ordinary_candidates(weather, [], rng)
    front = weather.local.rename(columns={"event": "block"}).assign(cohort="pre_front")
    front["o"] = front.passage - 6
    front = front[front.o.between(CONTEXT, len(weather.times) - HORIZON)]
    rule = original_design["matching"]
    ordinary, ordinary_audit = select_cohort(ordinary, weather, rule, rng)
    front, front_audit = select_cohort(front, weather, rule, rng)
    cases = pd.concat([ordinary, front], ignore_index=True)
    _verify_primary_blocks(cases)
    cases["case_id"] = cases.point_id.astype(str) + "_" + cases.origin.dt.strftime("%Y%m%dT%H")
    cases["split"] = "heldout"
    reference = pd.read_csv(previous / "reference_residuals.csv", float_precision="round_trip")
    calibration = original_design["calibration"].copy()
    cases, _ = _add_draws(cases, reference, original_design["settings"]["seed"], calibration)
    audit = pd.concat([ordinary_audit, front_audit], ignore_index=True)
    for table, filename in ((cases, "cases.csv"), (audit, "eligibility.csv")):
        atomic(out / filename, lambda handle, t=table: handle.write(t.to_csv(index=False).encode()))

    write_json(out / "freeze.json", {
        "freeze_schema": 1,
        "acquisition_sha256": digest(out / "inputs.json"),
        "weather_sha256": {p: digest(out / p) for p in (
            "grid_long.parquet", "points_with_labels.csv", "events.parquet", "fronts.csv",
        )},
        "event_builder_sha256": digest(EVENT_BUILDER),
        "acquisition_builder_sha256": digest(BUILDER / "build_dataset_austria.py"),
        "matching_and_dose_code_sha256": source_digest("measurement_perturbation_design.py"),
        "followup_code_sha256": source_digest(Path(__file__).name),
        "original_design_id": original_design["design_id"],
        "original_protocol_sha256": digest(previous / "protocol.json"),
        "reference_residuals_sha256": digest(previous / "reference_residuals.csv"),
        "checkpoint_revision": original_design["checkpoint_revision"],
        "inference_settings": engineering["settings"],
        "input_hour_gap": int((earliest_previous - weather.times[-1]) / pd.Timedelta(hours=1)),
        "context_hours": CONTEXT,
        "forecast_horizon_hours": HORIZON,
        "primary_leads": list(range(1, PRIMARY_HOURS + 1)),
        "quantiles": protocol["quantiles"],
        "contrasts": ["q50 movement", "MAE", "pinball", "calibration"],
        "strata_and_signs": "Four primary-filter empirical quartile draws, crossed with both signs and positions.",
        "bootstrap_blocks": "UTC week for ordinary weather and system peak for pre-front weather.",
        "bootstrap_seed": protocol["bootstrap_seed"],
        "bootstrap_replicates": protocol["n_bootstrap"],
        "practical_margins": protocol["bands"],
        "selection_seed": SEED,
        "selection": "One eligible case per chronological week/system, sampled uniformly among options "
                     "whose 24 lead verification windows do not overlap an earlier selection in the cohort. "
                     "Require a complete age-1 patch, matched controls and all first-day targets.",
        "ordinary_pool": "Sample 12 sites per origin outside development data and 36 hours either side "
                         "of national front peaks, keeping all 24 targets in one UTC calendar week.",
        "front_pool": "Use starts six hours before each site's onset in the national front window.",
        "labeled_front_systems": len(weather.peaks),
        "cases_by_cohort": cases.groupby("cohort").size().to_dict(),
        "case_manifest_sha256": digest(out / "cases.csv"),
        "eligibility_sha256": digest(out / "eligibility.csv"),
    })
    print(cases.groupby("cohort").size().to_string(), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("acquire", "freeze"))
    parser.add_argument("--out", type=Path, default=DEFAULT_FOLLOWUP)
    parser.add_argument("--point-manifest", type=Path, default=DEFAULT_DATA / "points_with_labels.csv")
    parser.add_argument("--previous", type=Path, default=DEFAULT_OUT)
    args = parser.parse_args()
    if (args.out / "freeze.json").exists():
        raise ValueError("The evaluation is already frozen. Use a separate output directory.")
    if args.stage == "acquire":
        acquire(args.out, args.point_manifest)
    else:
        freeze(args.out, args.previous)


if __name__ == "__main__":
    main()
