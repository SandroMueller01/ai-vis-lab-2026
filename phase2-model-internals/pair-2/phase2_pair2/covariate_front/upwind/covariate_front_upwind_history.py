"""Supply observed issuance wind for the disjoint 2023–25 INCA archive."""

import argparse
import json
from hashlib import file_digest
from io import BytesIO
from pathlib import Path

import pandas as pd

from phase2_pair2.paths import EXPERIMENTS, ROOT

HISTORY = ROOT / "data/tirex2-measurement-followup"
WIND = ROOT / "data/tirex2-upwind-confirmation"
PROVENANCE = EXPERIMENTS / "covariate_front/upwind/historical_inputs.json"


def provenance(data, out, record):
    def checksum(path):
        with path.open("rb") as stream:
            return file_digest(stream, "sha256").hexdigest()

    record.parent.mkdir(parents=True, exist_ok=True)
    record.write_text(json.dumps({
        "wind_source": "https://dataset.api.hub.geosphere.at/v1/timeseries/historical/inca-v1-1h-1km",
        "wind_columns": ["UU", "VV"],
        "wind_coverage_utc": ["2023-09-01T00:00:00Z", "2025-08-31T23:00:00Z"],
        "weather_directory": str(data.relative_to(ROOT)) if data.is_relative_to(ROOT) else str(data),
        "weather_sha256": {name: checksum(data / name) for name in (
            "grid_long.parquet", "points_with_labels.csv", "events.parquet", "fronts.csv", "inputs.json",
        )},
        "wind_shard_sha256": {path.name: checksum(path) for path in sorted(out.glob("wind_*.parquet"))},
    }, indent=2) + "\n")


def acquire(data, out):
    from phase2_pair2.measurement_perturbations.prepare_measurement_followup import (
        API,
        INCA,
        GeoSphereClient,
        assign_points,
    )

    points = pd.read_csv(data / "points_with_labels.csv").sort_values("point_id")
    client = GeoSphereClient(retries=4)
    out.mkdir(parents=True, exist_ok=True)
    for start in pd.date_range("2023-09-01", "2025-09-01", freq="2MS", inclusive="left", tz="UTC"):
        stop = start + pd.DateOffset(months=2) - pd.Timedelta(hours=1)
        for i in range(0, len(points), 80):
            subset = points.iloc[i:i+80]
            path = out / f"wind_{start:%Y%m}_{i:03d}.parquet"
            if path.exists():
                continue
            print(f"GeoSphere UU and VV {start:%Y-%m}, points {i+1}–{i+len(subset)}", flush=True)
            response = client.get(f"{API}/timeseries/historical/{INCA}", {
                "parameters": "UU,VV",
                "lat_lon": [f"{p.lat},{p.lon}" for p in subset.itertuples(index=False)],
                "start": start.strftime("%Y-%m-%dT%H:%M:%SZ"),
                "end": stop.strftime("%Y-%m-%dT%H:%M:%SZ"),
                "output_format": "csv",
            })
            frame = pd.read_csv(BytesIO(response.content)).rename(columns={"UU [m s-1]": "UU", "VV [m s-1]": "VV"})
            frame["time"] = pd.to_datetime(frame.time, utc=True)
            frame = assign_points(frame, subset)[["point_id", "time", "UU", "VV"]]
            expected = (int((stop - start) / pd.Timedelta(hours=1)) + 1) * len(subset)
            if frame.duplicated(["point_id", "time"]).any() or len(frame) != expected:
                raise ValueError(f"{path.name} has {len(frame)} rows, expected {expected}")
            temp = path.with_suffix(".tmp")
            frame.to_parquet(temp, index=False)
            temp.replace(path)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=HISTORY)
    parser.add_argument("--out", type=Path, default=WIND)
    parser.add_argument("--record", type=Path, default=PROVENANCE)
    args = parser.parse_args()
    acquire(args.data, args.out)
    provenance(args.data, args.out, args.record)
