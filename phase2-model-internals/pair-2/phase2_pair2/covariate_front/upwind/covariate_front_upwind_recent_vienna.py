"""Build short and long issue-time slices at the original 5 km Vienna node."""

from types import SimpleNamespace

import numpy as np
import pandas as pd

from phase2_pair2.covariate_front.covariate_front_vienna import TARGET, bearing_geometry
from phase2_pair2.covariate_front.covariate_front_weather import trailing_change
from phase2_pair2.covariate_front.trace.covariate_front_trace import HORIZON
from phase2_pair2.covariate_front.trace.covariate_front_trace_run import ROOT

from .covariate_front_upwind import OUT
from .covariate_front_upwind_cases import CONTEXT
from .covariate_front_upwind_recent import local_wind, score

HOUR = pd.Timedelta(hours=1)
FIELDS = ("T2M", "P0", "UU", "VV")
WEEKS = (-7, -14, 7, 14, -21, 21, -28, 28)
UPSTREAM_HISTORY = 90


def slices(nodes, grid, windows):
    filters = [[("time", ">=", left), ("time", "<", right), ("point_id", "in", nodes.tolist())]
               for left, right in windows]
    frame = pd.read_parquet(grid / "grid_long.parquet", columns=["point_id", "time", *FIELDS], filters=filters)
    return {field: frame.pivot(index="time", columns="point_id", values=field) for field in FIELDS}


def vienna_starts(grid=ROOT / "data/austria_5km"):
    points = pd.read_csv(grid / "points_with_labels.csv").set_index("point_id")
    xy = points[["x", "y"]] - points.loc[TARGET, ["x", "y"]]
    lattice = xy.mod(15_000).eq(0).all(axis=1)
    source = OUT.parent / "vienna"
    sites = pd.read_csv(source / "sites.csv")
    cases = pd.read_csv(source / "cases.csv", parse_dates=["local_arrival"])
    reduced = points.index[lattice & bearing_geometry(points, TARGET).distance.le(240)]
    nodes = pd.Index([TARGET, *sorted(set(reduced).union(sites.point_id) - {TARGET})])
    points = points.loc[nodes]
    center = cases.local_arrival + HOUR
    origins = {time + offset*24*HOUR for time in center for offset in (0, *WEEKS)}
    raw = slices(nodes, grid, [(time - 105*HOUR, time + 24*HOUR) for time in sorted(origins)])
    target = pd.read_parquet(grid / "grid_long.parquet", columns=["point_id", "time", *FIELDS],
                             filters=[("point_id", "==", TARGET)]).set_index("time").sort_index()
    dx, dy = ((points[["x", "y"]].to_numpy()[None] - points[["x", "y"]].to_numpy()[:, None]) / 1000).transpose(2, 0, 1)
    distance = np.hypot(dx, dy)
    bearing = np.degrees(np.arctan2(dx, dy)) % 360

    def window(at, h):
        origin = at - h*HOUR
        observed = pd.date_range(origin - CONTEXT*HOUR, periods=CONTEXT + HORIZON, freq="h")
        data = {}
        upstream = slice(-(UPSTREAM_HISTORY + HORIZON), None)
        for field in FIELDS:
            row = np.full((len(observed), len(points)), np.nan, dtype=np.float32)
            part = raw[field].reindex(index=observed[upstream], columns=nodes)
            row[upstream] = part.to_numpy(np.float32)
            row[:, 0] = target[field].reindex(observed).to_numpy(np.float32)
            data[field] = row / 100 if field == "P0" else row
        change = trailing_change(data["T2M"])
        anomaly = change.copy()
        anomaly[24:] -= change[:-24]
        anomaly[:24] = np.nan
        weather = SimpleNamespace(raw=data, points=points, times=observed)
        return SimpleNamespace(weather=weather, temp=data["T2M"], change=change, anomaly=anomaly,
                               distance=distance, bearing=bearing), origin

    for rank, actual in zip(cases["rank"], center, strict=True):
        controls = [actual + days*24*HOUR for days in WEEKS]
        for label, h in (("short", 3), ("long", 9)):
            for kind, at_list in (("front", [actual]), ("nonfront", controls)):
                for clock in at_list:
                    spatial, issue = window(clock, h)
                    b, speed = local_wind(spatial.weather, CONTEXT, 0)
                    future = spatial.temp[CONTEXT:, 0]
                    target_ok = np.isfinite(spatial.temp[:CONTEXT, 0]).mean() >= 0.95
                    if not target_ok or not np.isfinite(future).all() or not np.isfinite(b):
                        continue
                    anomaly = spatial.anomaly[CONTEXT - 1:, 0]
                    local_front = (anomaly[:-1] <= -2) & (anomaly[1:] <= -2) & (spatial.change[CONTEXT:, 0] <= -2)
                    if kind == "nonfront" and (abs(score(future, h)) > 1 or local_front.any()):
                        continue
                    yield spatial, SimpleNamespace(
                        col=0, o=CONTEXT, leaf=label, kind=kind, case_id=f"vienna-{rank}-{kind}-{label}",
                        system=f"Vienna-{rank}", block_id=f"Vienna-{rank}", score_onset=h, issue=issue,
                        wind_from=b, wind_speed=speed,
                    )
                    break
