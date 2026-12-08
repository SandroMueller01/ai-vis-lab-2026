"""Measure the local clock, observed advance and pulse size for the Vienna fronts."""

import argparse
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd

from phase2_pair2.covariate_front.covariate_front_vienna import TARGET, bearing_geometry
from phase2_pair2.covariate_front.covariate_front_weather import trailing_change
from phase2_pair2.covariate_front.trace.covariate_front_trace_run import ROOT

from .covariate_front_upwind import OUT
from .covariate_front_upwind_selection import DESTINATION, METHODS, fit_plane, observed_network, select

HOUR = pd.Timedelta(hours=1)


def temperatures(grid, cases, sites):
    points = pd.read_csv(grid / "points_with_labels.csv").set_index("point_id")
    geom = bearing_geometry(points, TARGET)
    xy = points[["x", "y"]] - points.loc[TARGET, ["x", "y"]]
    lattice = xy.mod(15_000).eq(0).all(axis=1)
    reduced = geom.index[lattice & geom.distance.le(240)]
    nodes = pd.Index([TARGET, *sorted(set(reduced).union(sites.point_id) - {TARGET})])
    filters = [[("time", ">=", origin - 90*HOUR), ("time", "<", origin + 35*HOUR),
                ("point_id", "in", nodes.tolist())] for origin in cases.first_forecast_hour]
    selected = pd.read_parquet(grid / "grid_long.parquet", columns=["time", "point_id", "T2M"], filters=filters)
    return points.loc[nodes], geom.loc[nodes], selected.pivot(index="time", columns="point_id", values="T2M")


def strongest(temp, axis, clock, window=(-12, 12)):
    dst = trailing_change(temp)
    mask = (axis >= clock + window[0]) & (axis <= clock + window[1]) & np.isfinite(dst)
    if not mask.any():
        return np.nan, np.nan
    offsets, changes = axis[mask], dst[mask]
    i = changes.argmin()
    return int(offsets[i]), float(-changes[i])


def published(cases, sites, temperatures):
    output = []
    for case in cases.itertuples(index=False):
        actual = case.local_arrival + HOUR
        first = case.first_forecast_hour
        subset = sites[sites["rank"].eq(case.rank)].sort_values("distance_km")
        window = pd.date_range(first - 90*HOUR, first + 34*HOUR, freq="h")
        values = temperatures.reindex(index=window)
        t = np.arange(-90, 35)
        local_h = int((actual-first) / HOUR)
        local_drop_at, local_drop = strongest(values[TARGET].to_numpy(), t, local_h)
        for site in subset.itertuples(index=False):
            confirmed = site.arrival + HOUR
            lead = (actual - confirmed) / HOUR
            h = (confirmed - first)/HOUR
            v = values[site.point_id].to_numpy()
            peak_h, peak_drop = strongest(v, t, local_h)
            drop = v[int(h)+87] - v[int(h)+90] if pd.notna(h) else np.nan
            timing_of_drop = local_drop_at - peak_h
            output.append({
                "rank": case.rank, "role": site.role, "point_id": site.point_id, "dist_km": site.distance_km,
                "same_day_anomaly_gap_h": lead, "cue_confirm_h": h,
                "local_confirm_h": local_h, "confirmed_at_issue": pd.notna(h) and h < 0,
                "local_absent_at_issue": local_h >= 0, "observed_3h_fall_c": drop,
                "steepest_drop_gap_h": timing_of_drop, "steepest_3h_fall_c": peak_drop,
                "local_steepest_3h_fall_c": local_drop,
            })
    return pd.DataFrame(output)


def plane_results(cases, points, geom, temp, published_rows, *, in_window=False):
    results = []
    for case in cases.itertuples(index=False):
        origin = case.first_forecast_hour
        axis = pd.date_range(origin - 90*HOUR, origin - HOUR, freq="h")
        raw = temp.reindex(index=axis, columns=points.index).to_numpy(np.float32)
        change = trailing_change(raw)
        anomaly = change.copy()
        anomaly[24:] -= change[:-24]
        anomaly[:24] = np.nan
        scope = SimpleNamespace(temperature=raw, anomaly=anomaly, change=change,
                                distance=geom.distance.to_numpy()[None], bearing=geom.bearing.to_numpy()[None])
        visible = published_rows[published_rows["rank"].eq(case.rank) &
                                 published_rows.role.eq("Issuance-time upwind") & published_rows.confirmed_at_issue &
                                 published_rows.observed_3h_fall_c.ge(2)].sort_values(["cue_confirm_h", "point_id"])
        earliest = visible.iloc[0] if not visible.empty else None
        row = SimpleNamespace(col=0, o=90, wind_from=case.wind_from_at_issuance_deg,
                              cue_arrival=earliest.cue_confirm_h if earliest is not None else np.nan,
                              selected_up=points.index.get_loc(earliest.point_id) if earliest is not None else 0,
                              up=" ".join(map(str, points.index.get_indexer(published_rows[
                                  published_rows["rank"].eq(case.rank) &
                                  published_rows.role.eq("Issuance-time upwind")
                              ].point_id))))
        network = observed_network(scope, row)
        anchor, support, speed = fit_plane(network, in_window=in_window)
        onset = int((case.local_arrival + HOUR - origin) / HOUR)
        for method in METHODS:
            chosen = select(scope, row, network, anchor, speed, method) if onset >= 0 else None
            node, offset, _ = chosen if chosen is not None else (None, None, None)
            results.append({"rank": case.rank, "method": method, "local_confirm_h": onset,
                            "raw_clock_h": anchor, "network_stations": support, "issued": chosen is not None,
                            "source_point_id": points.index[node] if node is not None else None,
                            "source_confirm_h": offset, "clock_error_h": anchor-onset if chosen is not None else None,
                            "source_gap_h": onset-offset if chosen is not None else None})
    return pd.DataFrame(results)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--grid", type=Path, default=ROOT / "data/austria_5km")
    parser.add_argument("--out", type=Path, default=DESTINATION)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    source = OUT.parent / "vienna"
    cases = pd.read_csv(source / "cases.csv", parse_dates=["first_forecast_hour", "local_arrival"])
    sites = pd.read_csv(source / "sites.csv", parse_dates=["arrival"])
    points, geom, raw = temperatures(args.grid, cases, sites)
    measured = published(cases, sites, raw)
    measured.to_csv(args.out / "vienna_arrivals.csv", index=False)
    clock = plane_results(cases, points, geom, raw, measured)
    clock.to_csv(args.out / "vienna_clocks.csv", index=False)
    window_clock = plane_results(cases, points, geom, raw, measured, in_window=True)
    window_clock.to_csv(args.out / "vienna_window_clocks.csv", index=False)


if __name__ == "__main__":
    main()
