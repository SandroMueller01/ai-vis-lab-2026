"""Compare thermal, pressure and wind predictors on calendar-disjoint archives."""

import argparse
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

from phase2_pair2.covariate_front.covariate_front_weather import cluster_stats, ridge_predictions

from .covariate_front_upwind_route import FOLLOWUP

DESTINATION = FOLLOWUP / "recent_network"
FEATURE_SETS = ("local", "thermal", "thermal_P0", "thermal_local_P0", "thermal_upwind_P0",
                "thermal_wind", "thermal_P0_wind")
LOCAL_FEATURES = ("local_hour_sin", "local_hour_cos", "local_local_3h", "local_local_6h",
                  "local_local_24h", "local_local_anomaly")
REGULARIZATION = 0.08
EMBARGO_HOURS = 96


def median(values):
    valid = np.isfinite(values)
    return float(np.median(np.asarray(values)[valid])) if valid.any() else np.nan


def features(spatial, row, network, plane):
    j, c = row.o, row.col
    temps, nodes = spatial.temp, network.nodes
    t = pd.Timestamp(row.issue)
    angle = 2*np.pi*t.hour/24
    local = dict(zip(("hour_sin", "hour_cos", "local_3h", "local_6h", "local_24h", "local_anomaly"),
                     (np.sin(angle), np.cos(angle), temps[j-1,c]-temps[j-4,c], temps[j-1,c]-temps[j-7,c],
                      temps[j-1,c]-temps[j-25,c], spatial.anomaly[j-1,c]), strict=True))
    hit_rows, hit_cols = np.where(network.hits[-6:] & network.covered)
    latest = int(hit_rows.max()) - 6 if len(hit_rows) else np.nan
    strength = -network.slopes[-6:][network.hits[-6:] & network.covered]
    anchor, count, speed, support = plane
    thermal = {"clock": anchor, "network_count": count, "front_speed": speed, "support": support,
               "recent_nodes": len(np.unique(hit_cols)), "latest_hit": latest, "multi_fall": median(strength)}
    raw = spatial.weather.raw
    p = raw["P0"]
    pressure = {f"P0_change_{h}h": float(p[j-1,c] - p[j-h-1,c]) for h in (3, 6, 12)}
    delta_p = p[j-1, nodes] - p[j-4, nodes]
    pressure["P0_upwind_3h"] = median(delta_p)
    pressure["P0_upwind_minus_local"] = pressure["P0_upwind_3h"] - pressure["P0_change_3h"]
    valid = np.isfinite(delta_p)
    pressure["P0_rising_fraction"] = float(np.mean(delta_p[valid] > 0.3)) if valid.any() else np.nan
    history = np.stack([raw[field][j-6:j, c] for field in ("UU", "VV")])
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", "Mean of empty slice", RuntimeWarning)
        previous, current = (np.nanmean(history[:, start:start+3], axis=1) for start in (0, 3))
    scale = np.linalg.norm(current) * np.linalg.norm(previous)
    dot = (current @ previous) / scale if scale > .25 else np.nan
    change = np.degrees(np.arccos(np.clip(dot, -1, 1)))
    axis = current / np.linalg.norm(current) if np.linalg.norm(current) > .5 else np.full(2, np.nan)
    projection = np.column_stack([raw[field][j-1, nodes] for field in ("UU", "VV")]) @ axis
    wind = {"speed": float(np.linalg.norm(current)), "wind_turn": float(change),
            "wind_speed_change": float(np.linalg.norm(current)-np.linalg.norm(previous)),
            "upwind_flow": median(projection), "wind_east": float(current[0]), "wind_north": float(current[1])}
    return {f"{group}_{key}": val for group, values in
            (("local", local), ("thermal", thermal), ("P0", pressure), ("wind", wind)) for key,val in values.items()}


def prefix_set(arm):
    values = ["local"]
    if arm != "local":
        values.append("thermal")
    if arm == "thermal_local_P0":
        return "local_", "thermal_", "P0_P0_change_"
    if arm == "thermal_upwind_P0":
        return "local_", "thermal_", "P0_P0_upwind_3h", "P0_P0_rising_fraction"
    if "_P0" in arm:
        values.append("P0")
    if "_wind" in arm:
        values.append("wind")
    return tuple(value + "_" for value in values)


def predictions(data):
    original = data.archive.eq("2023–25").to_numpy()
    evaluation = ~original
    emerged = data.kind.eq("front").to_numpy()
    assigned = data.local_clock_h.to_numpy()
    dates = pd.to_datetime(data.issue, utc=True, format="mixed")
    calendar = ((dates - pd.Timestamp("2022-01-03", tz="UTC")).dt.days // 84).to_numpy()
    times = dates.array.as_unit("s").asi8
    output = []
    metrics = []
    out = data.loc[evaluation, ["archive", "case_id", "system", "kind", "lead_group", "local_clock_h"]].assign(
        calendar_block=((dates[evaluation] - pd.Timestamp("2022-01-03", tz="UTC")).dt.days // 42
                        ).to_numpy()
    )
    for arm in FEATURE_SETS:
        global_prefixes = tuple(prefix for prefix in prefix_set(arm) if prefix != "local_")
        cols = [*LOCAL_FEATURES, *(c for c in data if c.startswith(global_prefixes))]
        x = data[cols].to_numpy(dtype=float)
        # Calibrate the event threshold on calendar blocks held out of training.
        oof = np.full(len(data), np.nan)
        for group in np.unique(calendar[original]):
            held = original & (calendar == group)
            near = ((times >= times[held].min() - EMBARGO_HOURS*3600)
                    & (times <= times[held].max() + EMBARGO_HOURS*3600))
            fit = original & ~held & ~near
            if len(np.unique(emerged[fit])) == 2:
                oof[held] = ridge_predictions(x, emerged, fit, held, classification=True, l2=REGULARIZATION)
        clean = oof[original & ~emerged & np.isfinite(oof)]
        threshold = np.quantile(clean, .95, method="higher")
        event = ridge_predictions(x, emerged, original, evaluation, classification=True, l2=REGULARIZATION)
        clock = ridge_predictions(x, assigned, original & emerged, evaluation,
                                  classification=False, l2=REGULARIZATION).clip(0, 17)
        posed = out.assign(arm=arm, p_front=event, threshold=threshold, alert=event > threshold, clock=clock)
        output.append(posed)
        for (archive, lead), test in posed.groupby(["archive", "lead_group"]):
            yes = test.kind.eq("front")
            timely = yes & test.alert & (test.clock-test.local_clock_h).abs().le(3)
            a, b = int(yes.sum()), int((~yes).sum())
            area = (test.p_front.rank()[yes].sum() - a * (a + 1) / 2) / (a * b) if a and b else np.nan
            metrics.append({"archive": archive, "lead_group": lead, "arm": arm, "fronts": int(yes.sum()),
                            "nonfronts": int((~yes).sum()), "front_alerts": int(test.loc[yes, "alert"].sum()),
                            "false_alerts": int(test.loc[~yes, "alert"].sum()), "timely": int(timely.sum()),
                            "brier": np.mean((test.p_front - yes)**2), "auc": area,
                            "arrival_mae_h": (test.loc[yes, "clock"]-test.loc[yes, "local_clock_h"]).abs().mean()})
    return pd.concat(output, ignore_index=True), pd.DataFrame(metrics)


def intervals(pred):
    rows = []
    for (archive, lead), d in pred.groupby(["archive", "lead_group"]):
        scores = d.assign(brier=(d.p_front - d.kind.eq("front"))**2,
                          onset_err=(d.clock-d.local_clock_h).abs().where(d.kind.eq("front")))
        for measure in ("brier", "onset_err"):
            block = "calendar_block" if measure == "brier" and archive != "Vienna" else "system"
            paired = scores.pivot(index=[block, "case_id"], columns="arm", values=measure)
            for arm in FEATURE_SETS:
                for reference in ("local", "thermal"):
                    rows.append({"archive": archive, "lead_group": lead, "arm": arm, "reference": reference,
                                 "measure": measure,
                                 **cluster_stats(paired[arm] - paired[reference], paired.index.get_level_values(block))})
    return pd.DataFrame(rows)


def weather_gate(pred, clocks):
    rows = []
    gate = pred.loc[pred.arm.isin(["thermal", "thermal_P0", "thermal_wind", "thermal_P0_wind"]),
                    ["archive", "case_id", "arm", "alert"]]
    tests = clocks.merge(gate, on=["archive", "case_id"], validate="many_to_many")
    for (archive, lead, kind, method, arm), case in tests.groupby(
        ["archive", "lead_group", "kind", "method", "arm"]
    ):
        active = case.issued & case.alert
        rows.append({"archive": archive, "lead_group": lead, "kind": kind, "method": method, "gate": arm,
                     "n": len(case), "before_alerts": int(case.issued.sum()), "gated_alerts": int(active.sum()),
                     "before_timely": int(case.timely.sum()), "gated_timely": int((case.timely & active).sum()),
                     "before_false_cooling": int(case.false_cooling.sum()),
                     "gated_false_cooling": int((case.false_cooling & active).sum())})
    return pd.DataFrame(rows)


def agreement_components(clocks):
    one = clocks[clocks.method.eq("recent_single")].set_index(["archive", "case_id"])
    agreement = clocks[clocks.method.eq("agreement")].set_index(["archive", "case_id"])
    gated = one.copy()
    for column in ("issued", "timely", "false_cooling"):
        gated[column] = gated[column] & agreement.issued
    gated["method"] = "same_single_pulse_with_agreement_gate"
    subset = pd.concat([one, gated, agreement]).reset_index()
    return subset.groupby(["archive", "lead_group", "kind", "method"]).agg(
        starts=("case_id", "size"), alerts=("issued", "sum"), timely=("timely", "sum"),
        false_cooling=("false_cooling", "sum")
    ).reset_index()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=DESTINATION)
    args = parser.parse_args()
    data = pd.read_csv(args.out / "weather_inputs.csv")
    pred, estimates = predictions(data)
    pred.to_csv(args.out / "feature_predictions.csv", index=False)
    estimates.to_csv(args.out / "feature_estimates.csv", index=False)
    intervals(pred).to_csv(args.out / "feature_intervals.csv", index=False)
    clocks = pd.read_csv(args.out / "clocks.csv")
    weather_gate(pred, clocks).to_csv(args.out / "feature_gate.csv", index=False)
    agreement_components(clocks).to_csv(args.out / "agreement_components.csv", index=False)
    cols = ("P0_P0_change_3h", "P0_P0_upwind_3h", "P0_P0_rising_fraction", "wind_speed", "wind_wind_turn")
    data.groupby(["archive", "lead_group", "kind"])[list(cols)].median().reset_index().to_csv(
        args.out / "feature_signals.csv", index=False
    )


if __name__ == "__main__":
    main()
