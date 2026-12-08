"""Test whether TiRex-2 uses observed Vienna pressure and wind as past-only inputs."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from phase2_pair2.covariate_front.covariate_front_weather import cluster_stats, trailing_change
from phase2_pair2.covariate_front.trace.covariate_front_trace import Q50, preflight
from phase2_pair2.covariate_front.trace.covariate_front_trace_run import CHECKPOINT, series
from phase2_pair2.pilot.pilot_experiments import CHECKPOINT_SHA256, Model
from phase2_pair2.pilot.run_phase2_pilot import write_json

from .covariate_front_upwind_recent import DESTINATION, score
from .covariate_front_upwind_recent_vienna import vienna_starts
from .covariate_front_upwind_transport import replay

ARMS = ("P0", "wind", "P0_and_wind")


def compare(model, spatial, row, checks):
    j, c = row.o, row.col
    raw = spatial.weather.raw
    p0 = trailing_change(raw["P0"][:, c])
    u, v = raw["UU"][:, c], raw["VV"][:, c]
    wind = np.stack((u, v, np.hypot(u, v)))
    channels = {
        "P0": p0[None, :j], "wind": wind[:, :j], "P0_and_wind": np.vstack((p0, wind))[:, :j],
    }
    target, observed = spatial.temp[:j, c], spatial.temp[j:, c]
    native = replay(model, (target, None, None))[0][Q50]
    h = row.score_onset
    evaluate = slice(h, h + 7)
    err = lambda values: float(np.abs(values[evaluate] - observed[evaluate]).mean())
    change = lambda values: float(values[evaluate].mean())
    out = []

    for label, rows in channels.items():
        aligned, shifted = rows.copy(), rows.copy()
        shared = np.isfinite(rows[:, -24:]) & np.isfinite(rows[:, -48:-24])
        aligned[:, -24:] = np.where(shared, rows[:, -24:], np.nan)
        shifted[:, -24:] = np.where(shared, rows[:, -48:-24], np.nan)
        actual, sham = (target, aligned, None), (target, shifted, None)
        if label not in checks:
            checks[label] = preflight(model, series(actual))
        a, b = [replay(model, arm)[0][Q50] for arm in (actual, sham)]
        out.append({
            "case_id": row.case_id, "system": row.system, "lead_group": row.leaf, "kind": row.kind, "arm": label,
            "cooling_vs_shifted_c": score(a, h) - score(b, h), "cooling_vs_native_c": score(a, h) - score(native, h),
            "onset_mae_vs_shifted_c": err(a) - err(b), "onset_mae_vs_native_c": err(a) - err(native),
            "post_q50_vs_shifted_c": change(a) - change(b),
            "post_q50_vs_native_c": change(a) - change(native),
            "nonfront_false_cooling": row.kind == "nonfront" and change(a) <= change(native) - 0.20,
            **{f"{arm}_lead_{i+1}": val for arm, curve in (("aligned", a), ("shifted", b), ("native", native))
               for i, val in enumerate(curve)},
        })
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=DESTINATION)
    parser.add_argument("--checkpoint", type=Path, default=CHECKPOINT)
    parser.add_argument("--threads", type=int, default=2)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(args.threads)
    model = Model(args.checkpoint, 4)
    results, checks = [], {}
    for spatial, row in vienna_starts():
        results.extend(compare(model, spatial, row, checks))
        print(row.case_id, flush=True)
    table = pd.DataFrame(results)
    table.to_csv(args.out / "vienna_past_weather.csv", index=False)
    cols = ("cooling_vs_shifted_c", "cooling_vs_native_c", "onset_mae_vs_shifted_c",
            "onset_mae_vs_native_c", "post_q50_vs_shifted_c", "post_q50_vs_native_c")
    records = []
    for (arm, lead, kind), group in table.groupby(["arm", "lead_group", "kind"]):
        for metric in cols:
            records.append({"arm": arm, "lead_group": lead, "kind": kind, "metric": metric,
                            **cluster_stats(group[metric], group.system)})
    pd.DataFrame(records).to_csv(args.out / "vienna_past_weather_estimates.csv", index=False)
    write_json(args.out / "vienna_past_weather_settings.json",
               {"model": model.settings(), "checkpoint": CHECKPOINT_SHA256, "preflight": checks})


if __name__ == "__main__":
    main()
