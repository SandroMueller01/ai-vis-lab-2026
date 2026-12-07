"""Measure whether a supervised hourly forecast extracts useful upwind information."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from phase2_pair2.covariate_front.covariate_front_weather import Weather15, cluster_stats
from phase2_pair2.covariate_front.trace.covariate_front_trace import HORIZON, Q50
from phase2_pair2.covariate_front.trace.covariate_front_trace_run import CHECKPOINT
from phase2_pair2.pilot.pilot_experiments import CHECKPOINT_SHA256, Model
from phase2_pair2.pilot.run_phase2_pilot import write_json

from .covariate_front_upwind import OUT, grid_sample, record
from .covariate_front_upwind_cases import SpatialCases
from .covariate_front_upwind_fresh_data import FRESH
from .covariate_front_upwind_history import HISTORY, WIND
from .covariate_front_upwind_hooks import scale_state
from .covariate_front_upwind_route import FOLLOWUP
from .covariate_front_upwind_transport import cue_input, replay

AGES = np.array([1, 3, 6, 9, 12, 18, 24, 36, 48, 72])
RIDGE = 0.05


def matrices(spatial, frame):
    local, upstream, shifted, response = [], [], [], []
    for row in frame.itertuples(index=False):
        j, c = row.o, row.col
        time = spatial.weather.times[j]
        angle = np.array([time.hour / 24, time.day_of_year / 365.25]) * 2 * np.pi
        history = spatial.temp[j-AGES, c]
        observed = spatial.temp[j-1, c] if np.isfinite(spatial.temp[j-1, c]) else np.nanmedian(
            spatial.temp[j-24:j, c]
        )
        local.append(np.r_[observed, np.sin(angle), np.cos(angle), history-observed,
                           spatial.temp[j-AGES, c] - spatial.temp[j-AGES-24, c]])
        rows = [int(x) for x in row.up.split()]
        for lag, feats in ((0, upstream), (24, shifted)):
            at = j - lag - AGES
            now = spatial.temp[at[:, None], rows]
            day = spatial.temp[(at - 24)[:, None], rows]
            tendency = spatial.change[at[:, None], rows]
            feats.append(np.r_[(now - day).ravel(), tendency.ravel()])
        response.append(spatial.temp[j:j+HORIZON, c] - observed)
    return tuple(np.asarray(lst, dtype=np.float64) for lst in (local, upstream, shifted, response))


def fit(train_x, train_y, train_groups, *targets):
    w = 1 / train_groups.map(train_groups.value_counts()).to_numpy(dtype=float)
    w *= len(w) / w.sum()
    fw = w[:, None] * np.isfinite(train_x)
    loc = (np.nan_to_num(train_x) * fw).sum(axis=0) / np.maximum(fw.sum(axis=0), 1)
    scale = np.sqrt((np.nan_to_num(train_x - loc)**2 * fw).sum(axis=0) / np.maximum(fw.sum(axis=0), 1))
    scale = np.maximum(scale, 0.01)

    def design(values):
        return np.column_stack((np.ones(len(values)), np.nan_to_num((values-loc) / scale)))

    x = design(train_x)
    reg = np.diag([0, *np.full(x.shape[1] - 1, RIDGE * w.sum())])
    coeff = np.linalg.solve((x.T * w) @ x + reg, (x.T * w) @ train_y)
    return [design(v) @ coeff for v in targets]


def predicted(spatial, train_spatial, train, test):
    x, u, _, y = matrices(train_spatial, train)
    xx, uu, ss, yy = matrices(spatial, test)
    base = xx[:, :1]
    direct_local, = fit(x, y, train.system, xx)
    direct_spatial, direct_shift = fit(np.column_stack([x, u]), y, train.system,
                                       np.column_stack([xx, uu]), np.column_stack([xx, ss]))
    return {"local_ridge": direct_local + base, "spatial_ridge": direct_spatial + base,
            "shifted_ridge": direct_shift + base, "observed": yy + base}


def direct_table(test, pred):
    path = []
    for i, row in enumerate(test.itertuples(index=False)):
        for name in ("local_ridge", "spatial_ridge", "shifted_ridge"):
            forecast = pred[name][i]
            reveal = pred["observed"][i]
            onset = int(row.onset)
            valid = 6 <= onset <= HORIZON - 7
            path.append({
                "case_id": row.case_id, "cohort": row.cohort, "system": row.system, "arm": name,
                "mae_24_c": np.abs(forecast - reveal).mean(),
                "mae_onset_c": np.abs(forecast[onset:onset+7]-reveal[onset:onset+7]).mean() if valid else np.nan,
                "clock_h": 6 + np.argmin(forecast[8:20] - forecast[5:17]), "actual_onset_h": onset,
                **{f"lead_{h+1}": value for h, value in enumerate(forecast)},
            })
    return pd.DataFrame(path)


def checkpoint_rows(spatial, cases, forecasts, model):
    rows = []
    local, spatial_proxy, shifted = (forecasts[name] for name in ("local_ridge", "spatial_ridge", "shifted_ridge"))
    for i, row in enumerate(cases.itertuples(index=False)):
        print(f"Ridge proxy: {row.case_id}", flush=True)
        sample = grid_sample(spatial, row)
        native, d = replay(model, (sample.target, None, None))
        baseline = cue_input(sample.target, local[i])
        fixed, _ = scale_state(model, baseline)
        mute, _ = replay(model, baseline, fixed_state=fixed)
        rows.append(record(sample, "native", native, variant="reference", diff=d))
        for a, raw in (("aligned", spatial_proxy[i]), ("shifted", shifted[i])):
            donor, branch = replay(model, cue_input(sample.target, raw), fixed_state=fixed)
            routed = native.copy()
            routed[Q50] += donor[Q50] - mute[Q50]
            direct = native.copy()
            direct[Q50] += raw - local[i]
            rows.extend([record(sample, a, routed, variant="routed_ridge", diff=branch),
                         record(sample, a, direct, variant="direct_ridge_increment", diff=d)])
    return pd.DataFrame(rows)


def improvements(native, direct, models):
    output = []
    for scope, table in direct.items():
        wide = table.pivot(index=["case_id", "cohort", "system"], columns="arm", values=["mae_24_c", "mae_onset_c"])
        for metric in ("mae_24_c", "mae_onset_c"):
            err = wide[metric].dropna()
            for reference in ("local_ridge", "shifted_ridge"):
                output.append({"scope": scope, "contrast": f"spatial_ridge – {reference}", "metric": metric,
                               **cluster_stats(err.spatial_ridge - err[reference], err.index.get_level_values("system"))})
    for (cohort, variant), frame in models[~models.variant.eq("reference")].groupby(["cohort", "variant"]):
        true = frame[frame.arm.eq("aligned")].set_index("case_id")
        ctrl = frame[frame.arm.eq("shifted")].set_index("case_id")
        for field in ("cooling_c", "onset_mae_c", "pre_q50_c", "post_q50_c"):
            for name, reference in (("native", native), ("shifted", ctrl)):
                output.append({"scope": cohort, "contrast": f"{variant} – {name}", "metric": field,
                               **cluster_stats(true[field] - reference.loc[true.index, field], true.system)})
    return pd.DataFrame(output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=FOLLOWUP)
    parser.add_argument("--checkpoint", type=Path, default=CHECKPOINT)
    parser.add_argument("--threads", type=int, default=2)
    opts = parser.parse_args()
    torch.set_num_threads(opts.threads)
    model = Model(opts.checkpoint, 4)
    train = pd.read_csv(OUT / "historical_cohort.csv")
    test = pd.read_csv(opts.out / "fresh_cohort.csv")
    selected = pd.read_csv(opts.out / "fresh_cases.csv")
    weather = SpatialCases(Weather15(FRESH))
    archived = SpatialCases(Weather15(HISTORY, external_wind=WIND))
    holdout = predicted(weather, archived, train, test)
    designated = predicted(weather, archived, train, selected)
    full = direct_table(test, holdout)
    matched = direct_table(selected, designated)
    deployed = checkpoint_rows(weather, selected, designated, model)
    ref = deployed[deployed.variant.eq("reference")].set_index("case_id")
    totals = improvements(ref, {"all_fresh": full, "matched_front": matched.query("cohort == 'front'"),
                                 "matched_control": matched.query("cohort == 'control'")}, deployed)
    full.to_csv(opts.out / "ridge_fresh_predictions.csv", index=False)
    deployed.to_csv(opts.out / "ridge_fresh_checkpoint.csv", index=False)
    totals.to_csv(opts.out / "ridge_fresh_summary.csv", index=False)
    write_json(opts.out / "ridge_fresh_settings.json", {
        "train": "2023–25 archive", "test": "2022–23 archive; secondary analysis", "l2": RIDGE,
        "train_n": len(train), "fresh_n": len(test), "model": model.settings(), "checkpoint": CHECKPOINT_SHA256,
    })


if __name__ == "__main__":
    main()
