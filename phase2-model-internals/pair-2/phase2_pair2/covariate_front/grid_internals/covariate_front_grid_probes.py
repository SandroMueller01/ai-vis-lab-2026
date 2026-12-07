"""Measure issuance-time front and arrival skill on blocked weather cohorts."""

import os

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import numpy as np
import pandas as pd

from phase2_pair2.covariate_front.generalization.covariate_front_generalization import DEV
from phase2_pair2.covariate_front.generalization.covariate_front_generalization_scores import FEATURES, probes, stat

from .covariate_front_grid_internals import ARCHIVES, EVIDENCE, WORK, starts

CONTROLS = {
    "upwind_matched": "matched_up",
    "downwind": "downwind",
    "upwind": "fitted",
    "shifted": "shifted",
}


def features(rows):
    for label, arm in CONTROLS.items():
        rows[f"{label}_arrival"] = rows[f"{arm}_arrival"]
        rows[f"{label}_count"] = rows[f"{arm}_fit_count"].fillna(0)
        rows[f"{label}_speed"] = rows[f"{arm}_speed_kmh"]
    local = [col for col in rows if col.startswith(FEATURES["local"])]
    return {"local": local,
            "thermal": local + [col for col in rows if col.startswith("tw_")],
            **{name: local + [f"{name}_{col}" for col in ("arrival", "count", "speed")]
               for name in CONTROLS}}


def comparison(frame, selection, a, b, label):
    part = frame.loc[selection]
    front = part.kind.eq("front")
    rows = []
    for metric, sample, y, suffix in (
        ("Brier loss", part, front.astype(float), "p"),
        ("arrival MAE (h)", part.loc[front], part.loc[front, "onset"], "clock"),
        ("timely arrival", part.loc[front], part.loc[front, "onset"], "clock"),
    ):
        left, right = sample[f"{a}_{suffix}"], sample[f"{b}_{suffix}"]
        if metric == "Brier loss":
            baseline, active = (right-y)**2, (left-y)**2
        elif metric == "timely arrival":
            baseline, active = abs(right-y).le(3).astype(float), abs(left-y).le(3).astype(float)
        else:
            baseline, active = abs(right-y), abs(left-y)
        rows.append({"support": label, "a": a, "b": b, "metric": metric,
                     "reference": stat(sample, baseline.to_numpy())["mean"],
                     "active": stat(sample, active.to_numpy())["mean"],
                     **stat(sample, (active-baseline).to_numpy())})
    return rows


def supported(frame, arms):
    exclusions = {"no_covered_sources", "no_wind", "insufficient_drops"}
    return frame.wind_pool_count.gt(0) & np.logical_and.reduce([
        ~frame[f"{arm}_reason"].isin(exclusions) for arm in arms
    ])


def cue_quiet(frame):
    part = frame.loc[frame.cue_age_h.notna()].copy()
    part["cue_age_band"] = pd.cut(part.cue_age_h, [0, 6, 18, 36])
    part["cue_distance_band"] = pd.cut(part.cue_distance_km, [0, 80, 160, 240])
    part["utc_hour"] = part.issue.dt.hour
    part["season"] = part.issue.dt.month % 12 // 3
    keys = ["region", "cue_age_band", "cue_distance_band", "utc_hour", "season", "local_visible"]
    totals = part.groupby([*keys, "kind"], observed=True).target_weight.sum().unstack()
    common = totals.dropna(subset=["front", "quiet"])
    scales = common.min(axis=1).to_frame("common").join(common)
    part = part.join(scales, on=keys).dropna(subset="common")
    part["matched_weight"] = part.target_weight * part.common / np.where(
        part.kind.eq("front"), part.front, part.quiet)
    return [{"kind": kind, "matched_strata": len(common),
             "local_probability": stat(rows, rows.local_p, "matched_weight")["mean"],
             "thermal_probability": stat(rows, rows.thermal_p, "matched_weight")["mean"],
             **stat(rows, rows.thermal_p-rows.local_p, "matched_weight")}
            for kind, rows in part.groupby("kind")]


def main():
    EVIDENCE.mkdir(exist_ok=True, parents=True)
    (WORK / "probes").mkdir(exist_ok=True, parents=True)
    definitions = (
        ("upwind", "shifted", ("fitted", "shifted"), "shared wind network"),
        ("upwind_matched", "downwind", ("matched_up", "downwind"), "geometry-matched networks"),
    )
    for archive in ARCHIVES:
        rows = starts(archive)
        columns = features(rows)
        if archive == DEV:
            train = rows
        scores = probes(train, rows if archive != DEV else None,
                        {key: columns[key] for key in ("local", "thermal")})
        for a, b, arms, _ in definitions:
            use = supported(rows, arms)
            paired_dev = train.loc[supported(train, arms)]
            pair = probes(paired_dev, rows.loc[use] if archive != DEV else None,
                          {key: columns[key] for key in (a, b)})
            keep = [f"{key}_{suffix}" for key in (a, b) for suffix in ("p", "clock")]
            scores = scores.join(pair[keep])
        scores[["start_id", *(f"{name}_{ext}" for name in columns for ext in ("p", "clock"))]].to_parquet(
            WORK / "probes" / f"{archive}.parquet", index=False)
        out = []
        scopes = {"all": scores, "held targets": scores.loc[scores.spatial_held]}
        for scope, frame in scopes.items():
            if frame.empty:
                continue
            comparable = (
                ("thermal", "local", np.ones(len(frame), dtype=bool), "all eligible"),
                ("thermal", "local", frame.cue_age_h.notna(), "upstream drop"),
                *((a, b, supported(frame, arms), label) for a, b, arms, label in definitions),
            )
            for a, b, keep, label in comparable:
                out.extend({"archive": archive, "scope": scope, **result}
                           for result in comparison(frame, keep, a, b, label))
        pd.DataFrame(out).to_csv(EVIDENCE / f"probes-{archive}.csv", index=False)
        pd.DataFrame(cue_quiet(scores)).to_csv(EVIDENCE / f"matched-quiet-{archive}.csv", index=False)
        print(f"{archive}: {len(scores):,} starts", flush=True)


if __name__ == "__main__":
    main()
