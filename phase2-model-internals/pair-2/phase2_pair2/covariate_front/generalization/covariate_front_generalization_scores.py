"""Freeze development choices and score paired historical replications."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from phase2_pair2.covariate_front.covariate_front_weather import ridge_predictions

from .covariate_front_generalization import (
    ALERT_HORIZON,
    ARCHIVES,
    ARMS,
    DATA,
    DEV,
    EMBARGO,
    EVIDENCE,
    OUT,
    REPLICATION,
    SEED,
    frozen_design,
    sha,
    write_json,
)

BANDS = ("1–3", "4–6", "7–12")
FEATURES = {
    "local": ("lc_",),
    "static_thermal": ("lc_", "ts_"),
    "thermal": ("lc_", "tw_"),
    "local_P0": ("lc_", "tw_", "pl_"),
    "upstream_P0": ("lc_", "tw_", "pu_"),
    "both_P0": ("lc_", "tw_", "pl_", "pu_"),
    "P0_sequence": ("lc_", "tw_", "pl_", "pu_", "ps_"),
    "extra_wind": ("lc_", "tw_", "wd_"),
    "P0_and_wind": ("lc_", "tw_", "pl_", "pu_", "ps_", "wd_"),
}
CONTRASTS = (
    ("static_thermal", "local"), ("thermal", "static_thermal"), ("local_P0", "thermal"),
    ("upstream_P0", "thermal"), ("P0_sequence", "local_P0"), ("P0_sequence", "both_P0"),
    ("extra_wind", "thermal"), ("P0_and_wind", "P0_sequence"),
)
L2 = .08
FA_CEILING = .01
MODEL_SAMPLE = {"front": 16, "quiet_baseline": 24, "quiet_active": 16}


def load_starts(out, archive):
    rows = pd.read_parquet(out / f"starts-{archive}.parquet")
    rows = rows.loc[rows.eligible & rows.verifiable].drop(
        columns=["ps_up_minus_local", "ps_prior_up_minus_local", "ps_up_tendency"]).copy()
    upstream_before = rows.pu_3h
    upstream_now = rows.pu_0h
    local_now = rows.pl_3h
    return rows.assign(ps_prior_up_rise_local_fall=upstream_before.clip(lower=0)*(-local_now).clip(lower=0),
                       ps_prior_up_fall_local_rise=(-upstream_before).clip(lower=0)*local_now.clip(lower=0),
                       ps_up_turn_with_local=(upstream_now-upstream_before)*local_now)


def columns(rows):
    return {arm: [name for name in rows if name.startswith(prefixes)] for arm, prefixes in FEATURES.items()}


def clock_predictions(x, y, train, test):
    return ridge_predictions(x, y, train, test, classification=False, l2=L2).clip(1, ALERT_HORIZON)


def probes(dev, test, features):
    if test is None:
        data = dev
        issues = data.issue_hour.to_numpy()
        folds = issues // (28*24)
        batches = []
        for fold in sorted(set(folds)):
            verify = folds == fold
            left, right = issues[verify].min(), issues[verify].max()
            train = (issues < left - EMBARGO) | (issues > right + EMBARGO)
            if data.loc[train, "system"].isin(data.loc[verify, "system"]).any():
                raise ValueError(f"A development system spans the embargo at fold {fold}")
            batches.append((train, verify))
        result = dev.copy()
    else:
        data = pd.concat([dev, test], ignore_index=True)
        train = np.arange(len(data)) < len(dev)
        batches = [(train, ~train)]
        result = test.copy()
    flag = data.kind.eq("front").to_numpy()
    clocks = data.onset.to_numpy()
    for arm, cols in features.items():
        p = np.full(len(data), np.nan)
        t = p.copy()
        x = data[cols].to_numpy(dtype=float)
        for train, verify in batches:
            if len(np.unique(flag[train])) != 2:
                raise ValueError("A development fit needs front and quiet starts")
            p[verify] = ridge_predictions(x, flag, train, verify, classification=True, l2=L2)
            t[verify] = clock_predictions(x, clocks, train & flag, verify)
        idx = slice(None) if test is None else slice(len(dev), None)
        result[f"{arm}_p"] = p[idx]
        result[f"{arm}_clock"] = t[idx]
    return result


def tie_breaks(rows):
    return pd.util.hash_pandas_object(rows[["issue_hour", "point_id"]], index=False).to_numpy(np.uint64)


def ranking(rows, arm):
    name = f"{arm}_p" if arm in FEATURES else f"{arm}_confidence"
    if name not in rows:
        return np.full(len(rows), np.nan)
    return rows[name].to_numpy()


def operating_point(rows, scores, budget):
    quiet = rows.kind.eq("quiet").to_numpy()
    eligible = np.flatnonzero(quiet & np.isfinite(scores))
    hashes = tie_breaks(rows)
    order = eligible[np.lexsort((hashes[eligible], -scores[eligible]))]
    accum = np.cumsum(rows.target_weight.to_numpy()[order])
    n = np.searchsorted(accum, budget * rows.loc[quiet, "target_weight"].sum(), side="right")
    if n == 0:
        return {"threshold": None, "tie": None, "all": False, "quiet_weight": 0.}
    if n == len(order):
        return {"threshold": None, "tie": None, "all": True, "quiet_weight": float(accum[-1])}
    last = order[n-1]
    return {"threshold": float(scores[last]), "tie": int(hashes[last]), "all": False,
            "quiet_weight": float(accum[n-1])}


def issue_at(rows, arm, point):
    scores = ranking(rows, arm)
    if point["all"]:
        accepted = np.isfinite(scores)
    elif point["threshold"] is None:
        accepted = np.zeros(len(rows), dtype=bool)
    else:
        accepted = ((scores > point["threshold"]) |
                    ((scores == point["threshold"]) & (tie_breaks(rows) <= point["tie"])))
    source = f"{arm}_clock" if arm in FEATURES else f"{arm}_arrival"
    return np.where(accepted, rows[source], np.nan)


def weighted(values, weights):
    good = np.isfinite(values)
    return np.average(values[good], weights=weights[good]) if good.any() else np.nan


def input_paths():
    paths = []
    for directory, winds in ARCHIVES.values():
        paths.extend(DATA / directory / name for name in ("grid_long.parquet", "points_with_labels.csv", "fronts.csv"))
        if winds:
            paths.extend(sorted((DATA / winds).glob("wind_*.parquet")))
    return paths


def freeze(out, evidence):
    protocol = evidence / "protocol.md"
    dev = load_starts(out, DEV)
    cols = columns(dev)
    result = probes(dev, None, cols)
    quiet = result.kind.eq("quiet")
    agreement_rate = weighted(result.agreement_arrival.notna().to_numpy()[quiet],
                              result.target_weight.to_numpy()[quiet])
    budget = min(FA_CEILING, agreement_rate) if agreement_rate > 0 else FA_CEILING
    candidates = ("agreement", "fitted", "earliest", *FEATURES)
    points = {}
    sweep = []
    for ceiling in sorted({budget, .0025, .005, FA_CEILING, .02}):
        for arm in candidates:
            point = operating_point(result, ranking(result, arm), ceiling)
            if ceiling == budget:
                points[arm] = point
            clock = issue_at(result, arm, point)
            front = ~quiet
            timely = abs(clock[front] - result.loc[front, "onset"]) <= 3
            sweep.append({"budget_per_100": 100*ceiling, "arm": arm, "front_n": int(front.sum()),
                          "quiet_n": int(quiet.sum()),
                          "timely": weighted(timely.to_numpy(), result.target_weight[front].to_numpy()),
                          "false_per_100": 100*weighted(np.isfinite(clock[quiet]),
                                                        result.target_weight[quiet].to_numpy())})
    grid = pd.DataFrame(sweep)
    grid.to_csv(evidence / "development_sweep.csv", index=False)
    at_budget = grid.loc[np.isclose(grid.budget_per_100, budget*100)]
    best = at_budget.loc[at_budget.arm.ne("agreement")].sort_values(
        ["timely", "false_per_100", "arm"], ascending=[False, True, True]).iloc[0].arm
    result.to_parquet(out / "development_oof.parquet", index=False)
    frozen = {"protocol_sha256": sha(protocol), "development_starts_sha256": sha(out / f"starts-{DEV}.parquet"),
              "inputs": {str(path.relative_to(DATA)): sha(path) for path in input_paths()},
              "features": cols, "l2": L2, "embargo_h": EMBARGO, "budget_per_100": 100*budget,
              "unfiltered_agreement_dev_false_per_100": 100*agreement_rate, "best_alternative": best,
              "operating_points": points, "model_sample": MODEL_SAMPLE, "seed": SEED,
              "contrasts": CONTRASTS, "historical_archives": REPLICATION}
    write_json(evidence / "freeze.json", frozen)
    print(f"Development freeze: {best}, {100*budget:.5f} false alerts per 100 quiet starts", flush=True)


def estimates(values, blocks, weights):
    values, blocks, weights = map(np.asarray, (values, blocks, weights))
    good = np.isfinite(values)
    stats = pd.DataFrame({"block": blocks[good], "w": weights[good], "sum": values[good]*weights[good]})
    totals = stats.groupby("block")[["w", "sum"]].sum()
    n = len(totals)
    w, s = totals.w.to_numpy(), totals["sum"].to_numpy()
    low, high, leave_min, leave_max = (np.nan,)*4
    estimate = s.sum()/w.sum() if n else np.nan
    if n >= 2:
        draws = np.random.default_rng(SEED).integers(0, n, size=(2400, n))
        low, high = np.quantile(s[draws].sum(axis=1)/w[draws].sum(axis=1), [.025, .975])
        leave = (s.sum()-s)/(w.sum()-w)
        leave_min, leave_max = leave.min(), leave.max()
    return {"mean": estimate, "lower95": low, "upper95": high, "loo_low": leave_min,
            "loo_high": leave_max, "n": int(good.sum()), "n_blocks": n, "weight": float(w.sum())}


def stat(frame, value, weight="target_weight"):
    result = estimates(value, frame.block, frame[weight])
    if "system" in frame and result["n"]:
        values = np.asarray(value)
        keep = np.isfinite(values)
        w = frame.loc[keep, weight].to_numpy()
        totals = pd.DataFrame({"system": frame.loc[keep, "system"].to_numpy(), "weight": w,
                               "sum": values[keep] * w}).groupby("system").sum()
        result["n_systems"] = len(totals)
        if len(totals) > 1:
            leave = (totals["sum"].sum()-totals["sum"]) / (totals.weight.sum()-totals.weight)
            result.update(system_loo_low=leave.min(), system_loo_high=leave.max())
    return result


def groups(rows):
    fifteen = rows.loc[rows.resolution_km.eq(15)]
    return [("pooled 15 km", fifteen),
            *((name, rows.loc[rows.archive.eq(name)]) for name in REPLICATION),
            *((f"15 km {name}", part) for name, part in fifteen.groupby("region")),
            *((f"{archive} {target}", part)
              for (archive, target), part in fifteen.groupby(["archive", "target_class"])),
            ("15 km held", fifteen.loc[fifteen.target_class.eq("held")]),
            ("15 km Vienna", fifteen.loc[fifteen.vienna]),
            ("5 km Vienna", rows.loc[rows.resolution_km.eq(5)])]


def rule_metrics(results, freeze):
    primary = [*ARMS, "lag1_earliest", "lag1_fitted", "lag1_agreement", "local_common",
               "agreement_common", "alternative_common"]
    rows = []
    for scope, part in groups(results):
        front = part.loc[part.kind.eq("front")]
        quiet = part.loc[part.kind.eq("quiet")]
        hard = quiet.loc[quiet.cue_age_h.notna()]
        for arm in primary:
            clock = f"{arm}_arrival"
            alert = part[clock].notna()
            rows.append({"scope": scope, "lead": "all", "arm": arm, "metric": "alert_coverage",
                         **stat(part, alert.to_numpy())})
            for label, control in (("false_per_100", quiet), ("hard_false_per_100", hard)):
                rows.append({"scope": scope, "lead": "all", "arm": arm, "metric": label,
                             **stat(control, 100*control[clock].notna().to_numpy())})
            for band in ("all", *BANDS):
                starts = front if band == "all" else front.loc[front.lead.eq(band)]
                errors = starts[clock]-starts.onset
                for metric, values in (("timely", errors.abs().le(3)), ("front_alert_coverage", errors.notna()),
                                       ("signed_error_h", errors), ("arrival_mae_h", errors.abs())):
                    rows.append({"scope": scope, "lead": band, "arm": arm, "metric": metric,
                                 **stat(starts, np.asarray(values))})
            event = front.assign(timely=(front[clock]-front.onset).abs().le(3)).groupby(
                ["archive", "point_id", "system"], as_index=False).agg(
                    hit=("timely", "max"), target_weight=("target_weight", "first"), block=("block", "first"))
            rows.append({"scope": scope, "lead": "all", "arm": arm, "metric": "target_system_recall",
                         **stat(event, event.hit.to_numpy())})
        for left, right in (("agreement", "fitted"), ("agreement_common", "alternative_common"),
                            ("matched_up", "downwind"), ("fitted", "shifted"), ("fitted", "lag1_fitted")):
            for band in ("all", *BANDS):
                starts = front if band == "all" else front.loc[front.lead.eq(band)]
                a, b = [starts[f"{arm}_arrival"]-starts.onset for arm in (left, right)]
                for metric, values in (("delta_timely", a.abs().le(3).astype(float)-b.abs().le(3)),
                                       ("delta_arrival_mae_h", a.abs()-b.abs())):
                    rows.append({"scope": scope, "lead": band, "arm": f"{left} − {right}",
                                 "metric": metric, **stat(starts, values.to_numpy())})
            values = 100*(quiet[f"{left}_arrival"].notna().astype(float)-quiet[f"{right}_arrival"].notna())
            rows.append({"scope": scope, "lead": "all", "arm": f"{left} − {right}",
                         "metric": "delta_false_per_100", **stat(quiet, values.to_numpy())})
    return pd.DataFrame(rows)


def cue_metrics(results):
    rows = []
    for scope, part in groups(results):
        front = part.loc[part.kind.eq("front")]
        for band in ("all", *BANDS):
            starts = front if band == "all" else front.loc[front.lead.eq(band)]
            cue = starts.cue_age_h.notna()
            sent = starts.agreement_arrival.notna()
            good = (starts.agreement_arrival-starts.onset).abs().le(3)
            values = {"visible_cue": cue, "late_or_missing": ~cue, "visible_but_abstained": cue & ~sent,
                      "issued_outside_tolerance": sent & ~good, "local_visible": starts.local_visible,
                      "local_raw_drop_at_issue": starts.lc_3h.le(-2),
                      "cue_after_extra_latency": starts.lag1_cue_age_h.notna(),
                      "cue_age_h": starts.cue_age_h, "transit_h": starts.transit_h,
                      "distance_km": starts.cue_distance_km, "strength_c": starts.cue_strength_c,
                      "alignment_deg": starts.cue_alignment_deg, "agreement_spread_h": starts.agreement_spread_h}
            for metric, sample in values.items():
                samples = np.asarray(sample)
                rows.append({"scope": scope, "lead": band, "metric": metric,
                             "count": int(np.count_nonzero(samples==1)) if sample.dtype == bool else None,
                             **stat(starts, samples)})
    return pd.DataFrame(rows)


def warning_distribution(results):
    rows = []
    for scope, part in groups(results):
        front = part.loc[part.kind.eq("front") & part.cue_age_h.notna()]
        measures = front.assign(remaining_h=front.onset-1)
        for key in ("remaining_h", "transit_h", "cue_age_h"):
            for hour, selected in measures.groupby(key):
                rows.append({"scope": scope, "metric": key, "h": hour,
                             "n": len(selected), "weight": selected.target_weight.sum()})
    return pd.DataFrame(rows)


def source_conditions(results):
    rows = []
    for scope, part in groups(results):
        front = part.loc[part.kind.eq("front") & part.cue_age_h.notna()]
        for band in BANDS:
            starts = front.loc[front.lead.eq(band)]
            alerts = starts.agreement_arrival.notna()
            for label, sample in (("visible but abstained", starts.loc[~alerts]),
                                  ("agreement alerted", starts.loc[alerts])):
                for metric in ("cue_age_h", "cue_distance_km", "cue_strength_c", "cue_alignment_deg",
                               "agreement_spread_h"):
                    rows.append({"scope": scope, "lead": band, "cohort": label, "metric": metric,
                                 **stat(sample, sample[metric].to_numpy())})
    return pd.DataFrame(rows)


def resolution_pairs(results):
    vienna = results.loc[results.vienna & results.archive.str.startswith("2025-26")]
    cols = ["issue_hour", "block", "kind", "onset", "cue_age_h", "fitted_arrival", "agreement_arrival"]
    a, b = [vienna.loc[vienna.resolution_km.eq(k), cols] for k in (15, 5)]
    pairs = a.merge(b, on="issue_hour", suffixes=("_15", "_5"), validate="one_to_one")
    pairs["block"] = pairs.issue_hour // (28*24)
    pairs["target_weight"] = 1.
    front_15, front_5 = pairs.kind_15.eq("front"), pairs.kind_5.eq("front")
    charts = {
        "front classifications, 5 km minus 15 km": (pairs, front_5.astype(float)-front_15),
        "cue coverage on common fronts": (
            pairs.loc[front_15 & front_5], pairs.cue_age_h_5.notna().astype(float)-pairs.cue_age_h_15.notna()),
        "agreement timely on common fronts": (
            pairs.loc[front_15 & front_5], (pairs.agreement_arrival_5-pairs.onset_5).abs().le(3).astype(float)
            - (pairs.agreement_arrival_15-pairs.onset_15).abs().le(3)),
        "agreement alerts on common quiet starts": (
            pairs.loc[~(front_15 | front_5)], pairs.agreement_arrival_5.notna().astype(float)
            - pairs.agreement_arrival_15.notna()),
    }
    return pd.DataFrame([{"metric": key, "front_15": int(front_15.sum()), "front_5": int(front_5.sum()),
                          "both_front": int((front_15 & front_5).sum()),
                          **stat(part, values.loc[part.index].to_numpy())}
                         for key, (part, values) in charts.items()])


def feature_metrics(results):
    rows, calibration = [], []
    for scope, frame in groups(results):
        truth = frame.kind.eq("front").to_numpy()
        for label in FEATURES:
            p = frame[f"{label}_p"]
            loss = (p-truth)**2
            rows.append({"scope": scope, "lead": "all", "arm": label, "metric": "brier",
                         **stat(frame, loss.to_numpy())})
            bins = pd.cut(p, [0, .0025, .005, .01, .02, .05, .1, .2, .5, 1], include_lowest=True)
            for cell, group in frame.groupby(bins, observed=True):
                weights = group.target_weight.to_numpy()
                calibration.append({"scope": scope, "arm": label, "bin": str(cell), "n": len(group),
                                    "weight": weights.sum(),
                                    "mean_p": weighted(group[f"{label}_p"].to_numpy(), weights),
                                    "event_rate": weighted(group.kind.eq("front").to_numpy(), weights)})
        for left, right in CONTRASTS:
            a = frame[f"{left}_p"].to_numpy()
            b = frame[f"{right}_p"].to_numpy()
            rows.append({"scope": scope, "lead": "all", "arm": f"{left} − {right}", "metric": "delta_brier",
                         **stat(frame, (a-truth)**2 - (b-truth)**2)})
            for band in ("all", *BANDS):
                starts = frame.loc[truth] if band == "all" else frame.loc[truth & frame.lead.eq(band).fillna(False)]
                a, b = [(starts[f"{label}_clock"]-starts.onset).abs() for label in (left, right)]
                rows.append({"scope": scope, "lead": band, "arm": f"{left} − {right}",
                             "metric": "delta_arrival_mae_h", **stat(starts, (a-b).to_numpy())})
    return pd.DataFrame(rows), pd.DataFrame(calibration)


def historical(out, evidence):
    frozen = frozen_design(out, evidence)
    dev = load_starts(out, DEV)
    archive_rows = pd.concat([load_starts(out, key) for key in REPLICATION], ignore_index=True)
    results = probes(dev, archive_rows, frozen["features"])
    for arm, label in (("agreement", "agreement"), (frozen["best_alternative"], "alternative"), ("local", "local")):
        results[f"{label}_common_arrival"] = issue_at(results, arm, frozen["operating_points"][arm])
    results.to_parquet(out / "scored_starts.parquet", index=False)
    cue_metrics(results).to_csv(evidence / "cues.csv", index=False)
    warning_distribution(results).to_csv(evidence / "warning_distribution.csv", index=False)
    source_conditions(results).to_csv(evidence / "source_conditions.csv", index=False)
    resolution_pairs(results).to_csv(evidence / "vienna_paired_resolution.csv", index=False)
    rule_metrics(results, frozen).to_csv(evidence / "rules.csv", index=False)
    scores, calibration = feature_metrics(results)
    scores.to_csv(evidence / "features.csv", index=False)
    calibration.to_csv(evidence / "calibration.csv", index=False)
    summary = []
    for archive in ARCHIVES:
        rows = pd.read_parquet(out / f"starts-{archive}.parquet")
        for (region, vienna), group in rows.groupby(["region", "vienna"]):
            yes = group.eligible & group.verifiable
            summary.append({"archive": archive, "region": region, "vienna": vienna, "targets": group.point_id.nunique(),
                            "scheduled": len(group), "eligible": int(group.eligible.sum()),
                            "eligible_unverified": int((group.eligible & ~group.verifiable).sum()),
                            "eligible_local_visible": int((group.eligible & group.local_visible).sum()),
                            "front": int((yes & group.kind.eq("front")).sum()),
                            "quiet": int((yes & group.kind.eq("quiet")).sum()),
                            "quiet_local_visible": int((yes & group.kind.eq("quiet") & group.local_visible).sum())})
    pd.DataFrame(summary).to_csv(evidence / "cohort.csv", index=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("freeze", "score"))
    parser.add_argument("--out", default=OUT, type=Path)
    parser.add_argument("--evidence", default=EVIDENCE, type=Path)
    args = parser.parse_args()
    {"freeze": freeze, "score": historical}[args.stage](args.out, args.evidence)


if __name__ == "__main__":
    main()
