"""Aggregate cold-front forecasts, interventions and matched controls."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from phase2_pair2.covariate_front.generalization.covariate_front_generalization import DEV
from phase2_pair2.covariate_front.generalization.covariate_front_generalization_scores import BANDS, estimates, stat

from .covariate_front_grid_internals import ARCHIVES, EVIDENCE, HISTORICAL, LEADS, TRUTH, WORK, starts
from .covariate_front_grid_interventions import MINIMUM, SEED, native_files

NATIVE_CLASSES = ("no onset", "mistimed", "weak cooling", "hit")
PAIRS = {
    "Past cue": ("past_observed", "past_shifted"),
    "Past cue, native scale": ("past_observed_native_scale", "past_shifted_native_scale"),
    "Add fixed pressure row": ("rich_observed", "rich_shifted"),
    "Source embedding swap": ("embedding_recovery", "past_shifted"),
    "First source recurrence swap": ("temporal_0_recovery", "past_shifted"),
    "Target pre-head swap": ("pre_head_recovery", "past_shifted"),
    "Projected edges recover": ("edge_recovery", "past_shifted"),
    "Projected edges remove": ("edge_removal", "past_observed"),
    "Off-route recover": ("off_route_recovery", "past_shifted"),
    "Edge vs off-route": ("edge_recovery", "off_route_recovery"),
    "Weight edit": ("mass_recovery", "past_shifted"),
    "Value edit": ("values_recovery", "past_shifted"),
    "Forced reverse past cue": ("forced_observed", "forced_shifted"),
    "Neutral-known past cue": ("neutral_observed", "neutral_shifted"),
    "Common reverse-prefix past cue": ("common_prefix_observed", "common_prefix_shifted"),
    "Issuance-only pulse": ("pulse_issuance_observed", "pulse_issuance_shifted"),
    "Issuance-only vs native": ("pulse_issuance_observed", "native"),
    "Issue-time pulse": ("pulse_fitted_observed", "pulse_fitted_shifted"),
    "Verified-time pulse": ("pulse_center_observed", "pulse_center_shifted"),
    "Early pulse": ("pulse_early_observed", "pulse_early_shifted"),
    "Late pulse": ("pulse_late_observed", "pulse_late_shifted"),
    "Reverse blocked": ("pulse_blocked_observed", "pulse_blocked_shifted"),
    "Reverse blocked vs native": ("pulse_blocked_observed", "native"),
    "Reverse prefix restore": ("pulse_recovery", "pulse_center_shifted"),
    "Reverse prefix remove": ("pulse_removal", "pulse_center_observed"),
    "Verified vs fitted time": ("pulse_center_observed", "pulse_fitted_observed"),
    "Verified-time vs native": ("pulse_center_observed", "native"),
    "Issue-time vs native": ("pulse_fitted_observed", "native"),
    "Observed past vs native": ("past_observed_native_scale", "native"),
}


def weighted_mean(x, w):
    return float(np.average(x, weights=w))


def uncertainty(frame, values, weight="model_weight"):
    values = np.asarray(values, dtype=float)
    out = stat(frame, values, weight)
    sys = estimates(values, frame.system, frame[weight])
    out.update(system_lower95=sys["lower95"], system_upper95=sys["upper95"])
    subset = frame.loc[np.isfinite(values)]
    out["n_catalog_groups"] = subset.loc[subset.system.str.startswith("catalog"), "system"].nunique()
    if len(subset):
        w = subset[weight].to_numpy()
        system_w = subset.groupby("system")[weight].sum().to_numpy()
        out.update(effective_starts=w.sum()**2 / np.sum(w*w),
                   effective_systems=system_w.sum()**2 / np.sum(system_w**2),
                   largest_system_weight_share=system_w.max()/system_w.sum())
    return out


def unpack(work, stage, archive, *, allow_partial=False):
    directory = work / stage / archive
    files = sorted(directory.glob("shard-*/*.parquet"))
    if not files:
        return None, None, None
    frame = pd.read_parquet(directory / "sample.parquet")
    paired = [f for f in files if f.with_suffix(".json").exists()]
    if not paired:
        return None, None, None
    output = pd.concat(map(pd.read_parquet, paired), ignore_index=True)
    records = [json.loads(f.with_suffix(".json").read_text()) for f in paired]
    diagnostics = pd.DataFrame([row for item in records for row in (item if isinstance(item, list) else [item])])
    if stage == "confirmation":
        frozen = json.loads((EVIDENCE / "confirmation.json").read_text())
        n = frozen["evaluation_starts_per_archive"]
        order = np.random.default_rng(SEED + 2907 + ARCHIVES.index(archive)).permutation(len(frame))
        selected = frame.iloc[order[:n]].copy()
        selected["wave_p"] = n/len(frame)
        selected["combined_sample_p"] = selected.wave_p * selected.sample_p
        selected["model_weight"] = selected.target_weight/selected.combined_sample_p
        frame = selected
        output = output.loc[output.start_id.isin(frame.start_id)]
        diagnostics = diagnostics.loc[diagnostics.start_id.isin(frame.start_id)]
    ids = output.loc[output.arm.eq("native"), "start_id"]
    if ids.duplicated().any() or (not allow_partial and set(ids) != set(frame.start_id)):
        raise ValueError(f"{archive} {stage} does not have one completed forecast per start")
    if len(ids) != len(diagnostics):
        raise ValueError(f"Incomplete diagnostics for {archive} {stage}")
    frame = frame.merge(diagnostics, on="start_id", validate="one_to_one")
    return frame, output, diagnostics


def contrast(frame, forecasts, active, reference):
    use = ["start_id", "mae", "bias", "status", "min_7h_delta", *LEADS]
    a = forecasts.loc[forecasts.arm.eq(active), use].set_index("start_id")
    b = forecasts.loc[forecasts.arm.eq(reference), use].set_index("start_id")
    if a.empty or b.empty:
        return []
    common = a.index.intersection(b.index)
    if common.empty:
        return []
    paired = frame.set_index("start_id").loc[common]
    diff = a.loc[common, LEADS].to_numpy()-b.loc[common, LEADS].to_numpy()
    a, b = a.loc[common], b.loc[common]
    cooling_fraction = np.lib.stride_tricks.sliding_window_view(diff, 7, axis=1).mean(-1).min(-1)
    front = paired.kind.eq("front")
    if not front.any() and paired.kind.eq("quiet").sum() == 0:
        return []
    leads = np.where(front, paired.onset.fillna(1).to_numpy().astype(int)-1, 0)
    findings = {
        "seven-hour MAE (°C)": (front, a.mae-b.mae, b.mae),
        "seven-hour q50 (°C)": (front, np.take_along_axis(diff, leads[:, None]+np.arange(7), axis=1).mean(1), b.bias),
        "timely-onset rate": (front, a.status.isin(("hit", "weak cooling")).astype(float)-
                               b.status.isin(("hit", "weak cooling")).astype(float),
                               b.status.isin(("hit", "weak cooling")).astype(float)),
        "quiet cooling risk": (~front, (cooling_fraction <= -.20).astype(float), np.zeros(len(a))),
        "quiet minimum seven-hour q50 (°C)": (~front, cooling_fraction, np.zeros(len(a))),
    }
    out = []
    for metric, (keep, signal, old) in findings.items():
        if keep.any():
            rows = paired.loc[keep]
            baseline = weighted_mean(np.asarray(old)[keep], rows.model_weight)
            out.append({"metric": metric, "reference": baseline,
                        **uncertainty(rows, np.asarray(signal)[keep])})
    return out


def pulse_timing_interaction(frame, forecasts):
    fields = ("pulse_center_observed", "pulse_center_shifted", "pulse_fitted_observed", "pulse_fitted_shifted")
    subset = forecasts.loc[forecasts.arm.isin(fields)]
    if not set(fields).issubset(subset.arm):
        return []
    out = []
    for column, metric in (("bias", "seven-hour q50 (°C)"), ("mae", "seven-hour MAE (°C)")):
        arms = subset.pivot(index="start_id", columns="arm", values=column).dropna(subset=list(fields))
        if arms.empty:
            continue
        paired = frame.set_index("start_id").loc[arms.index]
        diff = arms[fields[0]]-arms[fields[1]]-(arms[fields[2]]-arms[fields[3]])
        out.append({"metric": metric, "reference": 0.0, **uncertainty(paired, diff)})
    return out


def pulse_reverse_interaction(frame, forecasts):
    fields = ("pulse_center_observed", "pulse_center_shifted", "pulse_blocked_observed", "pulse_blocked_shifted")
    subset = forecasts.loc[forecasts.arm.isin(fields)]
    if not set(fields).issubset(subset.arm):
        return []
    arms = subset.pivot(index="start_id", columns="arm", values="bias").dropna(subset=list(fields))
    if arms.empty:
        return []
    diff = arms[fields[0]] - arms[fields[1]] - (arms[fields[2]] - arms[fields[3]])
    paired = frame.set_index("start_id").loc[arms.index]
    return [{"metric": "seven-hour q50 (°C)", "reference": 0.0, **uncertainty(paired, diff)}]


def misses(frame, forecasts):
    native = forecasts.loc[forecasts.arm.eq("native")].set_index("start_id")
    sample = frame.loc[frame.kind.eq("front")].set_index("start_id")
    status = sample.native_status if "native_status" in sample else native.loc[sample.index].status
    sample = sample.loc[status.ne("hit")]
    out = []
    for arm in ("past_observed_native_scale", "edge_recovery", "pulse_fitted_observed", "pulse_center_observed", "pulse_issuance_observed"):
        edited = forecasts.loc[forecasts.arm.eq(arm)].set_index("start_id").reindex(sample.index)
        eligible = edited.mae.notna()
        improves = (native.loc[sample.index].mae-edited.mae) >= MINIMUM
        changed = eligible & improves & edited.status.eq("hit")
        for label, selection, outcome in (
            ("eligible for edit", np.ones(len(sample), dtype=bool), eligible),
            ("changed among all misses", np.ones(len(sample), dtype=bool), changed),
            ("changed among supported misses", eligible, changed),
        ):
            if selection.any():
                out.append({"arm": arm, "denominator": label, **uncertainty(sample.loc[selection],
                                                                             outcome[selection].astype(float))})
    return out


def curve_summary(frame, output, arms):
    front = frame.loc[frame.kind.eq("front")].set_index("start_id")
    use = output.loc[output.arm.isin(arms)]
    common = set(front.index)
    for arm in arms:
        common &= set(use.loc[use.arm.eq(arm), "start_id"])
    if not common:
        return []
    idx = front.index[front.index.isin(common)]
    front = front.loc[idx]
    weights = front.model_weight.to_numpy() if "model_weight" in front else front.target_weight.to_numpy()
    onset = front.onset.to_numpy().astype(int)
    out = []
    for arm in [*arms, "Observed"]:
        values = use.loc[use.arm.eq(arms[0] if arm == "Observed" else arm)].set_index("start_id")
        values = values.loc[idx, TRUTH if arm == "Observed" else LEADS].to_numpy() - front.lc_temp.to_numpy()[:, None]
        for offset in range(-10, 13):
            at = onset-1+offset
            valid = (at >= 0) & (at < 24)
            if valid.any():
                out.append({"arm": arm, "relative_hour": offset, "n": int(valid.sum()),
                            "temperature": weighted_mean(values[valid, at[valid]], weights[valid]),
                            "issue_relative": weighted_mean(1-onset[valid], weights[valid])})
    return out


def native_summary(work):
    summaries, curves, scored = [], [], []
    for archive in HISTORICAL + (ARCHIVES[-1],):
        if not native_files(work, archive):
            continue
        population = starts(archive)
        outcomes = pd.concat(map(pd.read_parquet, native_files(work, archive)), ignore_index=True)
        people = population.merge(outcomes, on="start_id", how="left", validate="one_to_one")
        if people.loc[people.kind.eq("front"), "native_status"].isna().any():
            raise ValueError(f"Incomplete native front replay for {archive}")
        scored.append(people)
    complete = pd.concat(scored, ignore_index=True)
    historical = complete.loc[complete.resolution_km.eq(15)]
    datasets = [("Pooled 15 km", historical), *historical.groupby("archive"),
                ("Held targets", historical.loc[historical.spatial_held]),
                ("Vienna 15 km", historical.loc[historical.vienna & historical.archive.eq("2025-26")]),
                ("Vienna 5 km", complete.loc[complete.resolution_km.eq(5)])]
    for scope, rows in datasets:
        for band in ("all", *BANDS):
            front = rows.loc[rows.kind.eq("front") & (True if band == "all" else rows.lead.eq(band))]
            for cue in ("all", "present", "absent"):
                part = front if cue == "all" else front.loc[front.cue_age_h.notna().eq(cue == "present")]
                if part.empty:
                    continue
                variables = {
                    **{label: part.native_status.eq(label).astype(float) for label in NATIVE_CLASSES},
                    "miss": part.native_status.ne("hit").astype(float),
                    "native MAE (°C)": part.native_mae,
                    "native bias (°C)": part.native_bias,
                    "cue present": part.cue_age_h.notna().astype(float),
                    "cue age (h)": part.cue_age_h, "cue distance (km)": part.cue_distance_km,
                    "cue alignment (°)": part.cue_alignment_deg, "source coverage": part.wind_pool_coverage,
                    "local 3h change (°C)": part.lc_3h, "local drop visible": part.local_visible.astype(float),
                }
                for name, value in variables.items():
                    summaries.append({"scope": scope, "lead": band, "cue": cue, "metric": name,
                                      **uncertainty(part, value, "target_weight")})
        quiet = rows.loc[rows.kind.eq("quiet")]
        for flag, part in [("all", quiet), ("present", quiet.loc[quiet.cue_age_h.notna()]),
                           ("absent", quiet.loc[quiet.cue_age_h.isna()])]:
            complete_quiet = part.native_status.notna().all()
            record = {"scope": scope, "lead": "quiet", "cue": flag, "metric": "quiet starts",
                      "n": len(part), "scored": int(part.native_status.notna().sum()),
                      "weight": part.target_weight.sum()}
            summaries.append(record)
            if complete_quiet and len(part):
                summaries.append({**record, "metric": "native false onset",
                                  **uncertainty(part, part.native_onset.notna(), "target_weight")})
        front = rows.loc[rows.kind.eq("front")]
        if len(front):
            for item in curve_summary(front, front.assign(arm="native"), ["native"]):
                curves.append({"scope": scope, "lead": "all", **item})
            for band, part in front.groupby("lead"):
                for item in curve_summary(part, part.assign(arm="native"), ["native"]):
                    curves.append({"scope": scope, "lead": band, **item})
    return pd.DataFrame(summaries), pd.DataFrame(curves), complete


def intervention_summary(work, stage, *, allow_partial=False):
    loaded = [unpack(work, stage, archive, allow_partial=allow_partial)
              for archive in ((DEV,) if stage in ("discovery", "screen") else HISTORICAL+(ARCHIVES[-1],))]
    cohorts = [sample for sample, _, _ in loaded if sample is not None]
    forecasts = [output for _, output, _ in loaded if output is not None]
    if not cohorts:
        return None
    cohort, forecast = pd.concat(cohorts, ignore_index=True), pd.concat(forecasts, ignore_index=True)
    main = cohort.loc[cohort.resolution_km.eq(15)]
    groups = {"Pooled 15 km": main, "Held targets": main.loc[main.spatial_held],
              "Catalog systems": main.loc[main.system.str.startswith("catalog")],
              "Pulse contains center offset": main.loc[main.pulse_zero_offset_supported.eq(True)],
              **{name: rows for name, rows in cohort.groupby("archive")}}
    quiet = main.loc[main.kind.eq("quiet")]
    groups["Quiet with upwind drop"] = quiet.loc[quiet.has_cue]
    groups["Other quiet starts"] = quiet.loc[~quiet.has_cue]
    groups["Vienna 15 km"] = main.loc[main.target_class.eq("Vienna")]
    for lead, part in main.groupby("lead"):
        groups[lead] = part
    for region, part in main.groupby("region"):
        groups[region] = part
    outputs, rescue, trajectories = [], [], []
    for group, part in groups.items():
        if part.empty:
            continue
        output = forecast.loc[forecast.start_id.isin(part.start_id)]
        for label, (a, b) in PAIRS.items():
            outputs.extend({"scope": group, "contrast": label, **r} for r in contrast(part, output, a, b))
        outputs.extend({"scope": group, "contrast": "Timing interaction", **r}
                       for r in pulse_timing_interaction(part, output))
        outputs.extend({"scope": group, "contrast": "Reverse interaction", **r}
                       for r in pulse_reverse_interaction(part, output))
        rescue.extend({"scope": group, **r} for r in misses(part, output))
        if group in ("Pooled 15 km", "Held targets"):
            for row in curve_summary(part, output,
                                     ["native", "pulse_center_observed", "pulse_fitted_observed",
                                      "pulse_center_shifted"]):
                trajectories.append({"scope": group, **row})
    return map(pd.DataFrame, (outputs, rescue, trajectories)), cohort, forecast


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("discovery", "screen", "confirmation", "native"))
    parser.add_argument("--partial", action="store_true")
    parser.add_argument("--work", type=Path, default=WORK)
    args = parser.parse_args()
    EVIDENCE.mkdir(exist_ok=True, parents=True)
    if args.stage == "native":
        counts, curves, _ = native_summary(args.work)
        counts.to_csv(EVIDENCE / "native-rates.csv", index=False)
        curves.to_csv(EVIDENCE / "native-curves.csv", index=False)
        return
    tables, frame, _output = intervention_summary(args.work, args.stage, allow_partial=args.partial)
    for table, file in zip(tables, ("effects", "misses", "curves"), strict=True):
        table.to_csv(EVIDENCE / f"{args.stage}-{file}.csv", index=False)
    keep = ["start_id", "archive", "issue_hour", "point_id", "kind", "lead", "onset",
            "system", "block", "region", "target_class", "has_cue", "rule_accepted", "local_visible",
            "cue_age_h", "spatial_held", "native_status", "target_weight", "stratum", "stratum_size",
             "stratum_draws", "sample_p", "wave_p", "combined_sample_p", "model_weight"]
    frame[[col for col in keep if col in frame]].to_csv(EVIDENCE / f"{args.stage}-sample.csv", index=False)
    trace = frame.drop(columns=[col for col in frame if col not in keep and
                               not any(col.endswith(s) for s in ("_rms", "_mass", "_hours", "_gap"))
                               and not col.startswith(("pulse_", "past_source", "source_", "wrapper_"))])
    trace.to_csv(EVIDENCE / f"{args.stage}-trace.csv", index=False)


if __name__ == "__main__":
    main()
