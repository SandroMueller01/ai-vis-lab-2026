"""Verify cohort figures and compare Vienna forecasts on matched issue times."""

import argparse
import json

import numpy as np
import pandas as pd

from phase2_pair2.covariate_front.generalization.covariate_front_generalization import OUT, sha, write_json

from .covariate_front_grid_internals import ARCHIVES, EVIDENCE, HISTORICAL, LEADS, WORK, starts
from .covariate_front_grid_interventions import native_files
from .covariate_front_grid_scores import uncertainty, unpack


def native(archive):
    result = pd.concat(map(pd.read_parquet, native_files(WORK, archive)), ignore_index=True)
    return starts(archive).merge(result, on="start_id", validate="one_to_one")


def vienna():
    left = native("2025-26").loc[lambda f: f.vienna & f.kind.eq("front")]
    right = native(ARCHIVES[-1]).loc[lambda f: f.kind.eq("front")]
    shared = left.merge(right, on="issue_hour", suffixes=("_15", "_5"), validate="one_to_one")
    assert shared.system_15.equals(shared.system_5)
    assert shared.block_15.equals(shared.block_5)
    shared = shared.assign(system=shared.system_15, block=shared.block_15, model_weight=1.)
    out = []
    for metric, a, b in (
        ("Seven-hour MAE (°C)", shared.native_mae_5, shared.native_mae_15),
        ("Timely onset rate", shared.native_status_5.isin(("hit", "weak cooling")).astype(float),
         shared.native_status_15.isin(("hit", "weak cooling")).astype(float)),
        ("No onset rate", shared.native_status_5.eq("no onset").astype(float),
         shared.native_status_15.eq("no onset").astype(float)),
    ):
        out.append({"metric": metric, "mean_15km": float(b.mean()), "mean_5km": float(a.mean()),
                    **uncertainty(shared, a-b)})
    pd.DataFrame(out).to_csv(EVIDENCE / "vienna-paired.csv", index=False)


def verify(require_full):
    top = {"baseline": {}, "confirmation": {}}
    totals = {"front": 0, "quiet": 0}
    frozen = json.loads((EVIDENCE / "confirmation.json").read_text())
    for archive in HISTORICAL:
        all_starts = starts(archive)
        columns = ["start_id", "native_status", "native_mae", "native_onset", *LEADS]
        saved = pd.concat([pd.read_parquet(p, columns=columns) for p in native_files(WORK, archive)],
                          ignore_index=True)
        assert not saved.start_id.duplicated().any()
        starts_counts = all_starts.kind.value_counts()
        totals["front"] += int(starts_counts["front"])
        totals["quiet"] += int(starts_counts["quiet"])
        scored = all_starts.merge(saved, on="start_id", how="left", validate="one_to_one")
        front = scored.kind.eq("front")
        assert scored.loc[front, "native_status"].notna().all()
        counts = {kind: {"eligible": int(count), "scored": int(scored.loc[scored.kind.eq(kind), "native_status"].notna().sum())}
                  for kind, count in starts_counts.items()}
        if require_full:
            assert all(row["scored"] == row["eligible"] for row in counts.values())
        top["baseline"][archive] = {"starts": counts, "cohort_sha256": sha(OUT / f"starts-{archive}.parquet")}
        sample, output, _ = unpack(WORK, "confirmation", archive, allow_partial=not require_full)
        if sample is None:
            continue
        sample_path = WORK / "confirmation" / archive / "sample.parquet"
        assert sha(sample_path) == frozen["samples"][archive]
        np.testing.assert_array_equal(sample.sample_p, sample.stratum_draws/sample.stratum_size)
        np.testing.assert_array_equal(sample.model_weight, sample.target_weight/sample.combined_sample_p)
        base = output.loc[output.arm.eq("native")].merge(saved, on="start_id", suffixes=("", "_census"))
        trend = np.abs(base[LEADS].to_numpy()-base[[f"{name}_census" for name in LEADS]].to_numpy())
        changed = base.status.ne(base.native_status)
        onset_changed = ~np.isclose(base.predicted_onset, base.native_onset, equal_nan=True)
        distinct = output.groupby("arm").start_id.count().to_dict()
        top["confirmation"][archive] = {
            "starts": len(sample), "shards": len(list((WORK / "confirmation" / archive).glob("shard-*/manifest.json"))),
            "forecast_counts_by_arm": distinct, "native_comparisons": len(base),
            "batch_vs_census_q50_max_c": float(trend.max()), "batch_vs_census_q50_rms_c": float(np.sqrt((trend**2).mean())),
            "native_class_changes_vs_census": int(changed.sum()), "onset_changes_vs_census": int(onset_changed.sum()),
            "max_reverse_block_q50_gap_c": float(sample.blocked_gap.max()),
            "max_prefix_restore_q50_gap_c": float(sample.pulse_center_observed_swap_gap.max()),
            "max_prefix_removal_q50_gap_c": float(sample.pulse_center_shifted_swap_gap.max()),
        }
    assert totals == {"front": 9289, "quiet": 85013}
    write_json(EVIDENCE / "verification.json", top)


def region_rates():
    selected = []
    fields = ["start_id", "native_status", "native_mae", "native_bias"]
    for archive in HISTORICAL:
        files = [p for p in native_files(WORK, archive) if p.parent.parent.name in ("front", "all")]
        q50 = pd.concat([pd.read_parquet(p, columns=fields) for p in files], ignore_index=True)
        rows = starts(archive).loc[lambda f: f.kind.eq("front")]
        selected.append(rows.merge(q50, on="start_id", validate="one_to_one"))
    frame = pd.concat(selected, ignore_index=True)
    records = []
    for (region, lead), rows in frame.groupby(["region", "lead"]):
        for label, values in (
            ("native miss", rows.native_status.ne("hit")),
            ("no predicted onset", rows.native_status.eq("no onset")),
            ("MAE (°C)", rows.native_mae),
            ("warm bias (°C)", rows.native_bias),
            ("upwind drop observed", rows.cue_age_h.notna()),
        ):
            records.append({"region": region, "lead": lead, "metric": label,
                            **uncertainty(rows, values, "target_weight")})
    pd.DataFrame(records).to_csv(EVIDENCE / "native-regions.csv", index=False)


def quiet_controls():
    samples, outputs = zip(*(unpack(WORK, "confirmation", a)[:2] for a in HISTORICAL), strict=True)
    frame = pd.concat(samples, ignore_index=True).loc[lambda f: f.kind.eq("quiet")].set_index("start_id")
    curves = pd.concat(outputs, ignore_index=True)
    arms = ("past_observed_native_scale", "pulse_center_observed", "pulse_issuance_observed", "pulse_blocked_observed")
    records = []
    for label, rows in (("all quiet", frame), ("upwind drop observed", frame.loc[frame.has_cue]),
                        ("no upwind drop", frame.loc[~frame.has_cue])):
        for arm in arms:
            scoped = curves.loc[curves.arm.eq(arm)].set_index("start_id").reindex(rows.index)
            supported = scoped.min_7h_delta.notna()
            flag = scoped.min_7h_delta.le(-.20)
            data = [("all", rows, flag), ("supported", rows.loc[supported], flag.loc[supported])]
            for denom, population, value in data:
                if len(population):
                    records.append({"scope": label, "arm": arm, "denominator": denom,
                                    **uncertainty(population, value)})
    pd.DataFrame(records).to_csv(EVIDENCE / "quiet-controls.csv", index=False)


def manifests():
    files = sorted(WORK.glob("native/*/*/shard-*/manifest.json"))
    files.extend(sorted(WORK.glob("discovery/*/shard-*/manifest.json")))
    files.extend(sorted(WORK.glob("confirmation/*/shard-*/manifest.json")))
    inventory = {str(path.relative_to(WORK)): json.loads(path.read_text()) for path in files}
    write_json(EVIDENCE / "run-manifests.json", inventory)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--partial", action="store_true")
    args = parser.parse_args()
    vienna()
    verify(require_full=not args.partial)
    manifests()
    if not args.partial:
        region_rates()
        quiet_controls()
