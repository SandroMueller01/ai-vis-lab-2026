"""Measure how the weather forecasts change as local cooling enters the history."""

import argparse
import os
from pathlib import Path
from types import SimpleNamespace

os.environ["TORCHDYNAMO_DISABLE"] = "1"

import numpy as np
import pandas as pd
import torch

from phase2_pair2.pilot.pilot_experiments import CHECKPOINT_SHA256, Model
from phase2_pair2.pilot.run_phase2_pilot import write_json

from .covariate_front_vienna import BASE_CHECKPOINT
from .covariate_front_weather import ARTIFACTS, CONTEXT, ROOT, Weather15, cluster_stats

OFFSETS = (-12, -6, -3, 0, 3, 6, 12)
ARMS = {"A": "Target only", "P": "Local pressure", "U": "Upstream rings"}
SLOT_BAND = 8


def forecast_issuances(model, weather, cases):
    for offset in OFFSETS:
        arms = tuple(ARMS) if offset <= -6 else ("A",)
        for arm in arms:
            samples = []
            for row in cases.itertuples(index=False):
                origin = row.onset_idx + offset
                issue = SimpleNamespace(o=origin, point_id=row.point_id)
                target, past, future = weather.history(issue, arm, safe=True)
                samples.append(model.series(target, past, future))
            predictions, branches = model.forecast(samples)
            for row, quantiles, differenced in zip(cases.itertuples(index=False), predictions, branches):
                column = weather.columns[row.point_id]
                relative = offset + np.arange(24)
                observed = weather.raw["T2M"][row.onset_idx + relative, column]
                # Diagnose the trajectory with the actual observed temperature. Scoring
                # only uses forecastable windows on the same event-relative clock.
                cooling = np.nan
                if relative[0] <= -6 and relative[-1] >= 6:
                    before = quantiles[1, (relative >= -6) & (relative <= -1)]
                    after = quantiles[1, (relative >= 0) & (relative <= 6)]
                    cooling = before.mean() - after.mean()
                since_onset = weather.raw["T2M"][row.onset_idx:row.onset_idx + max(0, offset), column]
                anchor = weather.raw["T2M"][row.onset_idx, column]
                visible = np.isfinite(since_onset).any() and np.nanmin(since_onset) <= anchor - 1
                for lead, (hour, truth, q10, q50, q90) in enumerate(zip(relative, observed, *quantiles), start=1):
                    yield {
                        "case_id": row.case_id, "system": row.system, "split": row.split,
                        "offset_h": offset, "lead_h": lead, "event_hour": hour, "arm": arm,
                        "differenced": differenced, "cooling_c": cooling, "observed_c": truth,
                        "q10_c": q10, "q50_c": q50, "q90_c": q90, "local_drop_seen": visible,
                    }


def matched_natural_slots(weather, manifest, replay, out):
    """Compare older warning pulses just on either side of the same patch boundary."""
    front = manifest[manifest.cohort.eq("front") & manifest.warning_pairs.gt(0)].copy()

    def previous_flag_lag(row):
        column = weather.columns[row.point_id]
        start = row.o - CONTEXT
        # The current onset-minus-12 h flag is at lag 6 and has no natural
        # across-station slot variation under this fixed issuance schedule.
        prior = np.flatnonzero(weather.flags["B"][start:row.o - 6, column])
        return CONTEXT - prior[-1] if len(prior) else np.nan

    front["history_lag"] = [previous_flag_lag(row) for row in front.itertuples(index=False)]
    front = front[front.history_lag.gt(32)].copy()
    front["boundary"] = (front.history_lag / 32).round().astype(int) * 32
    front["distance"] = front.history_lag - front.boundary
    front["has_near"] = front.n_near.gt(0)
    candidate_groups = ["system", "boundary", "warning_pairs", "early_upstream", "has_near"]
    front = front[front.distance.between(1 - SLOT_BAND, SLOT_BAND)]
    scores = replay.loc[replay.setup.isin(("B", "C"))].pivot(index="case_id", columns="setup", values="cooling_c")
    if not {"B", "C"}.issubset(scores.columns):
        raise ValueError("The natural-slot comparison requires complete B and C replay results")
    deltas = scores.B - scores.C
    pairs = []
    for (system, boundary, count, early_upstream, has_near), group in front.groupby(candidate_groups):
        left = group[group.distance.le(0)]
        right = group[group.distance.gt(0)]
        nearby = []
        for newer in left.itertuples(index=False):
            for older in right.itertuples(index=False):
                lag_distance = older.history_lag - newer.history_lag
                pressure = abs(newer.pressure_change_12h_at_issuance_hpa - older.pressure_change_12h_at_issuance_hpa)
                drop = abs(newer.drop_c - older.drop_c)
                if lag_distance <= SLOT_BAND and pressure <= 3 and drop <= 2.5:
                    nearby.append((lag_distance, pressure, drop, newer.case_id, older.case_id))
        used = set()
        for distance, pressure, drop, new, old in sorted(nearby):
            if new in used or old in used or not np.isfinite(deltas.reindex([new, old])).all():
                continue
            used.update([new, old])
            cases = group.set_index("case_id")
            pairs.append({
                "system": system, "split": cases.loc[new, "split"], "historical_warning_pairs": count,
                "early_upstream": early_upstream, "near_ring": has_near,
                "newer_case": new, "older_case": old, "boundary_lag_h": boundary,
                "newer_lag_h": cases.loc[new, "history_lag"], "older_lag_h": cases.loc[old, "history_lag"],
                "lag_separation_h": distance, "pressure_difference_hpa": pressure, "drop_difference_c": drop,
                "newer_B_minus_C_c": deltas[new], "older_B_minus_C_c": deltas[old],
                "paired_cooling_change_c": deltas[old] - deltas[new],
            })
    if not pairs:
        raise ValueError("No complete natural slot matches under the prespecified criteria")
    pairs = pd.DataFrame(pairs)
    pairs.to_csv(out / "natural_slot_pairs.csv", index=False)
    summary = [
        {"split": split, **cluster_stats(rows.paired_cooling_change_c.to_numpy(), rows.system.to_numpy())}
        for split, rows in pairs.groupby("split")
    ]
    pd.DataFrame(summary).to_csv(out / "natural_slot_summary.csv", index=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=ROOT / "data/austria_15km")
    parser.add_argument("--cases", type=Path, default=ARTIFACTS.parent / "trace/trace_cases.csv")
    parser.add_argument("--checkpoint", type=Path, default=BASE_CHECKPOINT)
    parser.add_argument("--out", type=Path, default=ARTIFACTS.parent / "issuance")
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--matched-slots", action="store_true", help="Summarize natural slots from cached B/C replays")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(args.threads)
    weather = Weather15(args.data)
    if args.matched_slots:
        manifest = pd.read_csv(ARTIFACTS / "manifest.csv")
        replay = pd.read_csv(ARTIFACTS / "replay_by_case.csv")
        matched_natural_slots(weather, manifest, replay, args.out)
        return
    cases = pd.read_csv(args.cases)
    assert cases.groupby("system").size().max() == 1
    model = Model(args.checkpoint, batch_size=12)
    write_json(args.out / "settings.json", {
        **model.settings(), "checkpoint_sha256": CHECKPOINT_SHA256, "offsets_h": list(OFFSETS),
        "rows": list(ARMS), "support": cases.groupby("split").size().to_dict(),
        "local_drop_seen": "An observation from onset through the last available hour is >=1 °C cooler than at onset.",
    })
    rows = pd.DataFrame(forecast_issuances(model, weather, cases))
    rows.to_csv(args.out / "forecasts.csv", index=False)


if __name__ == "__main__":
    main()
