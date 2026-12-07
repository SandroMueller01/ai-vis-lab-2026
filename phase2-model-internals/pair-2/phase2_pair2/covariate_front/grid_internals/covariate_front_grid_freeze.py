"""Freeze historical samples, computations and decision criteria before replay."""

import numpy as np
import pandas as pd

from phase2_pair2.covariate_front.generalization.covariate_front_generalization import OUT, sha, write_json
from phase2_pair2.pilot.pilot_experiments import CHECKPOINT_REVISION, CHECKPOINT_SHA256, SOURCE_REVISION
from phase2_pair2.source_provenance import source_digest

from .covariate_front_grid_batch import PAST_ARMS, PULSE_ARMS
from .covariate_front_grid_internals import ARCHIVES, EVIDENCE, HISTORICAL, WORK
from .covariate_front_grid_interventions import MINIMUM, SEED


def main():
    destination = EVIDENCE / "confirmation.json"
    if destination.exists():
        raise FileExistsError(destination)
    paths = {archive: WORK / "confirmation" / archive / "sample.parquet" for archive in HISTORICAL}
    cohort = pd.concat(map(pd.read_parquet, paths.values()), ignore_index=True)
    if cohort.start_id.duplicated().any() or any((WORK / "confirmation").glob("*/shard-*/*.parquet")):
        raise ValueError("Freeze needs a unique sample and unopened replication outcomes")
    names = (
        "covariate_front_grid_batch.py", "covariate_front_grid_interventions.py",
        "covariate_front_grid_internals.py", "covariate_front_grid_scores.py",
        "covariate_front_grid_probes.py", "covariate_front_upwind_boundary.py",
        "covariate_front_upwind_hooks.py", "covariate_front_upwind_route.py",
        "covariate_front_upwind_timing.py", "covariate_front_trace.py",
    )
    specs = []
    for (archive, kind), rows in cohort.groupby(["archive", "kind"]):
        weights = rows.groupby("system").model_weight.sum()
        specs.append({"archive": archive, "kind": kind, "draws": len(rows),
                      "system_groups": len(weights), "effective_system_groups": float(weights.sum()**2/weights.pow(2).sum())})
    wave_size, wave_seed = 192, SEED + 2907
    waves = []
    for archive, path in paths.items():
        frame = pd.read_parquet(path)
        if len(frame) != 670:
            raise ValueError(f"Expected 670 frozen sample rows in {archive}")
        order = np.random.default_rng(wave_seed + ARCHIVES.index(archive)).permutation(len(frame))
        for kind, rows in frame.iloc[order[:wave_size]].groupby("kind"):
            w = rows.groupby("system").model_weight.sum()
            waves.append({"archive": archive, "kind": kind, "starts": len(rows),
                          "systems": len(w), "effective_systems": float(w.sum()**2 / w.pow(2).sum())})
    write_json(destination, {
        "scope": "Historical 15 km replication on 2022–23 and 2025–26 INCA archives",
        "seed": SEED, "minimum_meaningful_mae_gain_c": MINIMUM,
        "native_weak_warm_error_c": .20, "timely_tolerance_hours": 3,
        "score_window_hours": 7, "primary_contrast": "verified-time observed pulse vs paired shifted pulse",
        "forecast_error_reference": "target-only q50",
        "timing_control": "difference of cue–sham effects at verified and fitted clocks on identical donor support",
        "intervention_site": "all-layer reverse-cell input prefix before receiver token 63",
        "sensitivity": ["historical calendar archive", "reserved target blocks", "catalog-linked groups",
                        "lead bands", "offset zero available", "quiet starts"],
        "claim_criteria": [
            "Both historical archives agree in the direction of MAE benefit.",
            "The pooled interval supports a benefit and the pooled MAE gain reaches 0.20 °C.",
            "Timing controls, reverse blocking and stored-prefix swaps identify a specific computation.",
            "Quiet windows and matched sham edits support specificity to local fronts.",
            "A grid-miss mechanism needs a separate bridge to forecast-relevant information at issue.",
        ],
        "precision_plan": {
            "prior_replay_front_n": 679, "prior_replay_quiet_n": 336,
            "prior_active_system_sd_c": .795, "minimum_effective_groups_for_020_half_width": 61,
            "note": "The variance proxy comes from the active network pulse replay and may differ for timing interventions.",
        },
        "sample_summary": specs,
        "evaluation_starts_per_archive": wave_size,
        "wave_seed": wave_seed, "wave_p": wave_size/670, "evaluation_summary": waves,
        "parity_fallback": "Use the pinned scalar path when numerical parity fails in a batch.",
        "samples": {archive: sha(path) for archive, path in paths.items()},
        "source_cohorts": {archive: sha(OUT / f"starts-{archive}.parquet") for archive in HISTORICAL},
        "scripts": {name: source_digest(name) for name in names},
        "protocol_sha256": sha(EVIDENCE / "protocol.md"),
        "pinned_source_commit": SOURCE_REVISION, "checkpoint_revision": CHECKPOINT_REVISION,
        "checkpoint_sha256": CHECKPOINT_SHA256,
        "required_past_arms": list(PAST_ARMS), "required_pulse_arms": list(PULSE_ARMS),
        "expected_outputs": ["manifest.json", "preflight.json", "parquet forecasts and keyed JSON mask checks per shard"],
    })


if __name__ == "__main__":
    main()
