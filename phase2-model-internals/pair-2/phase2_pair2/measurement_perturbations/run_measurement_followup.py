#!/usr/bin/env python3
"""Freeze and run held-out TiRex-2 temperature measurement scenarios."""

import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd

from phase2_pair2.pilot.run_phase2_pilot import ROOT, save, write_json

from .run_measurement_perturbations import (
    DEFAULT_CHECKPOINT,
    DEFAULT_OUT,
    INFERENCE_MODULES,
    content_hash,
    file_hash,
    source_hashes,
    stack,
    write_csv,
)

FOLLOWUP = ROOT / "data/tirex2-measurement-followup"
SCENARIOS = {
    "isolated": {"hours": 1, "interior_max_lag": 60, "dose": "absolute single-hour development residuals"},
    "missing": {"hours": 1, "interior_max_lag": 60, "dose": "none; replace one raw reading with NaN"},
    "adjacent": {"hours": 3, "interior_max_lag": 60, "dose": "absolute 3-hour development residual window average"},
    "persistent": {"hours": 12, "interior_max_lag": 53, "dose": "absolute 12-hour development residual window average"},
}
CODE = (*INFERENCE_MODULES, "measurement_perturbation_design.py", "measurement_perturbation_statistics.py",
        "run_measurement_followup.py")


def read_json(path):
    return json.loads(path.read_text())


def calibration_windows(residuals, hours):
    """Keep gap-free windows from one station, substation and grid point."""
    stations = ["station", "substation", "point_id"]
    residuals = residuals.sort_values([*stations, "time"])
    if residuals.duplicated([*stations, "time"]).any():
        raise ValueError("A development station-grid series contains duplicate UTC hours")
    series = residuals.groupby(stations, dropna=False, sort=False)
    elapsed = residuals.time - series.time.shift(hours - 1)
    averaged = (
        series.residual_c.rolling(hours).mean()
        .reset_index(level=stations, drop=True).reindex(residuals.index)
    )
    eligible = elapsed.eq(pd.Timedelta(hours=hours - 1)) & averaged.notna()
    magnitudes = averaged.loc[eligible].abs().to_numpy()
    if not len(magnitudes):
        raise ValueError(f"No {hours}-hour contiguous development residual windows")
    return magnitudes, {
        "windows": len(magnitudes),
        "stations": int(residuals.loc[eligible, "station"].nunique()),
        "ending_utc_dates": int(residuals.loc[eligible, "time"].dt.normalize().nunique()),
        "abs_q0_q25_q50_q75_q90_q95_q100_c": np.quantile(magnitudes, [0, .25, .5, .75, .9, .95, 1]).tolist(),
    }


def frozen_inputs(args):
    data_freeze = read_json(args.data / "freeze.json")
    cases_path = args.data / "cases.csv"
    if file_hash(cases_path) != data_freeze["case_manifest_sha256"]:
        raise ValueError("The held-out case manifest differs from the frozen design")
    for name, digest in data_freeze["weather_sha256"].items():
        if file_hash(args.data / name) != digest:
            raise ValueError(f"Held-out weather hash differs for {name}")
    return {
        "data_freeze_sha256": file_hash(args.data / "freeze.json"),
        "development_protocol_sha256": file_hash(args.development / "protocol.json"),
        "development_residual_sha256": file_hash(args.development / "reference_residuals.csv"),
        "sources_sha256": source_hashes(CODE),
        "threads": args.threads,
    }


def freeze(args):
    from .measurement_perturbation_design import _empirical_quantile

    identity = frozen_inputs(args)
    protocol = read_json(args.development / "protocol.json")
    design = read_json(args.development / "design.json")
    cases = pd.read_csv(args.data / "cases.csv", dtype={"case_id": str})
    if cases.empty or cases.case_id.duplicated().any() or cases.duplicated(["cohort", "block"]).any():
        raise ValueError("Expected one unique held-out start per weather block")
    if not ((cases.match_lag_1.between(37, 60)) & (cases.match_lag_2.between(37, 60))
            & (cases.match_lag_1 != cases.match_lag_2)).all():
        raise ValueError("A held-out start is missing its two distinct interior controls")
    residuals = pd.read_csv(args.development / "reference_residuals.csv").query("filter == 'primary'").copy()
    residuals["time"] = pd.to_datetime(residuals.time, utc=True)
    weeks = residuals.time.dt.tz_localize(None).dt.to_period("W-SUN").astype(str)
    if not weeks.isin(design["calibration"]["development_weeks"]).all() or not np.isfinite(residuals.residual_c).all():
        raise ValueError("Calibration requires finite residuals from the original development weeks")
    percentiles = cases[[f"draw_percentile_{rank}" for rank in range(1, 5)]].to_numpy()
    if not ((np.arange(4) / 4 <= percentiles) & (percentiles < (np.arange(4) + 1) / 4)).all():
        raise ValueError("Each start must reuse one frozen draw in each magnitude quartile")
    single = _empirical_quantile(residuals.residual_c.abs(), percentiles)
    np.testing.assert_allclose(single, cases[[f"dose_{i}" for i in range(1, 5)]], atol=1e-12, rtol=0)
    support = {}
    calibrations = {}
    for name, settings in SCENARIOS.items():
        kept = cases[["match_lag_1", "match_lag_2"]].max(axis=1) <= settings["interior_max_lag"]
        cases[f"{name}_eligible"] = kept
        support[name] = cases.loc[kept].groupby("cohort").size().to_dict()
        if settings["hours"] > 1:
            magnitudes, calibrations[name] = calibration_windows(residuals, settings["hours"])
            doses = _empirical_quantile(magnitudes, percentiles)
            for idx, dose in enumerate(doses.T, start=1):
                cases[f"{name}_dose_{idx}"] = dose

    destination = args.out / "scenario_protocol.json"
    if destination.exists() or (args.out / "forecasts").exists():
        raise ValueError("Use a new --out when freezing a different run; existing archives are retained")
    cases_path = args.out / "scenario_cases.csv"
    write_csv(cases_path, cases)
    frozen = {
        **identity,
        "manifest_sha256": file_hash(cases_path),
        "checkpoint": protocol["checkpoint"],
        "quantiles": protocol["quantiles"],
        "batch_size": protocol["batch_size"],
        "primary_leads": protocol["primary_leads"],
        "n_bootstrap": protocol["n_bootstrap"],
        "bootstrap_seed": protocol["bootstrap_seed"],
        "bands": protocol["bands"],
        "scenarios": SCENARIOS,
        "eligible_starts": support,
        "residual_window_calibration": calibrations,
        "window_rule": "Apply the same sign and magnitude at anchor lag and successively older sample lags.",
        "reference_scope": "A flat offset proxy scaled to station–grid disagreement window averages.",
        "revision_scenario": "Requires distinct issuance vintages for the same valid hour; unavailable.",
        "inference_row_order": "Clean then pair, magnitude quartile, sign (minus, plus), edge/interior. "
                               "Duplicate raw inputs share their first assigned row. For isolated errors, native "
                               "near and solar controls fill after primary edits when duplicates leave space in "
                               "the first batch. Pad each physical batch to 33.",
        "uncertainty_scope": "Marginal paired 95% block intervals for each cohort and scenario over leads +1–24. "
                             "Movement is checked against zero, scores against the frozen practical bands.",
    }
    write_json(destination, frozen)
    print(f"Frozen {destination} ({content_hash(frozen)})", flush=True)
    print(pd.DataFrame(support).to_string(), flush=True)


def read_frozen(args):
    protocol = read_json(args.out / "scenario_protocol.json")
    actual = frozen_inputs(args)
    if any(protocol[name] != value for name, value in actual.items()):
        raise ValueError("Held-out sources, input hashes or runtime options differ from the frozen protocol")
    path = args.out / "scenario_cases.csv"
    if file_hash(path) != protocol["manifest_sha256"]:
        raise ValueError("The scenario support or doses differ from the freeze")
    return protocol, pd.read_csv(path, dtype={"case_id": str})


def run_windows(model, history, interior, magnitudes, hours, *, missing=False):
    from .measurement_perturbation_inference import _gather, _lookup_arms, _predict

    signed = np.array([[0.]]) if missing else magnitudes[:, None] * np.array([-1, 1])
    edits = {}

    def add(lag, delta):
        if not missing and delta == 0:
            return 0
        return edits.setdefault((int(lag), float(delta)), len(edits) + 1)

    indices = _lookup_arms(interior, signed, add)
    histories = np.repeat(history[None, :], len(edits) + 1, axis=0)
    applied = np.zeros((len(histories), hours), dtype=np.float64)
    target_lags = np.full((len(histories), hours), -1, dtype=int)
    requested = np.zeros(len(histories), dtype=float)
    for (lag, delta), i in edits.items():
        lags = np.arange(lag, lag + hours)
        cols = len(history) - lags
        if np.any((lags < 33) | (lags > 64)) or not np.isfinite(history[cols]).all():
            raise ValueError("Each scenario edit needs an observed window within the older input patch")
        requested[i] = np.nan if missing else delta
        histories[i, cols] = history[cols].astype(float) + requested[i]
        applied[i] = histories[i, cols].astype(float) - history[cols]
        target_lags[i] = lags
        if missing:
            np.testing.assert_array_equal(np.isfinite(histories[i, cols]), False)
        else:
            np.testing.assert_array_equal(np.isfinite(histories[i, cols]), True)
            rounding = np.spacing(np.maximum(np.abs(history[cols]), np.abs(histories[i, cols])))
            np.testing.assert_array_less(np.abs(applied[i] - delta), rounding.astype(float) * 1.01)
        keep = np.ones(len(history), dtype=bool)
        keep[cols] = False
        np.testing.assert_array_equal(histories[i, keep], history[keep])
    raw = _predict(model, histories)
    return {
        "clean": raw["forecast"][0],
        "clean_diff": raw["diff"][0],
        "clean_pre_sort_crossings": raw["crossings"][0],
        "edited": _gather(raw["forecast"], indices),
        "edited_diff": _gather(raw["diff"], indices, fill=False),
        "edited_pre_sort_crossings": _gather(raw["crossings"], indices, fill=255),
        "edited_applied_c": _gather(applied, indices),
        "raw_row_target_lags": target_lags,
        "raw_row_requested_c": requested,
        "trial_rows": indices,
    }


def archive_path(args, case_id):
    if not case_id or not all(character.isalnum() or character in "_-" for character in case_id):
        raise ValueError(f"Invalid case ID {case_id!r}")
    return args.out / "forecasts" / (case_id + ".npz")


def infer(args, protocol, cases):
    from .measurement_perturbation_design import case_arrays, load_weather
    from .measurement_perturbation_inference import make_model, run_case

    identity = content_hash(protocol)
    weather = load_weather(args.data)
    model = make_model(args.checkpoint, args.threads, protocol["batch_size"])
    write_json(args.out / "inference_environment.json", model.settings())
    if args.limit is not None:
        cases = cases.groupby("cohort", sort=False).head(args.limit)
    for idx, row in enumerate(cases.itertuples(index=False), start=1):
        path = archive_path(args, row.case_id)
        if path.exists():
            with np.load(path, allow_pickle=False) as archive:
                if archive["identity"].item() != f"{identity}:{row.case_id}":
                    raise ValueError(f"Archive {path} belongs to another scenario protocol")
            continue
        start = perf_counter()
        if weather.times[row.o] != pd.Timestamp(row.origin):
            raise ValueError(f"Forecast hour mismatch for {row.case_id}")
        history, truth = case_arrays(weather, row)
        if not np.isfinite(history[-64:-32]).all():
            raise ValueError(f"A held-out patch reading is missing for {row.case_id}")
        controls = np.array([row.match_lag_1, row.match_lag_2])
        alternatives = np.array([[row.near_lag_1, row.near_lag_2], [row.solar_lag_1, row.solar_lag_2]], dtype=float)
        alternatives = np.nan_to_num(alternatives, nan=-1).astype(int)
        single = np.asarray([getattr(row, f"dose_{rank}") for rank in range(1, 5)], dtype=np.float32)
        fills_primary_batch = len(np.unique(single[single != 0])) == 4
        native = run_case(
            model, history, truth, np.vstack((controls, alternatives)), single, controls=not fills_primary_batch,
        )
        np.testing.assert_array_equal(native["quantiles"], protocol["quantiles"])
        arrays = {
            "identity": np.asarray(f"{identity}:{row.case_id}"), "history": history,
            "truth": truth, "quantiles": native["quantiles"], "interior_lags": controls,
        }
        for scenario, settings in SCENARIOS.items():
            if not getattr(row, f"{scenario}_eligible"):
                continue
            if scenario == "isolated":
                result, doses = native, single
            elif scenario == "missing":
                doses = np.zeros(1, dtype=float)
                result = run_windows(model, history, controls, doses, 1, missing=True)
            else:
                doses = np.asarray([getattr(row, f"{scenario}_dose_{rank}") for rank in range(1, 5)], dtype=np.float32)
                result = run_windows(model, history, controls, doses, settings["hours"])
            arrays[f"{scenario}_doses"] = doses
            arrays.update({f"{scenario}_{name}": result[name] for name in (
                "clean", "edited", "clean_diff", "edited_diff", "clean_pre_sort_crossings",
                "edited_pre_sort_crossings", "edited_applied_c",
            )})
            for name in ("raw_row_target_lags", "raw_row_requested_c", "trial_rows"):
                if name in result:
                    arrays[f"{scenario}_{name}"] = result[name]
        save(path, **arrays)
        if idx == 1 or idx % 10 == 0 or idx == len(cases):
            print(f"Held-out inference {idx}/{len(cases)} {row.case_id} {perf_counter() - start:.2f} s", flush=True)


def score_results(args, protocol, cases):
    from .measurement_perturbation_statistics import score

    identity = content_hash(protocol)
    records = []
    for case_id in cases.case_id:
        path = archive_path(args, case_id)
        with np.load(path, allow_pickle=False) as archive:
            if archive["identity"].item() != f"{identity}:{case_id}":
                raise ValueError(f"Archive {path} belongs to another scenario protocol")
            records.append({name: archive[name] for name in archive.files})
    tables = []
    diagnostics = []
    for name in SCENARIOS:
        selected = cases[f"{name}_eligible"]
        if not selected.any():
            continue
        group = cases.loc[selected].reset_index(drop=True)
        subset = [record for record, keep in zip(records, selected, strict=True) if keep]
        fields = (
            "clean", "edited", "doses", "clean_pre_sort_crossings", "edited_pre_sort_crossings",
            "clean_diff", "edited_diff",
        )
        clean, edited, doses, clean_crossing, edit_crossing, clean_diff, edit_diff = [
            stack(subset, f"{name}_{key}") for key in fields
        ]
        result = score(
            group, np.asarray(protocol["quantiles"]), stack(subset, "truth"), clean, edited, doses, protocol["bands"],
            n_bootstrap=protocol["n_bootstrap"], seed=protocol["bootstrap_seed"],
            clean_crossings=clean_crossing, edited_crossings=edit_crossing,
        )
        tables.append(pd.concat((result.primary, result.intervals)).assign(scenario=name))
        native = stack(subset, "isolated_clean")
        switched = (edit_diff != clean_diff[:, None, None, None, None]).any(axis=(1, 2, 3, 4))
        clean_delta = np.abs(clean - native).max(axis=(1, 2))
        for cohort, part in group.groupby("cohort"):
            diagnostics.append({
                "scenario": name, "cohort": cohort, "originals_with_differencing": int(clean_diff[part.index].sum()),
                "starts_with_branch_switch": int(switched[part.index].sum()),
                "max_clean_minus_isolated_clean_c": float(clean_delta[part.index].max()),
            })
    output = args.out / "results"
    write_csv(output / "primary.csv", pd.concat(tables, ignore_index=True))
    write_csv(output / "diagnostics.csv", pd.DataFrame(diagnostics))
    write_json(output / "summary.json", {
        "protocol_identity": identity,
        "archives_sha256": {case: file_hash(archive_path(args, case)) for case in cases.case_id},
        "results_sha256": {name: file_hash(output / name) for name in ("primary.csv", "diagnostics.csv")},
    })
    print(f"Scored {len(records)} held-out case archives in {output}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("freeze", "infer", "score"))
    parser.add_argument("--data", type=Path, default=FOLLOWUP)
    parser.add_argument("--out", type=Path, default=FOLLOWUP)
    parser.add_argument("--development", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--limit", type=int, help="Infer at most this many cases per cohort for a smoke run.")
    args = parser.parse_args()
    if args.threads < 1 or (args.limit is not None and (args.stage != "infer" or args.limit < 1)):
        parser.error("Use positive threads and an optional positive inference-only limit")
    if args.stage == "freeze":
        freeze(args)
        return
    protocol, cases = read_frozen(args)
    if args.stage == "infer":
        infer(args, protocol, cases)
    else:
        score_results(args, protocol, cases)


if __name__ == "__main__":
    main()
