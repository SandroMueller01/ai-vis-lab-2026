"""Publish the compact, cache-backed measurement perturbation notebook results."""

import hashlib
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

from phase2_pair2.pilot.run_phase2_pilot import write_json

from .measurement_perturbation_statistics import score, score_sweep, score_variants

FIGURE_FILES = {
    "trials": "01_three_forecasts.png", "dose": "02_dose_response.png",
    "sweep": "03_slot_lead_sweep.png", "calibration": "04_calibration.png",
}


def json_value(value):
    """Convert NumPy scalars and arrays to portable strict JSON values."""
    if isinstance(value, dict):
        return {str(k): json_value(v) for k, v in value.items()}
    if isinstance(value, (list, tuple, np.ndarray)):
        return [json_value(v) for v in value]
    if isinstance(value, np.generic):
        return json_value(value.item())
    if isinstance(value, float) and not np.isfinite(value):
        return None
    if isinstance(value, Path):
        return str(value)
    return value


def stack(records, key):
    return np.stack([record[key] for record in records])


def optional_forecasts(records, key, *, arms_key=None, single_arm=None):
    """Align optional archives to the primary case axis with explicit missing rows."""
    names = [name for row in records for name in row.get(arms_key, [])] if arms_key else [single_arm]
    forecasts = {}
    for name in sorted(set(names)):
        example = next(row[key] for row in records if key in row)
        trailing = example.shape[1:] if arms_key else example.shape
        data = np.full((len(records), *trailing), np.nan, dtype=records[0]["edited"].dtype)
        for i, row in enumerate(records):
            if key not in row:
                continue
            if arms_key:
                indices = np.flatnonzero(row[arms_key] == name)
                if len(indices):
                    data[i] = row[key][indices.item()]
            else:
                data[i] = row[key]
        forecasts[str(name)] = data
    return forecasts


def validate_reduction(cases, quantiles, truth, clean, edited, primary):
    """Cross-check reported contrasts from raw forecasts with a direct calculation."""
    median = int(np.flatnonzero(np.isclose(quantiles, 0.5)).item())
    for cohort, group in cases.groupby("cohort"):
        block_scores = []
        for _, block in group.groupby("block"):
            positions = block.index.to_numpy()
            y = truth[positions, :24]
            fc = edited[positions, ..., :24, :].astype(np.float64)
            original = clean[positions, :24, median].astype(np.float64)
            error = y[:, None, None, None, None, :, None] - fc
            movement = np.abs(fc[..., median] - original[:, None, None, None, None, :])
            mae = np.abs(error[..., median])
            pinball = np.where(error >= 0, quantiles * error, (1 - quantiles) * -error)
            block_scores.append((
                movement.mean(axis=(0, 1, 2, 3, 5)),
                mae.mean(axis=(0, 1, 2, 3, 5)),
                pinball.mean(axis=(0, 1, 2, 3, 5, 6)),
                (error < 0).mean(axis=(0, 1, 2, 3, 5)),
            ))
        pairs = [np.mean([block[i] for block in block_scores], axis=0) for i in range(4)]
        pairs[-1] = np.abs(pairs[-1] - quantiles).mean(axis=1)
        for metric, pair in zip(("movement", "mae", "pinball", "calibration"), pairs):
            saved = primary.loc[(primary.cohort == cohort) & (primary.metric == metric), "contrast"].item()
            np.testing.assert_allclose(pair[0] - pair[1], saved, rtol=2e-6, atol=1e-7, err_msg=f"{cohort} {metric}")


def diagnostics(cases, records):
    """Report preprocessing and crossing support using the same weather weights."""
    rows = []
    for cohort, group in cases.groupby("cohort"):
        original_diff = stack([records[i] for i in group.index], "clean_diff").astype(bool)
        edited_diff = stack([records[i] for i in group.index], "edited_diff").astype(bool)
        switched = edited_diff != original_diff[:, None, None, None, None]
        native_crossings = stack([records[i] for i in group.index], "clean_pre_sort_crossings")[:, :24] > 0
        edit_crossings = stack([records[i] for i in group.index], "edited_pre_sort_crossings")[..., :24] > 0
        metrics = pd.DataFrame({
            "block": group.block,
            "original_pre_sort_crossing_rate": native_crossings.mean(axis=1),
            "end_pre_sort_crossing_rate": edit_crossings[..., 0, :].mean(axis=(1, 2, 3, 4)),
            "interior_pre_sort_crossing_rate": edit_crossings[..., 1, :].mean(axis=(1, 2, 3, 4)),
            "differencing_switch_rate": switched.mean(axis=(1, 2, 3, 4)),
        })
        rows.append({
            "cohort": cohort, "starts": len(group), "differenced_originals": int(original_diff.sum()),
            "cases_with_branch_switch": int(switched.any(axis=(1, 2, 3, 4)).sum()),
            "native_forecast_rows": int(sum(records[i]["native_forecast_rows"] for i in group.index)),
            **metrics.groupby("block").mean().mean().to_dict(),
        })
    return pd.DataFrame(rows)


def mechanism_check(cases, quantiles, truth, clean, variants, bands, robustness, options):
    """Check recovery relative to the equalized arm on exactly the mechanism cases."""
    if "equalized" not in variants or "restored" not in variants:
        return None, ""
    valid = np.isfinite(variants["equalized"][..., :24, :]).all(axis=(1, 2, 3, 4, 5, 6))
    if not valid.any():
        return None, ""
    recovery = score_variants(
        cases.loc[valid], quantiles, truth[valid], clean[valid], variants["equalized"][valid],
        {"restored vs equalized": variants["restored"][valid]}, bands, **options,
    )
    notes = []
    for row in recovery[recovery.metric.eq("movement")].itertuples():
        cohort = row.cohort.replace("_", "-")
        intervention = robustness[
            robustness.cohort.eq(row.cohort) & robustness.metric.eq("movement") & robustness.variant.eq("equalized")
        ].iloc[0]
        if intervention.change_high < 0 and row.change_low > 0 and intervention.native_contrast > 0:
            notes.append(f"Equalizing norms reduced the {cohort} movement contrast, and restoration increased it.")
        else:
            notes.append(f"The {cohort} intervals leave the equalization and restoration sequence unresolved.")
    return recovery, " ".join(notes)


def describe_design(design, split):
    support = design["case_counts"]
    pilot = support["pilot"]
    n_development = sum(item["cases"] for item in pilot.values())
    matched = sum(item["matched_cases"] for item in pilot.values())
    pilot_note = (
        f"All {n_development} development starts contribute original forecasts. "
        f"{matched} pass both matching calipers for paired development comparisons."
    )
    parts = [pilot_note]
    if split == "evaluation":
        evaluation = support["evaluation"]
        counts = sum(item["cases"] for item in evaluation.values())
        embargoed = sum(item["full_history_embargo_cases"] for item in evaluation.values())
        ordinary = evaluation["ordinary"]["max_history_overlap_hours"]
        front = evaluation["pre_front"]["max_history_overlap_hours"]
        parts.append(f"The pilot and evaluation verification windows are disjoint through lead +64. "
                     f"The full 672-hour embargo was feasible for {embargoed} of {counts} evaluation starts "
                     f"while retaining all eligible blocks. Remaining history overlap reaches {ordinary} h "
                     f"for ordinary starts and {front} h for pre-front starts.")
        available = design["weather"]["labeled_fronts"]
        blocks = evaluation["pre_front"]["blocks"]
        parts.append(f"The held-out cohort retains {blocks} of the {available} labeled fronts after development "
                     f"and eligibility exclusions. These {blocks} systems set the uncertainty scale for that cohort.")
    return " ".join(parts)


def reference_support(design):
    metadata = design["calibration"]
    rows = []
    for name, support in metadata["filter_support"].items():
        cuts = support["absolute_q0_q25_q50_q75_q90_q95_q100_c"]
        km, elevation = metadata["geometry_filters_km_m"][name]
        rows.append({
            "filter": name, "limit_km": km, "elevation_limit_m": elevation,
            "station_hours": support["observations"], "stations": support["stations"],
            "development_dates": support["unique_dates"],
            **{f"abs_p{pct}_c": cuts[index] for index, pct in enumerate((0, 25, 50, 75, 90, 95, 100))},
        })
    return pd.DataFrame(rows)


def report(args, split, cases, records, quantiles, design):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from .measurement_perturbation_figures import (
        figure_calibration,
        figure_dose,
        figure_sweep,
        figure_takeaways,
        figure_trials,
        opening_sentence,
    )
    from .measurement_perturbation_statistics import development_bands
    from .run_measurement_perturbations import N_BOOTSTRAP, SEED, read_json

    protocol = read_json(args.out / "protocol.json") if (args.out / "protocol.json").is_file() else {}
    if split == "evaluation" and not protocol:
        raise ValueError("A frozen protocol is required for holding out evaluation results")
    bands = protocol.get("bands")
    if bands is None:
        bands = development_bands(cases, quantiles, stack(records, "truth"), stack(records, "clean"))
    selected = np.array(["edited" in row for row in records])
    cases = cases.loc[selected].reset_index(drop=True)
    records = [row for row, keep in zip(records, selected) if keep]
    truth, clean, edited, doses, history = (
        stack(records, key) for key in ("truth", "clean", "edited", "magnitudes_c", "history")
    )
    options = {"n_bootstrap": protocol.get("n_bootstrap", N_BOOTSTRAP), "seed": protocol.get("bootstrap_seed", SEED)}
    result = score(
        cases, quantiles, truth, clean, edited, doses, bands,
        clean_crossings=stack(records, "clean_pre_sort_crossings"),
        edited_crossings=stack(records, "edited_pre_sort_crossings"), **options,
    )
    validate_reduction(cases, quantiles, truth, clean, edited, result.primary)

    variants = {}
    for key, name in (("near_edited", "near-edge controls"), ("same_edited", "same-hour controls"),
                      ("signed_edited", "empirical signed errors")):
        if any(key in row for row in records):
            variants.update(optional_forecasts(records, key, single_arm=name))
    for key, names in (("embedding_forecasts", "embedding_arms"), ("fixed_forecasts", "fixed_arms")):
        if any(key in row for row in records):
            variants.update(optional_forecasts(records, key, arms_key=names))
    robustness = score_variants(cases, quantiles, truth, clean, edited, variants, bands, **options)
    recovery, robustness_notes = mechanism_check(
        cases, quantiles, truth, clean, variants, bands, robustness, options,
    )
    has_sweep = np.array(["sweep" in row for row in records])
    sweep = None
    if has_sweep.any():
        subset = [row for row, present in zip(records, has_sweep) if present]
        sweep = score_sweep(cases[has_sweep], quantiles, truth[has_sweep], clean[has_sweep],
                            stack(subset, "sweep"), stack(subset, "sweep_magnitudes_c"))
    tables = {
        "primary": result.primary, "dose": result.dose, "sign": result.sign, "reliability": result.reliability,
        "interval_metrics": result.intervals, "sensitivity": result.sensitivity, "robustness": robustness,
        "matched_leads": result.lead, "sweep": sweep, "diagnostics": diagnostics(cases, records),
        "mechanism_recovery": recovery,
        "reference_filters": reference_support(design),
        "matching_balance": pd.read_csv(args.out / "balance.csv"),
        "eligibility": pd.read_csv(args.out / "eligibility.csv"),
        "front_audit": pd.read_csv(args.out / "front_audit.csv"),
    }
    destination = args.report_dir / "pilot" if split == "pilot" else args.report_dir
    destination.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=destination) as temporary:
        temporary = Path(temporary)
        for name, table in tables.items():
            if table is not None and not table.empty:
                table.to_csv(temporary / f"{name}.csv", index=False)
        make_figures = {
            "trials": lambda: figure_trials(result, quantiles, truth, clean, edited, doses, histories=history),
            "dose": lambda: figure_dose(result),
            "sweep": lambda: figure_sweep(sweep, result),
            "calibration": lambda: figure_calibration(result),
        }
        for name, make in make_figures.items():
            figure = make()
            figure.savefig(temporary / FIGURE_FILES[name], dpi=135, bbox_inches="tight")
            plt.close(figure)
        summary = {
            "split": split, "answer": opening_sentence(result) if split == "evaluation" else (
                "The development pilot verifies the paired experiment and leaves the held-out question open."
            ),
            "takeaways": dict(zip(FIGURE_FILES, figure_takeaways(result, sweep), strict=True)),
            "protocol": protocol, "design": design, "robustness_notes": robustness_notes,
            "design_notes": describe_design(design, split),
            "cohorts": cases.groupby("cohort").agg(
                starts=("case_id", "size"), grid_points=("point_id", "nunique"), blocks=("block", "nunique"),
                earliest_origin=("origin", "min"), latest_origin=("origin", "max"),
            ).astype({"earliest_origin": str, "latest_origin": str}).to_dict(orient="index"),
            "figures": {name: filename for name, filename in FIGURE_FILES.items() if (temporary / filename).is_file()},
            "engineering": read_json(args.out / "engineering.json"),
            "sha256": {file.name: hashlib.sha256(file.read_bytes()).hexdigest() for file in temporary.iterdir()},
        }
        write_json(temporary / "summary.json", json_value(summary))
        for filename in [*summary["sha256"], "summary.json"]:
            (temporary / filename).replace(destination / filename)
    print(result.primary.to_string(index=False), flush=True)
    print(f"Published {split} report in {destination}", flush=True)
