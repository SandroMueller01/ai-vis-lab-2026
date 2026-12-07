"""Summarize paired TiRex-2 probe responses and regenerate the figures."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from .run import OUT, SEED, read_split, write_json

PRIMARY_AMPLITUDE = 0.125
FLOOR_C = 1e-4
PRIMARY_LEADS = tuple(range(1, 25))
FIGURE_NAMES = (
    "01_hourly_saliency",
    "02_embedding_readout",
    "03_embedding_interventions",
    "04_recurrent_transport",
    "05_patch_and_weather_phase",
)


def records(out, suite, split, profiles=("full", "confirm", "detail", "core", "screen", "gradient")):
    """Load one result per case; a richer profile takes precedence."""
    found = {}
    _, design = read_split(out)
    for profile in profiles:
        for path in sorted((out / suite / split / profile).glob("*.npz")):
            if path.stem in found:
                continue
            with np.load(path, allow_pickle=False) as archive:
                metadata = json.loads(archive["case_metadata"].item())
                signature = json.loads(archive["run_signature"].item())
                if signature["split_id"] != design["split_id"]:
                    raise ValueError(f"{path} differs from the frozen design")
                if metadata["case_id"] != path.stem or metadata["split"] != split:
                    raise ValueError(f"{path} does not match its saved case and split")
                found[path.stem] = (metadata, {key: archive[key] for key in archive.files})
    return list(found.values())


def patch_metrics(response, floor=FLOOR_C):
    """Calculate mean absolute sensitivity, newest-slot excess, and edge ratio.

    Input axes end in [slot, lead], with the newest slot first. A complete case
    patch is the observation unit for these quantities.
    """
    if response.shape[-2] != 32:
        raise ValueError("A primary comparison must cover all 32 slots")
    complete = np.isfinite(response).all(axis=(-1, -2))
    magnitude = np.where(np.isfinite(response), np.abs(response), 0.0).mean(axis=-1)
    mean = np.where(complete, magnitude.mean(axis=-1), np.nan)
    edge = np.where(complete, magnitude[..., :2].mean(axis=-1), np.nan)
    ratio = np.full(mean.shape, np.nan)
    np.divide(edge, mean, out=ratio, where=mean >= floor)
    return mean, edge - mean, ratio


def embedding_metrics(archives):
    rows = []
    for metadata, archive in archives:
        names = archive["interventions"].astype(str)
        primary = np.flatnonzero(np.isclose(archive["amplitudes"], PRIMARY_AMPLITUDE))
        if not primary.size:
            continue
        lead_indices = np.flatnonzero(np.isin(archive["leads"], PRIMARY_LEADS))
        if len(lead_indices) != len(PRIMARY_LEADS):
            raise ValueError("Primary finite contrasts require all 24 forecast leads")
        forecast = archive["forecast"][primary[0]]
        centered = (forecast[:, :, 1] - forecast[:, :, 0]) / 2
        means, excesses, ratios = patch_metrics(centered[..., lead_indices])
        for method, name in enumerate(names):
            for patch, age in enumerate(archive["ages"]):
                rows.append(
                    {
                        **metadata,
                        "method": name,
                        "age": int(age),
                        "mean_abs_c": means[method, patch],
                        "excess_c": excesses[method, patch],
                        "ratio": ratios[method, patch],
                        "weak": bool(np.isfinite(means[method, patch]) and means[method, patch] < FLOOR_C),
                    }
                )
    return pd.DataFrame(rows)


def embedding_diagnostics(archives):
    rows = []
    for metadata, archive in archives:
        residual = archive["jacobian_residual"]
        nonlinear = archive["jacobian_mlp"]
        grad = archive["jacobian_readout"][:, archive["jacobian_leads"] <= 24]
        for i, age in enumerate(archive["ages"]):
            if not archive["valid_patch"][i]:
                continue
            for name, vectors in (("residual", residual), ("mlp", nonlinear), ("total", residual + nonlinear)):
                length = np.linalg.norm(vectors[i], axis=-1)
                projected = np.einsum("ld,sd->ls", grad[i], vectors[i])
                projection = np.abs(projected).mean(axis=0)
                rows.append(
                    {
                        **metadata,
                        "branch": name,
                        "age": age,
                        "realized_diff": bool(archive["diff"]),
                        "slot_norm_ratio": np.mean(length[:2]) / np.mean(length),
                        "projected_ratio": np.mean(projection[:2]) / np.mean(projection),
                        "projected_excess_c_per_scaled_unit": np.mean(projection[:2]) - np.mean(projection),
                        "replay_max_abs_c": archive["replay_max_abs_c"][i],
                        "raw_gradient_residual_max": np.max(np.abs(archive["raw_terms"][-1])),
                    }
                )
    return pd.DataFrame(rows)


def intervention_checks(archives):
    transfers, weights, interactions = [], [], []
    for metadata, archive in archives:
        primary = np.flatnonzero(np.isclose(archive["amplitudes"], PRIMARY_AMPLITUDE))
        if not primary.size:
            continue
        lead = np.isin(archive["leads"], PRIMARY_LEADS)
        arms = archive["forecast"][primary[0]]
        response = np.abs((arms[..., 1, :, :] - arms[..., 0, :, :]) / 2)[..., lead].mean(axis=-1)
        target = archive["permutation"][:2] - 1
        phase = (np.arange(2) + int(archive["phase_shift_slots"])) % 32
        for i, method in enumerate(archive["interventions"].astype(str)):
            for j, age in enumerate(archive["ages"]):
                profile = response[i, j]
                if not np.isfinite(profile).all():
                    continue
                transfers.append(
                    {
                        **metadata,
                        "method": method,
                        "age": age,
                        "newest_two_c": profile[:2].mean(),
                        "swap_targets_c": profile[target].mean(),
                        "phase_targets_c": profile[phase].mean(),
                        "peak_slot": int(np.argmax(profile)) + 1,
                    }
                )
        methods = archive["interventions"].astype(str).tolist()
        factorial = ("native", "residual_swap", "mlp_swap", "full_swap")
        if all(name in methods for name in factorial):
            base, residual, mlp, joint = (arms[methods.index(name)] for name in factorial)
            # Factorial contrast on signed, centered output before measuring magnitudes.
            joint_response = joint - residual - mlp + base
            effect = (joint_response[:, 1] - joint_response[:, 0]) / 2
            mean, excess, ratio = patch_metrics(effect[..., lead])
            for j, age in enumerate(archive["ages"]):
                if np.isfinite(mean[j]):
                    interactions.append(
                        {
                            **metadata,
                            "age": age,
                            "mean_abs_c": mean[j],
                            "excess_c": excess[j],
                            "ratio": ratio[j],
                        }
                    )
        if "weight_forecast" not in archive:
            continue
        forecast = archive["weight_forecast"]
        effect = ((forecast[:, :, 33:] - forecast[:, :, 1:33]) / 2)[..., lead]
        mean, excess, ratio = patch_metrics(effect)
        for method, name in enumerate(archive["weight_edit_names"].astype(str)):
            for j, dose in enumerate(archive["weight_doses"]):
                weights.append(
                    {
                        **metadata,
                        "method": name,
                        "dose": dose,
                        "mean_abs_c": mean[method, j],
                        "excess_c": excess[method, j],
                        "ratio": ratio[method, j],
                        "clean_forecast_max_drift_c": np.abs(forecast[method, j, 0] - forecast[method, 0, 0]).max(),
                        "clean_token_mean_drift": archive["weight_clean_token_drift"][method, j].mean(),
                    }
                )
    return pd.DataFrame(transfers), pd.DataFrame(weights), pd.DataFrame(interactions)


def block_estimate(frame, value, block="block", seed=SEED, n=5000):
    """Equal-weight the weather blocks and bootstrap independently sampled blocks."""
    units = frame.groupby(block)[value].mean().dropna().to_numpy()
    if not len(units):
        return {"estimate": np.nan, "lower": np.nan, "upper": np.nan, "blocks": 0}
    samples = np.random.default_rng(seed).choice(units, (n, len(units)), replace=True).mean(axis=1)
    low, high = np.quantile(samples, (0.025, 0.975)) if len(units) > 1 else (np.nan, np.nan)
    return {"estimate": units.mean(), "lower": low, "upper": high, "blocks": len(units)}


def paired_estimates(frame):
    if frame.empty:
        return pd.DataFrame()
    native = frame.loc[frame.method.eq("native"), ["case_id", "age", "excess_c", "mean_abs_c"]]
    native = native.rename(columns={"excess_c": "native_excess_c", "mean_abs_c": "native_mean_abs_c"})
    joined = frame.merge(native, on=["case_id", "age"], validate="many_to_one")
    joined = joined.assign(reduction_c=joined.native_excess_c - joined.excess_c)
    joined["reduction_fraction"] = joined.reduction_c / joined.native_excess_c.where(joined.native_excess_c.ge(FLOOR_C))
    joined["retained_sensitivity"] = joined.mean_abs_c / joined.native_mean_abs_c.where(
        joined.native_mean_abs_c.ge(FLOOR_C)
    )
    sham = joined.loc[joined.method.eq("sham"), ["case_id", "age", "reduction_c"]].rename(
        columns={"reduction_c": "sham_reduction_c"}
    )
    joined = joined.merge(sham, on=["case_id", "age"], how="left", validate="many_to_one")
    joined["reduction_over_sham_c"] = joined.reduction_c - joined.sham_reduction_c
    dates = pd.DatetimeIndex(pd.to_datetime(joined.origin, utc=True)).as_unit("ns")
    index = pd.Series(dates.asi8 // pd.Timedelta(days=28).value, index=joined.index)
    # A regional event that straddles the boundary stays in one broad block.
    joined["wider_block"] = index.groupby(joined.block).transform("min")
    result = []
    keys = ["split", "cohort", "method", "age"]
    fields = (
        "mean_abs_c",
        "excess_c",
        "ratio",
        "reduction_c",
        "reduction_fraction",
        "reduction_over_sham_c",
        "retained_sensitivity",
    )
    for group, values in joined.groupby(keys, sort=True):
        for field in fields:
            usable = values.dropna(subset=[field])
            estimate = block_estimate(usable, field)
            wider = block_estimate(usable, field, "wider_block")
            block_values = usable.groupby("block")[field].mean()
            dropped = (block_values.sum() - block_values) / (len(block_values) - 1) if len(block_values) > 1 else []
            result.append(
                {
                    **dict(zip(keys, group)),
                    "quantity": field,
                    "cases": usable.case_id.nunique(),
                    "weak_cases": int(values.weak.sum()),
                    **estimate,
                    "wider_blocks": wider["blocks"],
                    "wider_lower": wider["lower"],
                    "wider_upper": wider["upper"],
                    "leave_block_out_min": min(dropped, default=np.nan),
                    "leave_block_out_max": max(dropped, default=np.nan),
                }
            )
    return pd.DataFrame(result)


def transport_metrics(archives):
    rows = []
    for metadata, archive in archives:
        if "replay_forecast" not in archive:
            continue
        lead = np.arange(archive["replay_forecast"].shape[-1]) + 1
        forecasts = archive["replay_forecast"]
        response = (forecasts[..., 1, :] - forecasts[..., 0, :]) / 2
        means, excesses, ratios = patch_metrics(response[..., lead <= 24])
        for i, method in enumerate(archive["replay_modes"].astype(str)):
            for j, age in enumerate(archive["transport_age"]):
                if not archive["transport_complete"][j]:
                    continue
                rows.append(
                    {
                        **metadata,
                        "method": method,
                        "age": int(age),
                        "mean_abs_c": means[i, j],
                        "excess_c": excesses[i, j],
                        "ratio": ratios[i, j],
                        "weak": bool(np.isfinite(means[i, j]) and means[i, j] < FLOOR_C),
                    }
                )
    return pd.DataFrame(rows)


def transport_estimates(frame):
    result = paired_estimates(frame)
    if frame.empty:
        return result
    wide = frame.pivot(
        index=["case_id", "age", "split", "cohort", "block"], columns="method", values="excess_c"
    ).reset_index()
    extra = []
    for (split, cohort, age), values in wide.groupby(["split", "cohort", "age"]):
        placebo = {"remove": "sham_remove", "restore": "sham_restore"}
        for name in ("remove", "restore", "second_remove", "second_restore"):
            if name not in values:
                continue
            action = name.rsplit("_", 1)[-1]
            control = ("second_" if name.startswith("second_") else "") + placebo[action]
            if control not in values:
                continue
            sign = 1 if action == "restore" else -1
            comparison = values.assign(contrast=sign * (values[name] - values[control]))
            extra.append(
                {
                    "split": split,
                    "cohort": cohort,
                    "age": age,
                    "method": name,
                    "quantity": "effect_over_sham_c",
                    "cases": int(comparison.contrast.notna().sum()),
                    **block_estimate(comparison, "contrast"),
                }
            )
    return pd.concat([result, pd.DataFrame(extra)], ignore_index=True)


def archive_inventory(out):
    rows = []
    for path in sorted(out.glob("*/*/*/*.npz")):
        with np.load(path, allow_pickle=False) as archive:
            signature = json.loads(archive["run_signature"].item())
            command = archive["run_command"].tolist()
            rows.append(
                {
                    "file": str(path.relative_to(out)),
                    "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                    "seconds": float(archive["run_seconds"]) if "run_seconds" in archive else float(archive["seconds"]),
                    "threads": int(archive["threads"]),
                    "command": json.dumps(command),
                    "platform": archive["hardware"].item(),
                    **signature,
                }
            )
    return pd.DataFrame(rows)


def freeze_transport(out, target):
    from .transport import select_paths

    if target.exists():
        raise FileExistsError(f"Transport plan is already frozen at {target}")
    discovery = records(out, "transport", "discovery")
    if not discovery:
        raise ValueError("Run discovery transport before freezing paths")
    _, design = read_split(out)
    selection = select_paths(discovery)
    if not selection["paths"]:
        raise ValueError("No discovery paths passed the selection rule")
    write_json(
        target,
        {
            "split_id": design["split_id"],
            "metric": "forecast-projected newest-minus-interior contrast",
            **selection,
            "selection_cases": [metadata["case_id"] for metadata, _ in discovery],
        },
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", default=OUT, type=Path)
    parser.add_argument("--figures", type=Path)
    parser.add_argument("--freeze-transport", type=Path)
    args = parser.parse_args()
    if args.freeze_transport:
        freeze_transport(args.out, args.freeze_transport)
    if args.figures:
        render(args.out, args.figures)
    if not args.freeze_transport and not args.figures:
        parser.error("Provide --figures or --freeze-transport")


def render(out, directory):
    import matplotlib.pyplot as plt

    from .embedding import detail_controls, figure2, figure3
    from .saliency_figures import (
        cadence_rows,
        estimate_rows,
        figure1,
        figure5,
        historical_mask_rows,
        phase_validation,
        preprocessing_rows,
    )
    from .transport_figures import figure4, figure4_interactive

    directory.mkdir(parents=True, exist_ok=True)
    split, design = read_split(out)
    embedding = {cohort: records(out, "embedding", cohort) for cohort in ("discovery", "confirmation")}
    saliency = {
        cohort: records(out, "saliency", cohort) for cohort in ("discovery", "confirmation", "synthetic", "historical")
    }
    transport = {cohort: records(out, "transport", cohort) for cohort in ("discovery", "confirmation")}
    effects = embedding_metrics(embedding["discovery"] + embedding["confirmation"])
    estimates = paired_estimates(effects)
    effects.to_csv(directory / "embedding_case_metrics.csv", index=False)
    estimates.to_csv(directory / "embedding_block_estimates.csv", index=False)
    embedding_diagnostics(embedding["discovery"] + embedding["confirmation"]).to_csv(
        directory / "embedding_diagnostics.csv",
        index=False,
    )
    transfers, weights, interaction = intervention_checks(embedding["discovery"] + embedding["confirmation"])
    transfers.to_csv(directory / "embedding_slot_transfers.csv", index=False)
    weights.to_csv(directory / "embedding_weight_controls.csv", index=False)
    interaction.to_csv(directory / "embedding_branch_interaction.csv", index=False)
    pd.DataFrame(detail_controls(embedding["discovery"])).to_csv(
        directory / "embedding_detail_controls.csv", index=False
    )
    replay = transport_metrics(transport["confirmation"])
    replay.to_csv(directory / "transport_case_metrics.csv", index=False)
    transport_estimates(replay).to_csv(directory / "transport_block_estimates.csv", index=False)
    resolution = embedding_metrics(records(out, "embedding", "resolution"))
    resolution.to_csv(directory / "resolution_case_metrics.csv", index=False)
    context = embedding_metrics(records(out, "embedding", "context"))
    context.to_csv(directory / "context_length_metrics.csv", index=False)
    weather_saliency = saliency["discovery"] + saliency["confirmation"]
    pd.DataFrame(estimate_rows(saliency["confirmation"])).to_csv(directory / "raw_saliency_metrics.csv", index=False)
    pd.DataFrame(historical_mask_rows(saliency["historical"])).to_csv(
        directory / "historical_mask_metrics.csv", index=False
    )
    pd.DataFrame(preprocessing_rows(saliency["confirmation"])).to_csv(
        directory / "preprocessing_metrics.csv", index=False
    )
    pd.DataFrame(phase_validation(weather_saliency)).to_csv(directory / "phase_validation.csv", index=False)
    cadence_rows(saliency["synthetic"]).to_csv(directory / "synthetic_cadence_metrics.csv", index=False)
    split.to_csv(directory / "case_split.csv", index=False)
    write_json(directory / "design.json", design)
    archive_inventory(out).to_csv(directory / "archive_inventory.csv", index=False)
    for filename in ("smoke.json", "benchmark.json", "transport_plan.json"):
        evidence = out / filename
        if evidence.exists():
            write_json(directory / filename, json.loads(evidence.read_text()))

    panels = [
        lambda: figure1(saliency["historical"] + saliency["confirmation"]),
        lambda: figure2(
            embedding["confirmation"],
            calibration_records=[row for row in embedding["discovery"] if row[0]["profile"] in {"full", "detail"}],
        ),
        lambda: figure3(embedding["confirmation"]),
        lambda: figure4(transport["confirmation"]),
        lambda: figure5(weather_saliency, saliency["synthetic"], embedding["discovery"] + embedding["confirmation"]),
    ]
    for name, create in zip(FIGURE_NAMES, panels):
        figure = create()
        figure.savefig(directory / f"{name}.png", dpi=160, bbox_inches="tight")
        plt.close(figure)
    (directory / "04_recurrent_transport.html").write_text(figure4_interactive(transport["confirmation"]))
    print(f"Saved evidence tables and five figures in {directory}")


if __name__ == "__main__":
    main()
