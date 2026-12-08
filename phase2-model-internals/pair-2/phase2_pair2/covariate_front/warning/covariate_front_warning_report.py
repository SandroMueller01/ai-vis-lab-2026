#!/usr/bin/env python3
"""Summarize synthetic warning forecasts and write the notebook figures."""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import TwoSlopeNorm

from phase2_pair2.pilot.run_phase2_pilot import write_json

from .covariate_front_warning import CACHE, EXPERIMENT, MIN_EFFECT, ONSET_LEAD, ROUTES, SEED, STAGES, cooling

PAIRED = "Matched history"
SHUFFLED = "Shifted history"
ASSOCIATION = "Matched − shifted"
BACKGROUND_COLORS = {"diurnal": "#355c7d", "INCA background": "#be5d2d"}
QUANTILES = ("q10", "q50", "q90", "q90 − q10")


def resamples(kinds, n=5000):
    rng = np.random.default_rng(SEED + 9)
    groups = [np.flatnonzero(kinds == kind) for kind in np.unique(kinds)]
    return np.concatenate([rng.choice(group, size=(n, len(group)), replace=True) for group in groups], axis=1)


def estimate(values, sample):
    values = np.asarray(values, dtype=float)
    if not np.isfinite(values).all():
        raise ValueError("Every background must supply a finite value to an estimate")
    mean = values.mean(axis=0)
    low, high = np.quantile(values[sample].mean(axis=1), [0.025, 0.975], axis=0)
    leave_one = (values.sum(axis=0) - values) / (len(values) - 1)
    return mean, low, high, leave_one.min(axis=0), leave_one.max(axis=0)


def effect_groups(deltas):
    return ((PAIRED, deltas[:, 0]), (SHUFFLED, deltas[:, 1]), (ASSOCIATION, deltas[:, 0] - deltas[:, 1]))


def load_contrasts(cache, design):
    """Use a per-background 2×2 difference-in-differences at each route and count."""
    labels, kinds, records, maybes = [], [], [], []
    paired_by_background, stages_by_background, variants_by_background, controls_by_background = [], [], [], []
    counts = design["counts"]
    for index, expected in enumerate(design["background_ids"]):
        filename = cache / f"evidence-{index}.npz"
        with np.load(filename) as data:
            label, kind = data["identifier"].item(), data["kind"].item()
            if label != expected:
                raise ValueError(f"Background {label} does not match frozen design {expected}")
            labels.append(label)
            kinds.append(kind)
            settings, forecasts, hidden = data["settings"], data["forecast"], data["stages"]
            history, flags, branches = data["history"], data["flag"], data["branch"]
            d, h, v = {}, {}, {}
            for variant, route, count in sorted(set(zip(settings["variant"], settings["route"], settings["count"]))):
                contrast, stage, changed, controls = [], [], [], []
                for pairing in ("paired", "shuffled"):
                    rows = (
                        (settings["variant"] == variant)
                        & (settings["route"] == route)
                        & (settings["count"] == count)
                        & (settings["pairing"] == pairing)
                    )
                    off, on = np.flatnonzero(rows)
                    assert not settings[off]["active"] and settings[on]["active"]
                    np.testing.assert_array_equal(history[off], history[on])
                    controls.append(off)
                    quantiles = forecasts[on] - forecasts[off]
                    contrast.append(np.concatenate((quantiles, (quantiles[2] - quantiles[0])[None]), axis=0))
                    stage.append(hidden[on] - hidden[off])
                    changed.append(bool(branches[on] != branches[off]))
                    records.append(
                        {
                            "background": label,
                            "kind": kind,
                            "variant": variant,
                            "route": route,
                            "count": count,
                            "pairing": pairing,
                            "cooling_c": float(cooling(quantiles[1])),
                            "q50_lead24_c": float(quantiles[1, 23]),
                            "mean_interval_width_change_c": float((quantiles[2] - quantiles[0]).mean()),
                            "target_differencing_changed": changed[-1],
                        }
                    )
                first, second = controls
                np.testing.assert_array_equal(history[first], history[second])
                assert flags[first].sum() == flags[second].sum()
                if variant == "reference":
                    d[route, count] = contrast
                    h[route, count] = stage
                else:
                    v[variant] = contrast
                maybes.extend(changed)
            paired_by_background.append([[d[route, count] for count in counts] for route in ROUTES])
            stages_by_background.append([[h[route, count] for count in counts] for route in ROUTES])
            variants_by_background.append([v[name] for name in design["variants"][1:]])
            control = data["control"]
            controls_by_background.append(control[:, 1] - control[:, 0])
    return (
        labels,
        np.array(kinds),
        pd.DataFrame(records),
        np.asarray(paired_by_background),
        np.asarray(stages_by_background),
        np.asarray(variants_by_background),
        np.asarray(controls_by_background),
        sum(maybes),
    )


def response_tables(design, contrasts, stages, variants, samples):
    responses, leads, activations, variant_rows = [], [], [], []
    scalar_fields = ["mean_c", "low_c", "high_c", "leave_one_low_c", "leave_one_high_c"]
    for r, route in enumerate(ROUTES):
        for c, count in enumerate(design["counts"]):
            base = {"route": route, "paired_examples": count}
            for label, effect in effect_groups(contrasts[:, r, c]):
                row = {**base, "contrast": label, "backgrounds": len(effect)}
                responses.append(
                    {**row, **dict(zip(scalar_fields, estimate(cooling(effect[:, 1]), samples), strict=True))}
                )
                lead_stats = estimate(effect, samples)
                for q, quantile in enumerate(QUANTILES):
                    for lead, values in enumerate(zip(*(stats[q] for stats in lead_stats), strict=True), start=1):
                        leads.append(
                            {**row, "quantile": quantile, "lead": lead, **dict(zip(scalar_fields, values, strict=True))}
                        )
            for label, vectors in effect_groups(stages[:, r, c]):
                for s, name in enumerate(STAGES):
                    if np.isnan(vectors[:, s]).all():
                        continue
                    stats = estimate(np.linalg.norm(vectors[:, s], axis=-1), samples)
                    activations.append(
                        {
                            **base,
                            "stage": name,
                            "contrast": label,
                            "mean_l2": stats[0],
                            "low_l2": stats[1],
                            "high_l2": stats[2],
                        }
                    )
    future = ROUTES.index("Future warning")
    eight = design["counts"].index(8)

    def association(values):
        return cooling(values[:, 0, 1] - values[:, 1, 1])

    reference = association(contrasts[:, future, eight])
    regular = association(variants[:, design["variants"].index("regular") - 1])
    for index, name in enumerate(design["variants"][1:]):
        matched = regular if name in ("older", "closer spacing") else reference
        effect = association(variants[:, index]) - matched
        stats = estimate(effect, samples)
        variant_rows.append(
            {
                "setting": name,
                "comparator": "regular" if matched is regular else "reference",
                **dict(zip(scalar_fields, stats, strict=True)),
            }
        )
    return (pd.DataFrame(responses), pd.DataFrame(leads), pd.DataFrame(activations), pd.DataFrame(variant_rows))


def plot_response(contrasts, estimates, design, out):
    counts = design["counts"]
    colors = {PAIRED: "#15547e", SHUFFLED: "#b26714", ASSOCIATION: "#6e4486"}
    x = np.arange(len(counts))
    fig, axes = plt.subplots(4, 3, figsize=(12, 10), layout="constrained", height_ratios=(1.15, 1, 1, 1))
    # Shared absolute scale across route and paired/history comparisons.
    q50 = contrasts[:, :, :, :, 1].mean(axis=0)
    max_cell = max(0.25, float(np.abs(q50).max()), float(np.abs(q50[..., 0, :] - q50[..., 1, :]).max()))
    norm = TwoSlopeNorm(vmin=-max_cell, vcenter=0, vmax=max_cell)
    for r, (ax, route) in enumerate(zip(axes[0], ROUTES, strict=True)):
        grouped = estimates[estimates.route == route]
        for label in (PAIRED, SHUFFLED, ASSOCIATION):
            data = grouped[grouped.contrast == label].sort_values("paired_examples")
            ax.plot(x, data.mean_c, marker="o", markersize=3, color=colors[label], label=label)
            ax.fill_between(x, data.low_c, data.high_c, color=colors[label], alpha=0.15)
        ax.axhline(0, color="#63666a", linewidth=0.7)
        ax.axhline(MIN_EFFECT, color="#b0b3b7", linewidth=0.7, linestyle=":")
        ax.set(title=route, xticks=x, xticklabels=counts, xlabel="Historical examples")
        if r == 0:
            ax.set_ylabel("Cooling-score change (°C)")
        for i, (label, effect) in enumerate(effect_groups(contrasts[:, r].swapaxes(1, 2)), start=1):
            heat = axes[i, r]
            cell = effect[:, :, 1].mean(axis=0).T
            image = heat.imshow(
                cell,
                norm=norm,
                cmap="RdBu_r",
                origin="lower",
                aspect="auto",
                extent=(-0.5, len(counts) - 0.5, 0.5, 24.5),
            )
            heat.axhline(ONSET_LEAD - 0.5, color="#262626", linewidth=0.7, linestyle=":")
            heat.set(xticks=x, xticklabels=counts, yticks=(1, 7, 13, 19, 24))
            if r == 0:
                heat.set_ylabel("Forecast lead (h)")
            if r == len(ROUTES) - 1:
                heat.text(1.02, 0.5, label, transform=heat.transAxes, ha="left", va="center", fontsize=9)
    top_limits = [ax.get_ylim() for ax in axes[0]]
    for ax in axes[0]:
        ax.set_ylim(min(bounds[0] for bounds in top_limits), max(bounds[1] for bounds in top_limits))
    axes[0, 0].legend(loc="best", fontsize=8, frameon=False)
    fig.colorbar(image, ax=axes[1:], orientation="horizontal", label="Signed change in q50 (°C)", shrink=0.6, pad=0.025)
    fig.suptitle("Can earlier flag–drop pairs make a new warning useful?", fontsize=15)
    fig.savefig(out / "warning_evidence.png", dpi=160, bbox_inches="tight")
    plt.close(fig)


def plot_support(estimates, variant, controls, out):
    fig, axes = plt.subplots(1, 3, figsize=(14, 4), layout="constrained", width_ratios=(1.1, 1.4, 1.15))
    chart = estimates[(estimates.route == "Future warning") & (estimates.contrast == ASSOCIATION)]
    for stage, group in chart.groupby("stage", sort=False):
        axes[0].plot(group.paired_examples, group.mean_l2, "o-", label=stage, markersize=3)
    axes[0].set(
        xlabel="Historical examples",
        ylabel="Receiver change (L2)",
        title="Activation interaction",
        xticks=(0, 4, 8, 16),
    )
    axes[0].legend(fontsize=7, frameon=False)
    y = np.arange(len(variant))
    axes[1].errorbar(
        variant.mean_c,
        y,
        xerr=[variant.mean_c - variant.low_c, variant.high_c - variant.mean_c],
        fmt="o",
        markersize=4,
        color="#15547e",
    )
    axes[1].axvline(0, color="#777777", linewidth=0.7)
    axes[1].set(
        yticks=y,
        yticklabels=variant.setting,
        xlabel="Change in history interaction (°C)",
        title="Eight-example sensitivity",
    )
    axes[1].invert_yaxis()
    hours = np.arange(1, 25)
    for name, effect, color in zip(
        ("Observed target drop", "Continuous future cue"), controls.swapaxes(0, 1), ("#355c7d", "#be5d2d"), strict=True
    ):
        for curve in effect:
            axes[2].plot(hours, curve[1], color=color, alpha=0.17, linewidth=0.7)
        axes[2].plot(hours, effect.mean(axis=0)[1], label=name, color=color, linewidth=1.6)
    axes[2].axhline(0, color="#777777", linewidth=0.7)
    axes[2].axvline(ONSET_LEAD, color="#777777", linewidth=0.7, linestyle=":")
    axes[2].set(xlabel="Forecast lead (h)", ylabel="Signed change in q50 (°C)", title="Positive controls")
    axes[2].legend(fontsize=7, frameon=False)
    fig.savefig(out / "warning_controls.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_slots(cache, out):
    paths = sorted(cache.glob("slots-*.npz"))
    values, stages, labels = [], [], []
    for path in paths:
        with np.load(path) as arrays:
            forecasts = arrays["forecast"]
            values.append(forecasts[:, 1, 1] - forecasts[:, 0, 1])
            stages.append(np.linalg.norm(arrays["stages"][:, 1, 1:] - arrays["stages"][:, 0, 1:], axis=-1))
            labels.append(arrays["kind"].item())
    if len(values) != 2:
        raise ValueError("Expected the two frozen sweep backgrounds")
    values, stages = np.stack(values), np.stack(stages)
    limit = float(np.abs(values).max())
    fig, axes = plt.subplots(3, 3, figsize=(12, 6.7), layout="constrained", height_ratios=(1, 1, 0.75))
    for row, label in enumerate(labels):
        for age in range(3):
            ax = axes[row, age]
            cell = values[row, age * 32 : (age + 1) * 32].T
            image = ax.imshow(
                cell, extent=(0.5, 32.5, 24.5, 0.5), aspect="auto", cmap="RdBu_r", vmin=-limit, vmax=limit
            )
            ax.set(yticks=(1, 6, 12, 18, 24), xticks=(1, 8, 16, 24, 32))
            if row == 0:
                ax.set_title(f"Patch age {age}")
            if age == 0:
                ax.set_ylabel(f"{label}\nForecast lead (h)")
            if age == 0:
                # Drop at pulse+12 -> forecast lead 13−lag.
                lag = np.arange(1, 13)
                ax.plot(lag, 13 - lag, color="#151617", linestyle=":", linewidth=1)
    for age, ax in enumerate(axes[2]):
        for row, label in enumerate(labels):
            stage = stages[row, age * 32 : (age + 1) * 32, 0]
            ax.plot(np.arange(1, 33), stage, label=label, color=BACKGROUND_COLORS[label], lw=1.2)
        ax.set(xticks=(1, 8, 16, 24, 32), xlabel="Input slot (1 is newest)", yscale="log", ylim=(1e-7, 0.3))
    axes[2, 0].set_ylabel("Layer 0 attention\nchange (L2)")
    axes[2, 0].legend(frameon=False, loc="best", fontsize=8)
    fig.colorbar(image, ax=axes[:2], label="Warning on − off q50 (°C)", shrink=0.75)
    fig.suptitle("A fixed one-hour warning across every slot in three patch ages", fontsize=14)
    fig.savefig(out / "warning_slots.png", dpi=150, bbox_inches="tight")
    plt.close(fig)
    return {
        "sweep_backgrounds": labels,
        "sweep_exact_lags": [1, 96],
        "largest_abs_q50_c": limit,
        "sweep_before_target_cooling_lags": [1, 12],
        "sweep_full_leads": [1, 24],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, default=CACHE)
    parser.add_argument("--out", type=Path, default=EXPERIMENT)
    args = parser.parse_args()
    design = json.loads((args.cache / "design.json").read_text())
    args.out.mkdir(parents=True, exist_ok=True)
    labels, kinds, records, contrasts, stages, variants, controls, moved = load_contrasts(args.cache, design)
    estimates, leads, internal, sensitivity = response_tables(design, contrasts, stages, variants, resamples(kinds))
    for name, frame in (
        ("by_background", records),
        ("estimates", estimates),
        ("leads", leads),
        ("internal", internal),
        ("sensitivity", sensitivity),
    ):
        frame.to_csv(args.out / f"{name}.csv", index=False, float_format="%.7g")
    plot_response(contrasts, estimates, design, args.out)
    plot_support(internal, sensitivity, controls, args.out)
    slots = plot_slots(args.cache, args.out)
    with np.load(args.cache / "original-pilot.npz") as pilot:
        original = (pilot["forecast"][-1, 1, 1] - pilot["forecast"][-1, 0, 1]).tolist()
    primary = (
        estimates[
            (estimates.route == "Future warning")
            & (estimates.paired_examples == 16)
            & (estimates.contrast == ASSOCIATION)
        ]
        .iloc[0]
        .to_dict()
    )
    summary = {
        "backgrounds": labels,
        "elapsed_evidence_s": [float(np.load(path)["elapsed_s"]) for path in sorted(args.cache.glob("evidence-*.npz"))],
        "primary": primary,
        "minimum_meaningful_c": MIN_EFFECT,
        "within_pair_target_differencing_switches": moved,
        "original_pilot_16_example_lead24_c": original[-1],
        "slot_sweep": slots,
        "mean_controls_q50_c": dict(
            zip(
                ("observed target drop", "continuous future cue"),
                controls[:, :, 1].mean(axis=(0, 2)).tolist(),
                strict=True,
            )
        ),
        "checks": {path.stem: json.loads(path.read_text()) for path in sorted(args.cache.glob("verification-*.json"))},
    }
    write_json(args.out / "summary.json", summary)
    write_json(args.out / "design.json", design)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
