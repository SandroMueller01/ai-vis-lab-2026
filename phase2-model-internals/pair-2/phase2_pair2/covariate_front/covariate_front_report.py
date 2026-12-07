"""Build the executed covariate-front notebook from saved experiment results."""

import argparse
import json
import os
from contextlib import chdir
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import matplotlib.pyplot as plt
import nbformat
import numpy as np
import pandas as pd
from IPython.core.interactiveshell import InteractiveShell
from IPython.core.profiledir import ProfileDir
from IPython.utils.capture import capture_output
from traitlets.config import Config

from phase2_pair2.paths import EXPERIMENTS

BASE = EXPERIMENTS / "covariate_front"
NOTEBOOK = BASE / "Phase2_TiRex2_Covariate_Front_Root_Cause.ipynb"
BLUE = "#22668e"
ORANGE = "#a74b29"
PURPLE = "#735495"
DARK = "#202932"
ROLES = {"Vienna": DARK, "Fixed western": BLUE, "Issuance-time upwind": ORANGE, "Matched downwind": PURPLE}


def vienna_figure(out):
    cases = pd.read_csv(out / "cases.csv")
    sites = pd.read_csv(out / "sites.csv")
    curve = pd.read_csv(out / "observed.csv")
    scores = pd.read_csv(out / "scores.csv")
    forecasts = pd.read_csv(out / "forecasts.csv")
    # Map the largest drop, fixed by the replay rank before any forecast comparison.
    example = cases.loc[cases["rank"].eq(1)].iloc[0]
    shown = sites[sites["rank"].eq(example["rank"])]
    fig, axes = plt.subplots(2, 2, figsize=(12, 8), layout="constrained")
    ax = axes[0, 0]
    for role, part in shown.groupby("role", sort=False):
        ax.scatter(part.longitude, part.latitude, label=role, c=ROLES[role], s=40,
                   marker="*" if role == "Vienna" else "o", zorder=3)
    target = shown[shown.role.eq("Vienna")].iloc[0]
    angle = np.radians(example.wind_from_at_issuance_deg)
    ax.annotate("", xy=(target.longitude, target.latitude),
                xytext=(target.longitude + 1.15 * np.sin(angle), target.latitude + 0.8 * np.cos(angle)),
                arrowprops={"arrowstyle": "->", "color": ORANGE, "lw": 2})
    ax.set(xlabel="Longitude (°E)", ylabel="Latitude (°N)", title="Grid points for the largest Vienna drop")
    ax.set_aspect(1 / np.cos(np.radians(target.latitude)))
    ax.legend(loc="lower left", fontsize=8)
    ax.grid(alpha=0.15)

    ax = axes[0, 1]
    profiles = shown[shown.role.ne("Matched downwind")].sort_values("along_wind_km", ascending=False)
    for k, item in enumerate(profiles.itertuples(index=False)):
        values = curve[curve["rank"].eq(example["rank"]) & curve.role.eq(item.role)
                       & curve.point_id.eq(item.point_id)]
        values = values.set_index("relative_hour").temperature_c
        centered = values - values.loc[-30:-24].mean()
        vertical = -k * 9
        ax.plot(centered.index, centered + vertical, color=ROLES[item.role], lw=1.5)
        if np.isfinite(item.arrival_relative_h):
            t = int(item.arrival_relative_h)
            ax.scatter(t, centered.loc[t] + vertical, c=ROLES[item.role], s=22, zorder=4)
        ax.text(22.5, vertical + 1.8, f"{item.point_id} · {item.along_wind_km:.0f} km",
                ha="right", fontsize=8, c=ROLES[item.role])
    ax.axvspan(-12.5, 23, color=BLUE, alpha=0.06)
    ax.axvline(-12.5, color=DARK, ls=":")
    ax.axvline(0, color=DARK, ls="--", lw=1)
    ax.set(xlabel="Hours from minimum 24-hour temperature change", ylabel="Temperature anomaly (°C), offset",
           title="When cooling became observable", xlim=(-36, 24))
    ax.set_yticks([])
    ax.plot([], [], "o", color=DARK, label="Diagnosed cooling onset")
    ax.legend(loc="lower left", fontsize=8)

    ax = axes[1, 0]
    observed = curve[curve["rank"].eq(example["rank"]) & curve.role.eq("Vienna")]
    ax.plot(observed.relative_hour, observed.temperature_c, label="Observed Vienna", c=DARK, lw=2)
    arms = {"temperature": ("Target only", BLUE), "west_weather": ("Fixed western weather", PURPLE),
            "upwind_cooling": ("Issuance-time upstream cooling", ORANGE)}
    for arm, (name, color) in arms.items():
        sample = forecasts[forecasts["rank"].eq(example["rank"]) & forecasts.history_h.eq(2048)
                           & forecasts.arm.eq(arm)]
        if len(sample):
            ax.plot(sample.lead - 13, sample.q50_c, c=color, lw=1.5, label=name)
    ax.axvspan(-12.5, 23, color=BLUE, alpha=0.06)
    ax.axvline(-12.5, color=DARK, ls=":")
    ax.axvline(0, color=DARK, ls="--", lw=1)
    ax.set(xlabel="Hours from minimum 24-hour temperature change", ylabel="Vienna temperature (°C)",
           title="Three 2,048-hour forecasts", xlim=(-30, 20))
    ax.legend(fontsize=8, loc="best")

    ax = axes[1, 1]
    comparisons = (("upwind_cooling", "downwind_cooling", "Upwind vs downwind", ORANGE),
                   ("upwind_weather_plus_cooling", "upwind_weather_plus_sham", "Cooling added vs shifted", BLUE),
                   ("nw_rings_15km", "shifted_nw_rings_15km", "NW rings vs shifted", PURPLE))
    wide = scores.loc[scores.history_h.eq(2048)].pivot(index="rank", columns="arm", values="mae_c")
    for k, (treatment, control, label, color) in enumerate(comparisons):
        if treatment not in wide:
            continue
        d = wide[treatment] - wide[control]
        for j, (split, marker) in enumerate((("discovery", "o"), ("confirmation", "s"), ("unmatched", "^"))):
            ids = cases.loc[cases.split.eq(split), "rank"]
            ax.scatter(ids + (k - 1) * 0.17, d.reindex(ids), color=color, marker=marker, s=30,
                       label=label if j == 0 else None)
    ax.axhline(0, color=DARK, lw=1)
    ax.set(xlabel="Vienna case ranked by 24-hour drop", ylabel="Paired change in 24-hour MAE (°C)",
           title="Spatial controls for each replay case", xticks=range(1, 9))
    ax.legend(fontsize=8, loc="best")
    ax.grid(axis="y", alpha=0.20)
    fig.savefig(out / "spatial_comparison.png", dpi=150, facecolor="white")
    plt.close(fig)


def weather_figures(out):
    manifest = pd.read_csv(out / "manifest.csv")
    protocol = json.loads((out / "protocol.json").read_text())
    groups = manifest[manifest.cohort.eq("front")]
    typical = groups.loc[groups.eligible & groups.n_near.gt(0) & groups.n_far.gt(0)].assign(
        deviation=lambda frame: (frame.drop_c - groups.loc[groups.eligible, "drop_c"].median()).abs()
    ).sort_values(["deviation", "case_id"]).iloc[0]
    opposing = groups.loc[groups.eligible & ~groups.early_upstream].sort_values(
        ["pressure_change_12h_at_issuance_hpa", "case_id"], ascending=[False, True],
    ).iloc[0]
    hard = manifest[manifest.cohort.eq("pressure_fall")].copy()
    match = hard[hard.matched_front.eq(typical.case_id)]
    if not len(match):
        hard["deviation"] = (hard.pressure_change_12h_at_issuance_hpa
                             - hard.pressure_change_12h_at_issuance_hpa.median()).abs()
        match = hard.sort_values(["deviation", "case_id"])
    hard_negative = match.iloc[0]
    control_curves = {}
    for arm, color, label in [
        ("A_controls", BLUE, "Target only"),
        ("P_controls", PURPLE, "Pressure only"),
        ("U_controls", ORANGE, "Upstream"),
    ]:
        for shard in sorted((out / "shards" / arm).glob("[0-9]*.npz")):
            with np.load(shard) as data:
                indices = np.flatnonzero(data["case_id"] == hard_negative.case_id)
                if len(indices):
                    control_curves[arm] = (data["forecast"][indices.item(), 4], color, label)
                    break

    with np.load(out / "trajectories.npz") as trajectories, np.load(out / "forecasts.npz") as forecasts:
        items = ("temp", "pressure_hpa", "near_c3", "far_c3", "flag_B", "flag_E", "flag_F")
        cases = {label: trajectories[label] for label in items}
        indices = {case_id: i for i, case_id in enumerate(trajectories["case_id"].astype(str))}
        forecast_indices = {case_id: i for i, case_id in enumerate(forecasts["case_id"].astype(str))}
        hours = trajectories["event_hour"]
        leads = forecasts["lead"] - 7
        # The composite covers the full eligible station sample. The examples
        # share row scales and their own observed pre-onset reference.
        eligible = groups.loc[groups.eligible, "case_id"].map(indices).to_numpy()
        fig, axes = plt.subplots(4, 4, figsize=(15, 9.2), layout="constrained", sharex=True, sharey="row",
                                 gridspec_kw={"height_ratios": [1.35, 1, 1, 0.75]})
        examples = (
            (None, "269 drop-capture cases"),
            (typical, f"Typical front · {typical.point_id}"),
            (opposing, f"Opposing front · {opposing.point_id}"),
            (hard_negative, f"Pressure-fall control · {hard_negative.point_id}"),
        )
        for j, (row, title) in enumerate(examples):
            k = eligible if row is None else np.array([indices[row.case_id]])
            clock = (hours >= -24) & (hours < -18)
            x = np.nanmedian(cases["temp"][k][:, clock], axis=1)
            p = np.nanmedian(cases["pressure_hpa"][k][:, clock], axis=1)
            def median(name, center, rows=k):
                values = np.ma.masked_invalid(cases[name][rows] - center[:, None])
                return np.ma.median(values, axis=0).filled(np.nan)
            axes[0, j].plot(hours, median("temp", x), c=DARK, lw=2, label="Observed")
            axes[1, j].plot(hours, median("pressure_hpa", p), c=PURPLE, lw=1.7)
            axes[2, j].plot(hours, median("near_c3", np.zeros(len(k))), c=BLUE, lw=1.5, label="40–120 km")
            axes[2, j].plot(hours, median("far_c3", np.zeros(len(k))), c=ORANGE, lw=1.5, label="120–240 km")
            for name, shift, color, label in [
                ("flag_B", 2, BLUE, "Past pulse"), ("flag_F", 1, ORANGE, "Early warning"),
                ("flag_E", 0, PURPLE, "Drop marker"),
            ]:
                axes[3, j].step(hours, shift + 0.63 * median(name, np.zeros(len(k))),
                                where="post", c=color, lw=1.3, label=label)
            if row is None or row.case_id in forecast_indices:
                take = (groups.loc[groups.eligible, "case_id"].map(forecast_indices).to_numpy()
                        if row is None else np.array([forecast_indices[row.case_id]]))
                for arm, color, label in [("A", BLUE, "Target only"), ("D", PURPLE, "Local weather"),
                                          ("U", ORANGE, "Upstream"), ("F", "#417b57", "Early warning")]:
                    if arm in forecasts:
                        estimate = np.nanmedian(forecasts[arm][take, 4] - x[:, None], axis=0)
                        axes[0, j].plot(leads, estimate, color=color, lw=1.2, label=label)
            if row is not None and row.case_id == hard_negative.case_id:
                for estimate, color, label in control_curves.values():
                    axes[0, j].plot(leads, estimate - x.item(), color=color, lw=1.2, label=label)
                if control_curves:
                    axes[0, j].legend(fontsize=7, loc="best")
            for ax in axes[:, j]:
                ax.axvspan(-6.5, 23, color=BLUE, alpha=0.07)
                ax.axvline(-6.5, color=DARK, ls=":", lw=0.9)
                ax.axvline(0, color=DARK, ls="--", lw=0.9)
                ax.grid(alpha=0.15)
                ax.set_xlim(-26, 19)
            axes[0, j].set_title(title)
            axes[-1, j].set_xlabel("Hours from onset or control anchor")
        labels = ["Temperature anomaly (°C)", "Pressure anomaly (hPa)", "3 h temperature change (°C)", "Oracle state"]
        for ax, label in zip(axes[:, 0], labels):
            ax.set_ylabel(label)
        axes[3, 0].set_yticks([0.3, 1.3, 2.3], ["Marker", "Early", "Past"])
        axes[0, 0].legend(fontsize=7, loc="best")
        axes[2, 0].legend(fontsize=8, loc="best")
        fig.savefig(out / "01_aligned.png", dpi=150, facecolor="white")
        plt.close(fig)
        meta = {"typical": typical.case_id, "opposing": opposing.case_id, "hard_negative": hard_negative.case_id,
                "manifest_sha256": protocol["manifest_sha256"]}
        (out / "figure_examples.json").write_text(json.dumps(meta, indent=2) + "\n")

    estimates = pd.read_csv(out / "replay_summary.csv")
    systems = pd.read_csv(out / "replay_by_system.csv")
    skill = pd.read_csv(out / "precursor_skill.csv")
    contrasts = [
        ("P", "Pressure vs target only", PURPLE), ("U_vs_U_shift", "Upstream vs shifted", ORANGE),
        ("F_vs_F_off", "Warning on vs off", BLUE),
    ]
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.5), layout="constrained")
    ax = axes[0]
    for j, (arm, label, color) in enumerate(contrasts):
        subset = systems[systems.setup.eq(arm)]
        for split, marker in [("discovery", "o"), ("confirmation", "s")]:
            values = subset.loc[subset.split.eq(split), "delta_cooling_c"]
            jitter = np.linspace(-0.15, 0.15, len(values))
            ax.scatter(values, j + jitter, color=color, marker=marker, s=22, alpha=0.45)
        overall = estimates[estimates.setup.eq(arm) & estimates.split.eq("all")
                            & estimates.cohort.eq("cohort:front")]
        for row in overall.itertuples(index=False):
            limits = [[row.delta_cooling_c - row.delta_cooling_c_lower95],
                      [row.delta_cooling_c_upper95 - row.delta_cooling_c]]
            ax.errorbar(row.delta_cooling_c, j, xerr=limits, fmt="D", color=color, capsize=3)
    ax.set(yticks=np.arange(len(contrasts)), yticklabels=[triplet[1] for triplet in contrasts],
           xlabel="Paired cooling change (°C)", title="TiRex-2 · 15 weather systems")
    ax.invert_yaxis()

    cues = [("pressure_level", "Pressure level", PURPLE),
            ("pressure_change", "Pressure changes", PURPLE),
            ("upstream_with_coverage", "Upstream + coverage", ORANGE),
            ("upstream_anomaly_with_coverage", "Upstream anomaly + coverage", ORANGE),
            ("oracle_12h", "Oracle", BLUE)]
    for ax, metric, name, units in zip(axes[1:], ("Brier", "MAE_C"),
                                     ("Front classification", "Cooling magnitude"), ("", " (°C)")):
        subset = skill[skill.safe & skill.metric.eq(metric)]
        for j, (cue, _, color) in enumerate(cues):
            for cohort, offset, fmt in (("all", -0.10, "o"), ("hard_negative", 0.10, "s")):
                row = subset.loc[subset.cue.eq(cue) & subset.cohort.eq(cohort)].iloc[0]
                ax.errorbar(row["mean"], j + offset, xerr=[[row["mean"] - row.lower95],
                                                           [row.upper95 - row["mean"]]],
                            fmt=fmt, capsize=2, ms=4, c=color)
        ax.set(yticks=np.arange(len(cues)), yticklabels=[triplet[1] for triplet in cues],
               xlabel=f"Error reduction{units}", title=name)
        ax.invert_yaxis()
    for ax in axes:
        ax.axvline(0, lw=0.8, c=DARK)
        ax.grid(axis="x", alpha=0.20)
    fig.savefig(out / "01_effects_and_skill.png", dpi=150, facecolor="white")
    plt.close(fig)

    hourly = pd.read_csv(out / "replay_hourly.csv")
    hourly = hourly.loc[hourly.split.eq("confirmation") & hourly.cohort.eq("cohort:front")]
    fig, axes = plt.subplots(1, 3, figsize=(12.5, 3.9), sharex=True, sharey=True, layout="constrained")
    for ax, (arm, name, _) in zip(axes, contrasts):
        subset = hourly[hourly.setup.eq(arm)]
        for metric, color, label in [
            ("delta_q10_c", BLUE, "q10"),
            ("delta_q50_c", DARK, "q50"),
            ("delta_q90_c", ORANGE, "q90"),
            ("delta_width_c", PURPLE, "q90 − q10"),
        ]:
            values = subset[subset.metric.eq(metric)].sort_values("lead")
            ax.plot(values.lead, values["mean"], color=color, label=label, lw=1.5)
            if metric == "delta_q50_c":
                ax.fill_between(values.lead, values.lower95, values.upper95, color=color, alpha=0.15)
        ax.axhline(0, color=DARK, lw=0.7)
        ax.axvline(7, color=DARK, ls=":", lw=0.9)
        ax.grid(alpha=0.15)
        ax.set(xlabel="Forecast lead (h)", title=name, xticks=[1, 7, 12, 18, 24])
    axes[0].set_ylabel("Paired quantile or width change (°C)")
    axes[-1].legend(fontsize=8, loc="best")
    fig.savefig(out / "01_quantiles.png", dpi=150, facecolor="white")
    plt.close(fig)


def issuance_figure(out):
    data = pd.read_csv(out / "forecasts.csv")
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.1), layout="constrained")
    a = data[data.arm.eq("A")]
    reference = a.loc[a.offset_h.eq(-6) & a.event_hour.eq(-1)].set_index("case_id").observed_c
    a = a.assign(observed_anomaly=a.observed_c - a.case_id.map(reference),
                 forecast_anomaly=a.q50_c - a.case_id.map(reference))
    truth = a.groupby(["case_id", "event_hour"]).observed_anomaly.first().groupby("event_hour").median()
    axes[0].plot(truth.index, truth, color=DARK, label="Observed", lw=2)
    offsets = [-12, -6, 0, 3, 6]
    for offset, color in zip(offsets, plt.get_cmap("viridis")(np.linspace(0.10, 0.83, len(offsets)))):
        trajectories = a[a.offset_h.eq(offset)]
        median = trajectories.groupby("event_hour").forecast_anomaly.median()
        visible = trajectories[["case_id", "local_drop_seen"]].drop_duplicates().local_drop_seen.sum()
        axes[0].plot(median.index, median, color=color, lw=1.5, label=f"{offset:+} h · {visible} seen")
    axes[0].axvline(0, color=DARK, ls=":", lw=1)
    axes[0].set(xlim=(-12, 21), xlabel="Hours from local onset", ylabel="Temperature relative to hour −1 (°C)",
                title="Target-only q50 by first forecast hour")
    axes[0].legend(fontsize=8, ncol=2)

    ax = axes[1]
    cooling = data.loc[data.lead_h.eq(1) & data.cooling_c.notna()]
    base = cooling[cooling.arm.eq("A")].set_index(["case_id", "offset_h"]).cooling_c
    for j, (arm, label, color) in enumerate((("P", "Pressure − target only", PURPLE),
                                             ("U", "Upstream − target only", ORANGE))):
        for k, offset in enumerate((-12, -6)):
            values = cooling.loc[cooling.arm.eq(arm) & cooling.offset_h.eq(offset)].set_index(
                ["case_id", "offset_h"]).cooling_c - base.xs(offset, level="offset_h", drop_level=False)
            x = k + (j - 0.5) * 0.30
            ax.scatter(np.linspace(x - 0.08, x + 0.08, len(values)), values, s=18, c=color, alpha=0.45)
            ax.scatter(x, values.median(), s=46, c=color, marker="D", label=label if k == 0 else None)
    ax.axhline(0, color=DARK, lw=0.8)
    ax.set(xticks=[0, 1], xticklabels=["−12 h", "−6 h"], ylabel="Paired cooling change (°C)",
           xlabel="First forecast hour relative to onset", title="Fixed event-relative scoring windows")
    ax.legend(fontsize=8)
    for ax in axes:
        ax.grid(alpha=0.15)
    fig.savefig(out / "issuance.png", dpi=150, facecolor="white")
    plt.close(fig)


def markdown(source):
    return nbformat.v4.new_markdown_cell(source.strip())


def code(source):
    return nbformat.v4.new_code_cell(source.strip())


def image(path, alt):
    return code(f'display(Image(filename=str(ASSETS / "{path}"), alt="{alt}"))')


def notebook(cells, destination):
    document = nbformat.v4.new_notebook(cells=cells, metadata={
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python", "file_extension": ".py", "mimetype": "text/x-python"},
    })
    # Execute through IPython in-process so publishing the saved outputs needs
    # no local TCP listener or Jupyter server.
    config = Config({"HistoryManager": {"enabled": False}})
    with TemporaryDirectory() as profile, chdir(BASE), patch.dict(os.environ, {"IPYTHONDIR": profile}):
        shell = InteractiveShell.instance(config=config, profile_dir=ProfileDir.create_profile_dir(profile))
        try:
            for cell in document.cells:
                if cell.cell_type != "code":
                    continue
                with capture_output() as captured:
                    execution = shell.run_cell(cell.source, store_history=True)
                execution.raise_error()
                cell.execution_count = execution.execution_count
                for name in ("stdout", "stderr"):
                    stream = getattr(captured, name)
                    if stream:
                        cell.outputs.append(nbformat.v4.new_output("stream", name=name, text=stream))
                for display_output in captured.outputs:
                    cell.outputs.append(nbformat.v4.new_output("display_data", data=display_output.data,
                                                               metadata=display_output.metadata))
        finally:
            InteractiveShell.clear_instance()
    nbformat.validate(document)
    nbformat.write(document, destination)


SETUP = code("""
from pathlib import Path

import pandas as pd
from IPython.display import Image, display

relative = Path("phase2-model-internals/pair-2/experiments/covariate_front")
ASSETS = next(location for p in (Path.cwd(), *Path.cwd().parents)
              for location in (p / "covariate_front", p / relative) if location.is_dir())
pd.set_option("display.max_columns", 20)
pd.set_option("display.max_rows", 30)
""")

VIENNA = [
    markdown("""
### Eight selected Vienna drops at 5 km

This replay uses the original Vienna grid point 2798. The event timestamp is the minimum 24-hour temperature change in each episode. Lead 13 is that timestamp, since the first forecast hour was twelve clock hours earlier. The local bundle has nine weather channels. The original western bundle has 27 channels from Salzburg, Linz and Melk. Its site choice used wind measured at the drop timestamps. The follow-up fixes history length and picks upstream sites from the three wind vectors available before the forecast. Each matched downwind point has similar distance and observation coverage. Time-shifted controls use readings from 24 hours earlier.

The diagnosed cooling onset is the first sustained three-hour cooling anomaly of at least 2 °C relative to the same hours on the previous day. The test scans from 30 hours before to three hours after the reported drop minimum. This rule diagnoses lead time retrospectively. The forecast input uses only the trailing observed values.
"""),
    image("vienna/spatial_comparison.png", "Vienna neighbour locations, time traces, forecasts and paired spatial controls"),
    markdown("""
**Figure 1b.** The top row places the fixed and wind-selected neighbours on the grid, then orders traces along the observed wind direction. Dots mark the diagnosed arrival. The shaded interval starts after the last observation. In the lower right, negative values favour the first arm in each pair. Circles mark discovery systems, squares mark confirmation systems and triangles mark cases without a 15 km system match within 48 hours.
"""),
    code("""
v_cases = pd.read_csv(ASSETS / "vienna/cases.csv")
v_scores = pd.read_csv(ASSETS / "vienna/scores.csv")
baseline_arms = ["temperature", "local_weather", "west_weather"]
selected = v_scores.loc[v_scores.arm.isin(baseline_arms)]
display(selected.groupby(["history_h", "arm"]).agg(
    cases=("rank", "size"), mean_24h_MAE_C=("mae_c", "mean"),
    mean_error_at_drop_C=("signed_at_drop_c", "mean"),
).round(2))
saved = selected.dropna(subset=["phase1_mae_c"])
print(f"{len(saved)} original forecast scores checked against saved Phase I outputs.")
print("Maximum absolute difference from saved scores",
      f"{(saved.mae_c - saved.phase1_mae_c).abs().max():.3f} °C (MAE),",
      f"{(saved.signed_at_drop_c - saved.phase1_signed_at_drop_c).abs().max():.3f} °C (drop error).")
display(v_cases[["rank", "drop_time", "split", "local_cooling_observed", "upwind_cooling_observed"]])
"""),
    code("""
arms = v_scores[v_scores.history_h.eq(2048)].pivot(
    index="rank", columns="arm", values=["mae_c", "signed_at_drop_c"]
)
vienna_comparison = v_cases.set_index("rank")[["split", "upwind_cooling_observed", "local_cooling_observed"]]
for metric, label in [("mae_c", "MAE"), ("signed_at_drop_c", "drop error")]:
    vienna_comparison[f"Upwind − downwind {label} (°C)"] = (
        arms[metric]["upwind_cooling"] - arms[metric]["downwind_cooling"]
    )
display(vienna_comparison.round(2))
lag = pd.read_json(ASSETS / "vienna/lag_selection.json", typ="series")
lag_held_out = pd.read_csv(ASSETS / "vienna/confirmation_lag.csv")
print(f"Discovery selected a {lag.lag_hours} h travel-time shift.")
display(lag_held_out.pivot(index="rank", columns="arm", values="mae_c").round(2))
"""),
    markdown("""
The paired Vienna comparisons use the same eight timestamps and the same forecast starts at both history lengths. The six cases with a nearby 15 km system inherit its split. The lag was selected using the four discovery cases and applied unchanged to the two confirmation cases. The fitted shift is a predictive adjustment for these few cases. The station-selection and lag comparisons are limited by this support.

The upwind–downwind 24-hour MAE contrast averaged +0.007 °C across the eight cases, with opposite signs in the two confirmation systems. Five cases already showed diagnosed local cooling. Fixed western weather and wind-selected upstream cooling had little effect on the roughly 9 °C warm error at the drop timestamp.
"""),
]


def interval(mean, low, high, digits=2):
    return f"{mean:+.{digits}f} [{low:+.{digits}f}, {high:+.{digits}f}]"


def introduction(base):
    skill = pd.read_csv(base / "weather/precursor_skill.csv")
    use = skill[skill.safe & skill.cohort.eq("all") & skill.metric.eq("MAE_C")].set_index("cue")
    pressure = use.loc["pressure_change"]
    upstream = use.loc["upstream_with_coverage"]
    replay = pd.read_csv(base / "weather/replay_summary.csv")
    scores = replay.loc[replay.split.eq("all") & replay.cohort.eq("cohort:front")].set_index("setup")

    def main_effect(setup):
        if setup not in scores.index:
            return "The corresponding Phase I benchmark is shown below."
        row = scores.loc[setup]
        estimate = interval(row.delta_cooling_c, row.delta_cooling_c_lower95, row.delta_cooling_c_upper95)
        return f"The TiRex-2 replay changed the cooling score by **{estimate} °C**."

    evidence = json.loads((base / "warning/summary.json").read_text())["primary"]
    warn = interval(evidence["mean_c"], evidence["low_c"], evidence["high_c"])
    original = replay.loc[replay.setup.eq("A") & replay.cohort.eq("eligible") & replay.split.eq("all"),
                          "drop_capture_pct"].item()
    matched_n = scores.loc["P", "n"] if "P" in scores.index else 0
    return markdown(f"""
# Why extra inputs fail to improve TiRex-2 cold-front forecasts

A frozen checkpoint replay and an intervention study on Austria's hourly INCA weather grids.

- **Pressure carried useful information at issuance.** Adding pressure tendencies to a simple baseline reduced held-out cooling-magnitude error by **{interval(pressure["mean"], pressure.lower95, pressure.upper95)} °C**. {main_effect("P")}
- **The warning response depended on how it was supplied and paired.** Pairing 16 earlier warnings with drops increased cooling from the 12-hour future warning by **{warn} °C** relative to the same number of shifted warnings in synthetic histories. The one-hour past pulse produced a near-zero interaction. {main_effect("F_vs_F_off")}
- **The northwest-ring cue was weak across the mixed 15 km sample.** Adding ring cooling and coverage reduced blocked cooling-magnitude error by **{interval(upstream["mean"], upstream.lower95, upstream.upper95)} °C**. Coverage and timing varied by location. {main_effect("U_vs_U_shift")}

Brackets are 95% resampling intervals. Positive probe values mean lower error. Positive replay values mean more cooling across the onset windows. The matched forecast contrasts use {matched_n:d} eligible station forecasts. The regenerated target-only forecast captured **{original:.2f}%** of the legacy drop among all 269 eligible station forecasts.

The rest of the notebook follows signals from issuance through patch encoding, transfer between variables, recurrent transport and targeted interventions.
""")


WEATHER = [
    markdown("""
## 1. Weather available at issuance

The 15 km replay follows Phase I Experiments 3 and 4. Each case has a 1,680-hour history and a 24-hour forecast. Hour 0 is the onset of the strongest anomalous three-hour cooling within 12 hours of the original passage label. The first forecast hour is −6 and the last observation is −7. The smooth cooling score is mean q50 at event hours −6 through −1 minus mean q50 at hours 0 through +6. This is equivalent to lead +1 through +6 minus lead +7 through +13. The reported drop-capture metric instead uses the forecast drop from hour 0 to the minimum through +6, divides by the observed drop in the same window and clips the ratio to [0, 1]. Its 2 °C eligibility filter uses realized observations. [Exp 3 replay](../../../../phase1-model-behavior/pair-1/experiments/exp3_front_tells.ipynb) · [Exp 4 rings](../../../../phase1-model-behavior/pair-1/experiments/exp4_changes_upstream.ipynb)

We regenerated station × first-forecast-hour × system keys from the notebooks and the event files. The original forecast archives were unavailable locally. We compare to the aggregate results saved in the Phase I notebooks. The temporal holdout starts on 17 August 2026 UTC. Each system belongs to one partition, with 9 discovery and 6 confirmation systems. The outcomes are separated in calendar time. Contexts from the closest systems overlap by up to 465 hours and 17 same-station pairs share some observations.
"""),
    image("weather/01_aligned.png", "15 km temperature, pressure, ring cooling and warning states aligned to onset"),
    markdown("""
**Figure 1a.** The shaded region contains times after the last observation. In the first row, coloured curves show q50 where a forecast is available. The left column aligns the 269 eligible fronts. The typical example has both rings and the closest drop to the eligible cohort's median. The opposing front had the strongest prior pressure rise among eligible cases without observed upstream cooling. The final column shows a matched-calendar pressure fall with little realized cooling. A missing ring segment indicates that no ring temperature change was available. The drop marker and early warning use realized onset timestamps as oracle inputs.
"""),
    code("""
import json
import numpy as np

weather = pd.read_csv(ASSETS / "weather/manifest.csv")
coverage = pd.read_csv(ASSETS / "weather/coverage.csv")
display(coverage[["split", "cohort", "n", "systems", "calendar_blocks",
                  "eligible", "early_upstream", "geometric_near"]])
with np.load(ASSETS / "weather/trajectories.npz") as inputs:
    index = dict(zip(inputs["case_id"], range(len(inputs["case_id"]))))
    selected = [index[k] for k in weather.loc[weather.cohort.eq("front"), "case_id"]]
    hour = dict(zip(inputs["event_hour"], range(len(inputs["event_hour"]))))
    pressure = inputs["pressure_hpa"][selected]
    for end in (-7, 0):
        change = pressure[:, hour[end]] - pressure[:, hour[-24]]
        print(f"Median station pressure change from hour −24 to {end:+} h"
              f"  {np.nanmedian(change):+.2f} hPa (n={np.isfinite(change).sum()}).")
"""),
    markdown("""
The Phase I weather composite showed a pressure fall of roughly 7 hPa over the day preceding its drop. In this regenerated sample the median station fall from hour −24 to onset was 4.62 hPa. By the last observed hour, 3.39 hPa of the fall was visible on this scale. Of 288 forecast starts with early ring cooling, 255 also had local cooling observed by issuance. The 33 remaining cases supply the clearest opportunity for a spatial lead. [Phase I weather composite and post-front control](../../../../phase1-model-behavior/pair-1/experiments/exp5_after_the_front.ipynb)
"""),
    image("weather/01_effects_and_skill.png", "Per-system changes in model cooling and blocked precursor-probe skill"),
    markdown("""
**Figure 1c.** At left, circles show discovery systems, squares show confirmation systems and diamonds show the pooled estimate with a system-bootstrap interval. In the two probe panels, circles show the entire held-out cohort and squares show fronts with hard negatives only. Positive values mean lower error when a cue is added to the same local-temperature and UTC-hour baseline. These models are ridge logistic regression for front occurrence and ridge regression for the smooth cooling magnitude. Training-block data set the climatology, feature centring and scaling. Issuance-safe features use trailing changes and past-only gap filling. The hard negatives had strong antecedent pressure falls, little realized cooling and no accepted weather system at forecast time. The oracle separates most labelled fronts in this sampled comparison because its timing comes from those labels.
"""),
    code("""
replay = pd.read_csv(ASSETS / "weather/replay_summary.csv")
names = {"A": "Target only", "B": "Past warning", "C": "Random flag", "D": "Weather levels",
         "E": "Future drop marker", "F": "Future early warning", "G": "Three-hour weather changes",
         "U": "NW-ring cooling", "GU": "Changes and rings", "Ua": "NW-ring anomalies",
         "P": "Pressure only", "U_vs_U_shift": "Rings vs 24 h shifted", "F_vs_F_off": "Future warning on vs off"}
front = replay[replay.split.eq("all") & replay.cohort.eq("cohort:front")].set_index("setup")
available = [k for k in names if k in front.index]
comparison = front.loc[available, ["n", "drop_capture_pct", "mae_c", "onset_error_c",
                                   "cooling_c", "delta_cooling_c", "delta_width_c"]]
original = pd.read_csv(ASSETS / "weather/original_notebook_metrics.csv").drop_duplicates("setup").set_index("setup")
display(comparison.join(original[["drop_capture_pct", "mae_c"]].add_prefix("phase1_"), how="outer")
        .reindex(names).rename(index=names).round(3))
"""),
    code("""
pairs = [k for k in ["P", "F_vs_F_off", "U_vs_U_shift", "U_vs_U_shift_controls"] if k in replay.setup.unique()]
hold = replay[replay.split.eq("confirmation") & replay.setup.isin(pairs) &
              replay.cohort.isin(["cohort:front", "cohort:pressure_fall"])]
display(hold[["setup", "cohort", "n", "n_blocks", "delta_cooling_c",
              "delta_cooling_c_lower95", "delta_cooling_c_upper95", "delta_cooling_c_loo_low",
              "delta_cooling_c_loo_high", "delta_mae_c", "delta_width_c"]].round(3))
"""),
    code("""
align = replay.loc[replay.split.eq("all") & replay.cohort.eq("cohort:front")
                   & replay.setup.str.endswith("_label")]
display(align[["setup", "n", "n_systems", "mae_c", "onset_error_c", "delta_cooling_c",
               "delta_cooling_c_lower95", "delta_cooling_c_upper95"]].round(3))
"""),
    markdown("""
The passage-label rerun moves both issuance and the scoring anchor. Its drop-capture percentage uses a later, different observation window and changes the eligibility subset. The table reports smooth paired cooling effects on the same 82 matched station cases.
"""),
    code("""
support = replay[
    replay.split.eq("all") & replay.setup.eq("U") &
    replay.cohort.isin(["both_rings", "no_near_ring", "early_upstream", "no_early_upstream"])
]
display(support[["cohort", "n", "n_systems", "delta_cooling_c", "delta_cooling_c_lower95",
                 "delta_cooling_c_upper95", "delta_mae_c"]].round(3))
"""),
    image("weather/01_quantiles.png", "Lead-by-lead changes in central forecast, quantiles and interval width"),
    markdown("""
**Figure 1d.** Lines show paired held-out responses in °C. The shaded q50 band shows a pointwise weather-system bootstrap interval. A negative q50 value indicates a colder forecast. The dotted line marks onset at lead +7. Width can change even when the cooling-score response stays small.
"""),
    image("issuance/issuance.png", "Successive target-only forecasts and fixed-clock cooling contrasts"),
    markdown("""
**Figure 1e.** Each curve pools one representative station per system. “Seen” counts stations that have observed at least one post-onset temperature 1 °C cooler than at onset. At −12 h and −6 h, both parts of the primary cooling score can be computed on identical event windows. At later issuances the comparison uses the remaining forecast hours. After the drop enters the history, the model's target-only forecast follows the colder values.
"""),
]


TRACES = [
    markdown("""
## 2. What the model sees inside a 32-hour patch

TiRex-2 normalizes each row and embeds 32 hours at a time. It combines temporal recurrent mixing within each row with attention across variables at the same token. Target-only groups skip cross-variate mixing. Known-future covariates also run through a reverse temporal pass that carries later values to earlier tokens. The forecast receiver is token 63 in the padded forward order. It emits leads +1 through +32 through the output head. Lag 1 is the last observed hour. Patch age 0 is the newest observed token and slot 1 is its newest hour. [TiRex-2 internal maps guide](../../TiRex2_Internal_Maps_Guide.md)
"""),
    code("""
preflight = json.loads((ASSETS / "trace/preflight.json").read_text())
display(pd.DataFrame([
    {"input": key, "public parity C": row["parity_max_abs_c"], "no-op C": row["no_op_max_abs_c"],
     "largest kernel or gate error": max(row["reconstruction_max_error"].values()),
     "target differenced": row["diff"], "future-known rows": row["known_rows"]}
    for key, row in preflight["parity"].items()
]).set_index("input"))
"""),
    image("trace/02_saliency.png", "Hourly signed derivatives using lag, patch age and slot coordinates"),
    markdown("""
**Figure 2a.** The signed Jacobian asks how a small change in an observed hour changes a q50 forecast. The cooling-score derivative combines the same two lead windows as the replay. Pressure is shown per hPa, and temperature and ring changes per degree Celsius. Missing or padded hours are masked. Compare the absolute scales before reading the within-patch shares. The derivative holds the discrete preprocessing branch fixed. Centered finite edits at several sizes check the local direction because the recurrent operands use BF16.
"""),
    code("""
saliency = pd.read_csv(ASSETS / "trace/saliency_summary.csv")
display(saliency.round(3))
"""),
    image("warning/warning_slots.png", "Matched all-slot synthetic pulse sweep across the newest and older patches"),
    markdown("""
**Figure 2b.** A one-hour flag and its paired drop move together relative to issuance, probing all 32 slot offsets. The receiver's forecast leads identify output slots. Once a shift moves the drop before issuance, the target history includes that cooling. Compare the two backgrounds and the boundary lags on the signed scale. A slot stripe alone cannot establish attenuation by the patch embedding.

The slot-2 and slot-10 embedding edits moved the representation by different amounts. Equalizing their norms with the same presence mask narrowed the first-layer attention difference. Cooling-score changes stayed within ±0.020 °C over the three tested backgrounds. This intervention demonstrated unequal encoding gain without recovering useful pre-drop cooling.
"""),
    code("""
natural = pd.read_csv(ASSETS / "issuance/natural_slot_summary.csv")
display(natural.round(3))
"""),
    markdown("""
The current one-hour warning always occupies slot 6 at the fixed 15 km issuance. This observational comparison uses the most recent *historical* pulse. It pairs cases from the same weather system and evidence-count stratum whose historical pulses are within eight hours of each other and straddle the same older-patch boundary. It also matches near-ring availability and early upstream cooling, and constrains pressure change and realized drop magnitude. The score is the older-side B−C change minus the newer-side B−C change. Adjacent slots on opposite sides have different lags by construction.
"""),
    markdown("""
## 3. Signal transfer across variables and layers

For each cue, the target observations are identical in the cue and control runs. Continuous inputs use the most recent 24 hours from the same clock hours one day earlier as the control, on shared finite support. The past warning moves 24 hours earlier. The future marker is toggled off under the same known-future declaration. These controls preserve row order and enable replacements in aligned activations.
"""),
    image("trace/03_transfer.png", "Cue and sham activation differences at model stages and cross-variate receiver"),
    markdown("""
**Figure 3a.** A cue can move a representation without moving the cooling score. Magnitude shows the size of the change in each activation. The signed gradient projection shows local alignment with the cooling score. The model's value contributions into the target query are checked against the executed mixer output before residual additions. The paired linear probe below trains on discovery systems and tests cue versus sham on confirmation systems using label flips as a reference. It measures decodability of this comparison.
"""),
    code("""
probe = pd.read_csv(ASSETS / "trace/stage_probe.csv")
display(probe[probe.stage.isin(["embedding", "cross_variate_0", "pre_head", "raw_patch"])].round(3))
"""),
    image("trace/03_vienna_transfer.png", "Cross-variate weights and cue contributions in matched Vienna cases"),
    markdown("""
**Figure 3b.** Two Vienna cases had observed cooling upstream and no diagnosed local cooling by issuance. At a fixed 672-hour history, adding 27 western weather rows or their time-shifted counterparts reduced the upstream cue's relative weight and its immediate contribution at the target. The drop-hour forecast effects were small. This shows competition in the variate mixer while leaving the source of the larger spatial forecast error unresolved.
"""),
    markdown("""
## 4. Recurrent transport to the receiver

The mLSTM coefficients describe how a receiver uses projected values within one temporal mixer. The sLSTM flow reconstructs hidden state by weighting past writes with the realized gates. Running the covariate reverse pass changes the direction of transport. All maps here use original chronological token indices, including for reversed rows.
"""),
    image("trace/04_recurrence.png", "Head coefficients, value contributions, recurrent write flow and gate responses"),
    markdown("""
**Figure 4.** Dotted lines mark cue positions and horizontal dashed lines mark the forecast receiver. Inspect source to receiver transport before cross-variate transfer and the target state after it. The post-front target control checks transport when the model responds to newly observed cooling. The recurrent coefficients and realized gate paths are conditional on the executed state. The replacements in Figure 6 test whether changing those routes moves the forecast.
"""),
]


WARNING = [
    markdown("""
## 5. Does warning evidence in context teach an association?

For each background, the query target history is fixed. At each count, the paired and shuffled histories contain the same synthetic drops and number of flags. The shuffled flags move to matched times. Each history has a query-warning-on and query-warning-off prediction. The difference between those two toggle effects estimates how historical pairing changes the warning response. Eight backgrounds, split across synthetic diurnal series and observed INCA backgrounds, supply independent schedules for uncertainty. The main 0, 1, 2, 4, 8 and 16 counts hold pulse width and lag fixed within each route.
"""),
    image("warning/warning_evidence.png", "Warning response curves and signed lead-by-count heatmaps for three warning routes"),
    markdown("""
**Figure 5a.** Top panels show the cooling-score response with background-resampled intervals. Each heatmap shows the signed q50 change across leads and counts. The first two comparisons toggle the query within paired or shuffled histories. The third panel in each route subtracts those two changes. Strong context learning would give reproducible, correctly timed cooling in that difference.

The 16-example future-warning interaction averaged +2.48 °C on four simulated diurnal series and +0.28 °C on four INCA backgrounds with slower inserted drop shapes. The design varied background and drop shape together. On natural weather cases only 0–5 prior warnings were visible and the direction of the count-stratified effects differed between discovery and confirmation cases.
"""),
    image("warning/warning_controls.png", "Warning pairing sensitivity, intermediate activations and positive controls"),
    markdown("""
**Figure 5b.** Fixed-count variations probe spacing, recency, jitter and false alarms. Cool forecasts after an observed synthetic drop and a known-future continuous cue check that this instrumented setup can move q50. The original single-history +24 h observation is reported alongside the matched experiment in the saved summary.
"""),
    code("""
warn = json.loads((ASSETS / "warning/summary.json").read_text())
print("Replayed single-history 16-example effect at lead +24 h",
      f"{warn['original_pilot_16_example_lead24_c']:+.3f} °C (warning on − off).")
display(pd.Series(warn["mean_controls_q50_c"], name="Mean signed q50 response (°C)").to_frame().round(3))
w = pd.read_csv(ASSETS / "warning/estimates.csv")
display(w[w.paired_examples.eq(16)][["route", "contrast", "backgrounds", "mean_c", "low_c", "high_c",
                                     "leave_one_low_c", "leave_one_high_c"]].round(3))
"""),
    code("""
natural_counts = replay[
    replay.setup.eq("F_vs_F_off") & replay.cohort.str.startswith("warning_pairs:") &
    replay.split.isin(["discovery", "confirmation"])
].copy()
natural_counts["prior pairs"] = natural_counts.cohort.str.split(":").str[-1].astype(int)
display(natural_counts[["split", "prior pairs", "n", "n_systems", "delta_cooling_c",
                        "delta_cooling_c_lower95", "delta_cooling_c_upper95"]].round(3))
"""),
]


INTERVENTIONS = [
    markdown("""
## 6. Which routes move the forecast under intervention?

Recovery copies the cue state into its matched control and scores the change from that control. Removal copies the control state into the cue run and scores the change from the cue. Row count, context, masks and unaffected residuals stay fixed. Identical and unrelated replacements check the instrumentation. For the future marker, the reverse branch can also be blocked with the same input declaration, and normalization statistics can be fixed across the cue pair.

The representative traces use one station per system. The first discovery example carries the full-gradient and detailed recurrent maps. The primary confirmation cut and the all-layer reverse block were specified before confirmation. The trace protocol uses a 0.20 °C meaningful cooling-score effect. The replay and warning study use 0.25 °C. All effects are in absolute °C.
"""),
    image("trace/06_intervention.png", "Intervention site by forecast lead with cue, sham, rescued and removed paths"),
    markdown("""
**Figure 6a.** A useful rescue lowers q50 after onset while retaining an appropriate pre-onset trajectory. Read a rescue with the removal at the same site, the unrelated replacement and the observed-target control. A full branch replacement can transmit an existing small effect. Repeatable direction, timing and controls on held-out systems are needed for a bottleneck claim. This weather trace uses the coincident three-hour marker (E in Phase I). The cohort toggle in Figure 1 uses the earlier twelve-hour warning (F).
"""),
    code("""
cut = pd.read_csv(ASSETS / "trace/intervention_estimates.csv")
keep = cut.split.eq("confirmation") & (
    (cut.arm.eq("actual_minus_sham") & cut.site.isin(["natural", "reverse_block", "fixed_scaling"])) |
    (cut.site.eq("cross_variate") & cut.arm.isin(["recovery", "removal", "sham_site"]))
)
display(cut[keep].round(3))
"""),
    code("""
order = pd.read_csv(ASSETS / "trace/quantile_order_audit.csv")
display(order.round(3))
"""),
    image("trace/06_late_cut.png", "Frozen layer-nine value replacement and reverse blocking across held-out weather and synthetic backgrounds"),
    markdown("""
**Figure 6b.** A layer-9 cut (zero-based) selected on discovery replaces only forecast-receiver covariate values into the target query. The upper panels show paired results for the six held-out systems. The coincident real-weather marker reduced the cooling score by 0.162 °C on average and its on/off gap vanished in every system when both reverse branches were blocked. The late cut transmitted part of that response with uncertainty across systems. In both synthetic backgrounds, reverse blocking largely removed the future-warning effect. The single-layer replacement recovered appreciable cooling in the diurnal case and little in the INCA case.
"""),
    code("""
late = pd.read_csv(ASSETS / "trace/late_cut_estimates.csv")
synthetic = pd.read_csv(ASSETS / "trace/late_cut_synthetic.csv")
display(late.round(3))
display(synthetic.pivot(index="case_id", columns="arm", values="delta_cooling_c").round(3))
"""),
]


def evidence_table(base):
    replay = pd.read_csv(base / "weather/replay_summary.csv")
    completed = set(replay.setup.unique())
    cut = pd.read_csv(base / "trace/intervention_estimates.csv")
    trace_counts = cut.loc[cut.split.eq("confirmation")].groupby("family").n_systems.max().to_dict()
    shown = ", ".join(f"{key.replace('_', ' ')} ({count})" for key, count in sorted(trace_counts.items()))
    return markdown(f"""
## What the evidence supports

| Explanation | Pressure | Warning | Upstream neighbours |
| --- | --- | --- | --- |
| Limited cue at issuance | Pressure changes improved the blocked probe. This explanation alone cannot account for the forecast gap. | Onset-derived flags identify the labelled front by construction. | Northwest rings had little pooled skill for cooling magnitude. Coverage, wind direction and how early local cooling began also matter. |
| Too few or inconsistent examples | Historical pairing was tested for the synthetic flag. | The matched difference supports a pairing effect for both future-known routes in synthetic histories. Its size falls on INCA backgrounds. Natural evidence-count strata had sparse, inconsistent effects. | The matched historical intervention targeted the flag. |
| Patch encoding attenuates the cue | Hourly sensitivity is uneven. The real-case map is exploratory. | Synthetic slot and lag contrasts show when the effect is detectable. Coincident changes in target observations limit attribution to a slot. | The real-case Jacobian shows the scaling of local sensitivities. |
| Transfer or temporal retention | The late receiver cut produced small responses. A causally supported remedy for the pressure forecast gap remains unresolved. | Reverse transport mediated a usable effect on two synthetic backgrounds. The corresponding late cut partly transmitted a warming response to the coincident marker in weather cases. | Weak availability and weak use can coexist. Extra weather rows attenuated the upstream contribution in two Vienna cases, with small effects at the output. |
| Forecast readout damps the signal | The pre-head and raw-patch comparisons show where movement survives. The forecast tests leave an isolated readout bottleneck unresolved. | Cue decodability complements direct replacements. Reverse transport was the better-supported explanation for the synthetic response. | Vienna's small selected sample leaves a separate spatial readout mechanism unresolved. |

**Scope.** The full 15 km replay and the matched Vienna replay answer different questions. The spatial contrasts in Vienna have only two linked confirmation systems. In the 15 km analysis, neighbouring station forecasts within a system share weather and context, so system and calendar-block intervals govern inference. The replay has {len(completed & {"A", "B", "C", "D", "E", "F", "G", "U", "GU", "Ua"})} of the ten Phase I arms regenerated. The number of confirmation systems is given in parentheses for each traced route ({shown}). The climate window and checkpoint are fixed, and the many secondary slot, lead, gate and head comparisons are exploratory.
""")


REPRODUCIBILITY = markdown("""
## Reproducibility

Re-execute the notebook to display the saved results from this folder. Run the inference scripts from `phase2-model-internals/pair-2` in the pinned CPU environment with both local INCA grids available. The model uses source commit `9e9d19a1767845e986a084924ddb64eb1aa1c49a`, checkpoint revision `30788a311699acba7e6393ad9700ea7b7cb9bb2d` and PyTorch 2.9.1 CPU. The loader validates the config and weights against recorded SHA-256 values. Each runner records the forecast settings, split definitions and raw array locations. [Pinned model setup](../../TiRex2_Internal_Maps_Guide.md#install-and-run)

```bash
export HF_HUB_OFFLINE=1
checkpoint="$HOME/.cache/huggingface/hub/models--NX-AI--TiRex-2/snapshots/30788a311699acba7e6393ad9700ea7b7cb9bb2d"

python -m phase2_pair2.covariate_front.covariate_front_weather --summarize
python -m phase2_pair2.covariate_front.covariate_front_weather --checkpoint "$checkpoint" --forecast all
python -m phase2_pair2.covariate_front.covariate_front_weather --summarize

python -m phase2_pair2.covariate_front.covariate_front_vienna --checkpoint "$checkpoint"
python -m phase2_pair2.covariate_front.trace.covariate_front_trace_run freeze
python -m phase2_pair2.covariate_front.trace.covariate_front_trace_run preflight --checkpoint "$checkpoint"
python -m phase2_pair2.covariate_front.trace.covariate_front_trace_run run --scope discovery --checkpoint "$checkpoint"
python -m phase2_pair2.covariate_front.trace.covariate_front_trace_late freeze
python -m phase2_pair2.covariate_front.trace.covariate_front_trace_run run --scope synthetic --checkpoint "$checkpoint"
python -m phase2_pair2.covariate_front.trace.covariate_front_trace_run run --scope confirmation --checkpoint "$checkpoint"
python -m phase2_pair2.covariate_front.trace.covariate_front_trace_run summarize
python -m phase2_pair2.covariate_front.covariate_front_issuance --checkpoint "$checkpoint"
python -m phase2_pair2.covariate_front.covariate_front_issuance --matched-slots

python -m phase2_pair2.covariate_front.warning.covariate_front_warning --smoke --checkpoint "$checkpoint"
python -m phase2_pair2.covariate_front.warning.covariate_front_warning --checkpoint "$checkpoint"
python -m phase2_pair2.covariate_front.warning.covariate_front_warning_slots --checkpoint "$checkpoint"
python -m phase2_pair2.covariate_front.warning.covariate_front_warning_report

python -m phase2_pair2.covariate_front.trace.covariate_front_trace_vienna --checkpoint "$checkpoint"
python -m phase2_pair2.covariate_front.trace.covariate_front_trace_late run --scope confirmation --checkpoint "$checkpoint"
python -m phase2_pair2.covariate_front.trace.covariate_front_trace_late run --scope synthetic --checkpoint "$checkpoint"
python -m phase2_pair2.covariate_front.trace.covariate_front_trace_late audit --checkpoint "$checkpoint"
python -m phase2_pair2.covariate_front.trace.covariate_front_trace_figures

python -m phase2_pair2.covariate_front.covariate_front_report
```

Follow the INCA data instructions to prepare the weather inputs. [Data setup](../../../../data_acquisition/README.md) · [Weather split and coordinates](weather/protocol.json) · [Intervention protocol](trace/trace_protocol.json) · [Vienna protocol](vienna/protocol.json) · [Warning design](warning/design.json)
""")


def spatial_notebook(base):
    from phase2_pair2.covariate_front.upwind.covariate_front_upwind_figures import figures

    from .covariate_front_weather import cluster_stats

    out = base / "upwind"
    scope = "historical"
    key = figures(out, scope)
    protocol = json.loads((out / "frozen_protocol.json").read_text())
    estimates = pd.read_csv(out / "historical_estimates.csv")
    cases = pd.read_csv(out / "historical_cases.csv")
    cohort = pd.read_csv(out / "historical_cohort.csv")
    row = cases[cases.case_id.eq(key)].iloc[0]
    legacy = pd.read_csv(base / "trace/vienna_transfer.csv")
    parity = json.loads((out / "vienna_parity.json").read_text())
    path = pd.read_csv(out / "discovery_path.csv")
    predictions = pd.read_csv(out / "discovery_forecasts.csv")
    control = json.loads((out / "spatial_controls_qa.json").read_text())["observed_post_front"]
    known_positive = json.loads((out / "known_future_positive.json").read_text())
    scores = pd.read_csv(out / "frozen_replay_estimates.csv")
    travel = json.loads((out / "travel_ridge.json").read_text())
    ridge = pd.read_csv(out / "ridge.csv")
    manifest = pd.read_csv(base / "weather/manifest.csv")
    front = manifest[manifest.cohort.eq("front")]
    ring = front[front.early_upstream]
    rich = path[path.case_id.str.startswith("Vienna") & path.stage.eq("edge_0") & path.token.eq(63)].groupby(
        "variant"
    )[["mass", "rms", "key_delta_rms", "value_delta_rms"]].mean()
    key_value_gap = (rich.loc["west_27"] - rich.loc["cue_alone"])[["key_delta_rms", "value_delta_rms"]].abs().max()
    center = predictions[predictions.cohort.eq("pilot") & predictions.variant.isin(["west_27", "shifted_west_27"])]
    native = center[center.layer.eq(-1)].pivot(index=["case_id", "variant"], columns="arm", values="cooling_c")
    repaired = center[center.layer.eq(0)].pivot(
        index=["case_id", "variant"], columns="arm", values="cooling_c"
    )
    restored = repaired.aligned_edge - repaired.shifted_edge - (native.aligned - native.shifted)
    restored_mass = repaired.aligned_mass - repaired.shifted_mass - (native.aligned - native.shifted)
    restored_values = repaired.aligned_values - repaired.shifted_values - (native.aligned - native.shifted)
    redistribution = center[center.layer.eq(0)].noncue_mass_reduction.dropna()
    rank_three = predictions[predictions.case_id.eq("Vienna-3") & predictions.layer.eq(-1)].pivot_table(
        index="variant", columns="arm", values="post_q50_c"
    )
    rank_three_post = rank_three.aligned - rank_three.shifted
    v13 = legacy.query("layer == 0 and arm == 'cooling_alone'").sort_values("rank").q50_delta_drop_c

    def metric(arm, field, *, data=estimates, group="front", cluster="system"):
        return data[(data.arm == arm) & (data.metric == field) & (data.cohort == group)
                    & (data.cluster == cluster)].iloc[0]

    gain = metric("rescue", "delta_cooling_c")
    mae = metric("rescue", "delta_onset_mae_c")
    before = metric("rescue", "delta_pre_q50_c")
    after = metric("rescue", "delta_post_q50_c")
    off = metric("off_route", "delta_cooling_c")
    nonfront = metric("rescue", "delta_cooling_c", group="control")
    removal = metric("removal", "delta_cooling_c")
    recovery = metric("recovery", "delta_cooling_c")
    block = metric("rescue", "delta_cooling_c", cluster="six_weeks")
    front_effects = pd.read_csv(out / "historical_effects.csv").query("cohort == 'front' and arm == 'rescue'")
    support = front_effects.merge(cases[["case_id", "support_first", "support_last"]], on="case_id").sort_values(
        "support_first"
    )
    first, last = (pd.to_datetime(support[name], utc=True) for name in ("support_first", "support_last"))
    connected = first.gt(last.cummax().shift()).cumsum()
    overlap = cluster_stats(support.delta_cooling_c, connected)
    old = metric("rescue", "delta_cooling_c", data=scores)
    replay_forecasts = pd.read_csv(out / "historical_forecasts.csv")
    fronts = replay_forecasts[replay_forecasts.cohort.eq("front")]
    miss = fronts[fronts.arm.eq("rescue")].post_bias_c.mean()
    native_miss = fronts[fronts.arm.eq("aligned") & fronts.variant.eq("cue_alone")].post_bias_c.mean()
    natural = fronts[fronts.variant.eq("cue_alone")].pivot(
        index="case_id", columns="arm", values=["cooling_c", "onset_mae_c"]
    )
    path_rows = path[path.case_id.isin(protocol["finite_input_verified_cases"])]
    source = path_rows[path_rows.stage.eq(f"edge_{protocol['layer']}") & path_rows.token.eq(62)].projection_c.mean()
    recv = path_rows[path_rows.stage.eq(f"edge_{protocol['layer']}") & path_rows.token.eq(63)].projection_c.mean()
    cue_tests = pd.read_csv(out / "spatial_controls.csv").pivot(
        index=["case_id", "variant", "lag", "drop"], columns="arm", values=["cooling_c", "post_q50_c"]
    )
    delayed = (cue_tests.cooling_c.aligned - cue_tests.cooling_c.shifted).xs("past_delayed_copy", level="variant")
    known = (cue_tests.post_q50_c.aligned - cue_tests.post_q50_c.shifted).xs("known_continuous", level="variant")
    known_cut = known_positive["cooling_c"]["removal"] - known_positive["cooling_c"]["aligned"]
    ctrl_first = ridge.loc[ridge.group.eq("all")].set_index("model")
    true_onset = pd.Timestamp(row.issue) + pd.Timedelta(hours=int(row.onset))
    caliper = cases[cases.cohort.eq("front")].down_distance_gap_km.le(45).sum()
    substantive = (gain["mean"] >= protocol["minimum_cooling_c"] and gain.lower95 > 0 and gain.loo_low > 0
                   and mae["mean"] < 0 and after["mean"] < 0 and abs(after["mean"]) > abs(before["mean"]))
    headline = (
        "The receiver edit increased timed cooling in the archived cases." if substantive else
        "The frozen receiver edit fell short of the cooling and onset-error test."
    )
    return [
        markdown(f"""
# Why TiRex-2 missed cooling after an upwind lead

{headline} Across **{int(gain.n_blocks)} archived weather systems**, adding one observed
aligned-minus-shifted contribution at **layer {protocol['layer']}, token {protocol['token']}**
changed onset-window cooling by **{interval(gain['mean'], gain.lower95, gain.upper95, 4)} °C**
and seven-hour onset MAE by **{mae['mean']:+.4f} °C**. We set a +{protocol['minimum_cooling_c']:.2f} °C cooling
minimum before opening the archived spatial cohort. All intervals are 95% resampling intervals.

The upwind rows reached the target query. We measured how much that route could change missed cooling at
the tested dose. Phase I's 15 km temperature-only replay captured 21.1% of the observed onset drop across 269 eligible station
starts. The Vienna replays also stayed warm at the cold-drop minimum. We followed the observed upwind rows to
the target query to see how much of that miss the projected edge could account for.
[Phase I 15 km replay](../../../../phase1-model-behavior/pair-1/experiments/exp3_front_tells.ipynb) · [Phase I Vienna](../../../../phase1-model-behavior/pair-2/Phase1_Pair2_Findings.ipynb)
"""),
        SETUP,
        markdown(f"""
## The upwind lead was visible before issuance

Among {len(ring)} original 15 km front starts with early northwest-ring cooling, {int(ring.cooling_already_visible.sum())}
also had local cooling at issuance. We selected three upwind grid nodes from the last three hours of observed wind
and paired them by distance and coverage with three downwind nodes. Of the {int(gain.n_blocks)} archived front
examples, {caliper} had all three distance gaps within 45 km. We held the 672-hour target history and first forecast
hour fixed. The shifted arm used the same upwind rows 24 hours earlier over the last 48 hours on common finite support.

We timestamped arrival at the second consecutive hour with trailing three-hour cooling at least 2 °C stronger than
at the same hours the previous day. The archived screen yielded {int(cohort.cohort.eq('front').sum())} station starts
across {int(gain.n_blocks)} systems. We kept the start nearest each system's median cue amplitude and matched
{int(nonfront.n_blocks)} system-linked non-front starts by cue amplitude, age, distance and coverage. These
controls also had little local cooling. We reserved the realized local onset
for screening and scoring. Inputs contain observations through the last observed hour.
"""),
        image("upwind/01_observed_lead.png", "Upwind and downwind grid nodes and their observed temperatures before the local onset"),
        markdown(f"""
**Figure 1.** {key} is the lower median of the archived systems by cooling-score effect, with ties ordered by case key.
Its upwind node crossed {abs(int(row.cue_arrival))} hours before the first forecast hour and the target crossed
{int(row.onset)} hours after it ({true_onset:%Y-%m-%d %H:%M} UTC). The paired distance gaps reach
{row.down_distance_gap_km:.0f} km here. The arrow shows the direction of air movement at the target.

Across 186 March–April replay starts, blocked ridge MAE for later cooling was {ctrl_first.loc['local', 'mae']:.2f} °C
with local history and UTC hour, {ctrl_first.loc['upwind', 'mae']:.2f} °C with raw upwind rows, and
{ctrl_first.loc['northwest', 'mae']:.2f} °C with the northwest-ring benchmark.
Travel alignment, fitted on four discovery starts, lowered MAE by {travel['mean']:.2f} °C
[{travel['lower95']:.2f}, {travel['upper95']:.2f}] across {travel['n_blocks']} replay blocks. The score uses fixed
hours relative to issuance so the predictor never receives the realized local onset. The skill test supports a small
timing-dependent cue in this sample.
[Cohort and strata](upwind/cohort.csv) · [Ridge contrasts](upwind/ridge.csv)
"""),
        markdown("""
## The upwind rows reached the target query

We followed aligned and shifted inputs through scaling, patch embedding, temporal mixing, projected upwind
contributions into the target query, target recurrence and the output head. We tested the earlier affected token,
the forecast receiver and both together. For the Vienna pilots the last 24 changed hours fit in the receiver patch.
In the 15 km replay the last 48 changed hours can span both patches. The earlier patch is an affected source
window. It contains the diagnosed cue arrival for cases where that arrival predates hour −32 at issuance.
"""),
        image("upwind/02_internal_path.png", "Projected upwind edge by layer and token, signed cooling projection, and Vienna competition by row count"),
        markdown(f"""
**Figure 2.** The green dashed line marks layer {protocol['layer']}. The signed discovery projections at this
layer averaged {source:+.3f} °C at the
earlier token and {recv:+.3f} °C at the receiver. We used projections to rank the cut and checked their sign with
finite input edits. Two of three raw-input gradients missed the numerical tolerance. We measured the forecast
effect with the edits shown below the traces. We reconstructed the executed attention output from the projected
values and weights before each cut.

In Vienna, the 27 western rows reduced mean layer-0 cue mass from {rich.loc['cue_alone', 'mass']:.3f}
to {rich.loc['west_27', 'mass']:.3f}, and paired edge RMS from {rich.loc['cue_alone', 'rms']:.3f}
to {rich.loc['west_27', 'rms']:.3f}. The aligned-minus-shifted key and value RMS measures changed by at most
{key_value_gap:.6f} when we added the weather rows. Across the two pilots and both 27-row backgrounds, restoring the cue-only
edge changed the aligned-minus-shifted cooling gap by {restored.min():+.3f} to {restored.max():+.3f} °C at this layer.
Mass-only and values-only changes reached {restored_mass.abs().max():.3f} °C and {restored_values.abs().max():.3f} °C
in absolute value. Mass restoration preserved ratios within the two groups and reduced the native non-cue weights
by {redistribution.min():.0%} to {redistribution.max():.0%} on average across heads. At rank 3 the native cue effect on post-onset q50 shifted from
{rank_three_post.loc['cue_alone']:+.3f} °C with the cue alone to {rank_three_post.loc['west_27']:+.3f} °C with
western weather, even as the cue contribution fell. We repeated the native pairs with fixed row statistics.
The native cue-only level shifts at the old lead-13 drop minimum were {v13.iloc[0]:+.3f} °C and
{v13.iloc[1]:+.3f} °C. These shifts use the drop minimum clock.
The one-thread rerun reproduced the legacy table byte for byte. With two threads the largest lead-level difference
from the legacy table was {parity['two_thread_max_abs_lead_delta_c']:.3f} °C.
[Vienna trace](upwind/vienna_reproduction.csv) · [Internal path measurements](upwind/discovery_path.csv)
"""),
        markdown("""
## The receiver edit left most of the warm error

We added the case's own aligned-minus-shifted projected upwind edge to its aligned run. The same vector
subtracted from that run tests removal. Adding the vector to the shifted run tests recovery. The off-route edit
adds the same-norm vector two tokens earlier. We scored mean q50 at event hours −6 through −1 minus mean q50
at 0 through +6, with a separate q50 MAE over 0 through +6. We checked signed change before and after onset
to detect apparent cooling gains caused by a warmer pre-onset trajectory.
"""),
        image("upwind/03_causal_test.png", "Forecast curves, paired changes by lead, and archived system effects for the receiver intervention"),
        markdown(f"""
**Figure 3.** Blue and green shading mark the pre-onset and post-onset scoring windows. The vertical dashed line
at +0.20 °C marks the frozen cooling minimum. We place each non-front marker on its matched front's date.
The archived edit shifted q50 by {before['mean']:+.3f} °C before onset and {after['mean']:+.3f} °C after
onset. Mean post-onset warm error was {native_miss:.2f} °C in the aligned run and {miss:.2f} °C after the edit.
Recovery and removal changed cooling by {recovery['mean']:+.3f} °C and {removal['mean']:+.3f} °C, respectively.
The off-route control changed cooling by {off['mean']:+.3f} °C. The {int(nonfront.n_blocks)} non-front controls
averaged {nonfront['mean']:+.3f} °C with the same editing procedure. The leave-one-system-out means ranged from
{gain.loo_low:+.3f} to {gain.loo_high:+.3f} °C. Resampling {int(block.n_blocks)} six-week blocks gave
{interval(block['mean'], block.lower95, block.upper95, 3)} °C. Grouping all overlapping raw windows into
{overlap['n_blocks']} disjoint sets gave {interval(overlap['mean'], overlap['lower95'], overlap['upper95'], 3)} °C.
The two March–April replay systems averaged
{old['mean']:+.3f} °C. The native aligned-minus-shifted archived cooling gap averaged
{(natural.cooling_c.aligned - natural.cooling_c.shifted).mean():+.3f} °C.
[Archived effects](upwind/historical_effects.csv) · [Frozen replay](upwind/frozen_replay_estimates.csv)
"""),
        markdown(f"""
## Scope and reproduction

Observed post-front target cooling shifted the next 24 q50 hours by {control['mean_c']:+.2f} °C on average in the
target control. In the repeated synthetic spatial copies, past-only cue changes moved cooling by
{delayed.min():+.3f} to {delayed.max():+.3f} °C across tested lags and amplitudes. The known-future continuous
cue moved the post-onset mean by {known.min():+.3f} to {known.max():+.3f} °C. In the 2,048-hour positive control,
a continuous synthetic cue placed at local onset shifted 24-hour q50 by {known_positive['mean_c']:+.2f} °C on
average. Removing the matched receiver contribution changed its cooling score by {known_cut:+.2f} °C.
The tested past-only cues produced small changes at the scored onset.

The March–April 2026 replay shares prior analyses with model selection work. Its model inputs and outcomes use
different dates from the June–July discovery cases and the two Vienna pilot runs. The Vienna station builder also
checks a longer coverage window that overlaps some March–April starts. The 2023–25 archive shares dates with
earlier univariate perturbation work. We downloaded issuance wind for the frozen spatial test. The archive shares
no weather hours with this study's discovery or replay. Nearby archived systems can share context with each other,
so we also resampled blocks and groups of overlapping windows. The upper endpoint bounds the mean effect of
this edit under the sampled conditions. A larger or differently
timed spatial representation could use another route through the checkpoint.

From `phase2-model-internals/pair-2`, use the pinned TiRex-2 CPU environment. Run the wind acquisition in the
repository's acquisition environment. The control batch and the model replay use the pinned checkpoint.
[Environment](../../README.md) · [Experiment log](upwind/discovery.md) · [Frozen protocol](upwind/frozen_protocol.json) · [Archived inputs](upwind/historical_inputs.json)

```bash
python -m phase2_pair2.covariate_front.upwind.covariate_front_upwind_history
export TORCHDYNAMO_DISABLE=1
python -m phase2_pair2.covariate_front.upwind.covariate_front_upwind prepare
python -m phase2_pair2.covariate_front.upwind.covariate_front_upwind discover --threads 2
python -m phase2_pair2.covariate_front.upwind.covariate_front_upwind controls --threads 2
python -m phase2_pair2.covariate_front.upwind.covariate_front_upwind freeze
python -m phase2_pair2.covariate_front.warning.covariate_front_warning --threads 2 --spatial-edge experiments/covariate_front/upwind/frozen_protocol.json
python -m phase2_pair2.covariate_front.upwind.covariate_front_upwind replay --threads 2
python -m phase2_pair2.covariate_front.upwind.covariate_front_upwind confirm --threads 2
python -m phase2_pair2.covariate_front.covariate_front_report
```
"""),
        code("""
estimates = pd.read_csv(ASSETS / "upwind/historical_estimates.csv")
results = estimates.query(
    "cluster == 'system' and cohort == 'front' and arm == 'rescue' "
    "and metric in ['delta_cooling_c', 'delta_onset_mae_c']"
)
display(results[["metric", "mean", "lower95", "upper95", "loo_low", "loo_high", "n_blocks"]].round(3))
"""),
    ]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=NOTEBOOK)
    parser.add_argument("--legacy", action="store_true", help="Regenerate the broader experiment notebook")
    args = parser.parse_args()
    if not args.legacy:
        followup = BASE / "upwind/followup"
        if (followup / "boundary_fresh_effects.csv").exists() and (followup / "fresh/temperatures.csv").exists():
            from phase2_pair2.covariate_front.upwind.covariate_front_upwind_followup_report import read

            cells = read(BASE, markdown, code, image, SETUP)
        else:
            cells = spatial_notebook(BASE)
        notebook(cells, args.out)
        return
    weather_figures(BASE / "weather")
    vienna_figure(BASE / "vienna")
    issuance_figure(BASE / "issuance")
    cells = [introduction(BASE), SETUP, *WEATHER, *VIENNA, *TRACES, *WARNING, *INTERVENTIONS,
             evidence_table(BASE), REPRODUCIBILITY]
    notebook(cells, args.out)


if __name__ == "__main__":
    main()
