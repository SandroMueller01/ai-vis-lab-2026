"""Render three figures from the saved spatial contrasts."""

import json

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D

COLORS = {
    "target": "#263746", "upwind": "#b44d23", "downwind": "#7a6a9c",
    "aligned": "#b44d23", "shifted": "#7a6a9c", "rescue": "#127b73", "removal": "#416692",
    "off_route": "#7a7f86",
}


def save(fig, path):
    fig.savefig(path, dpi=170, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def clock(ax, onset):
    ax.axvline(0, color="#263746", lw=1.1, zorder=1)
    ax.axvline(-1 - onset, color="#687784", ls=":", lw=1.2, zorder=1)


def exemplar(out, scope):
    effects = pd.read_csv(out / f"{scope}_effects.csv")
    chosen = effects[effects.arm.eq("rescue") & effects.cohort.eq("front")].sort_values(
        ["delta_cooling_c", "case_id"]
    )
    return chosen.iloc[(len(chosen) - 1) // 2].case_id


def precursor(out, scope, key):
    archive = out / scope if scope in ("historical", "fresh") else out
    sites = pd.read_csv(archive / "sites.csv").query("case_id == @key").copy()
    traces = pd.read_csv(archive / "temperatures.csv").query("case_id == @key")
    target = sites[sites.side.eq("target")].iloc[0]
    sites["x"] = (sites.x - target.x) / 1000
    sites["y"] = (sites.y - target.y) / 1000
    onset = int(target.onset)
    fig, (map_ax, time) = plt.subplots(1, 2, figsize=(12.8, 4.1), gridspec_kw={"width_ratios": [1, 1.65]},
                                      layout="constrained")
    for role, frame in sites.groupby("side", sort=False):
        map_ax.scatter(frame.x, frame.y, s=60 if role == "target" else 38, color=COLORS[role], zorder=3,
                       marker="*" if role == "target" else "o", label=role.capitalize())
        for row in frame.itertuples(index=False):
            if role != "target":
                map_ax.annotate(str(row.station), (row.x, row.y), xytext=(3, 5), textcoords="offset points",
                                color=COLORS[role], fontsize=7)
    theta = np.deg2rad(target.wind_from)
    map_ax.annotate("", xy=(0, 0), xytext=(40 * np.sin(theta), 40 * np.cos(theta)),
                    arrowprops={"arrowstyle": "->", "lw": 1.1, "color": "#647380"})
    map_ax.set(title="Issuance-time wind and nodes", xlabel="East of target (km)", ylabel="North of target (km)",
               aspect="equal")
    span_y = max(float(sites.y.max() - sites.y.min()) + 50, 95)
    middle_y = float((sites.y.max() + sites.y.min()) / 2) + 4
    map_ax.set_ylim(middle_y - span_y / 2, middle_y + span_y / 2)
    map_ax.margins(x=0.11)
    map_ax.legend(loc="upper center", ncol=3, frameon=False, fontsize=8)
    for (role, station), frame in traces.groupby(["side", "station"], sort=False):
        selected = sites.loc[sites.station.eq(station), "selected_up"].item()
        time.plot(frame.hour - onset, frame.temperature, color=COLORS[role],
                  lw=2 if role == "target" or selected else 1, alpha=1 if role == "target" or selected else .42)
    clock(time, onset)
    weather = float(target.cue_arrival) - onset
    time.axvline(weather, color=COLORS["upwind"], ls="--", lw=1)
    time.axvspan(-onset, 15, color="#e2e8ed", alpha=.35, zorder=0)
    top = time.get_ylim()[1]
    time.annotate("Forecast hours", (14.5, time.get_ylim()[0]), xytext=(0, 7), textcoords="offset points",
                  ha="right", fontsize=8, color="#586878")
    for x, label, color, y_pad in [(weather, "Upwind arrival", COLORS["upwind"], -19),
                                   (-1-onset, "Last observation", "#586878", -5),
                                   (0, "Local onset", COLORS["target"], -19)]:
        time.annotate(label, (x, top), xytext=(4, y_pad), textcoords="offset points", va="top",
                      fontsize=8, color=color)
    time.set(title=f"Observed temperatures · {key}", xlabel="Hour relative to local onset", ylabel="Temperature (°C)",
             xlim=(-48, 15))
    save(fig, out / "01_observed_lead.png")


def internal_path(out, scope, key, protocol):
    stage = pd.read_csv(out / f"{scope}_path.csv").query("case_id == @key")
    discover = pd.read_csv(out / "discovery_path.csv")
    edges = stage[stage.region.eq("edge")].assign(layer=lambda f: f.stage.str.split("_").str[-1].astype(int))
    candidates = discover[discover.variant.eq("cue_alone") & discover.region.eq("edge")].copy()
    cases = pd.read_csv(out / "trace_cases.csv").query("split == 'discovery' and cohort == 'front'")
    candidates = candidates[candidates.case_id.isin(cases.case_id)]
    candidates["layer"] = candidates.stage.str.split("_").str[-1].astype(int)
    fig, axes = plt.subplot_mosaic([["edges", "projection", "competition"], ["stages", "stages", "restoration"]],
                                  figsize=(14.5, 7.3), height_ratios=[1.15, 1], layout="constrained")
    left, middle, right = (axes[key] for key in ("edges", "projection", "competition"))
    for token, color in [(62, COLORS["downwind"]), (63, COLORS["upwind"])]:
        subset = edges[edges.token.eq(token)].sort_values("layer")
        features = candidates[candidates.token.eq(token)].groupby("layer").projection_c.mean()
        label = f"Token {token}"
        left.plot(subset.layer, subset.rms, color=color, marker="o", lw=1.5, label=label)
        middle.plot(features.index, features, color=color, marker="o", lw=1.5, label=label)
    middle.axhline(0, color="#93a0aa", lw=.85)
    left.set(title=f"Projected upwind edge · {key}", ylabel="Aligned − shifted edge (RMS)", xlabel="Layer")
    middle.set(title="Cooling projection in discovery", ylabel="Signed projection (°C)", xlabel="Layer")
    for axis in (left, middle):
        axis.set_xticks(range(12))
        axis.axvline(protocol["layer"], color=COLORS["rescue"], ls="--", lw=1.1)
    left.legend(fontsize=8, title="Hours before issue\n62: −64 to −33\n63: −32 to −1", title_fontsize=7)
    pilot = discover[discover.case_id.str.startswith("Vienna") & discover.stage.eq("edge_0")
                     & discover.token.eq(63)].copy()
    layouts = ["cue_alone", "west_9", "west_18", "west_27", "shifted_west_27"]
    labels = ["0", "9", "18", "27", "27\nshifted"]
    scale = right.twinx()
    for name, marker in [("Vienna-3", "o"), ("Vienna-7", "s")]:
        rows = pilot[pilot.case_id.eq(name)].set_index("variant").reindex(layouts)
        right.plot(range(len(layouts)), rows.mass, color=COLORS["upwind"], marker=marker, lw=1.2,
                   label=name.replace("-", " "))
        scale.plot(range(len(layouts)), rows.cue_norm, color=COLORS["shifted"], marker=marker, ls=":", lw=1.2)
    right.set(title="Vienna receiver · layer 0", xlabel="Western weather rows",
              ylabel="Upwind attention mass")
    right.set_xticks(range(len(labels)), labels)
    scale.set_ylabel("Absolute edge norm", color=COLORS["shifted"])
    right.yaxis.label.set_color(COLORS["upwind"])
    right.legend(fontsize=8)
    forecast = pd.read_csv(out / "discovery_forecasts.csv")
    discovery = forecast[forecast.case_id.isin(cases.case_id)]
    base = discovery[discovery.arm.eq("shifted")].set_index("case_id").cooling_c
    stage_axis = axes["stages"]
    stage_order = ["embedding_cue", "temporal_0_cue", "temporal_1_target", "pre_head_target"]
    stage_labels = ["Cue embedding", "Cue temporal output\nlayer 0", "Target recurrence\nlayer 1", "Target pre-head"]
    for i, stage_name in enumerate(stage_order):
        subset = discovery[discovery.part.eq(stage_name) & discovery.arm.eq("recovery")]
        delta = subset.cooling_c - subset.case_id.map(base)
        stage_axis.scatter(delta, [i] * len(delta), c=COLORS["downwind"], alpha=.8, s=30)
        stage_axis.scatter(delta.mean(), i, color=COLORS["rescue"], marker="D", s=32)
    stage_axis.axvline(0, color="#93a0aa", lw=.85)
    stage_axis.set(title="Discovery stage replacements at the observed route", yticks=range(4),
                   yticklabels=stage_labels, xlabel="Cooling score change from shifted run (°C)")
    stage_axis.invert_yaxis()
    stage_axis.legend(handles=[
        Line2D([], [], color=COLORS["downwind"], marker="o", ls="", label="Per system"),
        Line2D([], [], color=COLORS["rescue"], marker="D", ls="", label="Mean"),
    ], fontsize=8)
    competition = forecast[forecast.variant.isin(["west_27", "shifted_west_27"])]
    normal = competition[competition.layer.eq(-1)].pivot(index=["case_id", "variant"],
                                                           columns="arm", values="cooling_c")
    restored = competition[competition.layer.eq(0)].pivot(index=["case_id", "variant"],
                                                         columns="arm", values="cooling_c")
    repair_axis = axes["restoration"]
    initial = normal.aligned - normal.shifted
    repaired = restored.aligned_edge - restored.shifted_edge
    for i, label in enumerate(initial.index):
        repair_axis.plot([initial.loc[label], repaired.loc[label]], [i, i], color="#acb7bd", lw=1.45)
    marker = np.arange(len(initial))
    repair_axis.scatter(initial, marker, color=COLORS["upwind"], label="Native", zorder=2)
    repair_axis.scatter(repaired, marker, color=COLORS["rescue"], label="Edge restored", zorder=3)
    repair_axis.axvline(0, color="#93a0aa", lw=.85)
    repair_axis.set(title="Matched Vienna edge restoration", xlabel="Aligned − shifted cooling (°C)", yticks=marker,
                    yticklabels=[f"{case.replace('-', ' ')} · {'shifted west' if arm.startswith('shifted') else 'west'}"
                                 for case, arm in initial.index])
    repair_axis.invert_yaxis()
    repair_axis.legend(fontsize=8)
    save(fig, out / "02_internal_path.png")


def causal_test(out, scope, key, protocol):
    all_fc = pd.read_csv(out / f"{scope}_forecasts.csv")
    forecast = all_fc[all_fc.case_id.eq(key) & all_fc.arm.isin(["aligned", "shifted", "rescue", "removal", "off_route"])]
    onset = forecast.onset_index.iloc[0]
    archive = out / "historical" if scope == "historical" else out
    actual = pd.read_csv(archive / "temperatures.csv").query("case_id == @key and side == 'target'")
    effects = pd.read_csv(out / f"{scope}_effects.csv")
    effect = effects[effects.arm.eq("rescue") & effects.cohort.eq("front")].sort_values("system")
    controls = effects[effects.arm.eq("rescue") & effects.cohort.eq("control")].sort_values("system")
    pool = pd.read_csv(out / f"{scope}_estimates.csv").query(
        "cohort == 'front' and arm == 'rescue' and cluster == 'system' and metric == 'delta_cooling_c'").iloc[0]
    fig, (ax, inset, by_system) = plt.subplots(1, 3, figsize=(15.4, 4.9),
                                               gridspec_kw={"width_ratios": [1.4, 1, 1.1]}, layout="constrained")
    names = {"aligned": "Aligned", "shifted": "Shifted", "rescue": "Edge add-back", "removal": "Edge removal",
             "off_route": "Same-norm off-route"}
    leads = [f"lead_{i}" for i in range(1, 25)]
    hours = np.arange(24) - onset
    ax.plot(actual.hour - onset, actual.temperature, color=COLORS["target"], lw=2.2, label="Observed")
    aligned = forecast.loc[forecast.arm.eq("aligned"), leads].iloc[0].to_numpy(dtype=float)
    for row in forecast.itertuples(index=False):
        values = np.asarray([getattr(row, lead) for lead in leads])
        ax.plot(hours, values, color=COLORS[row.arm], lw=1.5, label=names[row.arm],
                ls="--" if row.arm in ("shifted", "removal") else "-")
        if row.arm != "aligned":
            inset.plot(hours, values - aligned, label=names[row.arm], color=COLORS[row.arm], lw=1.4)
    for axis in (ax, inset):
        clock(axis, onset)
        axis.axvspan(-6.5, -.5, color="#c6d6e0", alpha=.35, zorder=0)
        axis.axvspan(-.5, 6.5, color="#bcdfd7", alpha=.45, zorder=0)
    ax.set(title=f"Forecast at observed onset · {key}", xlabel="Hour relative to local onset",
           ylabel="Temperature (°C)", xlim=(-16, min(15, hours[-1])))
    ax.legend(fontsize=8, ncol=2, loc="best")
    inset.axhline(0, color="#788793", lw=.8)
    inset.set(title="Difference from native aligned q50", xlabel="Hour relative to local onset", ylabel="Change (°C)")
    positions = np.arange(len(effect))
    by_system.axvline(0, lw=1, color="#8c9ba6")
    by_system.axvline(protocol["minimum_cooling_c"], lw=1, color="#8c9ba6", ls="--")
    by_system.scatter(effect.delta_cooling_c, positions, color=COLORS["rescue"], s=33)
    by_system.scatter(effect.delta_onset_mae_c, positions, color=COLORS["removal"], s=25, marker="x")
    dates = pd.to_datetime(effect.system, utc=True).dt.strftime("%Y-%m-%d")
    ctrl = controls.set_index("system").delta_cooling_c
    chosen_controls = effect.system.map(ctrl)
    by_system.scatter(chosen_controls, positions, color=COLORS["off_route"], s=23, marker="s")
    by_system.errorbar(pool["mean"], len(effect), color=COLORS["rescue"], fmt="D", markersize=5,
                       xerr=[[max(0, pool["mean"] - pool.lower95)], [max(0, pool.upper95 - pool["mean"])]],
                       capsize=3)
    by_system.set(title="Paired changes by system", xlabel="Change (°C)", yticks=[*positions, len(effect)],
                  yticklabels=[*dates, "Pooled"], ylim=(-.6, len(effect) + .6))
    by_system.invert_yaxis()
    by_system.legend(handles=[
        Line2D([], [], color=COLORS["rescue"], marker="o", ls="", label="Cooling score"),
        Line2D([], [], color=COLORS["removal"], marker="x", ls="", label="Onset MAE"),
        Line2D([], [], color=COLORS["off_route"], marker="s", ls="", label="Matched non-front"),
    ], loc="best", fontsize=8)
    if len(effect) > 10:
        by_system.tick_params(axis="y", labelsize=7)
    save(fig, out / "03_causal_test.png")


def figures(out, scope):
    protocol = json.loads((out / "frozen_protocol.json").read_text())
    key = exemplar(out, scope)
    with plt.rc_context({"axes.spines.top": False, "axes.spines.right": False, "axes.titleweight": "bold",
                         "font.size": 10, "axes.labelcolor": "#263746", "text.color": "#263746"}):
        precursor(out, scope, key)
        internal_path(out, scope, key, protocol)
        causal_test(out, scope, key, protocol)
    return key
