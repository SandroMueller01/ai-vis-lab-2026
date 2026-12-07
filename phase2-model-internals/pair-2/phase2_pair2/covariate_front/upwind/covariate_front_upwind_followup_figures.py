"""Render the follow-up spatial evidence from the saved pulse and route tests."""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D

from phase2_pair2.paths import EXPERIMENTS

from .covariate_front_upwind_figures import COLORS, clock, precursor, save

FOLLOWUP = EXPERIMENTS / "covariate_front/upwind/followup"
PULSE_COLORS = {"native": COLORS["target"], "oracle_clock_anchored": COLORS["rescue"],
                "oracle_early_anchored": "#a67a35", "oracle_late_anchored": COLORS["downwind"],
                "plane_anchored": COLORS["upwind"]}
LABELS = {"native": "Native TiRex-2", "oracle_clock_anchored": "Pulse at observed onset",
          "oracle_early_anchored": "Same pulse 6 h early", "oracle_late_anchored": "Same pulse 6 h late",
          "plane_anchored": "Issuance-only clock"}


def illustrative_case(out):
    effects = pd.read_csv(out / "timing_fresh_effects.csv")
    samples = effects.query("variant == 'oracle_clock_anchored' and contrast == 'relative_to_native' and cohort == 'front'")
    return samples.sort_values(["onset_mae_c", "case_id"]).iloc[(len(samples) - 1) // 2].case_id


def plot_route(out, example):
    distributed = pd.read_csv(out / "distributed_discovery.csv").query("cohort == 'front'")
    boundary = pd.read_csv(out / "boundary_synthetic_replay_effects.csv")
    pulse = pd.read_csv(out / "boundary_pulse_discovery.csv").query("cohort == 'front'")
    fresh = pd.read_csv(out / "boundary_fresh_effects.csv").query("case_id == @example")
    fig, (left, middle, right) = plt.subplots(1, 3, figsize=(15.1, 4.7), layout="constrained")
    shifted = distributed.query("variant == 'distributed' and arm == 'shifted'").set_index("case_id").cooling_c
    paths = ["earlier_tokens", "receiver_all_layers", "early_layers", "middle_layers", "late_layers",
             "all_target_output"]
    names = ["Earlier tokens", "Receiver token", "Layers 0–3", "Layers 4–7", "Layers 8–11", "All target attention"]
    for i, cut in enumerate(paths):
        swap = distributed.query("variant == @cut and arm == 'recovery'")
        change = swap.cooling_c - swap.case_id.map(shifted)
        left.scatter(change, [i] * len(change), color=COLORS["downwind"], s=27)
        left.scatter(change.mean(), i, color=COLORS["rescue"], s=42, marker="D")
    left.axvline(0, color="#93a0aa", lw=.9)
    left.set(title="Observed past-only path", xlabel="Cooling gained by transplant (°C)", yticks=range(len(paths)),
             yticklabels=names)
    left.invert_yaxis()
    left.legend(handles=[
        Line2D([], [], color=COLORS["downwind"], marker="o", ls="", label="Per discovery system"),
        Line2D([], [], color=COLORS["rescue"], marker="D", ls="", label="Mean"),
    ], loc="upper right", fontsize=8)

    stages = ["missing", "common_neutral_into_missing", "neutral"]
    values = boundary.pivot(index="case_id", columns="variant", values="cooling_c")[stages]
    for _, row in values.iterrows():
        middle.plot(range(3), row, color="#708391", alpha=.55, marker="o", ms=3, lw=1.1)
    middle.plot(range(3), values.mean(), color=COLORS["rescue"], marker="D", ms=5, lw=2, label="Eight-seed mean")
    measured = fresh.set_index("variant").cooling_c.reindex(stages)
    middle.plot(range(3), measured, color=COLORS["upwind"], marker="s", lw=1.3, label="Illustrative weather case")
    middle.axhline(0, color="#93a0aa", lw=.9)
    middle.set(title="What the reverse cell reads", ylabel="Aligned − shifted cooling (°C)", xticks=range(3),
               xticklabels=["Missing\nfuture input", "Shared neutral\nstate prefix", "Neutral\nfuture input"])
    middle.legend(fontsize=8, loc="best")

    native = pulse[pulse.variant.eq("native")].pivot(index="case_id", columns="arm", values="cooling_c")
    blocked = pulse[pulse.variant.eq("reverse_blocked")].pivot(index="case_id", columns="arm", values="cooling_c")
    y = [native.aligned - native.shifted, blocked.aligned - blocked.shifted]
    stage_names = ["Native\nreverse", "Reverse\nblocked"]
    for cut in ("first", "early", "middle", "late", "all"):
        rows = pulse[pulse.variant.eq(f"prefix_{cut}") & pulse.arm.eq("recovery")].set_index("case_id")
        y.append(rows.cooling_c - native.shifted)
        stage_names.append({"first": "L0", "early": "L0–3", "middle": "L4–7", "late": "L8–11", "all": "All"}[cut])
    for i, v in enumerate(y):
        right.scatter([i] * len(v), v, color=COLORS["downwind"], s=25)
        right.scatter(i, v.mean(), color=COLORS["rescue"], marker="D", s=35)
    right.axhline(0, color="#93a0aa", lw=.9)
    right.axvline(1.5, color="#bac5cc", ls=":", lw=1)
    right.set(title="Retrospectively placed real pulse", ylabel="Cooling response (°C)", xticks=range(len(y)),
              xticklabels=stage_names)
    right.text(0.65, .95, "Future prefix restored", transform=right.transAxes, ha="center", va="top", fontsize=8)
    save(fig, out / "02_reverse_route.png")


def plot_timing(out, example):
    effects = pd.read_csv(out / "timing_fresh_effects.csv")
    forecasts = pd.read_csv(out / "timing_fresh.csv").query("case_id == @example")
    target = pd.read_csv(out / "fresh/temperatures.csv").query("case_id == @example and side == 'target'")
    x = np.arange(24) - forecasts.onset_index.iloc[0]
    observed_onset = int(forecasts.onset_index.iloc[0])
    fig, (left, differences, systems) = plt.subplots(1, 3, figsize=(15.2, 5.0), layout="constrained")
    left.plot(target.hour - observed_onset, target.temperature, color="#253745", lw=2.3, label="Observed")
    leads = [f"lead_{h}" for h in range(1, 25)]
    native = forecasts[forecasts.arm.eq("native")][leads].iloc[0].to_numpy(dtype=float)
    left.plot(x, native, color="#7a7f86", lw=1.6, ls="--", label=LABELS["native"])
    for strategy, color in PULSE_COLORS.items():
        if strategy == "native":
            continue
        row = forecasts[forecasts.variant.eq(strategy) & forecasts.arm.eq("aligned")].iloc[0]
        if strategy == "plane_anchored" and row.forecast_mask == 0:
            continue
        values = row[leads].to_numpy(dtype=float)
        left.plot(x, values, color=color, lw=1.6, label=LABELS[strategy])
        differences.plot(x, values - native, color=color, lw=1.7)
    for axis in (left, differences):
        clock(axis, observed_onset)
        axis.axvspan(-6.5, -.5, color="#c6d6e0", alpha=.30, zorder=0)
        axis.axvspan(-.5, 6.5, color="#bcdfd7", alpha=.42, zorder=0)
        axis.set(xlabel="Hour relative to local onset", xlim=(-12, min(15, x[-1])))
    differences.axhline(0, color="#93a0aa", lw=.8)
    left.set(title="Same pulse at three forecast times", ylabel="Temperature (°C)")
    differences.set(title="Increment on the native forecast", ylabel="q50 change (°C)")
    left.legend(fontsize=8)
    exact = effects.query("variant == 'oracle_clock_anchored' and contrast == 'relative_to_native' and cohort == 'front'")
    exact = exact.sort_values("system")
    issued = effects.query("variant == 'plane_anchored' and contrast == 'relative_to_native' and cohort == 'front'")
    issued = issued.set_index("case_id").loc[exact.case_id]
    controls = effects.query("variant == 'plane_anchored' and contrast == 'relative_to_native' and cohort == 'control'")
    ctrl = exact.system.map(controls.set_index("system").cooling_c)
    y = np.arange(len(exact))
    systems.axvline(0, color="#93a0aa", lw=.9)
    systems.axvline(.2, color="#93a0aa", lw=.9, ls="--")
    systems.scatter(exact.cooling_c, y, color=COLORS["rescue"], label="Verified onset", s=36)
    systems.scatter(issued.cooling_c, y - .11, color=COLORS["upwind"], label="Issuance-only", s=32, marker="D")
    systems.scatter(ctrl, y + .11, color=COLORS["off_route"], label="Non-front, issuance-only", s=24, marker="s")
    systems.set(title="Cooling change across fresh systems", xlabel="Cooling score change vs native (°C)", yticks=y,
                yticklabels=pd.to_datetime(exact.system, utc=True).dt.strftime("%Y-%m-%d"))
    systems.invert_yaxis()
    systems.legend(fontsize=8)
    save(fig, out / "03_timed_forecasts.png")


def figures(out):
    key = illustrative_case(out)
    with plt.rc_context({"axes.spines.top": False, "axes.spines.right": False, "axes.titleweight": "bold",
                         "font.size": 10, "text.color": "#263746", "axes.labelcolor": "#263746"}):
        precursor(out, "fresh", key)
        plot_route(out, key)
        plot_timing(out, key)
    return key


def save_geometry(out):
    from phase2_pair2.covariate_front.covariate_front_weather import Weather15

    from .covariate_front_upwind import geo_file
    from .covariate_front_upwind_cases import SpatialCases
    from .covariate_front_upwind_fresh_data import FRESH

    assets = out / "fresh"
    assets.mkdir(exist_ok=True)
    geo_file(SpatialCases(Weather15(FRESH)), pd.read_csv(out / "fresh_cases.csv"), assets)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=FOLLOWUP)
    opts = parser.parse_args()
    save_geometry(opts.out)
    figures(opts.out)
