"""Render three figures from the saved grid replay estimates."""

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from phase2_pair2.covariate_front.generalization.covariate_front_generalization_scores import BANDS

from .covariate_front_grid_internals import EVIDENCE

INK = "#263549"
GREY = "#687584"
BLUE = "#23677f"
RUST = "#ac5031"
GOLD = "#c49137"
LAVENDER = "#71658e"
TEAL = "#377a70"


def configure():
    plt.rcParams.update({
        "font.size": 10, "text.color": INK, "axes.labelcolor": INK, "axes.titlesize": 12,
        "axes.spines.right": False, "axes.spines.top": False, "axes.edgecolor": "#a5adb6",
        "xtick.color": INK, "ytick.color": INK, "legend.frameon": False, "figure.dpi": 120,
        "savefig.dpi": 170, "axes.titleweight": "bold",
    })


def curves(ax, data, series, *, band=None):
    if band:
        data = data.loc[data.lead.eq(band)]
    for arm, label, color, line in series:
        use = data.loc[data.arm.eq(arm)]
        ax.plot(use.relative_hour, use.temperature, label=label, color=color, linestyle=line, lw=2)
    ax.axvspan(0, 6, color=BLUE, alpha=.10, lw=0)
    ax.axvline(0, color=INK, alpha=.65, lw=.8)
    if band:
        lo, hi = {"1–3": (-2, 0), "4–6": (-5, -3), "7–12": (-11, -6)}[band]
        ax.axvspan(lo-.25, hi+.25, color=GOLD, alpha=.22, lw=0)
        ax.set_title(f"Onset at lead {band} h")
    ax.set_xlabel("Hours from observed onset")
    ax.grid(axis="y", alpha=.2)
    ax.set_xlim(-10.2, 12.2)


def native():
    rates = pd.read_csv(EVIDENCE / "native-rates.csv")
    trajectories = pd.read_csv(EVIDENCE / "native-curves.csv")
    rates = rates.loc[rates.scope.eq("Pooled 15 km")]
    trajectories = trajectories.loc[trajectories.scope.eq("Pooled 15 km")]
    fig = plt.figure(figsize=(11.4, 7.6), layout="constrained")
    grid = fig.add_gridspec(2, 3, height_ratios=(1.34, 1))
    ax = fig.add_subplot(grid[0, :])
    labels = [(band, cue) for band in BANDS for cue in ("present", "absent")]
    y = np.array([0, 1, 2.45, 3.45, 4.9, 5.9])
    shade = ("#a2432f", GOLD, LAVENDER, TEAL)
    statuses = ("no onset", "mistimed", "weak cooling", "hit")
    total = np.zeros(len(labels))
    ticks = []
    for metric, color in zip(statuses, shade, strict=True):
        values = [rates.loc[rates.lead.eq(band) & rates.cue.eq(cue) & rates.metric.eq(metric)].iloc[0]
                  for band, cue in labels]
        if metric == "no onset":
            ticks = [f"{band} h  ·  cue {cue}  ·  n={row.n:,.0f}" for (band, cue), row in zip(labels, values, strict=True)]
        width = 100*np.array([r["mean"] for r in values])
        ax.barh(y, width, left=total, height=.71, color=color, label=metric.capitalize())
        for at, left, w in zip(y, total, width, strict=True):
            if w >= 6.3:
                ax.text(left+w/2, at, f"{w:.0f}%", va="center", ha="center",
                        color="white" if metric != "mistimed" else INK, fontsize=9, weight="bold")
        total += width
    ax.set_yticks(y, ticks)
    ax.invert_yaxis()
    ax.set_xlim(0, 100)
    ax.set_xlabel("Target-weighted share of historical front starts (%)")
    ax.set_title("Target-only q50 seldom meets the local onset rule", loc="left")
    ax.legend(ncols=4, loc="lower center", bbox_to_anchor=(.5, 1.12))
    obs = (("Observed", "Observed", INK, "-"), ("native", "Target-only q50", RUST, "--"))
    for j, band in enumerate(BANDS):
        ax = fig.add_subplot(grid[1, j])
        curves(ax, trajectories, obs, band=band)
        if j == 0:
            ax.set_ylabel("Temperature vs last reading (°C)")
            ax.legend(loc="lower left", fontsize=8)
    fig.savefig(EVIDENCE / "01-native-misses.png", bbox_inches="tight")
    plt.close(fig)


def effect_row(rows, contrast, metric, scope="Pooled 15 km"):
    query = rows.loc[rows.scope.eq(scope) & rows.contrast.eq(contrast) & rows.metric.eq(metric)]
    return None if query.empty else query.iloc[0]


def forest(ax, rows, labels, metric, *, scope="Pooled 15 km", units=1, title=None):
    y = []
    captions = []
    for i, key in enumerate(labels):
        if isinstance(key, tuple):
            contrast, caption = key
        else:
            contrast = caption = key
        value = effect_row(rows, contrast, metric, scope)
        if value is None:
            continue
        y.append(i)
        captions.append(caption)
        x = value["mean"]*units
        bounds = np.array([value.system_lower95, value.system_upper95])*units
        if np.isfinite(bounds).all():
            ax.plot(bounds, [i, i], lw=1.6, color=BLUE)
        ax.scatter(x, i, s=35, color=RUST, zorder=3)
    ax.set_yticks(y, captions)
    if y:
        ax.set_ylim(max(y)+.55, -.65)
    ax.axvline(0, color="#a5adb6", lw=.9)
    ax.grid(axis="x", alpha=.2)
    if title:
        ax.set_title(title, loc="left")


def mechanism():
    trace = pd.read_csv(EVIDENCE / "discovery-trace.csv")
    expanded = pd.read_csv(EVIDENCE / "discovery-effects.csv")
    model_effects = expanded
    fig = plt.figure(figsize=(12.2, 8.0), layout="constrained")
    grid = fig.add_gridspec(3, 2, height_ratios=(1.0, 1.45, 1.58))
    route_ax = fig.add_subplot(grid[0, :])
    route_ax.set_axis_off()
    names = ["32-hour\nsource patches", "Source\nembedding", "Temporal\nmixers", "Cross-variate\nattention", "Target receiver\ntoken 63", "q50\nhead"]
    xs = np.linspace(.075, .925, len(names))
    for j, (x, label) in enumerate(zip(xs, names, strict=True)):
        border = RUST if j in (2, 3) else BLUE
        route_ax.text(x, .73, label, ha="center", va="center", transform=route_ax.transAxes,
                      bbox={"fc": "white", "ec": border, "lw": 1.4, "boxstyle": "round,pad=.5"})
        if j < len(names)-1:
            route_ax.annotate("", (xs[j+1]-.062, .73), (x+.062, .73), xycoords="axes fraction",
                              arrowprops={"arrowstyle": "->", "lw": 1.1, "color": GREY})
    route_ax.annotate("Swap reverse-cell prefix before receiver\nKnown-covariate pulse arm",
                      xy=(xs[2], .49), xycoords="axes fraction", xytext=(.27, .02), textcoords="axes fraction",
                      ha="center", color=RUST, fontsize=9, arrowprops={"arrowstyle": "-|>", "color": RUST})
    route_ax.annotate("Swap projected source edges at tokens 62–63\nPast-covariate stage screen",
                      xy=(xs[3], .49), xycoords="axes fraction", xytext=(.68, .02), textcoords="axes fraction",
                      ha="center", color=RUST, fontsize=9, arrowprops={"arrowstyle": "-|>", "color": RUST})
    ax = fig.add_subplot(grid[1, 0])
    cuts = [
        ("scaled_patch", "Scaled patch"), ("embedding", "Source embedding"), ("temporal_0", "First temporal mixer"),
        ("temporal_11", "Last temporal mixer"), ("pre_head", "Target before head"), ("raw", "Raw quantile patch"),
    ]
    values = [trace[f"{name}_relative_rms"].dropna().median() for name, _ in cuts]
    ax.barh(range(len(values)), np.array(values)*100, color=[BLUE]*4+[TEAL]*2)
    ax.set_yticks(range(len(values)), [label for _, label in cuts])
    ax.invert_yaxis()
    ax.set_title("Observed-vs-shifted activation change", loc="left")
    ax.set_xlabel("Median RMS change / shifted-arm RMS (%)")
    ax.grid(axis="x", alpha=.2)
    ax = fig.add_subplot(grid[1, 1])
    layers = np.arange(12)
    edge = [trace[f"edge_{layer}_absolute_rms"].dropna().median() for layer in layers]
    changed = [trace[f"edge_{layer}_delta_rms"].dropna().median() for layer in layers]
    ax.plot(layers + 1, edge, "o-", color=BLUE, label="Projected source contribution")
    ax.plot(layers + 1, changed, "o-", color=RUST, label="Observed − shifted change")
    ax.set_xlabel("Cross-variate attention layer")
    ax.set_ylabel("RMS in projected units")
    ax.set_title("Source contributions at the last two tokens", loc="left")
    ax.legend(fontsize=8)
    ax.grid(axis="y", alpha=.2)
    ax = fig.add_subplot(grid[2, 0])
    forest(ax, expanded, ["Source embedding swap", "First source recurrence swap", "Projected edges recover",
                          "Off-route recover", "Target pre-head swap"], "seven-hour q50 (°C)", title="Past-covariate edits")
    ax.set_xlabel("Mean seven-hour q50 change (°C)")
    ax = fig.add_subplot(grid[2, 1])
    forest(ax, model_effects, ["Verified-time pulse", ("Issue-time pulse", "Fitted-time pulse (shared mask)"), "Reverse blocked",
                               "Reverse prefix restore", "Reverse prefix remove"], "seven-hour q50 (°C)",
           title="Reverse edits and timing controls")
    ax.set_xlabel("Mean seven-hour q50 change (°C)")
    fig.savefig(EVIDENCE / "02-cue-path.png", bbox_inches="tight")
    plt.close(fig)


def confirmation():
    table = pd.read_csv(EVIDENCE / "confirmation-effects.csv")
    curve = pd.read_csv(EVIDENCE / "confirmation-curves.csv").query('scope == "Pooled 15 km"')
    fig = plt.figure(figsize=(12.3, 8.4), layout="constrained")
    grid = fig.add_gridspec(2, 2, width_ratios=(1.1, 1), height_ratios=(1.2, 1))
    ax = fig.add_subplot(grid[0, 0])
    forest(ax, table, [
        "Observed past vs native",
        ("Verified-time pulse", "Verified-time pulse vs shifted"),
        ("Issue-time pulse", "Fitted-time pulse vs shifted"),
        ("Early pulse", "Early pulse vs shifted"),
        ("Late pulse", "Late pulse vs shifted"),
        "Reverse blocked",
        "Reverse prefix restore",
        "Verified-time vs native",
        "Issuance-only vs native",
    ], "seven-hour MAE (°C)", title="Historical 15 km replication")
    ax.axvline(-.20, color=TEAL, lw=1.3, linestyle="--")
    ax.set_xlabel("Seven-hour MAE change (°C)  ·  lower is better")
    ax = fig.add_subplot(grid[0, 1])
    series = (
        ("Observed", "Observed", INK, "-"), ("native", "Target-only q50", GREY, "--"),
        ("pulse_center_observed", "Pulse at verified onset", RUST, "-"),
        ("pulse_fitted_observed", "Pulse at fitted clock", BLUE, ":"),
        ("pulse_center_shifted", "Shifted pulse at verified onset", LAVENDER, "-."),
    )
    curves(ax, curve, series)
    ax.set_title("Same supported front starts", loc="left")
    ax.set_ylabel("Temperature vs last reading (°C)")
    ax.legend(loc="lower left", fontsize=8)
    ax = fig.add_subplot(grid[1, 0])
    groups = ["Pooled 15 km", "2022-23", "2025-26", "Held targets", *BANDS]
    positions = []
    ticks = []
    for i, scope in enumerate(groups):
        row = effect_row(table, "Timing interaction", "seven-hour MAE (°C)", scope)
        if row is not None:
            ticks.append(f"{scope}  ·  {row.n_systems:.0f} groups")
            positions.append(i)
            ax.plot([row.system_lower95, row.system_upper95], [i, i], color=BLUE, lw=1.6)
            ax.scatter(row["mean"], i, s=34, color=RUST, zorder=3)
    ax.set_yticks(positions, ticks)
    ax.invert_yaxis()
    ax.axvline(0, lw=.9, color=GREY)
    ax.grid(axis="x", alpha=.2)
    ax.set_title("Verified minus fitted cue effect", loc="left")
    ax.set_xlabel("Difference in cue–sham MAE change (°C)")
    ax = fig.add_subplot(grid[1, 1])
    forest(ax, table, [
        "Observed past vs native",
        ("Verified-time vs native", "Pulse at fitted quiet clock"),
        "Reverse blocked vs native",
    ], "quiet cooling risk", units=100, title="Quiet starts with seven-hour cooling")
    ax.set_xlabel("Supported quiet starts ≥0.20 °C cooler than native (%)")
    fig.savefig(EVIDENCE / "03-historical-effects.png", bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    configure()
    native()
    mechanism()
    confirmation()
