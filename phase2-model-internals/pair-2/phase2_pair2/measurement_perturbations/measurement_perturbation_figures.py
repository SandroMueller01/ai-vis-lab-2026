"""Figures and result text for the measurement perturbation study."""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
from matplotlib.ticker import MaxNLocator

from .measurement_perturbation_statistics import ARM_NAMES, COHORT_NAMES, PRIMARY_LEADS

COLORS = {"original": "#334155", "end": "#a84e27", "interior": "#1c7182", "end_minus_interior": "#563c81"}
ARM_LABELS = {"original": "Original", "end": "Patch end", "interior": "Matched interior",
              "end_minus_interior": "End − interior"}
METRIC_LABELS = {"movement": "Median movement", "centered_movement": "Centered median movement",
                 "mae": "Median MAE", "pinball": "Pinball loss", "calibration": "Calibration gap",
                 "coverage": "Coverage", "lower_miss": "Lower miss", "upper_miss": "Upper miss",
                 "width": "Interval width", "crossing": "Quantile crossings"}


def _cohorts(frame):
    found = set(frame.cohort)
    return [cohort for cohort in COHORT_NAMES if cohort in found] + sorted(found - set(COHORT_NAMES))


def _cohort_name(cohort):
    return COHORT_NAMES.get(cohort, cohort)


def _quantile(qlevels, q):
    return int(np.flatnonzero(np.isclose(qlevels, q, atol=1e-6, rtol=0))[0])


def _errorbars(ax, x, low, high, color, *, width=0.25, alpha=1):
    ax.vlines(x, low, high, color=color, alpha=alpha, lw=1.2)
    ax.hlines(low, x - width, x + width, color=color, alpha=alpha, lw=1.1)
    ax.hlines(high, x - width, x + width, color=color, alpha=alpha, lw=1.1)


def _schematic(ax):
    ax.axvspan(-64.5, -32.5, color="#e9f0f8")
    ax.axvspan(-32.5, -0.5, color="#f0f2f4")
    ax.axvspan(0.5, 24.5, color="#eef2e5")
    for x, label in ((-48.5, "Older 32-hour patch"), (-16.5, "Newest 32-hour patch"), (12.5, "Same realized future")):
        ax.text(x, 2.26, label, ha="center", va="bottom", fontsize=9, weight="bold")
    for row in (0, 1, 2):
        ax.hlines(row, -64, -1, color="#697989", linewidth=1.2)
        ax.hlines(row, 1, 24, color="#647149", linewidth=1.2)
    ax.axvline(0, color="#4d5966", linewidth=0.8, linestyle="--")
    for x, row, name, marker in ((-33, 1, "end", "D"), (-40, 0, "interior", "o")):
        ax.scatter(x, row, s=37, marker=marker, color=COLORS[name], zorder=3)
        ax.annotate(f"same δ at lag {-x}", (x, row), xytext=(-8, 8), textcoords="offset points",
                    ha="right", color=COLORS[name], fontsize=8)
    ax.set(xlim=(-65, 25), ylim=(-0.36, 2.69), yticks=[2, 1, 0], yticklabels=list(ARM_LABELS.values())[:3])
    ax.set_xticks([-64, -48, -32, -16, 0, 12, 24],
                  ["Lag 64", "Lag 48", "Lag 32", "Lag 16", "Forecast issued", "+12 h", "+24 h"])
    ax.tick_params(axis="both", length=0, pad=5, labelsize=8)
    ax.spines[:].set_visible(False)


def timeline_cases(result):
    """Choose a single representative case per cohort without hand-picking forecasts."""
    picked = []
    for cohort in _cohorts(result.case_contrasts):
        group = result.case_contrasts.loc[result.case_contrasts.cohort == cohort].copy()
        group["distance"] = (group.pinball - group.pinball.median()).abs()
        picked.append(group.sort_values(["distance", "case_id"], kind="stable").index[0])
    return result.case_contrasts.loc[picked]


def figure_trials(result, qlevels, truth, clean, edited, doses, histories=None):
    selected = timeline_cases(result)
    fig = plt.figure(figsize=(10.8, 7.6), layout="constrained")
    fig.suptitle("One edit, three forecasts", x=0.01, ha="left", weight="bold")
    grid = fig.add_gridspec(4, len(selected), height_ratios=(1.5, 1, 1, 1))
    _schematic(fig.add_subplot(grid[0, :]))
    original_legend = [Line2D([], [], color="#181b1e", lw=1.2, ls="--", label="Realized INCA"),
                       Rectangle((0, 0), 1, 1, color="#8795a7", alpha=0.18, label="q10–q90 interval")]
    low, middle, high = [_quantile(qlevels, quantile) for quantile in (0.1, 0.5, 0.9)]
    leads = np.arange(1, PRIMARY_LEADS + 1)
    for column, (i, row) in enumerate(selected.iterrows()):
        # The second magnitude quartile, positive sign, and lag 33 are fixed for display.
        fore = np.stack((clean[i], edited[i, 0, 1, 1, 0], edited[i, 0, 1, 1, 1]))[:, :PRIMARY_LEADS]
        observed = truth[i, :PRIMARY_LEADS]
        if histories is None:
            history = np.array([])
        else:
            history = np.asarray(histories[i])[-12:]
        vals = np.concatenate((fore.ravel(), observed, history))
        minimum, maximum = np.nanmin(vals), np.nanmax(vals)
        pad = max(0.2, (maximum - minimum) * 0.08)
        for a, arm in enumerate(ARM_NAMES):
            ax = fig.add_subplot(grid[a + 1, column])
            if len(history):
                ax.plot(np.arange(-len(history) + 1, 1), history, lw=1.15, color="#79818a")
                ax.axvline(0, color="#697989", linestyle=":", lw=1)
            data = fore[a]
            color = COLORS[arm]
            ax.fill_between(leads, data[:, low], data[:, high], color=color, alpha=0.19, linewidth=0)
            ax.plot(leads, data[:, middle], color=color, lw=1.55)
            ax.plot(leads, observed, "--", color="#181b1e", lw=1.1)
            ax.text(0.03, 0.93, ARM_LABELS[arm], color=color, va="top", transform=ax.transAxes, fontsize=8,
                    weight="bold", bbox={"facecolor": "white", "edgecolor": "none", "alpha": .82, "pad": 1})
            ax.set(ylim=(minimum - pad, maximum + pad), xlim=(-12 if len(history) else 0.5, 24.5),
                   ylabel="°C" if column == 0 else None)
            ax.grid(axis="y", alpha=0.24)
            ax.spines[["right", "top"]].set_visible(False)
            if a == 0:
                origin = pd.Timestamp(row.origin).strftime("%d %b %Y %H:%M UTC")
                point = f" · {row.point_id}" if "point_id" in row else ""
                match = f"lag {int(row.match_lag_1)}" if "match_lag_1" in row and pd.notna(row.match_lag_1) else "its match"
                ax.set_title(f"{_cohort_name(row.cohort)}{point} · {origin}\n"
                             f"+{doses[i, 1]:.2f} °C at lag 33 or {match}", loc="left", fontsize=9)
                if column == len(selected) - 1:
                    ax.legend(handles=original_legend, loc="upper right", fontsize=7, frameon=False)
            if a == 2:
                ax.set_xlabel("Hours after last observation" if len(history) else "Forecast lead (h)")
            else:
                ax.tick_params(labelbottom=False)
    return fig


def _loss_sign_cancellation(sign):
    selected = sign.loc[sign.metric.isin(("mae", "pinball"))]
    estimates = selected.pivot(index=["cohort", "metric", "stratum"], columns="sign",
                                values=["end_delta", "interior_delta", "contrast"])
    if estimates.empty or not {-1, 1}.issubset(estimates.columns.get_level_values(1)):
        return False
    minus = estimates.xs(-1, axis=1, level=1)
    plus = estimates.xs(1, axis=1, level=1)
    return bool(((minus * plus) < 0).any().any())


def figure_dose(result):
    cohorts = _cohorts(result.dose)
    fig, axes = plt.subplots(len(cohorts), 3, figsize=(11.6, 3.15 * len(cohorts) + 0.65),
                             squeeze=False, layout="constrained", sharex=True)
    fig.suptitle("Forecast movement and score by error size", x=0.01, ha="left", weight="bold")
    unpack = {"end": "end_delta", "interior": "interior_delta", "end_minus_interior": "contrast"}
    signs = _loss_sign_cancellation(result.sign)
    for row, cohort in enumerate(cohorts):
        for column, metric in enumerate(("movement", "mae", "pinball")):
            ax = axes[row, column]
            group = result.dose.loc[(result.dose.cohort == cohort) & (result.dose.metric == metric)]
            x = group.mean_dose_c.to_numpy()
            offset = max(float(np.ptp(x)) * 0.014, 0.001)
            ax.axhline(0, color="#737b85", lw=0.8)
            band = float(group.band.iloc[0])
            if np.isfinite(band):
                ax.axhspan(-band, band, color="#d9dce1", alpha=0.55, linewidth=0)
            for i, (arm, value) in enumerate(unpack.items()):
                position = x + offset * (i - 1)
                color = COLORS[arm]
                ax.plot(position, group[value], "o-", color=color, lw=1.4, ms=3.0, label=ARM_LABELS[arm])
                if arm == "end_minus_interior":
                    _errorbars(ax, position, group.low, group.high, color, width=offset * 0.62)
                if signs and metric in ("mae", "pinball"):
                    for sign, style in ((-1, ":"), (1, "--")):
                        subgroup = result.sign.loc[(result.sign.cohort == cohort) & (result.sign.metric == metric)
                                                   & (result.sign.sign == sign)]
                        ax.plot(position, subgroup[value], linestyle=style, lw=0.85, color=color, alpha=0.52)
            ax.spines[["right", "top"]].set_visible(False)
            ax.grid(axis="y", alpha=0.21)
            if row == 0:
                ax.set_title(METRIC_LABELS[metric], weight="bold", fontsize=10)
            if row == len(cohorts) - 1:
                ax.set_xlabel("Mean error magnitude (°C)")
            label = "Absolute q50 change (°C)" if metric == "movement" else "Loss change (°C)"
            ax.set_ylabel(f"{_cohort_name(cohort)}\n{label}" if column == 0 else label)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    labels[-1] += " (95% CI)"
    handles.append(Rectangle((0, 0), 1, 1, color="#d9dce1", alpha=0.55, linewidth=0))
    labels.append("Practical effect band")
    if signs:
        handles.extend([Line2D([], [], ls=":", color="#69737d"), Line2D([], [], ls="--", color="#69737d")])
        labels.extend(["Minus sign", "Plus sign"])
    fig.legend(handles, labels, loc="outside lower center", ncols=len(handles), frameon=False, fontsize=8)
    return fig


def _matched_lead_panels(axes, result):
    palettes = {"ordinary": "#2d6585", "pre_front": "#a15835"}
    for ax, metric in zip(axes, ("movement", "pinball"), strict=True):
        for cohort, group in result.lead.groupby("cohort", sort=True):
            rows = group.loc[(group.arm == "end_minus_interior") & (group.metric == metric)]
            ax.plot(rows.lead, rows.estimate, lw=1.45, color=palettes.get(cohort), label=_cohort_name(cohort))
        ax.axhline(0, color="#697989", lw=0.7)
        ax.axvline(32.5, color="#697989", linestyle="--", lw=0.85)
        ax.set(xlim=(1, 64), xlabel="Forecast lead (h)", ylabel="End − interior (°C)")
        ax.set_title(f"Matched {METRIC_LABELS[metric].lower()} by lead", loc="left", fontsize=9, weight="bold")
        ax.grid(axis="y", alpha=0.2)
        ax.spines[["right", "top"]].set_visible(False)
    axes[-1].legend(frameon=False, loc="best", fontsize=8)


def figure_sweep(sweep_table, result):
    if sweep_table is None or sweep_table.empty:
        fig, axes = plt.subplots(1, 2, figsize=(10.8, 3.1), layout="constrained")
        fig.suptitle("Where the matched patch pattern reaches the future", x=.01, ha="left", weight="bold")
        _matched_lead_panels(axes, result)
        return fig
    cohorts = _cohorts(sweep_table)
    rows = [(cohort, stratum) for cohort in cohorts for stratum in ("typical", "upper")]
    fig = plt.figure(figsize=(10.9, 2.05 * len(rows) + 2.65), layout="constrained")
    fig.suptitle("Where the patch pattern reaches the future", x=0.01, ha="left", weight="bold")
    grid = fig.add_gridspec(len(rows) + 1, 2, height_ratios=[1] * len(rows) + [1.05])
    for column, metric in enumerate(("movement", "pinball")):
        all_values = sweep_table.loc[sweep_table.metric == metric, "estimate"]
        w = max(float(np.nanmax(np.abs(all_values))), 1e-6)
        max_color = w
        min_color = 0 if metric == "movement" else -w
        color = "magma" if metric == "movement" else "RdBu_r"
        heat_axes = []
        for i, (cohort, stratum) in enumerate(rows):
            ax = fig.add_subplot(grid[i, column])
            heat_axes.append(ax)
            group = sweep_table.loc[(sweep_table.cohort == cohort) & (sweep_table.stratum == stratum)
                                    & (sweep_table.metric == metric)]
            heat = group.pivot(index="slot", columns="lead", values="estimate").sort_index().sort_index(axis=1)
            im = ax.imshow(heat, aspect="auto", extent=(0.5, 64.5, 32.5, 0.5),
                           cmap=color, vmin=min_color, vmax=max_color, interpolation="nearest")
            ax.axvline(32.5, color="#687483", ls="--", lw=0.85)
            ax.add_patch(Rectangle((0.5, 0.5), 64, 2, fill=False, lw=1.15, edgecolor="#2d9c9b"))
            ax.set_xticks([1, 16, 32, 48, 64])
            ax.set_yticks([1, 8, 16, 24, 32])
            if column == 0:
                dose = group.mean_dose_c.iloc[0]
                ax.set_ylabel(f"{_cohort_name(cohort)} · {dose:.2f} °C\nInput slot", fontsize=8)
            if i == 0:
                ax.set_title("Absolute q50 movement" if metric == "movement" else "Pinball loss change",
                             fontsize=10, weight="bold")
            if i == len(rows) - 1:
                ax.set_xlabel("Forecast lead (h)")
        fig.colorbar(im, ax=heat_axes, shrink=0.8, label="°C")
    _matched_lead_panels([fig.add_subplot(grid[-1, j]) for j in range(2)], result)
    return fig


def figure_calibration(result):
    cohorts = _cohorts(result.reliability)
    fig = plt.figure(figsize=(12, 3.0 * len(cohorts) + .5), layout="constrained")
    fig.suptitle("Did calibration improve?", x=0.01, ha="left", weight="bold")
    grid = fig.add_gridspec(len(cohorts), 4, width_ratios=(1.15, 1.15, 1.1, 0.56))
    interval_widths = result.intervals.loc[result.intervals.metric == "width", list(ARM_NAMES)].to_numpy()
    width_padding = max(np.ptp(interval_widths) * 0.08, 0.025)
    width_limits = (interval_widths.min() - width_padding, interval_widths.max() + width_padding)
    for row, cohort in enumerate(cohorts):
        rel = result.reliability.loc[result.reliability.cohort == cohort]
        interval = result.intervals.loc[result.intervals.cohort == cohort].set_index("metric")
        reliability, difference, comp, width = [fig.add_subplot(grid[row, j]) for j in range(4)]
        reliability.plot((0, 100), (0, 100), color="#697989", linestyle="--", lw=0.75)
        difference.axhline(0, color="#697989", lw=0.75)
        comp.axvline(80, color="#697989", lw=0.75, linestyle="--")
        comp.axvline(10, color="#697989", lw=0.75, linestyle="--")
        shown = ("coverage", "lower_miss", "upper_miss")
        for i, arm in enumerate(ARM_NAMES):
            data = rel.loc[rel.arm == arm]
            color = COLORS[arm]
            x = data["quantile"].to_numpy() * 100
            reliability.plot(x, data.hit_rate * 100, "o-", color=color, lw=1.0, ms=3, label=ARM_LABELS[arm])
            if arm != "original":
                off = (i - 1.5) * 1.4
                difference.plot(x + off, data.delta * 100, "o-", color=color, lw=0.8, ms=2.8)
                _errorbars(difference, x + off, data.delta_low * 100, data.delta_high * 100,
                           color, width=0.65, alpha=0.6)
            comp.scatter(interval.loc[list(shown), arm] * 100, np.arange(3) + (i - 1) * 0.17, color=color, s=15)
            width.scatter(interval.loc["width", arm], (i - 1) * 0.22, color=color, s=18)
        diff = rel.loc[rel.arm == "end_minus_interior"]
        x = diff["quantile"].to_numpy() * 100
        difference.plot(x, diff.delta * 100, "D-", color=COLORS["end_minus_interior"], lw=1, ms=2.6)
        _errorbars(difference, x, diff.delta_low * 100, diff.delta_high * 100,
                   COLORS["end_minus_interior"], width=0.7)
        reliability.set(xlim=(0, 100), ylim=(0, 100), xlabel="Nominal quantile (%)",
                        ylabel=f"{_cohort_name(cohort)}\nObserved below (%)")
        difference.set(xlim=(0, 100), xlabel="Nominal quantile (%)", ylabel="Hit rate difference (pp)")
        comp.set(xlim=(-3, 103), xlabel="Frequency (%)", yticks=np.arange(3),
                 yticklabels=["Coverage", "Lower miss", "Upper miss"])
        comp.invert_yaxis()
        width.set(xlabel="Width (°C)", xlim=width_limits, yticks=[], ylim=(-.45, .45))
        width.xaxis.set_major_locator(MaxNLocator(nbins=3))
        if row == 0:
            for ax, title in zip((reliability, difference, comp, width),
                                 ("Quantile reliability", "Paired differences (95% CI)", "80% interval", "Mean width"),
                                 strict=True):
                ax.set_title(title, fontsize=10, weight="bold")
        for ax in (reliability, difference, comp, width):
            ax.spines[["right", "top"]].set_visible(False)
            ax.tick_params(labelsize=8)
        width.spines["left"].set_visible(False)
    keys = [Line2D([], [], color=COLORS[arm], lw=1.4, label=ARM_LABELS[arm]) for arm in ARM_LABELS]
    fig.legend(handles=keys, loc="outside lower center", ncols=4, frameon=False, fontsize=8)
    return fig


def opening_sentence(result):
    cohorts = _cohorts(result.primary)
    resolved_rows = result.primary.loc[result.primary.metric.isin(("mae", "pinball", "calibration"))]
    verdicts = set(resolved_rows.verdict)
    movement = result.primary.loc[result.primary.metric == "movement"].set_index("cohort")
    larger = [cohort for cohort in cohorts if movement.loc[cohort, "low"] > 0]
    if not larger:
        return "The held-out starts did not establish a larger patch-end response under the applied temperature errors."
    where = " and ".join(_cohort_name(cohort).lower() for cohort in larger)
    if verdicts == {"little practical effect"}:
        return (f"Patch-end errors moved TiReX-2 forecasts more in {where} weather, with little practical effect on "
                "accuracy or calibration across the scored cohorts.")
    if verdicts <= {"little practical effect", "unresolved"}:
        return (f"Patch-end errors moved TiReX-2 forecasts more in {where} weather, while the paired intervals "
                "showed little practical effect or left the effect unresolved for accuracy and calibration.")
    effects = []
    for row in resolved_rows.itertuples():
        if row.verdict in ("harm", "benefit"):
            effect = "worsened" if row.verdict == "harm" else "improved"
            effects.append(f"{effect} {_cohort_name(row.cohort).lower()} {METRIC_LABELS[row.metric].lower()}")
    if len(effects) <= 3:
        phrase = ", ".join(effects[:-1]) + " and " + effects[-1] if len(effects) > 1 else effects[0]
        return f"Patch-end errors moved TiReX-2 forecasts more in {where} weather and {phrase}."
    return (f"Patch-end errors moved TiReX-2 forecasts more in {where} weather, with practical changes in "
            "multiple accuracy or calibration estimates.")


def figure_takeaways(result, sweep_table=None):
    """Generate exactly one data-based sentence for each of the four figures."""
    primary = result.primary
    cohorts = _cohorts(primary)
    picked = timeline_cases(result)
    trial_changes = [f"{_cohort_name(row.cohort).lower()} {row.pinball:+.3f} °C" for row in picked.itertuples()]
    trial = "The selected examples have case-level patch-end minus interior pinball changes of " + " and ".join(trial_changes) + "."
    move = primary.loc[primary.metric == "movement"].set_index("cohort")
    movement = [f"{_cohort_name(cohort).lower()} {move.loc[cohort, 'contrast']:+.3f} °C" for cohort in cohorts]
    dose = "Across error strata, the absolute median movement contrast averaged " + " and ".join(movement) + "."
    sweep = "The matched lead estimates show how the paired contrast varies through the 32/33-hour transition."
    if sweep_table is not None and not sweep_table.empty:
        contents = sweep_table.loc[(sweep_table.metric == "movement") & (sweep_table.lead <= 24)]
        grouped = contents.assign(edges=contents.slot <= 2).groupby(["cohort", "edges"]).estimate.mean().unstack()
        edges = grouped[True] - grouped[False]
        values = [f"{_cohort_name(cohort).lower()} {edges[cohort]:+.3f} °C" for cohort in edges.index]
        sweep = "Through lead +24, the sweep’s mean slots 1–2 minus other-slot movement was " + " and ".join(values) + "."
    cal = primary.loc[primary.metric == "calibration"].set_index("cohort")
    effects = [f"{_cohort_name(cohort).lower()} {100 * cal.loc[cohort, 'contrast']:+.2f} pp" for cohort in cohorts]
    calibration = "The patch-end minus interior calibration gap was " + " and ".join(effects) + "."
    return trial, dose, sweep, calibration
