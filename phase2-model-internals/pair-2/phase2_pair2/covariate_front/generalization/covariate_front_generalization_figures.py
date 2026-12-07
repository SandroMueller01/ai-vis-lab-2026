"""Draw the three notebook figures from the saved replay estimates."""

import json

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

BANDS = ("1–3", "4–6", "7–12")
INK = "#263549"
COLORS = ("#226a84", "#af522b", "#6a5692", "#426950", "#697381")
POOLED = "pooled 15 km"


def row(table, **filters):
    mask = np.logical_and.reduce([table[key].eq(value) for key, value in filters.items()])
    match = table.loc[mask]
    if len(match) != 1:
        raise ValueError(f"{len(match)} saved estimates for {filters}")
    return match.iloc[0]


def style(fig, axes):
    fig.set_facecolor("white")
    for ax in np.ravel(axes):
        ax.spines[["top", "right"]].set_visible(False)
        ax.spines[["bottom", "left"]].set_color("#bfccd7")
        ax.tick_params(labelsize=9, colors=INK)
        ax.title.set_color(INK)
        ax.set_axisbelow(True)


def error(ax, x, estimate, scale=1, **kwargs):
    if not np.isfinite(estimate["mean"]):
        return
    lo, hi, mid = (estimate[key]*scale for key in ("lower95", "upper95", "mean"))
    if np.isfinite(lo) and np.isfinite(hi):
        ax.errorbar(x, mid, yerr=[[max(0, mid-lo)], [max(0, hi-mid)]], capsize=3, **kwargs)
    else:
        ax.plot(x, mid, **kwargs)


def warning(data):
    cues = pd.read_csv(data / "cues.csv")
    dist = pd.read_csv(data / "warning_distribution.csv")
    fig, (a, b) = plt.subplots(1, 2, figsize=(11, 3.8), layout="constrained")
    style(fig, (a, b))
    front_n = int(row(cues, scope=POOLED, lead="all", metric="visible_cue").n)
    for i, (metric, label) in enumerate((("remaining_h", "Issue to onset"),
                                         ("cue_age_h", "Cue age at issue"),
                                         ("transit_h", "Source drop to target onset"))):
        s = dist.loc[dist.scope.eq(POOLED) & dist.metric.eq(metric)].sort_values("h")
        a.step(np.r_[0, s.h], np.r_[0, 100*s.weight.cumsum()/s.weight.sum()], where="post",
               label=label, color=COLORS[i], lw=2)
    visible = int(dist.loc[dist.scope.eq(POOLED) & dist.metric.eq("transit_h"), "n"].sum())
    a.set(title=f"Time budget on {visible:,} cued starts", xlabel="Elapsed hours",
          ylabel="Cumulative share of cued starts (%)", xlim=(0, 48), ylim=(0, 104))
    a.set_xticks(np.arange(0, 49, 8))
    a.grid(axis="y", alpha=.22)
    a.legend(frameon=False, loc="lower right", fontsize=9)
    for i, scope in enumerate((POOLED, "2025-26 Vienna", "5 km Vienna")):
        name = {POOLED: "Pooled 15 km", "2025-26 Vienna": "Vienna 15 km (2025–26)",
                "5 km Vienna": "Vienna 5 km (2025–26)"}[scope]
        for j, band in enumerate(BANDS):
            result = row(cues, scope=scope, lead=band, metric="visible_cue")
            x = j+(i-1)*.23
            error(b, x, result, 100, marker="o", color=COLORS[i],
                  label=name if j == 0 else None)
            y = max(result["mean"], result["upper95"] if pd.notna(result["upper95"]) else 0)*100
            b.annotate(f'{int(result["count"]):,}/{int(result.n):,}', (x, y), xytext=(0, 4),
                       textcoords="offset points", ha="center", color=COLORS[i], fontsize=7)
    b.set(title=f"Upwind cue coverage · {front_n:,} pooled starts",
          ylabel="Front starts with an observed cue (%)", xlabel="Verified lead band (h)",
          xticks=range(3), xticklabels=BANDS, ylim=(0, 110), xlim=(-.48, 2.48))
    b.grid(axis="y", alpha=.22)
    b.legend(frameon=False, loc="lower right", fontsize=8)
    return fig


def alerts(data):
    scores = pd.read_csv(data / "rules.csv")
    cohort = pd.read_csv(data / "cohort.csv")
    freeze = json.loads((data / "freeze.json").read_text())
    fig = plt.figure(figsize=(11, 6), layout="constrained")
    gs = fig.add_gridspec(2, 2, width_ratios=(1.15, 1))
    scatter, paired, counts = fig.add_subplot(gs[0, 0]), fig.add_subplot(gs[1, 0]), fig.add_subplot(gs[:, 1])
    style(fig, (scatter, paired, counts))
    labels = {
        "earliest": "Earliest", "fitted": "Fitted", "agreement": "Agreement",
        "agreement_common": "Agreement at budget", "static": "Static bearing",
        "local_common": "Local at budget", "alternative_common": "Development alternative at budget",
    }
    for i, arm in enumerate(labels):
        x = row(scores, scope=POOLED, lead="all", arm=arm, metric="false_per_100")
        y = row(scores, scope=POOLED, lead="all", arm=arm, metric="timely")
        marker = "s" if arm == "local_common" else "D" if arm.endswith("_common") else "o"
        edge = "#354e6f" if arm == "local_common" else COLORS[i % len(COLORS)]
        face = "none" if arm == "local_common" else edge
        xerr = [[x["mean"]-x.lower95], [x.upper95-x["mean"]]]
        yerr = [[100*(y["mean"]-y.lower95)], [100*(y.upper95-y["mean"])]]
        scatter.errorbar(x["mean"], 100*y["mean"], xerr=np.maximum(0, xerr), yerr=np.maximum(0, yerr),
                         color=edge, marker=marker, markerfacecolor=face, capsize=2, ls="none",
                         ms=8 if arm == "local_common" else 5, label=labels[arm])
    budget = freeze["budget_per_100"]
    scatter.axvline(budget, ls=":", lw=1, color="#67788a")
    scatter.set(title="Observed trade-off in historical replication",
                xlabel="False alerts per 100 quiet starts", ylabel="Timely hits per 100 front starts",
                xlim=(0, None), ylim=(0, None))
    scatter.grid(alpha=.22)
    scatter.legend(frameon=False, loc="upper left", bbox_to_anchor=(-.01, -.29),
                   fontsize=7, ncol=2, columnspacing=.7, handletextpad=.3)
    scatter.annotate(f"Development budget {budget:g}", (budget, .97), xycoords=("data", "axes fraction"),
                     xytext=(4, -1), textcoords="offset points", fontsize=7, color=INK)
    paired.axhline(0, color="#67788a", lw=1)
    for i, band in enumerate(BANDS):
        for j, (name, label) in enumerate((("agreement − fitted", "Raw rules"),
                                            ("agreement_common − alternative_common", "Same development budget"))):
            point = row(scores, scope=POOLED, lead=band, arm=name, metric="delta_timely")
            error(paired, i + (j-.5)*.24, point, 100, marker="o", color=COLORS[j],
                  label=label if i == 0 else None)
    lead_totals = [int(row(scores, scope=POOLED, lead=b, arm="fitted", metric="timely").n) for b in BANDS]
    paired.set(title="Timely-hit change from agreement",
               ylabel="Paired change (percentage points)", xlabel="Verified lead band (h)",
               xticks=range(3), xticklabels=[f"{label}\nn={n:,}" for label, n in zip(BANDS, lead_totals, strict=True)],
               xlim=(-.45, 2.45))
    paired.grid(axis="y", alpha=.22)
    paired.legend(frameon=False, loc="best", fontsize=8)
    counts.set_axis_off()
    base = cohort.loc[cohort.archive.isin(["2022-23", "2025-26"])]
    rows = []
    for key in ("2022-23", "2025-26", "15 km held", "15 km Vienna"):
        a = row(scores, scope=key, lead="all", arm="agreement_common", metric="timely")
        b = row(scores, scope=key, lead="all", arm="agreement_common", metric="false_per_100")
        rows.append([key.replace("-", "–"), f"{a.n:,}", f"{b.n:,}", f"{100*a['mean']:.2f}", f"{b['mean']:.2f}"])
    labels = {"west-south": "West south", "central-south": "Central south", "central-north": "Central north*",
              "east-south": "East south", "east-north": "East north*"}
    reg = base.groupby("region")[["front", "quiet"]].sum()
    for key, label in labels.items():
        a = row(scores, scope=f"15 km {key}", lead="all", arm="agreement_common", metric="timely")
        b = row(scores, scope=f"15 km {key}", lead="all", arm="agreement_common", metric="false_per_100")
        assert int(a.n) == reg.loc[key, "front"] and int(b.n) == reg.loc[key, "quiet"]
        rows.append([label, f"{a.n:,}", f"{b.n:,}", f"{100*a['mean']:.2f}", f"{b['mean']:.2f}"])
    counts.text(0, .97, "Agreement at the frozen operating point", color=INK, fontsize=11, weight="bold")
    tab = counts.table(cellText=rows, colLabels=["Historical cohort", "Front n", "Quiet n", "Hits / 100", "False / 100"],
                       cellLoc="right", colLoc="right", colWidths=[.29, .16, .17, .18, .2], bbox=(0, .28, 1, .63))
    tab.auto_set_font_size(False)
    tab.set_fontsize(8)
    for (r, c), cell in tab.get_celld().items():
        cell.set_edgecolor("#e2e8ee")
        cell.set_facecolor("#edf2f6" if r in (0, 5) else ("#f8fafc" if r % 2 == 0 else "white"))
        cell.get_text().set_color(INK)
        if c == 0:
            cell.get_text().set_ha("left")
    counts.text(0, .23, "* Spatial blocks held out of fitting. Counts are observed starts.", color=INK, fontsize=8)
    counts.text(0, .19, "Rates use inverse target-inclusion weights.", color=INK, fontsize=8)
    return fig


def forecast_value(data):
    features = pd.read_csv(data / "features.csv")
    values = pd.read_csv(data / "model_scores.csv")
    contrasts = pd.read_csv(data / "model_contrasts.csv")
    fig, axes = plt.subplots(2, 2, figsize=(11, 7.4), layout="constrained")
    style(fig, axes)
    a, b, c, d = axes.ravel()
    changes = [("local_P0 − thermal", "Local P0 over thermal"),
               ("upstream_P0 − thermal", "Upstream P0 over thermal"),
               ("P0_sequence − both_P0", "Pressure sequence over both P0 sets"),
               ("extra_wind − thermal", "Extra wind over thermal"),
               ("thermal − static_thermal", "Wind-based over static geometry")]
    for i, (arm, label) in enumerate(changes):
        point = row(features, scope=POOLED, lead="all", arm=arm, metric="delta_brier")
        mean, low, high = (1000*point[v] for v in ("mean", "lower95", "upper95"))
        a.errorbar(mean, i, xerr=[[max(0, mean-low)], [max(0, high-mean)]], marker="o",
                   color=COLORS[i], capsize=3)
    a.axvline(0, color="#67788a", lw=1)
    a.set(title=f"Weather probes · 12 h Brier score · n={point.n:,}", xlabel="Paired Brier change (× 10⁻³)",
          yticks=range(len(changes)), yticklabels=[label for _, label in changes],
          ylim=(len(changes)-.5, -.5))
    for j, (arm, label) in enumerate((changes[0], changes[2], changes[3])):
        for i, band in enumerate(BANDS):
            r = row(features, scope=POOLED, lead=band, arm=arm, metric="delta_arrival_mae_h")
            error(b, i+(j-1)*.2, r, marker="o", color=COLORS[(0, 2, 3)[j]], label=label if i == 0 else None)
    b.axhline(0, color="#67788a", lw=1)
    b.set(title="Weather probes · arrival error", ylabel="Paired MAE change (h)", xlim=(-.48, 2.48))
    b.legend(frameon=False, fontsize=7, loc="best")
    for j, (arm, label) in enumerate((("gated − single", "Gate only"),
                                      ("network − network_shift", "Network pulse vs shifted"),
                                      ("P0 − P0_shift", "Native P0 vs shifted"),
                                      ("wind − wind_shift", "Native wind vs shifted"))):
        for i, band in enumerate(BANDS):
            r = row(contrasts, scope=POOLED, lead=band, arm=arm, metric="onset_mae_c")
            error(c, i+(j-1.5)*.16, r, marker="o", color=COLORS[j], label=label if i == 0 else None)
    c.axhline(0, color="#67788a", lw=1)
    c.set(title="TiRex-2 · q50 error in the first 7 h after onset",
          ylabel="Paired MAE change (°C)", xlim=(-.48, 2.48))
    c.legend(frameon=False, loc="best", fontsize=7)
    for ax, table, column, metric in ((b, features, changes[0][0], "delta_arrival_mae_h"),
                                      (c, contrasts, "gated − single", "onset_mae_c")):
        counts = [row(table, scope=POOLED, lead=k, arm=column, metric=metric).n for k in BANDS]
        ax.set(xticks=range(3), xticklabels=[f"{k}\nn={n:,}" for k, n in zip(BANDS, counts, strict=True)],
               xlabel="Verified lead band (h)")
    names = (("single", "Single pulse"), ("gated", "Gated single"), ("network", "Network pulse"),
             ("P0", "Native P0"), ("wind", "Native wind"))
    for j, (arm, label) in enumerate(names):
        r = row(values, scope=POOLED, lead="quiet", arm=arm, metric="false_cooling")
        error(d, j, r, 100, marker="o", color=COLORS[j])
        d.annotate(f"{int(r['count'])}/{int(r.n)}", (j, 100*max(r["mean"], r.upper95)), xytext=(0, 4),
                   textcoords="offset points", ha="center", fontsize=8, color=COLORS[j])
    d.set(title="TiRex-2 · extra cooling of ≥0.20 °C vs native q50",
          ylabel="Quiet starts with extra cooling (%)", xticks=range(len(names)),
          xticklabels=[label.replace(" ", "\n", 1) for _, label in names], ylim=(0, None))
    d.margins(y=.16)
    for ax in (b, c, d):
        ax.grid(axis="y", alpha=.22)
    a.grid(axis="x", alpha=.22)
    return fig
