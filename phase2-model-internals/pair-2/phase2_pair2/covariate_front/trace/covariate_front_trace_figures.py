"""Plot native TiRex-2 traces and summarize paired interventions using saved arrays."""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .covariate_front_trace_run import CACHE, OUT

FAMILIES = {
    "pressure": "Pressure tendency",
    "upstream": "Northwest rings",
    "past_warning": "Past warning",
    "future_warning": "Future marker",
}
SITES = {
    "embedding": "Cue embedding",
    "temporal": "Covariate forward cell",
    "reverse": "Covariate reverse cell",
    "cross_variate": "Covariate values into target",
    "target_recurrence": "Target recurrence",
    "pre_head": "Target pre-head",
}
SEED = 2606


def image(ax, values, vmax, *, signed, extent=None, origin="upper"):
    return ax.imshow(
        values,
        cmap="RdBu_r" if signed else "magma",
        vmin=-vmax if signed else 0,
        vmax=vmax,
        aspect="auto",
        interpolation="nearest",
        extent=extent,
        origin=origin,
    )


def cache_name(cache, case, family):
    return cache / f"{case}_{family}.npz"


def save(fig, path):
    fig.savefig(path, dpi=145, facecolor="white", bbox_inches="tight")
    plt.close(fig)


def available(cache, case, families):
    return {f: cache_name(cache, case, f) for f in families if cache_name(cache, case, f).exists()}


def fold(values, data):
    """Fold [variate, hour] by native age and reverse within-patch slot."""
    age, slot, hour = (data[f"coord_{k}"] for k in ("patch_age", "slot", "raw_hour"))
    out = np.full((len(values), age.max() + 1, 32), np.nan, dtype=np.float32)
    out[:, age, slot - 1] = values[:, hour]
    return out


def saliency(cache, case, out):
    paths = available(cache, case, ("pressure", "upstream"))
    if not paths:
        return
    panels, qa = [], []
    for family, path in paths.items():
        labels = ["Temperature", "Pressure tendency"] if family == "pressure" else [
            "Temperature", "Near northwest ring", "Far northwest ring"
        ]
        with np.load(path) as data:
            folded = fold(data["grad_cooling"], data)
            hourly = np.stack([fold(lead, data) for lead in data["grad"]], axis=1)
            raw = data["raw_true"]
            # The padded native model context ends at the forecast receiver's last hour.
            end = (int(data["coord_receiver_token"][0]) + 1) * 32
            prior = raw[:, end - 24:end]
            for i, (label, scores, lead) in enumerate(zip(labels, folded, hourly, strict=True)):
                if family == "upstream" and label == "Temperature" and "pressure" in paths:
                    continue
                panels.append((label, scores, lead))
                magnitude = np.abs(scores)
                recent = magnitude[:1, :24]
                threshold = -0.5 if family == "pressure" else -2.0
                cue_hours = prior[i, ::-1] <= threshold
                qa.append({
                    "case_id": case, "family": family, "variate": label,
                    "abs_cooling_gradient": np.nansum(magnitude),
                    "abs_latest_24h_share": np.nansum(recent) / np.nansum(magnitude),
                    "precursor_threshold_past_3h_physical_units": threshold if i else np.nan,
                    "precursor_hours_in_latest_24h": int(cue_hours.sum()) if i else np.nan,
                    "abs_precursor_hour_share": np.nansum(recent[0, cue_hours]) / np.nansum(magnitude)
                    if i else np.nan,
                })
            print(f"{family} finite differences at +lead/row/lag {data['fd_location']} "
                  f"gradient={data['fd_gradient']:.6g}, steps/slopes={data['fd_steps_slopes'].tolist()}")
    n = len(panels)
    fig, axs = plt.subplots(5, n, figsize=(3.25 * n, 10.9), layout="constrained", squeeze=False)
    score_v = np.nanmax([np.nanmax(np.abs(s)) for _, s, _ in panels])
    lead_v = np.nanmax([np.nanmax(np.abs(j[:, :2])) for _, _, j in panels])
    share_v = max(np.nanmax(np.abs(score) / np.maximum(np.nansum(np.abs(score), axis=1, keepdims=True), 1e-12))
                  for _, score, _ in panels)
    for column, (label, score, jac) in enumerate(panels):
        score_img = image(axs[0, column], score, score_v, signed=True, extent=(.5, 32.5, len(score)-.5, -.5))
        raw_img = image(axs[1, column], np.abs(score), score_v, signed=False,
                        extent=(.5, 32.5, len(score)-.5, -.5))
        share = np.abs(score) / np.maximum(np.nansum(np.abs(score), axis=1, keepdims=True), 1e-12)
        share_img = image(axs[2, column], share, share_v, signed=False,
                          extent=(.5, 32.5, len(score)-.5, -.5))
        axs[0, column].set_title(label, fontsize=11)
        for age in (0, 1):
            lead_img = image(axs[3 + age, column], jac[:, age], lead_v, signed=True,
                             extent=(.5, 32.5, .5, 24.5), origin="lower")
        for ax in axs[:, column]:
            ax.set_xticks([1, 8, 16, 24, 32])
            ax.set_xlabel("Slot from newest hour")
    for row, label in enumerate(["Patch age", "Patch age", "Patch age", "Lead (h), age 0", "Lead (h), age 1"]):
        axs[row, 0].set_ylabel(label)
    fig.colorbar(score_img, ax=axs[0], shrink=.7, label="Cooling-score change (°C per physical unit)")
    fig.colorbar(raw_img, ax=axs[1], shrink=.7, label="Absolute cooling sensitivity")
    fig.colorbar(share_img, ax=axs[2], shrink=.7, label="Within-patch share", ticks=[0, .1, .2])
    fig.colorbar(lead_img, ax=axs[3:], shrink=.7, label="q50 change (°C per physical unit)")
    fig.suptitle("Signed input sensitivity in a pre-front weather example", fontsize=15)
    save(fig, out / "02_saliency.png")
    pd.DataFrame(qa).to_csv(out / "saliency_summary.csv", index=False)


def transfer(cache, case, out):
    paths = available(cache, case, FAMILIES)
    if not paths:
        return
    ncols = len(paths)
    fig, axs = plt.subplots(3, ncols, figsize=(3.35 * ncols, 7.8), layout="constrained", squeeze=False)
    history = slice(53, 65)
    packed = []
    summaries = []
    for family, path in paths.items():
        with np.load(path) as data:
            keys = sorted((k for k in data if k.startswith("attention_values_")), key=lambda key: int(key.rsplit("_", 1)[1]))
            raw = np.stack([data[k].mean(axis=(1, 2)) for k in keys])
            align = np.stack([data[k.replace("values_", "projected_")].sum(axis=(1, 2)) for k in keys])
            stages = [
                "embedding", "temporal_0", "reverse_0", "cross_variate_0", "variate_output_0", "pre_head"
            ]
            hidden = [data[f"movement_{k}"] for k in stages if f"movement_{k}" in data]
            names = [name for name in stages if f"movement_{name}" in data]
            for k, stage in zip(names, hidden, strict=True):
                summaries.append({
                    "case_id": case, "family": family, "stage": k, "latest_receiver_target_rms": stage[0, 63]
                    if (stage.shape[0] > 1 and k not in ("embedding", "temporal_0")) else np.nan,
                    "latest_receiver_covariate_rms": stage[-1, 63],
                    "max_rms_observed_and_first_future_tokens": np.nanmax(stage[:, 11:65]),
                })
            packed.append((family, data["cue_tokens"], raw, align, hidden, names))
    raw_max = max(r[:, history].max() for _, _, r, _, _, _ in packed)
    align_max = max(np.abs(a[:, history]).max() for _, _, _, a, _, _ in packed)
    for i, (family, cue, raw, align, hidden, names) in enumerate(packed):
        axs[0, i].set_title(FAMILIES[family], fontsize=11)
        raw_img = image(axs[0, i], raw[:, history], raw_max, signed=False, extent=(52.5, 64.5, len(raw)-.5, -.5))
        align_img = image(axs[1, i], align[:, history], align_max, signed=True,
                          extent=(52.5, 64.5, len(align)-.5, -.5))
        for ax in axs[:2, i]:
            ax.axvline(63, color="#808080", lw=1.2, ls="--")
            for token in cue:
                if history.start <= token < history.stop:
                    ax.axvline(token, color="#32a0ac", lw=1, ls=":")
            ax.set_xticks([53, 58, 63])
            ax.set_xlabel("Token index")
        for j, (name, stage) in enumerate(zip(names, hidden, strict=True)):
            row = 0 if name in ("cross_variate_0", "variate_output_0", "pre_head") else -1
            label = {"embedding": "Embed", "temporal_0": "Forward cell", "reverse_0": "Reverse cell",
                     "cross_variate_0": "Attention", "variate_output_0": "Mixer output", "pre_head": "Pre-head"}[name]
            axs[2, i].scatter(j, stage[row, 63] + 1e-8, c="#167988" if row == -1 else "#ac523b")
            axs[2, i].text(j, np.clip(stage[row, 63]+1e-8, 2e-7, 1e1), label, rotation=45, fontsize=7,
                           va="bottom", ha="left")
        axs[2, i].set_yscale("log")
        axs[2, i].set_ylim(1e-8, 1e1)
        axs[2, i].set_xlim(-.3, len(hidden)+.4)
        axs[2, i].set_xticks([])
        axs[2, i].grid(axis="y", alpha=.2)
    axs[0, 0].set_ylabel("Attention layer")
    axs[1, 0].set_ylabel("Attention layer")
    axs[2, 0].set_ylabel("Receiver activation RMS")
    fig.colorbar(raw_img, ax=axs[0], shrink=.75, label="Key-to-target change (RMS)")
    fig.colorbar(align_img, ax=axs[1], shrink=.75, label="Projected cooling (°C)")
    fig.suptitle("What enters the target row at the forecast receiver", fontsize=15)
    save(fig, out / "03_transfer.png")
    pd.DataFrame(summaries).to_csv(out / "transfer_summary.csv", index=False)


def recurrence(cache, case, out):
    paths = available(cache, case, ("past_warning", "future_warning"))
    positive = out / "post_front_control.npz"
    if not paths or not positive.exists():
        return
    fig, axs = plt.subplots(5, len(paths)+1, figsize=(11.4, 12.2), layout="constrained", squeeze=False)
    examples = []
    for family, path in paths.items():
        with np.load(path) as d:
            direction = "rev" if family == "future_warning" else "fwd"
            prefix = f"actual_recurrent_0_{direction}_row1"
            target_prefix = "actual_recurrent_0_fwd_row0"
            s_prefix = f"actual_recurrent_1_{direction}_row1"
            g_prefix = f"sham_recurrent_1_{direction}_row1"
            examples.append((FAMILIES[family], d["cue_tokens"],
                             d[f"{prefix}_signed_value"], d[f"{target_prefix}_coeff"],
                             d[f"{s_prefix}_memory"], d[f"{g_prefix}_gate_saliency"], d[f"{s_prefix}_gate"],
                             d["actual_recurrent_1_fwd_row0_memory"]))
    with np.load(positive) as d:
        examples.append(("Observed target drop", np.array([63]), d["0_fwd_row0_signed_value"], d["0_fwd_row0_coeff"],
                         d["1_fwd_row0_memory"], None, d["1_fwd_row0_gate"], d["1_fwd_row0_memory"]))
    start, stop, receiver = 48, 69, 63
    extent = (start-.5, stop-.5, stop-.5, start-.5)
    value_max = max(np.max(np.abs(x[2][:, receiver, start:stop])) for x in examples)
    coeff_max = max(np.max(np.abs(x[3][0, 59:65, start:stop])) for x in examples)
    mem_max = max(np.max(x[j][start:stop, start:stop]) for x in examples for j in (4, 7))
    gate_max = max(np.max(x[5][:, start:stop]) for x in examples if x[5] is not None)
    for i, (title, cue, val, target, mem, grad, gate, target_mem) in enumerate(examples):
        axs[0, i].set_title(title, fontsize=11)
        v_img = image(axs[0, i], val[:, receiver, start:stop], value_max, signed=True,
                      extent=(start-.5, stop-.5, len(val)-.5, -.5))
        c_img = image(axs[1, i], target[0, start:stop, start:stop], coeff_max, signed=True, extent=extent)
        m_img = image(axs[2, i], mem[start:stop, start:stop], mem_max, signed=False, extent=extent)
        tm_img = image(axs[3, i], target_mem[start:stop, start:stop], mem_max, signed=False, extent=extent)
        if grad is not None:
            g_img = image(axs[4, i], grad[:, start:stop], gate_max, signed=False,
                          extent=(start-.5, stop-.5, 3.5, -.5))
            axs[4, i].set_yticks(range(4), ["write", "retain", "candidate", "output"], fontsize=8)
        else:
            for j, label in enumerate(["write", "retain", "candidate", "output"]):
                axs[4, i].plot(np.arange(start, stop), gate[j, start:stop], label=label, lw=1)
            axs[4, i].legend(fontsize=7, loc="best")
            axs[4, i].set_xlim(start-.5, stop-.5)
        for j, ax in enumerate(axs[:, i]):
            for token in cue:
                if start <= token < stop:
                    ax.axvline(token, color="#2792a5", lw=1.3, ls=":")
            if j in (1, 2, 3):
                ax.axhline(receiver, color="#666666", lw=1, ls="--")
            ax.set_xlabel("Source token" if j < 4 else "Gate token")
    for j, (im, label) in enumerate([(v_img, "Signed value"), (c_img, "Head 0 weight"),
                                     (m_img, "Write magnitude"), (tm_img, "Write magnitude"), (g_img, "Gate saliency (°C)")]):
        fig.colorbar(im, ax=axs[j, :2] if j == 4 else axs[j], shrink=.72, label=label)
    for j, lab in enumerate(("mLSTM head", "Target receiver token", "Cue sLSTM receiver",
                             "Target sLSTM receiver", "sLSTM gate")):
        axs[j, 0].set_ylabel(lab)
    fig.suptitle("Realized recurrent transport, mapped to chronological token order", fontsize=14)
    save(fig, out / "04_recurrence.png")


def bootstrap(values):
    values = np.asarray(values, dtype=float)
    n = len(values)
    rng = np.random.default_rng(SEED)
    estimates = values[rng.integers(n, size=(5000, n))].mean(1)
    loo = (values.sum() - values) / (n - 1) if n > 1 else np.array([np.nan])
    return {"n_systems": n, "mean_c": values.mean(), "lo_c": np.quantile(estimates, .025),
            "hi_c": np.quantile(estimates, .975), "loo_min_c": np.min(loo), "loo_max_c": np.max(loo)}


def summarize_interventions(frame, out):
    filtered = frame[frame.arm.isin(["actual_minus_sham", "recovery", "removal", "sham_site"])].copy()
    offsets = frame[frame.site.isin(["reverse_block", "fixed_scaling"])].pivot(
        index=["case_id", "system", "family", "split", "site"], columns="arm", values="cooling_c"
    )
    if not offsets.empty:
        offsets = offsets.reset_index()
        offsets["arm"] = "actual_minus_sham"
        offsets["delta_cooling_c"] = offsets.actual - offsets.sham
        filtered = pd.concat((filtered, offsets[filtered.columns.intersection(offsets.columns)]),
                             ignore_index=True)
    records = []
    for key, sub in filtered.groupby(["family", "split", "arm", "site"]):
        cases = sub.groupby("system").delta_cooling_c.mean()
        records.append(dict(zip(("family", "split", "arm", "site"), key, strict=True), **bootstrap(cases)))
    pd.DataFrame(records).to_csv(out / "intervention_estimates.csv", index=False)


def interventions(cache, case, out):
    file = out / "interventions.csv"
    if not file.exists():
        return
    frame = pd.read_csv(file)
    summarize_interventions(frame, out)
    pop = "confirmation" if frame.split.eq("confirmation").any() else "discovery"
    families = [f for f in FAMILIES if f in frame.family.unique()]
    ncol = len(families)
    dates = frame[frame.split.eq(pop)]
    cols = [f"lead_{lead}_delta_c" for lead in range(1, 25)]
    panels = []
    for f in families:
        data = dates[dates.family.eq(f)]
        sites = [k for k in SITES if k in data.site.unique()]
        if not sites:
            continue
        profiles = data.groupby(["arm", "site"])[cols].mean()
        recovery = np.stack([profiles.loc[("recovery", site)].to_numpy() for site in sites])
        removal = np.stack([profiles.loc[("removal", site)].to_numpy() for site in sites])
        systems = data[data.arm.eq("actual_minus_sham")][["system", "delta_cooling_c"]].copy()
        panels.append((f, sites, recovery, removal, systems))
    if not panels:
        return
    ncol = len(panels)
    fig, axs = plt.subplots(4, ncol, figsize=(3.5*ncol, 9.5), layout="constrained", squeeze=False)
    limit = max(np.max(np.abs(v)) for _, _, r, s, _ in panels for v in (r, s))
    profiles_limit = max(.25, float(dates[dates.arm.eq("actual_minus_sham")].delta_cooling_c.abs().max()) * 1.15)
    for i, (family, sites, recovery, removal, systems) in enumerate(panels):
        axs[0, i].set_title(FAMILIES[family], fontsize=11)
        for j, v in enumerate([recovery, removal]):
            img = image(axs[j, i], v, limit, signed=True, extent=(.5, 24.5, len(sites)-.5, -.5))
            axs[j, i].set_yticks(range(len(sites)), [SITES[k] for k in sites], fontsize=7)
            axs[j, i].set_xlabel("Forecast lead (h)")
            axs[j, i].axvline(7, color="#666666", ls=":", lw=1)
        path = cache_name(cache, case, family)
        if path.exists():
            with np.load(path) as d:
                baseline = d["sham_forecast"][4]
                candidate = "cross_variate"
                for key, label in (("actual_forecast", "Actual"),
                                   (f"forecast_recovery_{candidate}", "Rescue"),
                                   (f"forecast_removal_{candidate}", "Removal")):
                    axs[2, i].plot(np.arange(1, 25), d[key][4]-baseline, lw=1.6, label=label)
            axs[2, i].axhline(0, color="#999999", lw=1)
            axs[2, i].axvline(7, color="#666666", ls=":", lw=1)
            axs[2, i].set_xlabel("Forecast lead (h)")
            axs[2, i].legend(fontsize=7, loc="best")
        if not systems.empty:
            values = systems.delta_cooling_c.to_numpy()
            estimate = bootstrap(values)
            axs[3, i].scatter(values, np.arange(len(values)), s=14)
            axs[3, i].set_yticks(np.arange(len(values)), systems.system.str.slice(5, 10), fontsize=7)
            axs[3, i].errorbar(estimate["mean_c"], -1.0,
                               xerr=[[estimate["mean_c"]-estimate["lo_c"]], [estimate["hi_c"]-estimate["mean_c"]]],
                               fmt="D", c="#a74740", ms=4, capsize=3)
        axs[3, i].set_xlabel("Cooling-score change (°C)")
        axs[3, i].axvline(0, color="#999999", lw=1)
        axs[3, i].set_xlim(-profiles_limit, profiles_limit)
    for j, label in enumerate(("Recovery in sham", "Removal in actual", "q50 vs sham (°C)", "System and mean")):
        axs[j, 0].set_ylabel(label)
    fig.colorbar(img, ax=axs[:2], shrink=.55, label=f"Mean q50 change (°C), {pop} systems")
    fig.suptitle("Paired interventions and the timing of the recovered response", fontsize=15)
    save(fig, out / "06_intervention.png")


def matched_probe(cache, out):
    """Probe paired sign from receiver activations with fixed system partitions."""
    cases = pd.read_csv(out / "trace_cases.csv")
    rng = np.random.default_rng(SEED)
    results = []
    for family in FAMILIES:
        by_stage = {}
        for case in cases.itertuples(index=False):
            path = cache_name(cache, case.case_id, family)
            if not path.exists():
                continue
            with np.load(path) as data:
                for stage in ("embedding", "temporal_0", "reverse_0", "cross_variate_0", "pre_head", "raw_patch"):
                    key = "receiver_delta_" + stage
                    if key not in data:
                        continue
                    rows = data[key]
                    if stage in ("embedding", "temporal_0", "reverse_0"):
                        vector = rows[-1]
                    else:
                        vector = rows[0]
                    by_stage.setdefault(stage, {}).setdefault(case.split, []).append(vector)
        for stage, groups in by_stage.items():
            if len(groups.get("discovery", [])) < 3 or len(groups.get("confirmation", [])) < 2:
                continue
            train, test = map(np.stack, (groups["discovery"], groups["confirmation"]))
            # Ridge difference ranker. Learn exclusively from discovery values, with
            # paired label flips as the null. Orthogonal sign labels remove intercept.
            scale = np.linalg.norm(train) / np.sqrt(len(train))
            if scale <= 0:
                continue
            train, test = train / scale, test / scale
            k_train = train @ train.T
            k_test = test @ train.T
            labels = np.ones(len(train))
            null_labels = rng.choice([-1., 1.], size=(len(train), 512))
            directions = np.linalg.solve(k_train + np.eye(len(train)), np.column_stack((labels, null_labels)))
            scores = k_test @ directions
            wins = np.where(scores > 0, 1.0, np.where(scores < 0, 0.0, .5)).mean(0)
            results.append({
                "family": family, "stage": stage, "n_discovery": len(train), "n_confirmation": len(test),
                "held_out_paired_accuracy": wins[0], "label_shuffle_mean": wins[1:].mean(),
                "label_shuffle_q95": np.quantile(wins[1:], .95),
                "label_shuffle_tail_fraction": (1 + np.sum(wins[1:] >= wins[0])) / len(wins),
            })
    if results:
        pd.DataFrame(results).to_csv(out / "stage_probe.csv", index=False)


def vienna_plot(out):
    path = out / "vienna_transfer.csv"
    if not path.exists():
        return
    frame = pd.read_csv(path)
    fig, axs = plt.subplots(3, 2, figsize=(9.9, 8), layout="constrained")
    labels = {"cooling_alone": "Cooling alone", "plus_western_weather": "With western weather",
              "plus_shifted_western_weather": "With shifted weather"}
    colors = ("#1e7a84", "#ad493e", "#6f7a94")
    for x, (rank, subset) in enumerate(frame.groupby("rank")):
        axs[0, x].set_title(f"Vienna case {rank} ({subset.split.iloc[0]})")
        for (arm, label), color in zip(labels.items(), colors, strict=True):
            rows = subset[subset.arm.eq(arm)]
            axs[0, x].plot(rows.layer, rows.cooling_attention_mass_aligned, "-o", ms=3, color=color, label=label)
            axs[1, x].plot(rows.layer, rows.cue_contribution_delta_rms, "-o", ms=3, color=color)
            delta = rows.iloc[0][[f"lead_{lead}_delta_c" for lead in range(1, 25)]].to_numpy(dtype=float)
            axs[2, x].plot(np.arange(1, 25), delta, color=color)
        for ax in axs[:2, x]:
            ax.set_xlabel("Layer index")
            ax.set_xticks(np.arange(0, 12, 2))
        axs[0, x].set_ylim(0, 1)
        axs[2, x].set_xlabel("Forecast lead (h)")
        axs[2, x].axhline(0, color="#888888", lw=.8)
        axs[2, x].axvline(13, color="#888888", lw=.8, ls="--")
    axs[0, 0].legend(fontsize=8, loc="lower left")
    for j, y in enumerate(("Attention mass on cooling rows", "Cooling-value movement (RMS)", "q50 vs shifted cue (°C)")):
        axs[j, 0].set_ylabel(y)
    fig.suptitle("How additional weather channels change transfer into Vienna’s target", fontsize=14)
    save(fig, out / "03_vienna_transfer.png")


def late_plot(out):
    human_path = out / "late_cut_confirmation.csv"
    synth_path = out / "late_cut_synthetic.csv"
    if not human_path.exists() or not synth_path.exists():
        return
    real = pd.read_csv(human_path)
    synth = pd.read_csv(synth_path)
    families = [f for f in FAMILIES if f in real.family.unique()]
    names = ("natural", "recovery", "removal", "sham_site")
    labels = ("Cue minus sham", "Recovery", "Removal", "Earlier-token sham")
    fig, axs = plt.subplots(2, 2, figsize=(12.2, 7.1), layout="constrained")
    colors = ("#166e78", "#b45d4d", "#927141", "#708095", "#765e8d")
    estimates = []
    cols = [f"lead_{lead}_delta_c" for lead in range(1, 25)]

    for row, family in enumerate(families):
        block = real[real.family.eq(family)]
        for col, arm in enumerate(names):
            matched = block[block.arm.eq(arm)].groupby("system").delta_cooling_c.mean()
            x = col + (row - 1.5) * .14
            stats = bootstrap(matched)
            lo, mean, hi = stats["lo_c"], stats["mean_c"], stats["hi_c"]
            axs[0, 0].errorbar(x, mean, yerr=[[mean-lo], [hi-mean]], fmt="o", c=colors[row],
                               capsize=2, label=FAMILIES[family] if col == 0 else None)
            estimates.append({"family": family, "arm": arm, **stats})
        fc = block[block.arm.eq("recovery")][cols].mean().to_numpy()
        axs[0, 1].plot(np.arange(1, 25), fc, color=colors[row], label=FAMILIES[family])
    for ax in axs[0]:
        ax.axhline(0, color="#999999", lw=.8)
    axs[0, 0].set_xticks(range(len(labels)), labels, fontsize=8)
    axs[0, 0].set_ylabel("Cooling-score change (°C)")
    axs[0, 0].legend(fontsize=7, ncol=2)
    axs[0, 1].axvline(7, color="#999999", lw=.8, ls="--")
    axs[0, 1].set(xlabel="Forecast lead (h)", ylabel="q50 recovery (°C)")
    axs[0, 0].set_title("Paired late-cut effects in confirmation weather systems")
    axs[0, 1].set_title("Timing of recovered response")
    for x, (case_id, block) in enumerate(synth.groupby("case_id")):
        if x >= 2:
            break
        for arm, label, color in zip((*names, "reverse_block"), (*labels, "Cue minus sham with reverse block"),
                                      colors, strict=True):
            rows = block[block.arm.eq(arm)]
            vals = rows.iloc[0][cols].to_numpy(dtype=float)
            delta = rows.delta_cooling_c.iloc[0]
            axs[1, x].plot(np.arange(1, 25), vals, color=color, label=f"{label} ({delta:+.2f} °C)")
        axs[1, x].axvline(7, color="#999999", lw=.8, ls="--")
        axs[1, x].axhline(0, color="#999999", lw=.8)
        axs[1, x].set(xlabel="Forecast lead (h)", ylabel="Paired q50 change (°C)",
                      title={"evidence-0": "Synthetic diurnal history", "evidence-4": "Synthetic history on INCA data"}[case_id])
        axs[1, x].legend(fontsize=7)
    fig.suptitle("Layer 9 receiver cut in held-out weather systems and synthetic warning histories", fontsize=14)
    pd.DataFrame(estimates).to_csv(out / "late_cut_estimates.csv", index=False)
    save(fig, out / "06_late_cut.png")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=OUT)
    parser.add_argument("--cache", type=Path, default=CACHE)
    parser.add_argument("--only", choices=["all", "details", "interventions"], default="all")
    args = parser.parse_args()
    cases = pd.read_csv(args.out / "trace_cases.csv")
    case = cases[cases.split.eq("discovery")].case_id.iloc[0]
    if args.only in ("details", "all"):
        saliency(args.cache, case, args.out)
        transfer(args.cache, case, args.out)
        recurrence(args.cache, case, args.out)
        vienna_plot(args.out)
    if args.only in ("interventions", "all"):
        interventions(args.cache, case, args.out)
        matched_probe(args.cache, args.out)
        late_plot(args.out)


if __name__ == "__main__":
    main()
