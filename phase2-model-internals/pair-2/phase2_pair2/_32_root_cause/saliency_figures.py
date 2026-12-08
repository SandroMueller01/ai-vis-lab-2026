"""Models and figures for hourly saliency and weather phase."""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .core import FLOOR, PATCH
from .saliency import edges, matched_cadence_ages, responses

METHODS = ("mask", "±0.25 °C", "±1 °C")


def nanmean(values, axis=None):
    """Mean over available forecasts without filling unprobed hours."""
    values = np.asarray(values)
    count = np.isfinite(values).sum(axis=axis)
    return np.divide(
        np.nansum(values, axis=axis),
        count,
        out=np.full(np.shape(count), np.nan),
        where=count > 0,
    )


def patch_stack(arrays, values, n_ages=21, complete_only=True):
    """Map newest-first raw hours to [age, slot] with explicit missing patches."""
    result = np.full((*values.shape[:-1], n_ages, PATCH), np.nan)
    allowed = dict(zip(arrays["available_patch_age"], arrays["complete_patch"]))
    for age in range(n_ages):
        idx = np.flatnonzero(arrays["patch_age"] == age)
        if len(idx) and (allowed[age] or not complete_only):
            result[..., age, arrays["slot"][idx] - 1] = values[..., idx]
    return result


def estimate_rows(records):
    """Case-patch rows retain scale, ratio floor status, and branch provenance."""
    result = []
    for metadata, arrays in records:
        raw = responses(arrays)[:, :24]
        allowed = dict(zip(arrays["available_patch_age"], arrays["complete_patch"]))
        effects = patch_stack(arrays, nanmean(np.abs(raw), axis=1), n_ages=max(allowed) + 1)
        for method, by_patch in zip(METHODS, effects):
            ratio, excess, mean, weak = edges(by_patch[1:])
            for age, (r, e, m, w) in enumerate(zip(ratio, excess, mean, weak), 1):
                if not allowed.get(age, False):
                    result.append(
                        {
                            **metadata,
                            "method": method,
                            "age": age,
                            "complete": False,
                            "ratio": np.nan,
                            "excess_c": np.nan,
                            "mean_c": np.nan,
                            "weak": False,
                            "realized_diff": bool(arrays["clean_diff"]),
                        }
                    )
                elif np.isfinite(m):
                    result.append(
                        {
                            **metadata,
                            "method": method,
                            "age": age,
                            "complete": True,
                            "ratio": r,
                            "excess_c": e,
                            "mean_c": m,
                            "weak": bool(w),
                            "realized_diff": bool(arrays["clean_diff"]),
                        }
                    )
    return pd.DataFrame(result)


def historical_mask_rows(records):
    """Recreate the omission of lags 1–24 on full archived mask sweeps."""
    result = []
    for metadata, arrays in records:
        if not bool(arrays["used_cached_atlas"]):
            continue
        masked = np.abs(responses(arrays)[0, :24])
        masked[:, :24] = np.nan
        profile = nanmean(patch_stack(arrays, masked, complete_only=False), axis=(0, 1))
        ratio, excess, mean, weak = edges(profile)
        result.append(
            {
                **metadata,
                "ratio": float(ratio),
                "excess_c": float(excess),
                "mean_c": float(mean),
                "weak": bool(weak),
                "newest_24_hours_omitted": True,
            }
        )
    return pd.DataFrame(result)


def preprocessing_rows(records):
    """Within-case tests of stock, fixed preprocessing, and presence/value edits."""
    result = []
    for metadata, arrays in records:
        modes = arrays["control_forecast"]
        if not modes.shape[-1]:
            continue
        effect = ((modes[:, 1] - modes[:, 0]) / 2)[:, :24]
        ratio, excess, mean, weak = edges(nanmean(np.abs(effect), axis=1))
        switched = arrays["control_diff"][0] != bool(arrays["clean_diff"])
        for i, name in enumerate(arrays["control_mode"]):
            result.append(
                {
                    **metadata,
                    "method": str(name),
                    "age": 1,
                    "ratio": ratio[i],
                    "excess_c": excess[i],
                    "mean_c": mean[i],
                    "weak": bool(weak[i]),
                    "realized_diff": bool(arrays["clean_diff"]),
                    "branch_switch_arms": int(switched.sum()),
                }
            )
        switched_lag = switched.any(axis=0)
        if switched_lag.any():
            for i, name in ((0, "stock_at_branch_switch"), (1, "fixed_realized_at_branch_switch")):
                result.append(
                    {
                        **metadata,
                        "method": name,
                        "age": 1,
                        "ratio": np.nan,
                        "excess_c": np.nan,
                        "mean_c": float(nanmean(np.abs(effect[i][:, switched_lag]))),
                        "weak": False,
                        "realized_diff": bool(arrays["clean_diff"]),
                        "branch_switch_arms": int(switched.sum()),
                    }
                )
        flags = arrays["mask_factorial_forecast"] - arrays["clean_q50"][None, :, None]
        interaction = flags[2] - flags[0] - flags[1]
        masking_profile = nanmean(np.abs(np.concatenate((flags, interaction[None]))[:, :24]), axis=1)
        ratio, excess, mean, weak = edges(masking_profile)
        for i, name in enumerate((*arrays["mask_factorial_arm"].tolist(), "fill_flag_interaction")):
            result.append(
                {
                    **metadata,
                    "method": str(name),
                    "age": 1,
                    "ratio": ratio[i],
                    "excess_c": excess[i],
                    "mean_c": mean[i],
                    "weak": bool(weak[i]),
                    "realized_diff": bool(arrays["clean_diff"]),
                    "branch_switch_arms": int(switched.sum()),
                }
            )
    return pd.DataFrame(result)


def _heat(ax, matrix, title, *, signed, limit, extent, xlabel, ylabel):
    img = ax.imshow(
        matrix,
        aspect="auto",
        interpolation="nearest",
        origin="lower",
        extent=extent,
        cmap="coolwarm" if signed else "viridis",
        vmin=-limit if signed else 0,
        vmax=limit,
    )
    ax.set(title=title, xlabel=xlabel, ylabel=ylabel)
    return img


def _limit(values, percentile=98):
    finite = np.abs(values[np.isfinite(values)])
    return max(1e-8, np.percentile(finite, percentile)) if len(finite) else 1.0


def _phase_matched_average(records):
    """Condition the UTC fold on patch slot using equal observed cell weights."""
    matrices = []
    for _, arrays in records:
        if "lag_utc_hour" not in arrays:
            continue
        effect = responses(arrays)[1]
        older = np.isin(arrays["patch_age"], [1, 2, 3])
        cubes = np.full((2, effect.shape[0], PATCH, 24), np.nan)
        for slot in range(1, PATCH + 1):
            for hour in range(24):
                match = older & (arrays["slot"] == slot) & (arrays["lag_utc_hour"] == hour)
                if match.any():
                    cubes[0, :, slot - 1, hour] = nanmean(effect[:, match], axis=1)
                    cubes[1, :, slot - 1, hour] = nanmean(np.abs(effect[:, match]), axis=1)
        matrices.append(cubes)
    if not matrices:
        return np.full((2, 64, 24), np.nan)
    return nanmean(nanmean(matrices, axis=0), axis=2)


def figure1(records):
    """Raw hourly effects and folds for the centered quarter-degree probe."""
    weather = [(m, a) for m, a in records if len(a["lag"]) == 672 and "lag_utc_hour" in a]
    if not weather:
        raise ValueError("Figure 1 requires at least one 672-hour weather saliency archive")
    native = np.stack([responses(a) for _, a in weather])
    raw = native[:, 1]
    patches = np.stack([patch_stack(a, y) for (_, a), y in zip(weather, raw)])
    fig, axes = plt.subplots(6, 2, figsize=(14, 17), layout="constrained")
    short_count = sum(bool(a["used_cached_atlas"]) for _, a in weather)
    extended_count = sum(np.isfinite(responses(a)[1, 24:]).any() for _, a in weather)
    fig.suptitle(
        f"Hourly saliency on the 32-hour grid · {len(weather)} weather starts\n"
        f"Cached full lag sweeps through +24 h: {short_count} · Extended probes through +64 h: {extended_count}",
        fontsize=14,
    )
    extent_full = (0.5, 672.5, 0.5, 64.5)
    extent_fold = (0.5, PATCH + 0.5, 0.5, 64.5)
    extent_ages = (0.5, PATCH + 0.5, -0.5, patches.shape[-2] - 0.5)
    limit = _limit(raw)
    signed_utc, absolute_utc = _phase_matched_average(weather)
    for col, (title, array, patch_data, utc) in enumerate(
        (("Signed", raw, patches, signed_utc), ("Absolute", np.abs(raw), np.abs(patches), absolute_utc))
    ):
        signed = col == 0
        img = _heat(
            axes[0, col],
            nanmean(array, axis=0),
            title + " response by raw lag",
            signed=signed,
            limit=limit,
            extent=extent_full,
            xlabel="Input lag (hours)",
            ylabel="Lead (hours)",
        )
        for boundary in np.arange(32.5, 672.5, 32):
            axes[0, col].axvline(boundary, color="white", alpha=0.1, linewidth=0.45)
        for ax, matrix, name, extent, xlabel, ylabel in (
            (
                axes[1, col],
                nanmean(patch_data[:, :, 1:], axis=(0, 2)),
                "complete older patches by slot",
                extent_fold,
                "Slot from newest",
                "Lead (hours)",
            ),
            (
                axes[2, col],
                nanmean(patch_data[:, :24], axis=(0, 1)),
                "lead +1…24 response by age",
                extent_ages,
                "Slot from newest",
                "Patch age",
            ),
            (
                axes[3, col],
                utc,
                "UTC fold balanced on observed slot × hour",
                (-0.5, 23.5, 0.5, 64.5),
                "UTC hour of observed temperature",
                "Lead (hours)",
            ),
        ):
            _heat(
                ax, matrix, title + " " + name, signed=signed, limit=limit, extent=extent, xlabel=xlabel, ylabel=ylabel
            )
        fig.colorbar(img, ax=axes[:4, col], label="q50 half-difference (°C)")
    same_support = np.isfinite(native).all(axis=1, keepdims=True)
    matched = np.where(same_support, native, np.nan)
    for method, method_data in zip(METHODS, matched.transpose(1, 0, 2, 3)):
        sample = np.stack([patch_stack(a, v) for (_, a), v in zip(weather, method_data)])[:, :24, 1:]
        axes[4, 0].plot(np.arange(1, 33), nanmean(np.abs(sample), axis=(0, 1, 2)), label=method)
    axes[4, 0].set(
        xlabel="Slot from newest",
        ylabel="Mean |change in q50| (°C)",
        xlim=(0.5, 32.5),
        title="Matched mask and temperature perturbations",
    )
    axes[4, 0].legend()
    fold = nanmean(np.abs(raw[:, :24]), axis=1)
    for start in range(1, 7):
        a = start * 96
        axes[4, 1].plot(
            np.arange(1, 97), nanmean(fold[:, a : a + 96], axis=0), label=f"Lags {a + 1}–{a + 96}", alpha=0.8
        )
    for edge in (32.5, 64.5):
        axes[4, 1].axvline(edge, color="0.5", linestyle="--", linewidth=0.8)
    axes[4, 1].set(
        xlabel="Input position within 96 h",
        ylabel="Mean |change in q50| (°C)",
        title="Three patches and four days share a 96-hour grid",
    )
    axes[4, 1].legend(fontsize=7, ncol=2)
    patch_size = nanmean(np.abs(patches[:, :24]), axis=1)
    within_case = nanmean(patch_size, axis=-1)[..., None]
    relative = np.divide(
        patch_size,
        within_case,
        out=np.full_like(patch_size, np.nan),
        where=np.isfinite(within_case) & (within_case >= FLOOR),
    )
    relative_map = nanmean(relative, axis=0)
    normalized_image = _heat(
        axes[5, 0],
        relative_map,
        "Response relative to each patch’s mean",
        signed=False,
        limit=_limit(relative_map),
        extent=extent_ages,
        xlabel="Slot from newest",
        ylabel="Patch age",
    )
    fig.colorbar(normalized_image, ax=axes[5, 0], label="Relative sensitivity")
    raw_by_age = nanmean(within_case, axis=0)[:, 0]
    axes[5, 1].plot(np.arange(len(raw_by_age)), raw_by_age, marker=".", linewidth=1)
    axes[5, 1].set(title="Underlying patch sensitivity", xlabel="Patch age", ylabel="Mean |change in q50| (°C)")
    return fig


def _phase_table(records):
    rows = []
    for metadata, arrays in records:
        if "lag_local_hour" not in arrays:
            continue
        lag = arrays["phase_lag"]
        hours = arrays["lag_local_hour"][lag - 1]
        utc_hours = arrays.get("lag_utc_hour", arrays["lag_local_hour"])[lag - 1]
        arms = arrays["phase_forecast"]
        for shape, probe, decisions in zip(arrays["phase_shape"], arms, arrays["phase_diff"]):
            has_branch = (decisions[0] >= 0).all(axis=0)
            switches = (decisions[0] != bool(arrays["clean_diff"])).any(axis=0)
            body = nanmean(np.abs((probe[0, 1] - probe[0, 0]) / 2)[:24], axis=0)
            for i, response in enumerate(body):
                idx = lag[i] - 1
                age = int(arrays["patch_age"][idx])
                if np.isfinite(response) and bool(arrays["raw_available"][idx]) and age > 0:
                    rows.append(
                        {
                            **metadata,
                            "shape": str(shape),
                            "lag": int(lag[i]),
                            "slot": int(arrays["slot"][idx]),
                            "age": age,
                            "local_hour": float(hours[i]),
                            "probe_utc_hour": float(utc_hours[i]),
                            "response_c": float(response),
                            "cadence_hours": float(arrays["cadence_hours"]),
                            "branch_switch": bool(has_branch[i] and switches[i]),
                        }
                    )
    return pd.DataFrame(rows)


def cadence_rows(records):
    """Summarize paired probes for each case, cadence, and pulse shape."""
    data = _phase_table(records)
    if data.empty:
        return data
    data = _matched_cadence_phases(data)
    field = ["case_id", "block", "cohort", "cadence_hours", "shape"]
    profiles = data.groupby([*field, "slot"]).response_c.mean().unstack().reindex(columns=range(1, PATCH + 1))
    ratio, excess, sensitivity, weak = edges(profiles.to_numpy())
    return profiles.index.to_frame(index=False).assign(
        peak_slot=profiles.idxmax(axis=1).to_numpy(),
        ratio=ratio,
        excess_c=excess,
        mean_c=sensitivity,
        weak=weak,
    )


def _matched_cadence_phases(data):
    matched = []
    for (_, cadence, _), group in data.groupby(["case_id", "cadence_hours", "shape"]):
        complete = group.groupby("age").slot.nunique()
        ages = matched_cadence_ages(complete.index[complete == PATCH], cadence)
        matched.append(group[group.age.isin(ages)])
    return pd.concat(matched) if matched else data


def _harmonics(phase, period):
    theta = np.asarray(phase)[:, None] * np.arange(1, 4)[None] * 2 * np.pi / period
    return np.concatenate((np.sin(theta), np.cos(theta)), axis=1)


def _phase_matrix(rows, period):
    age = rows.lag.to_numpy() / 96
    variability = np.asarray(rows.get("variability", np.zeros(len(rows))), dtype=float) / 10
    # Absolute age, diurnal hour and the nuisance factors used in matching are
    # present in both fits. The phase terms have six degrees of freedom each.
    nuisance = [
        np.ones(len(rows)),
        age,
        age**2,
        age**3,
        np.nan_to_num(variability),
    ]
    for field, categories in (
        ("season", ("DJF", "MAM", "JJA")),
        ("region", ("central", "east")),
        ("exp10", ("pre-front",)),
    ):
        nuisance.extend(np.asarray(rows.get(field, "") == cat, dtype=float) + np.zeros(len(rows)) for cat in categories)
    phase = [_harmonics(rows.probe_utc_hour, 24)]
    if period is not None:
        phase.append(_harmonics(rows.lag, period))
    return np.column_stack((*nuisance, *phase))


def phase_validation(records):
    """Fit equally flexible 24- and 32-sample models on discovery weather blocks."""
    table = _phase_table(records)
    need = {"split", "block", "case_id"}
    if table.empty or not need.issubset(table):
        return pd.DataFrame()
    table = table.loc[~table.branch_switch].dropna(subset=["response_c", "local_hour", "lag", "block"])
    outputs = []
    for name, group in table.groupby("shape"):
        train, holdout = (group[group.split.eq(split)].copy() for split in ("discovery", "confirmation"))
        if train.empty or holdout.empty:
            continue
        train["hour_bin"] = train.probe_utc_hour.astype(int)
        # Reweight the joint slot x weather phase and each block's replication.
        cell_count = train.groupby(["slot", "hour_bin"]).response_c.transform("size")
        block_count = train.groupby("block").case_id.transform("nunique")
        weights = 1 / np.sqrt(cell_count * block_count)
        for period in (None, 24, 32):
            design = _phase_matrix(train, period)
            coeff = np.linalg.lstsq(design * weights.to_numpy()[:, None], train.response_c * weights, rcond=None)[0]
            prediction = _phase_matrix(holdout, period) @ coeff
            residual = holdout.response_c - prediction
            for block, frame in holdout.assign(squared=residual**2).groupby("block"):
                outputs.append(
                    {
                        "shape": name,
                        "period_samples": period or 0,
                        "block": block,
                        "cases": frame.case_id.nunique(),
                        "mean_squared_error_c2": frame.squared.mean(),
                    }
                )
    return pd.DataFrame(outputs)


def _phase_plot(phase_rows, ax):
    if phase_rows.empty:
        ax.text(0.5, 0.5, "No synthetic cadence replay", transform=ax.transAxes, ha="center")
        ax.set_axis_off()
        return
    selected = phase_rows.loc[phase_rows["shape"].eq("localized")].copy()
    selected["hour_bin"] = selected.local_hour.astype(int)
    # First average within the randomized series, then average the supported
    # phase cells. Preserve blank cells when the cadence supplies no hour.
    selected = selected[selected["cohort"].eq("daily") & selected.cadence_hours.eq(1)]
    cube = selected.groupby(["case_id", "slot", "hour_bin"]).response_c.mean().reset_index()
    matrix = (
        cube.pivot_table(index="hour_bin", columns="slot", values="response_c")
        .reindex(
            index=range(24),
            columns=range(1, 33),
        )
        .to_numpy()
    )
    im = _heat(
        ax,
        matrix,
        "Hourly synthetic daily cycle at independent phases",
        signed=False,
        limit=_limit(matrix),
        extent=(0.5, 32.5, -0.5, 23.5),
        xlabel="32-sample slot from newest",
        ylabel="Synthetic local hour",
    )
    ax.figure.colorbar(im, ax=ax, label="Mean |q50 half-difference| (°C)")


def _cadence_plot(phase_rows, ax):
    if phase_rows.empty:
        ax.text(0.5, 0.5, "No synthetic cadence replay", transform=ax.transAxes, ha="center")
        ax.set_axis_off()
        return
    selected = phase_rows[phase_rows["shape"].eq("localized") & phase_rows["cohort"].eq("daily")].copy()
    for cadence, group in _matched_cadence_phases(selected).groupby("cadence_hours"):
        curves = group.groupby(["case_id", "slot"]).response_c.mean().unstack()
        ax.plot(curves.columns, curves.mean(), label=f"{cadence:g} h cadence · {32 * cadence:g} h per patch")
    ax.set(title="Patch slot across sampling cadences", xlabel="Slot from newest", ylabel="Mean |q50 change| (°C)")
    if ax.lines:
        ax.legend(fontsize=8)


def _atlas_lag_plot(records, ax):
    lag = np.arange(33, 129)
    stack = []
    for _, arrays in records:
        phase = arrays["phase_forecast"]
        pos = np.searchsorted(arrays["phase_lag"], lag)
        if (pos < len(arrays["phase_lag"])).all() and np.array_equal(arrays["phase_lag"][pos], lag):
            stack.append(((phase[1, 0, 1] - phase[1, 0, 0]) / 2)[:, pos])
    matrix = nanmean(stack, axis=0) if stack else np.full((64, len(lag)), np.nan)
    im = _heat(
        ax,
        matrix,
        "Moving tapered probe on weather histories",
        signed=True,
        limit=_limit(matrix),
        extent=(32.5, 128.5, 0.5, 64.5),
        xlabel="Probe center lag (hours)",
        ylabel="Forecast lead (hours)",
    )
    for boundary in (64.5, 96.5):
        ax.axvline(boundary, color="0.15", ls=":", lw=0.7)
    ax.figure.colorbar(im, ax=ax, label="q50 half-difference (°C)")


def _validation_plot(records, ax):
    results = phase_validation(records)
    if results.empty:
        ax.text(0.5, 0.5, "No independent weather block estimates", transform=ax.transAxes, ha="center")
        ax.set_axis_off()
        return
    for shape, subset in results.groupby("shape"):
        summary = subset.groupby("period_samples").mean_squared_error_c2.mean().sort_index()
        ax.plot([0, 1, 2], np.sqrt(summary), "o-", label=shape.capitalize())
    ax.set(title="Weather holdout fit, equal block weights", ylabel="q50 response RMSE (°C)")
    ax.set_xticks([0, 1, 2], ["UTC and age", "+24 h phase", "+32 h phase"])
    ax.legend(fontsize=8)


def figure5(weather_records, synthetic_records, embedding_records=(), *, winning_intervention=None):
    """Moving probes with cadence and phase controls, plus held-out embedding edits."""
    fig, axes = plt.subplots(3, 2, figsize=(13, 12), layout="constrained")
    fig.suptitle("Weather phase and the next-patch sample grid", fontsize=15)
    _atlas_lag_plot(weather_records, axes[0, 0])
    synthetic = _phase_table(synthetic_records)
    _phase_plot(synthetic, axes[0, 1])
    _validation_plot(weather_records, axes[1, 0])
    _cadence_plot(synthetic, axes[1, 1])
    _embedding_panels(embedding_records, *axes[2], winning_intervention=winning_intervention)
    return fig


def _embedding_profiles(arrays):
    doses = np.flatnonzero(np.isclose(arrays["amplitudes"], 0.125))
    if not len(doses):
        return {}
    forecasts = arrays["forecast"][doses[0]]
    first_day = np.asarray(arrays["leads"]) <= 24
    centered = (forecasts[:, :, 1] - forecasts[:, :, 0]) / 2
    profiles = nanmean(np.abs(centered[..., first_day]), axis=-1)
    return dict(zip(arrays["interventions"], profiles))


def _embedding_panels(records, ax_phase, ax_forest, *, winning_intervention=None):
    if not records:
        for ax in (ax_phase, ax_forest):
            ax.set_axis_off()
            ax.text(0.5, 0.5, "Embedding replay archives unavailable", transform=ax.transAxes, ha="center")
        return
    profiles = [(m, _embedding_profiles(a)) for m, a in records]
    shift_names = ("native", "phase_full", "phase_residual", "phase_mlp")
    paired = []
    for _, p in profiles:
        if set(shift_names).issubset(p):
            valid_age = np.isfinite(np.stack([p[name] for name in shift_names])).all(axis=(0, 2))
            if valid_age.any():
                paired.append({name: p[name][valid_age].mean(axis=0) for name in shift_names})
    for name in shift_names:
        if paired:
            data = [p[name] for p in paired]
            ax_phase.plot(np.arange(1, PATCH + 1), nanmean(data, axis=0), label=name.replace("_", " "))
    ax_phase.set(
        title="Native versus +8-slot response shifts",
        xlabel="Slot from newest",
        ylabel="Mean |q50 half-difference| (°C)",
    )
    if paired:
        ax_phase.legend(fontsize=8)
    else:
        ax_phase.text(0.5, 0.5, "No matched phase-shift archives", transform=ax_phase.transAxes, ha="center")

    candidate = winning_intervention or "equal_norm"
    rows = []
    for metadata, p in profiles:
        if metadata.get("split") != "confirmation" or "native" not in p or candidate not in p:
            continue
        native, counterfactual = p["native"], p[candidate]
        shared = np.isfinite(native).all(axis=1) & np.isfinite(counterfactual).all(axis=1)
        if not shared.any():
            continue
        _, base_excess, _, _ = edges(native[shared])
        _, new_excess, _, _ = edges(counterfactual[shared])
        rows.append(
            {
                **metadata,
                "native_excess": base_excess.mean(),
                "change": (new_excess - base_excess).mean(),
            }
        )
    estimates = pd.DataFrame(rows)
    if estimates.empty or not {"region", "season", "block"}.issubset(estimates.columns):
        ax_forest.set_axis_off()
        ax_forest.text(
            0.5, 0.5, "No held-out embedding replay by region and season", transform=ax_forest.transAxes, ha="center"
        )
        return
    generator = np.random.default_rng(1907)
    labels = []
    for row_idx, ((region, season), block_rows) in enumerate(estimates.groupby(["region", "season"])):
        by_block = block_rows.groupby("block")[["native_excess", "change"]].mean()
        counts = len(by_block)
        labels.append(f"{region} · {season} · {counts}")
        values = by_block.to_numpy()
        point = values.mean(axis=0)
        if counts > 1:
            resampled = generator.integers(counts, size=(1000, counts))
            bounds = np.quantile(values[resampled].mean(axis=1), [0.025, 0.975], axis=0)
        else:
            bounds = np.broadcast_to(point, (2, 2))
        for j, (color, label) in enumerate(
            (
                ("tab:blue", "Native slot excess"),
                ("tab:orange", "Paired change"),
            )
        ):
            y = row_idx + (j - 0.5) * 0.26
            ax_forest.plot(bounds[:, j], [y, y], "-", color=color)
            ax_forest.plot(point[j], y, "o", color=color, label=label if row_idx == 0 else None)
    ax_forest.set_yticks(range(len(labels)), labels)
    ax_forest.invert_yaxis()
    ax_forest.axvline(0, color="0.5", linestyle="--", linewidth=0.8)
    ax_forest.set(
        title=f"Confirmation blocks · {candidate.replace('_', ' ')}",
        xlabel="Newest-two slot excess (°C)",
        ylabel="Region · season · blocks",
    )
    ax_forest.legend(fontsize=8)
