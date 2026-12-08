"""Recreate embedding and readout figures from saved case arrays."""

import warnings

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .core import FLOOR, PATCH, PRIMARY_AMPLITUDE

LABELS = {
    "native": "Native",
    "equal_norm": "Equal norms",
    "norm_swap": "Norm swap",
    "direction_swap": "Direction swap",
    "full_swap": "Both branches swapped",
    "residual_swap": "Residual swap",
    "mlp_swap": "MLP swap",
    "sham": "Interior permutation",
    "norm_restore": "Edge norm restored",
    "direction_flatten": "Directions matched",
    "direction_restore": "Edge direction restored",
}


def avg(values, axis=0):
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", "Mean of empty slice", RuntimeWarning)
        return np.nanmean(values, axis=axis)


def positive_limits(*values):
    finite = np.concatenate([np.asarray(x).reshape(-1) for x in values])
    finite = finite[np.isfinite(finite)]
    return max(1e-12, np.percentile(np.abs(finite), 99)) if len(finite) else 1.0


def heat(axes, values, title, *, labels=None, signed=False, cap=None, x="Patch slot", cbar=True):
    cap = positive_limits(values) if cap is None else cap
    image = axes.imshow(
        values,
        aspect="auto",
        interpolation="nearest",
        cmap="RdBu_r" if signed else "viridis",
        vmin=-cap if signed else 0,
        vmax=cap,
    )
    axes.set(title=title, xlabel=x)
    if x == "Patch slot":
        axes.set_xticks([0, 7, 15, 23, 31], [1, 8, 16, 24, 32])
    if labels is not None:
        axes.set_yticks(range(len(labels)), labels)
    if cbar:
        axes.figure.colorbar(image, ax=axes, fraction=0.047, pad=0.03)
    return image


def cases_by_method(records):
    for metadata, archive in records:
        idx = np.flatnonzero(np.isclose(archive["amplitudes"], PRIMARY_AMPLITUDE))
        if not len(idx):
            continue
        forecasts = archive["forecast"][idx[0], ...]
        yield metadata, archive, dict(zip(archive["interventions"].astype(str), forecasts))


def figure2(records, calibration_records=None):
    fig, grid = plt.subplots(5, 3, figsize=(15.4, 16.3), layout="constrained")
    fig.suptitle("Embedding gain, direction and forecast readout", fontsize=17)
    if not records:
        grid[0, 0].text(0.01, 0.6, "No embedding archives available", transform=grid[0, 0].transAxes)
        for axes in grid.flat:
            axes.axis("off")
        return fig
    ages = records[0][1]["ages"]
    leads = records[0][1]["jacobian_leads"]
    maps = {
        name: []
        for name in (
            "res",
            "mlp",
            "alignment",
            "norm",
            "cosine",
            "projection",
            "kernel",
            "raw_residual",
            "raw_terms",
            "pre_head",
            "normalized",
            "finite_bias",
            "res_project",
            "mlp_project",
        )
    }
    for _, archive in records:
        res = archive["jacobian_residual"]
        mlp = archive["jacobian_mlp"]
        total = res + mlp
        g = archive["jacobian_readout"]
        r_norm, m_norm, t_norm, g_norm = (np.linalg.norm(array, axis=-1) for array in (res, mlp, total, g))
        maps["res"].append(r_norm)
        maps["mlp"].append(m_norm)
        maps["alignment"].append(np.sum(res * mlp, axis=-1) / np.maximum(r_norm * m_norm, 1e-12))
        maps["norm"].append(t_norm)
        total_projection = np.einsum("ahd,asd->ahs", g, total)
        maps["cosine"].append((total_projection / np.maximum(g_norm[..., None] * t_norm[:, None, :], 1e-12))[0])
        maps["projection"].append(total_projection[0])
        maps["res_project"].append(np.einsum("ahd,asd->ahs", g, res)[0])
        maps["mlp_project"].append(np.einsum("ahd,asd->ahs", g, mlp)[0])
        unit = total / np.maximum(t_norm[..., None], 1e-12)
        maps["kernel"].append(unit[0] @ unit[0].T)
        maps["raw_residual"].append(archive["raw_terms"][-1, :, PATCH : 2 * PATCH])
        maps["raw_terms"].append(np.mean(np.abs(archive["raw_terms"][1:7]), axis=(1, 2)))
        maps["pre_head"].append(archive["native_pre_head_norm"][0].T)
        normalized = archive["native_normalized_forecast"][0]
        med = (normalized[1, :, :, 4] - normalized[0, :, :, 4]) / 2
        maps["normalized"].append(med.reshape(PATCH, -1).T)
        native = archive["forecast"][
            np.flatnonzero(np.isclose(archive["amplitudes"], PRIMARY_AMPLITUDE))[0],
            np.flatnonzero(archive["interventions"] == "native")[0],
            0,
        ]
        finite = (native[1, :, leads - 1] - native[0, :, leads - 1]) / (2 * PRIMARY_AMPLITUDE)
        maps["finite_bias"].append(finite - total_projection[0])
    maps = {name: avg(values) for name, values in maps.items()}
    norm_cap = positive_limits(maps["res"], maps["mlp"], maps["norm"])
    for axes, key, title in (
        (grid[0, 0], "res", "Residual projection norm"),
        (grid[0, 1], "mlp", "MLP derivative norm"),
        (grid[0, 2], "norm", "Total embedding derivative norm"),
    ):
        heat(axes, maps[key], title, labels=ages, cap=norm_cap)
        axes.set_ylabel("Patch age")
    heat(grid[1, 0], maps["alignment"], "Residual and MLP cosine", labels=ages, signed=True, cap=1)
    grid[1, 0].set_ylabel("Patch age")
    heat(grid[1, 1], maps["cosine"], "Forecast and embedding cosine · age 1", labels=leads, signed=True, cap=1)
    heat(grid[1, 2], maps["projection"], "Signed q50 derivative · °C / scaled unit", labels=leads, signed=True)
    for axes in grid[1, 1:]:
        axes.set_ylabel("Lead (h)")
    heat(grid[2, 0], maps["kernel"], "Embedding direction cosine · age 1", signed=True, cap=1)
    grid[2, 0].set_yticks([0, 7, 15, 23, 31], [1, 8, 16, 24, 32])
    grid[2, 0].set_ylabel("Patch slot")
    heat(grid[2, 1], maps["raw_residual"], "Raw reconstruction residual · age 1", labels=leads, signed=True)
    grid[2, 1].set_ylabel("Lead (h)")
    paths = ["Fixed token", "Input location", "Input scale", "Output location", "Output scale", "Level anchor"]
    grid[2, 2].barh(paths, maps["raw_terms"], color="#166c89")
    grid[2, 2].invert_yaxis()
    grid[2, 2].set(xlabel="Mean |derivative| (°C / °C)", title="Raw-temperature gradient paths")
    heat(grid[3, 0], maps["pre_head"], "Centered norm before output MLP · age 1", labels=["+1 to +32", "+33 to +64"])
    grid[3, 0].set_ylabel("Readout receiver")
    heat(grid[3, 1], maps["normalized"], "Normalized median channel · age 1", signed=True)
    grid[3, 1].set_yticks([0, 15, 31, 47, 63], [1, 16, 32, 48, 64])
    grid[3, 1].axhline(31.5, color="0.2", lw=1)
    grid[3, 1].set_ylabel("Lead (h)")
    heat(grid[3, 2], maps["finite_bias"], "Finite minus local q50 slope · age 1", labels=leads, signed=True)
    grid[3, 2].set_ylabel("Lead (h)")
    projected_cap = positive_limits(maps["res_project"], maps["mlp_project"], maps["projection"])
    heat(
        grid[4, 0],
        maps["res_project"],
        "Signed residual projection onto q50",
        labels=leads,
        signed=True,
        cap=projected_cap,
    )
    heat(
        grid[4, 1], maps["mlp_project"], "Signed MLP projection onto q50", labels=leads, signed=True, cap=projected_cap
    )
    for axes in grid[4, :2]:
        axes.set_ylabel("Lead (h)")
    axes = grid[4, 2]
    amplitude_bias = []
    for _, archive in calibration_records or records:
        jacobian = archive["jacobian_scaled"][0]
        indices = archive["jacobian_leads"] - 1
        method = np.flatnonzero(archive["interventions"] == "native")[0]
        for amplitude, arms in zip(archive["amplitudes"], archive["forecast"][:, method, 0]):
            if np.isfinite(arms).all():
                finite = (arms[1, :, indices] - arms[0, :, indices]) / (2 * amplitude)
                amplitude_bias.append(
                    {
                        "amplitude": amplitude,
                        "error": np.mean(np.abs(finite - jacobian)),
                    }
                )
    if amplitude_bias:
        errors = pd.DataFrame(amplitude_bias)
        values = errors.groupby("amplitude")["error"].mean()
        axes.plot(values.index, values, "o-", color="#166c89")
        axes.set_xticks(values.index)
    title = "Discovery dose calibration" if calibration_records else "Local derivative calibration"
    axes.set(title=title, xlabel="Scaled probe amplitude", ylabel="Mean |finite slope − local slope|")
    return fig


def centered(arms):
    return (arms[1] - arms[0]) / 2


def stats(values, seed=1907):
    blocks = values.groupby("block")["value"].mean().dropna().to_numpy()
    if not len(blocks):
        return np.nan, np.nan, np.nan
    if len(blocks) == 1:
        return blocks[0], np.nan, np.nan
    boot = np.random.default_rng(seed).choice(blocks, (4000, len(blocks))).mean(axis=-1)
    low, high = np.quantile(boot, (0.025, 0.975))
    return blocks.mean(), low, high


def figure3(records):
    fig, grid = plt.subplots(3, 4, figsize=(17.2, 11.6), layout="constrained")
    fig.suptitle("Forecast response to embedding interventions", fontsize=17)
    runs = list(cases_by_method(records))
    paired = [run for run in runs if "equal_norm" in run[2] and np.isfinite(run[2]["equal_norm"][0]).all()]
    if not paired:
        grid[0, 0].text(0.01, 0.6, "No paired intervention archives available", transform=grid[0, 0].transAxes)
        for axes in grid.flat:
            axes.axis("off")
        return fig
    names = (
        "native",
        "equal_norm",
        "norm_swap",
        "direction_swap",
        "residual_swap",
        "mlp_swap",
        "full_swap",
        "norm_restore",
    )
    maps = {name: avg([centered(run[2][name][0]).T for run in paired]) for name in names}
    cap = positive_limits(*maps.values())
    for axes, name in zip(grid[:2].flat, names):
        heat(axes, maps[name], LABELS[name], signed=True, cap=cap)
        axes.set_yticks([0, 15, 31, 47, 63], [1, 16, 32, 48, 64])
        axes.axhline(31.5, lw=0.6, color="0.2")
        axes.set_ylabel("Lead (h)")
    summary_methods = (*names, "sham", "direction_flatten", "direction_restore")
    rows = []
    for metadata, archive, methods in paired:
        for name in summary_methods:
            arms = methods[name]
            for age, patch in zip(archive["ages"], arms):
                if not np.isfinite(patch).all():
                    continue
                profile = np.abs(centered(patch)[:, :24]).mean(axis=-1)
                mean, edge = profile.mean(), profile[:2].mean()
                rows.append(
                    {
                        "block": metadata["block"],
                        "case": metadata["case_id"],
                        "name": name,
                        "age": age,
                        "excess": edge - mean,
                        "ratio": edge / mean - 1 if mean >= FLOOR else np.nan,
                    }
                )
    frame = pd.DataFrame(rows)
    positions = np.arange(len(summary_methods))
    labels = [LABELS[name] for name in summary_methods]
    for axes, quantity, xlabel in (
        (grid[2, 0], "excess", "Slot 1–2 excess (°C)"),
        (grid[2, 1], "ratio", "Edge ratio minus one"),
    ):
        for position, name in zip(positions, summary_methods):
            values = frame.loc[(frame.name == name) & (frame.age == 1)].rename(columns={quantity: "value"})
            mean, low, high = stats(values)
            axes.plot(mean, position, "o", ms=5, color="#166c89")
            if np.isfinite([low, high]).all():
                axes.hlines(position, low, high, color="#166c89", lw=1.6)
        axes.set(yticks=positions, yticklabels=labels, xlabel=xlabel, title="Age 1 · 95% block bootstrap")
        axes.invert_yaxis()
        axes.axvline(0, color="0.6", lw=0.8)
    axes = grid[2, 2]
    cases = frame[frame.age == 1].pivot(index="case", columns="name", values="excess")
    bounds = [0.0]
    for flattened, restored, label in (
        ("equal_norm", "norm_restore", "Norm"),
        ("direction_flatten", "direction_restore", "Direction"),
    ):
        x = cases.native - cases[flattened]
        y = cases[restored] - cases[flattened]
        axes.scatter(x, y, label=label, s=18, alpha=0.7)
        bounds.extend((x.min(), y.min(), x.max(), y.max()))
    lower, upper = min(bounds), max(bounds)
    axes.plot([lower, upper], [lower, upper], color="0.55", ls=":", lw=1)
    axes.set(xlabel="Suppression (°C)", ylabel="Recovery (°C)", title="Paired case suppression and restoration")
    axes.legend(fontsize=8, loc="best")
    example, archive, methods = paired[0]
    axes = grid[2, 3]
    axes.plot(archive["leads"], archive["clean_forecast"], color="0.45", label="Clean", lw=1.5)
    for name in ("native", "equal_norm", "norm_restore"):
        axes.plot(archive["leads"], methods[name][0, 1, 0], label=LABELS[name], lw=1.05)
    axes.set(xlabel="Lead (h)", ylabel="q50 (°C)", title=f"Slot 1 warming · {example['case_id']}")
    axes.legend(fontsize=7, loc="best")
    inset = axes.inset_axes([0.58, 0.06, 0.39, 0.30])
    for color, name in zip(("C0", "C1", "C2"), ("native", "equal_norm", "norm_restore")):
        inset.plot(archive["leads"], (methods[name][0, 1, 0] - archive["clean_forecast"]) * 1000, color=color, lw=0.8)
    inset.set_title("Change (m°C)", fontsize=7)
    inset.tick_params(labelsize=6, length=2)
    return fig
