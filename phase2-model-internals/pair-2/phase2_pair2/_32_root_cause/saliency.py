"""Hourly occlusion, temperature probes, and weather-phase controls."""

from contextlib import ExitStack
from time import perf_counter
from unittest.mock import patch

import numpy as np
import torch

from .core import AGES, FLOOR, HORIZON, PATCH, coordinates

ARM_NAMES = ("mask", "minus_025", "plus_025", "minus_1", "plus_1")
RAW_DELTAS = (np.nan, -0.25, 0.25, -1.0, 1.0)
PHASE_AMPLITUDES = (0.25, 1.0)
PULSE_WEIGHTS = np.asarray([0.25, 0.75, 1.0, 0.75, 0.25], dtype=np.float32)
CADENCE_CENTERS = (96, 160)


def matched_cadence_ages(ages, cadence):
    """Choose complete patches nearest the same two physical ages."""
    ages = np.unique(ages)
    centers = (PATCH * ages + (PATCH + 1) / 2) * cadence
    windows = (centers >= 64) & (centers < 192)
    ages, centers = ages[windows], centers[windows]
    distance = np.abs(centers[:, None] - np.asarray(CADENCE_CENTERS))
    return ages[distance.argmin(axis=0)] if len(ages) else ages


def raw_perturbations(history, lags, delta, taper=False):
    """Build raw histories in lag order, preserving pre-existing missingness."""
    x = np.broadcast_to(history, (len(lags), len(history))).copy()
    i = np.arange(len(lags))
    hour = len(history) - lags
    if taper:
        x[i[:, None], hour[:, None] + np.arange(-2, 3)] += PULSE_WEIGHTS * delta
    else:
        x[i, hour] += delta
    return x


def scaled_with_fixed_state(scaler, x, state):
    """Reapply clean affine/arcsinh parameters, including output scaling."""
    loc, scale, binary = (t if t is None else t.expand(x.shape[0], -1) for t in state)
    normalized = (x - loc) / scale
    if scaler.use_arcsinh:
        squashed = normalized.asinh()
        normalized = torch.where(binary, normalized, squashed) if binary is not None else squashed
    return normalized, (loc, scale, binary)


@torch.no_grad()
def batched_raw(
    model,
    histories,
    *,
    branch=None,
    scale_state=None,
    scaler_mode="both",
    anchor=None,
    pad_context=True,
):
    """Forecast groups of independent univariate cases, preserving signed arms."""
    if len(histories) == 0:
        return np.empty((HORIZON, 0), dtype=np.float32), np.empty(0, dtype=np.int8)
    q50, realized = [], []
    scaler = model.net.scaler
    native_scale, native_rescale = scaler.scale, scaler.re_scale
    for start in range(0, len(histories), model.batch_size):
        subset = histories[start : start + model.batch_size]
        prepared = model.prepare(subset, branch=branch, pad_context=pad_context)
        if anchor is not None:
            for params in prepared[3]["transform_params"]:
                params["last_values"] = anchor
        with ExitStack() as stack:
            if scale_state is not None and scaler_mode == "both":
                stack.enter_context(
                    patch.object(scaler, "scale", lambda x: scaled_with_fixed_state(scaler, x, scale_state))
                )
            if scale_state is not None and scaler_mode == "input":

                def fixed_input(x):
                    normalized, _ = scaled_with_fixed_state(scaler, x, scale_state)
                    return normalized, native_scale(x)[1]

                stack.enter_context(patch.object(scaler, "scale", fixed_input))
            if scale_state is not None and scaler_mode == "output":

                def fixed_output(y, _):
                    clean_state = tuple(t if t is None else t.expand(y.shape[0], -1) for t in scale_state)
                    return native_rescale(y, clean_state)

                stack.enter_context(patch.object(scaler, "re_scale", fixed_output))
            output = model.predict_prepared(prepared)
        q50.append(output[:, 4].detach().numpy().T)
        realized.extend(row[0] for row in prepared[3]["diff_masks"])
    return np.concatenate(q50, axis=1), np.asarray(realized, dtype=np.int8)


def _cached_atlas(path, history):
    if path is None or not path.is_file():
        return None
    with np.load(path, allow_pickle=False) as archive:
        required = (
            "history",
            "forecast",
            "base_diff",
            "median_grad",
            "mask_forecasts",
            "mask_diff",
            "fd025_forecasts",
            "fd025_diff",
            "fd1_forecasts",
            "fd1_diff",
        )
        if not all(name in archive for name in required) or not np.array_equal(
            archive["history"], history, equal_nan=True
        ):
            return None
        forecasts = np.concatenate([archive[f"{key}_forecasts"] for key in ("mask", "fd025", "fd1")])
        branches = np.concatenate([archive[f"{key}_diff"] for key in ("mask", "fd025", "fd1")])
        return forecasts, branches, archive["median_grad"], archive["forecast"][1], bool(archive["base_diff"])


@torch.no_grad()
def _mask_factorial(model, history, receiver, branch, *, pad_context=True):
    """Value fill and presence changes act on separate embedding columns."""
    token = receiver - 1
    prepared = model.prepare([history], branch=branch, pad_context=pad_context)
    values = model.embedding_inputs(prepared)[0, token]
    slot_column = torch.arange(PATCH - 1, -1, -1)
    fill = torch.zeros((PATCH, 2 * PATCH), dtype=values.dtype)
    flag = torch.zeros_like(fill)
    row = torch.arange(PATCH)
    fill[row, slot_column] = model.net.nan_mask_value - values[slot_column]
    flag[row, PATCH + slot_column] = -values[PATCH + slot_column]
    edits = torch.cat((fill, flag, fill + flag))
    out = model.scaled_probes(history, token, edits, branch=branch, pad_context=pad_context)
    return out.reshape(3, PATCH, HORIZON).transpose(1, 2).numpy()


@torch.no_grad()
def run_case(model, history, metadata, *, pilot_archive=None):
    """Save forecasts with axes named by each archive's coordinate arrays.

    Stock arrays use [arm, lead, lag], the preprocessing suite uses
    [mode, sign, lead, control_lag], and phase uses
    [probe_shape, amplitude, sign, lead, phase_lag]. Minus precedes plus.
    Unmeasured forecasts are NaN and their branch decisions are -1.
    """
    t0 = perf_counter()
    history = np.asarray(history, dtype=np.float32)
    padded = bool(metadata.get("pad_context", True))
    coords = coordinates(model.net, len(history), padded)
    lags, ages = coords["lag"], coords["patch_age"]
    raw_available = np.isfinite(history[::-1])
    clean, clean_branch = batched_raw(model, [history], pad_context=padded)
    clean, branch = clean[:, 0], bool(clean_branch[0])
    synthetic = "phase_hour" in metadata
    scope = metadata.get("saliency_scope") or "full"
    if scope not in ("atlas", "phase", "controls", "full", "all-lags"):
        raise ValueError(f"Unknown saliency scope {scope}")
    cadence = float(metadata.get("cadence_hours", 1.0))
    compact_cadence = synthetic and metadata.get("profile") == "screen" and scope == "phase"
    if compact_cadence:
        complete = np.bincount(ages)
        candidates = np.flatnonzero((complete == PATCH) & (np.arange(len(complete)) > 0))
        phase_indices = np.flatnonzero(np.isin(ages, matched_cadence_ages(candidates, cadence)))
    elif synthetic:
        # Compare complete older patches whose centers are within the same
        # physical range at each cadence, retaining all 32 model phases.
        centers = (PATCH * ages + (PATCH + 1) / 2) * cadence
        phase_indices = np.flatnonzero((ages > 0) & (centers >= 64) & (centers < 192))
    else:
        phase_indices = np.flatnonzero(np.isin(ages, (1, 2, 3)))
    phase_indices = phase_indices[(lags[phase_indices] >= 3) & (lags[phase_indices] <= len(lags) - 2)]
    main_indices = phase_indices
    if scope in ("full", "all-lags"):
        main_indices = np.union1d(phase_indices, np.flatnonzero(np.isin(ages, AGES)))
    if scope == "all-lags":
        main_indices = np.arange(len(lags))
    if scope == "atlas":
        main_indices = np.array([], dtype=int)
    stock = np.full((len(ARM_NAMES), HORIZON, len(lags)), np.nan, dtype=np.float32)
    stock_diff = np.full((len(ARM_NAMES), len(lags)), -1, dtype=np.int8)
    cached = _cached_atlas(pilot_archive, history) if padded else None
    cached_arm = np.zeros_like(stock_diff, dtype=bool)
    cached_clean, cached_branch = np.full(24, np.nan, dtype=np.float32), branch
    timing = [perf_counter() - t0]
    t0 = perf_counter()
    if cached is not None:
        stock[:, :24], stock_diff[:], cached_grad, cached_clean, cached_branch = cached
        cached_arm[:] = True
    else:
        if scope == "atlas":
            raise ValueError("The atlas-only saliency scope requires a matching Phase II pilot archive")
        cached_grad = np.full((24, len(lags)), np.nan, dtype=np.float32)
    stock_arms = range(len(ARM_NAMES)) if scope in ("full", "all-lags") else (1, 2)
    for arm in stock_arms:
        if (synthetic and arm == 0) or scope == "atlas":
            continue
        delta = RAW_DELTAS[arm]
        forecasts, decisions = batched_raw(
            model,
            raw_perturbations(history, lags[main_indices], delta),
            pad_context=padded,
        )
        stock[arm][:, main_indices] = forecasts
        stock_diff[arm, main_indices] = decisions
        cached_arm[arm, main_indices] = False
    timing.append(perf_counter() - t0)
    t0 = perf_counter()

    phase_len = len(phase_indices)
    phase = np.full((2, len(PHASE_AMPLITUDES), 2, HORIZON, phase_len), np.nan, dtype=np.float32)
    phase_diff = np.full((2, len(PHASE_AMPLITUDES), 2, phase_len), -1, dtype=np.int8)
    phase[0] = stock[1:].reshape(2, 2, HORIZON, len(lags))[..., phase_indices]
    phase_diff[0] = stock_diff[1:].reshape(2, 2, len(lags))[..., phase_indices]
    tapered_doses = PHASE_AMPLITUDES if scope in ("full", "all-lags") else PHASE_AMPLITUDES[:1]
    if scope == "atlas" or compact_cadence:
        tapered_doses = ()
    for amp_i, amp in enumerate(tapered_doses):
        for sign_i, sign in enumerate((-1, 1)):
            phase[1, amp_i, sign_i], phase_diff[1, amp_i, sign_i] = batched_raw(
                model,
                raw_perturbations(history, lags[phase_indices], sign * amp, taper=True),
                pad_context=padded,
            )
    timing.append(perf_counter() - t0)
    t0 = perf_counter()

    control_indices = np.array([], dtype=int)
    if not synthetic and scope in ("controls", "full", "all-lags"):
        control_indices = np.flatnonzero(ages == 1)
    mode_names = (
        "stock",
        "fixed_realized",
        "forced_levels",
        "fixed_clean_scaler",
        "fixed_clean_anchor",
        "fixed_scaler_and_anchor",
    )
    if scope in ("full", "all-lags"):
        mode_names += ("fixed_input_scaler", "fixed_output_scaler")
    control = np.full((len(mode_names), 2, HORIZON, len(control_indices)), np.nan, dtype=np.float32)
    control_clean = np.repeat(clean[None], len(mode_names), axis=0)
    control_branches = np.full((len(mode_names), 2, len(control_indices)), -1, dtype=np.int8)
    mask_names = ("fill_only", "flag_only", "fill_and_flag")
    mask_factorial = np.full((len(mask_names), HORIZON, PATCH), np.nan, dtype=np.float32)
    if len(control_indices):
        clean_prepared = model.prepare([history], branch=branch, pad_context=padded)
        _, scale_state = model.net.scaler.scale(clean_prepared[1]["x"])
        anchor = clean_prepared[3]["transform_params"][0]["last_values"]
        if branch:
            control_clean[2] = batched_raw(model, [history], branch=False, pad_context=padded)[0][:, 0]
        control[0] = stock[1:3][..., control_indices]
        control_branches[0] = stock_diff[1:3][..., control_indices]
        for sign_i, sign in enumerate((-1, 1)):
            raw = raw_perturbations(history, lags[control_indices], sign * 0.25)
            switched = control_branches[0, sign_i] != branch
            control[1, sign_i] = control[0, sign_i]
            control_branches[1, sign_i] = branch
            if switched.any():
                control[1, sign_i][:, switched] = batched_raw(
                    model,
                    raw[switched],
                    branch=branch,
                    pad_context=padded,
                )[0]
            if branch:
                control[2, sign_i], control_branches[2, sign_i] = batched_raw(
                    model,
                    raw,
                    branch=False,
                    pad_context=padded,
                )
            else:
                control[2, sign_i] = control[1, sign_i]
                control_branches[2, sign_i] = False
            control[3, sign_i], control_branches[3, sign_i] = batched_raw(
                model,
                raw,
                branch=branch,
                pad_context=padded,
                scale_state=scale_state,
            )
            # Older temperature edits leave the native last observed anchor
            # untouched for complete histories. Still run the explicit freeze
            # when missingness makes an age-1 observation the anchor.
            last_observed_lag = lags[raw_available].min(initial=len(lags) + 1)
            if branch and last_observed_lag in lags[control_indices]:
                for mode, state in ((4, None), (5, scale_state)):
                    control[mode, sign_i], control_branches[mode, sign_i] = batched_raw(
                        model,
                        raw,
                        branch=branch,
                        pad_context=padded,
                        scale_state=state,
                        anchor=anchor,
                    )
            else:
                control[4, sign_i], control[5, sign_i] = control[1, sign_i], control[3, sign_i]
                control_branches[4:6, sign_i] = branch
            if len(mode_names) > 6:
                for mode, name in ((6, "input"), (7, "output")):
                    control[mode, sign_i], control_branches[mode, sign_i] = batched_raw(
                        model,
                        raw,
                        branch=branch,
                        pad_context=padded,
                        scale_state=scale_state,
                        scaler_mode=name,
                    )
        mask_factorial = _mask_factorial(
            model,
            history,
            int(coords["receiver_token"][0]),
            branch,
            pad_context=padded,
        )
    timing.append(perf_counter() - t0)

    patch_ages = np.unique(ages)
    patch_complete = np.asarray(
        [(ages == age).sum() == PATCH and raw_available[ages == age].all() for age in patch_ages], dtype=bool
    )
    result = {
        **coords,
        "history": history,
        "clean_q50": clean,
        "clean_diff": branch,
        "raw_available": raw_available,
        "available_patch_age": patch_ages,
        "complete_patch": patch_complete,
        "raw_arm": np.asarray(ARM_NAMES),
        "raw_delta_c": RAW_DELTAS,
        "raw_stock_forecast": stock,
        "raw_stock_diff": stock_diff,
        "raw_source_cached": cached_arm,
        "stock_branch_switch": (stock_diff >= 0) & (stock_diff != np.where(cached_arm, cached_branch, branch)),
        "cached_grad": cached_grad,
        "used_cached_atlas": cached is not None,
        "cached_clean_q50": cached_clean,
        "cached_clean_diff": cached_branch,
        "cached_clean_max_abs_difference_c": np.max(np.abs(cached_clean - clean[:24]))
        if cached is not None
        else np.nan,
        "phase_shape": np.asarray(["localized", "tapered"]),
        "phase_amplitude_c": PHASE_AMPLITUDES,
        "phase_lag": lags[phase_indices],
        "phase_elapsed_hours": lags[phase_indices] * cadence,
        "phase_forecast": phase,
        "phase_diff": phase_diff,
        "control_mode": np.asarray(mode_names),
        "control_lag": lags[control_indices],
        "control_clean_q50": control_clean,
        "control_forecast": control,
        "control_diff": control_branches,
        "mask_factorial_arm": np.asarray(mask_names),
        "mask_factorial_forecast": mask_factorial,
        "cadence_hours": cadence,
        "pad_context": padded,
        "saliency_scope": scope,
        "compact_cadence": compact_cadence,
        "timing_stage": np.asarray(["setup", "stock", "tapered", "preprocessing"]),
        "timing_seconds": timing,
    }
    origin = metadata.get("origin")
    if origin is not None and not synthetic:
        import pandas as pd

        utc = pd.Timestamp(origin)
        if utc.tzinfo is None:
            utc = utc.tz_localize("UTC")
        else:
            utc = utc.tz_convert("UTC")
        observed = utc - pd.to_timedelta(lags, unit="h")
        result["lag_utc_hour"] = observed.hour.to_numpy()
        result["lag_local_hour"] = observed.tz_convert("Europe/Vienna").hour.to_numpy()
    elif synthetic:
        result["lag_local_hour"] = (float(metadata["phase_hour"]) - lags * cadence) % 24
    return result


def responses(arrays):
    stock = arrays["raw_stock_forecast"]
    mask = stock[0] - arrays["clean_q50"][:, None]
    if "cached_clean_q50" in arrays:
        cached_lags = arrays["raw_source_cached"][0]
        mask[:24, cached_lags] = stock[0, :24][:, cached_lags] - arrays["cached_clean_q50"][:, None]
    return np.stack((mask, (stock[2] - stock[1]) / 2, (stock[4] - stock[3]) / 2))


def edges(scores, floor=FLOOR):
    """Per-patch ratio, absolute excess, sensitivity, and near-zero flag."""
    values = np.abs(np.asarray(scores))
    mean = values.mean(axis=-1)
    edge = values[..., :2].mean(axis=-1)
    weak = mean < floor
    ratio = np.full_like(mean, np.nan, dtype=float)
    np.divide(edge, mean, out=ratio, where=~weak & np.isfinite(mean))
    return ratio, edge - mean, mean, weak
