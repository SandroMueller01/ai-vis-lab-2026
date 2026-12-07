"""Pinned native inference and same-token gain controls for raw measurement errors."""

import os
from contextlib import ExitStack
from pathlib import Path
from time import perf_counter
from unittest.mock import patch
from zipfile import BadZipFile

# Match the pinned root-cause runner's eager backend before importing the model.
os.environ["TORCHDYNAMO_DISABLE"] = "1"

import numpy as np
import torch

from phase2_pair2._32_root_cause.core import HORIZON, PATCH, ExperimentModel, coordinates
from phase2_pair2._32_root_cause.embedding import unit_vectors
from phase2_pair2._32_root_cause.saliency import scaled_with_fixed_state
from phase2_pair2.pilot.pilot_cases import CONTEXT
from phase2_pair2.pilot.run_phase2_pilot import REVISION, save

CHECKPOINT = Path.home() / ".cache/huggingface/hub/models--NX-AI--TiRex-2/snapshots" / REVISION
END_LAGS = np.array([33, 34])
SWEEP_DOSES = (1, 3)  # Second magnitude stratum and upper quartile.
EMBEDDING_ARMS = ("equalized", "restored", "sham")
FIXED_ARMS = ("fixed_scaler", "fixed_diff", "fixed_both")
CACHE_VERSION = 2
TOLERANCE_C = 3e-4


def make_model(checkpoint=CHECKPOINT, threads=4, batch_size=33):
    """Use the root-cause checkpoint digest, source, backend and padding checks."""
    if torch.__version__ != "2.9.1+cpu":
        raise RuntimeError("The verified TiReX-2 backend requires PyTorch 2.9.1+cpu")
    if min(threads, batch_size) < 1:
        raise ValueError("Threads and batch size must be positive")
    torch.set_num_threads(threads)
    model = ExperimentModel(Path(checkpoint), batch_size)
    mapping = coordinates(model.net, CONTEXT)
    source = mapping["source_token"][END_LAGS - 1]
    np.testing.assert_array_equal(source, mapping["receiver_token"][0] - 1)
    np.testing.assert_array_equal(mapping["slot"][END_LAGS - 1], [1, 2])
    model.measurement_token = int(source[0])
    return model


def raw_edits(history, lags, errors):
    """Apply exactly one raw edit per row and verify valid presence and location."""
    lags, errors = np.asarray(lags), np.asarray(errors, dtype=np.float64)
    if (
        lags.ndim != 1 or lags.shape != errors.shape or lags.dtype.kind not in "iu"
        or np.any((lags < 1) | (lags > CONTEXT)) or not np.isfinite(errors).all()
    ):
        raise ValueError("Raw edits need valid integer lags and finite paired errors")
    cols = CONTEXT - lags
    if not np.isfinite(history[cols]).all():
        raise ValueError("Raw measurement errors require an observed value at every touched lag")
    edited = np.broadcast_to(history, (len(lags), CONTEXT)).copy()
    rows = np.arange(len(edited))
    edited[rows, cols] = history[cols].astype(np.float64) + errors
    np.testing.assert_array_equal(np.isfinite(edited), np.broadcast_to(np.isfinite(history), edited.shape))
    applied = edited[rows, cols].astype(np.float64) - history[cols]
    # The checkpoint consumes float32, so store its actual rounded Celsius delta too.
    roundoff = np.spacing(np.maximum(np.abs(history[cols]), np.abs(edited[rows, cols]))).astype(np.float64)
    if np.any(np.abs(applied - errors) > roundoff):
        raise RuntimeError("Raw edit did not preserve the requested Celsius delta at model precision")
    touched = edited[rows, cols].copy()
    edited[rows, cols] = history[cols]
    np.testing.assert_array_equal(edited, np.broadcast_to(history, edited.shape))
    edited[rows, cols] = touched
    return edited, applied


def _scaler_state(model, history, branch=None):
    prepared = model.prepare([history], branch=branch)
    return model.net.scaler.scale(prepared[1]["x"])[1]


def _stack_states(states, branch):
    selected = [states[bool(value)] for value in branch]
    return tuple(
        None if selected[0][i] is None else torch.cat([state[i] for state in selected])
        for i in range(len(selected[0]))
    )


@torch.no_grad()
def _predict(
    model, histories, *, capture_token=False, branch=None, scale_states=None, replacement=None, pad_batch=True,
):
    """Retain the native pipeline, logging preprocessing and pre-sort crossings."""
    net = model.net
    scaler, post, embedding = net.scaler, net.postprocessor, net.input_patch_embedding
    scale_native, output_native = scaler.scale, post.transform_output
    records = {key: [] for key in ("forecast", "diff", "scaler", "binary", "missing", "crossings")}
    token_rows = []
    for i in range(0, len(histories), model.batch_size):
        part = slice(i, i + model.batch_size)
        subset = histories[part]
        used = len(subset)
        if pad_batch and used < model.batch_size:
            # CPU kernels change rounding with the number of rows. Match the
            # input shape across clean, edited and replayed forecasts.
            subset = np.concatenate((subset, np.repeat(subset[:1], model.batch_size - used, axis=0)))
        prepared = model.prepare(subset, branch=branch)
        diff = np.asarray(prepared[3]["diff_masks"], dtype=bool)[:, 0]
        records["diff"].append(diff[:used])
        records["missing"].append(prepared[1]["x"][:used].isnan().numpy())
        unsorted = []
        state = []
        fixed = None if scale_states is None else _stack_states(scale_states, diff)

        def log_scale(x, fixed=fixed, state=state):
            transform = scale_native(x) if fixed is None else scaled_with_fixed_state(scaler, x, fixed)
            state.append(transform[1])
            return transform

        def log_before_sort(*args, unsorted=unsorted, **kwargs):
            output = output_native(*args, **kwargs)
            unsorted.append(torch.cat(output))
            return output

        def embedding_hook(_, args, out, used=used, part=part):
            if capture_token:
                token_rows.append(out[:used, model.measurement_token].clone())
            if replacement is not None:
                out = out.clone()
                out[:used, model.measurement_token] = replacement[part]
            return out

        with ExitStack() as stack:
            stack.enter_context(patch.object(scaler, "scale", log_scale))
            stack.enter_context(patch.object(post, "transform_output", log_before_sort))
            if capture_token or replacement is not None:
                stack.enter_context(embedding.register_forward_hook(embedding_hook))
            forecast = model.predict_prepared(prepared)
        records["forecast"].append(forecast[:used].transpose(-1, -2).float().numpy())
        records["crossings"].append((unsorted[0][:used].diff(dim=1) < 0).sum(dim=1).numpy().astype(np.uint8))
        location, spread, binary = state[0]
        records["scaler"].append(torch.cat((location[:used], spread[:used]), dim=1).numpy())
        records["binary"].append(np.zeros(used, dtype=bool) if binary is None else binary[:used, 0].numpy())
    result = {key: np.concatenate(parts) for key, parts in records.items()}
    if not np.isfinite(result["forecast"]).all():
        raise ValueError("The pinned checkpoint returned nonfinite quantiles")
    if capture_token:
        result["token"] = torch.cat(token_rows)
    return result


def native_clean(model, histories):
    """Forecast native quantiles at all 64 leads for one or more clean 672-hour histories."""
    histories = np.atleast_2d(np.asarray(histories, dtype=np.float32))
    if histories.ndim != 2 or histories.shape[1] != CONTEXT or not len(histories) or np.isinf(histories).any():
        raise ValueError("Expected one or more 672-hour clean histories with finite values or NaNs")
    return _predict(model, histories)["forecast"]


def _lookup_arms(interior, signed, add):
    """Index forecasts in (matched pair, dose, sign, end/interior) order."""
    indices = np.full((2, *signed.shape, 2), -1, dtype=int)
    for p, control in enumerate(interior):
        if control == -1:
            continue
        for k, sign in np.ndindex(signed.shape):
            for a, lag in enumerate((END_LAGS[p], control)):
                indices[p, k, sign, a] = add(lag, signed[k, sign])
    return indices


def _gather(source, index, fill=np.nan):
    """Restore the experiment axes, with explicit missing entries for unavailable controls."""
    out = np.full((*index.shape, *source.shape[1:]), fill, dtype=source.dtype)
    available = index >= 0
    out[available] = source[index[available]]
    return out


def _diagnostics(result, prefix, raw, index, applied):
    result[f"{prefix}_applied_c"] = _gather(applied, index)
    result[f"{prefix}_diff"] = _gather(raw["diff"].astype(np.int8), index, -1)
    result[f"{prefix}_scaler"] = _gather(raw["scaler"], index)
    result[f"{prefix}_binary"] = _gather(raw["binary"].astype(np.int8), index, -1)
    different = (raw["missing"] != raw["missing"][0]).sum(axis=1).astype(np.int16)
    result[f"{prefix}_changed_mask_hours"] = _gather(different, index, -1)
    result[f"{prefix}_pre_sort_crossings"] = _gather(raw["crossings"], index, 255)


@torch.no_grad()
def _gain_controls(model, history, histories, raw, primary, interior, signed):
    """Equalize paired local gains while preserving directions and the clean embedding.

    Other tokens and the readout retain their native responses to each raw edit.
    Restoring only the edge norm keeps the interior in its equalized state.
    The sham changes only the interior norm, using a distinct similar interior slot.
    """
    edit_indices = primary.ravel()
    clean = raw["token"][0]
    vector = (raw["token"][edit_indices] - clean).reshape((*primary.shape, -1))
    direction, norms = unit_vectors(vector)
    target = norms.mean(dim=-2, keepdim=True)
    equalized = direction * target
    restored = equalized.clone()
    restored[..., 0, :] = vector[..., 0, :]

    candidates = np.arange(37, 61)  # Older patch slots 5 through 28.
    candidates = candidates[np.isfinite(history[CONTEXT - candidates])]
    chosen = set(interior.tolist())
    for_sham = []
    for lag in interior:
        available = np.array([value for value in candidates if value not in chosen], dtype=int)
        if available.size == 0:
            raise ValueError("The sham requires two additional observed interior slots")
        delta = np.abs(history[CONTEXT - available] - history[CONTEXT - lag])
        other = int(available[np.lexsort((available, np.abs(available - lag), delta))[0]])
        for_sham.append(other)
        chosen.add(other)
    sham_x, _ = raw_edits(history, np.repeat(for_sham, signed.size), np.tile(signed.ravel(), 2))
    sham_parts = []
    for i in range(0, len(sham_x), model.batch_size):
        subset = sham_x[i:i + model.batch_size]
        used = len(subset)
        padded = np.concatenate((subset, np.repeat(subset[:1], model.batch_size - used, axis=0)))
        sham_batch = model.prepare(padded)[1]
        sham_parts.append(model.net._prepare_forward(sham_batch)[0][:used, model.measurement_token])
    sham_token = torch.cat(sham_parts)
    sham_norm = torch.linalg.vector_norm(sham_token - clean, dim=-1).reshape((*primary.shape[:-1], 1))
    sham = vector.clone()
    sham[..., 1, :] = direction[..., 1, :] * sham_norm

    # Keep each row in the same physical batch and position as the native run.
    # The CPU backend can change rounding when otherwise identical rows move.
    stop = min(len(histories), (edit_indices.max() // model.batch_size + 1) * model.batch_size)
    replay_histories = histories[:stop]
    original_tokens = raw["token"][:stop]
    native_replay = _predict(model, replay_histories, replacement=original_tokens)["forecast"]
    native_parity = np.max(np.abs(native_replay - raw["forecast"][:stop]))
    np.testing.assert_array_equal(native_replay, raw["forecast"][:stop])

    generated, norms_out = [], []
    clean_parity = []
    for displacement in (equalized, restored, sham):
        target_embedding = original_tokens.clone()
        edited = edit_indices != 0
        target_embedding[edit_indices[edited]] = clean + displacement.flatten(0, -2)[edited]
        replay = _predict(model, replay_histories, replacement=target_embedding)["forecast"]
        clean_parity.append(np.max(np.abs(replay[0] - raw["forecast"][0])))
        np.testing.assert_array_equal(replay[0], raw["forecast"][0])
        output = replay[edit_indices]
        generated.append(output.reshape((*primary.shape, *output.shape[1:])))
        norms_out.append(torch.linalg.vector_norm(displacement, dim=-1).numpy())
    return {
        "embedding_arms": np.asarray(EMBEDDING_ARMS),
        "embedding_forecasts": np.stack(generated),
        "embedding_native_norm": norms[..., 0].numpy(),
        "embedding_control_norm": np.stack(norms_out),
        "embedding_sham_lags": np.asarray(for_sham),
        "embedding_native_parity_max_c": np.asarray(native_parity),
        "embedding_clean_parity_max_c": np.asarray(clean_parity),
    }


def _fixed_controls(model, history, histories, raw, primary):
    clean_diff = bool(raw["diff"][0])
    states = {branch: _scaler_state(model, history, branch) for branch in (False, True)}
    variants = ((None, states), (clean_diff, None), (clean_diff, states))
    outputs = [
        _predict(model, histories[primary.ravel()], branch=branch, scale_states=scales)
        for branch, scales in variants
    ]
    return {
        "fixed_arms": np.asarray(FIXED_ARMS),
        "fixed_forecasts": np.stack([
            item["forecast"].reshape((*primary.shape, *item["forecast"].shape[1:])) for item in outputs
        ]),
        "fixed_diff": np.stack([item["diff"].reshape(primary.shape) for item in outputs]),
        "fixed_scaler": np.stack([item["scaler"].reshape((*primary.shape, 2)) for item in outputs]),
    }


def run_case(
    model, history, truth, interior_lags, magnitudes_c, *, sweep=False, embedding=False,
    signed_errors_c=None, fixed_controls=False, controls=True, sweep_magnitudes_c=None,
):
    """Forecast one case using identical signed Celsius errors in two paired arms.

    Forecast values use (lead, quantile) axes, prepended by (pair, dose, sign,
    end/interior) for edits. Control variants contain NaNs for unavailable pairs.
    Only the first 24 target leads need to be observed; extended sweeps skip gaps.
    """
    history, truth = np.asarray(history, dtype=np.float32), np.asarray(truth, dtype=np.float32)
    magnitudes = np.asarray(magnitudes_c, dtype=np.float64)
    interior = np.asarray(interior_lags)
    if history.shape != (CONTEXT,) or truth.shape != (HORIZON,) or not np.isfinite(truth[:24]).all():
        raise ValueError("Expected a 672-hour history and 64 raw leads with complete primary targets")
    if np.isinf(history).any() or np.isinf(truth).any():
        raise ValueError("Raw weather values must be finite or missing")
    if interior.shape != (3, 2) or interior.dtype.kind not in "iu":
        raise ValueError("Expected two integer matched lags for each of primary, near, and same-hour controls")
    if (
        (interior[0] < 37).any() or (interior[0] > 60).any() or interior[0, 0] == interior[0, 1]
        or np.any((interior != -1) & ((interior < 37) | (interior > 60)))
    ):
        raise ValueError("Primary controls must be distinct interior observations among slots 5–28")
    if magnitudes.shape != (4,) or not np.isfinite(magnitudes).all() or np.any(magnitudes < 0):
        raise ValueError("Expected four finite nonnegative error magnitudes in degrees Celsius")
    if signed_errors_c is not None:
        signed_errors_c = np.asarray(signed_errors_c, dtype=np.float64)
        if signed_errors_c.shape != (4,) or not np.isfinite(signed_errors_c).all():
            raise ValueError("Expected four finite signed-distribution draws")
    signed = magnitudes[:, None] * np.array([-1, 1])
    sweep_magnitudes = magnitudes[list(SWEEP_DOSES)] if sweep_magnitudes_c is None else np.asarray(
        sweep_magnitudes_c, dtype=np.float64
    )
    if sweep and (
        sweep_magnitudes.shape != (2,) or not np.isfinite(sweep_magnitudes).all() or np.any(sweep_magnitudes < 0)
    ):
        raise ValueError("The complete sweep requires two nonnegative error magnitudes")
    if fixed_controls not in (False, True, "if_switched"):
        raise ValueError("Fixed preprocessing controls must be on, off, or conditional on a primary branch switch")
    edits = {}

    def add(lag, delta):
        if not np.isfinite(history[CONTEXT - lag]):
            raise ValueError(f"Missing touched raw observation at lag {lag}")
        if delta == 0:
            return 0
        return edits.setdefault((int(lag), float(delta)), len(edits) + 1)

    primary = _lookup_arms(interior[0], signed, add)
    groups = {"edited": primary}
    if controls:
        groups["near_edited"] = _lookup_arms(interior[1], signed, add)
        groups["same_edited"] = _lookup_arms(interior[2], signed, add)
    if signed_errors_c is not None:
        groups["signed_edited"] = _lookup_arms(interior[0], signed_errors_c[:, None], add)
    if sweep:
        sweep_index = np.full((PATCH, len(SWEEP_DOSES), 2), -1, dtype=int)
        for slot, dose, sign in np.ndindex(sweep_index.shape):
            lag = PATCH + slot + 1
            if np.isfinite(history[CONTEXT - lag]):
                sweep_index[slot, dose, sign] = add(lag, sweep_magnitudes[dose] * (-1, 1)[sign])
        groups["sweep"] = sweep_index

    lags = np.fromiter((lag for lag, _ in edits), dtype=int)
    requested = np.fromiter((delta for _, delta in edits), dtype=np.float64)
    altered, applied = raw_edits(history, lags, requested)
    histories = np.concatenate((history[None, :], altered))
    raw = _predict(model, histories, capture_token=embedding)
    result = {
        "quantiles": model.net.quantiles.numpy().copy(),
        "history": history,
        "history_present": np.isfinite(history),
        "truth": truth,
        "magnitudes_c": magnitudes,
        "interior_lags": interior,
        "clean": raw["forecast"][0],
        "clean_diff": raw["diff"][0],
        "clean_scaler": raw["scaler"][0],
        "clean_binary": raw["binary"][0],
        "clean_prepared_present": ~raw["missing"][0],
        "clean_pre_sort_crossings": raw["crossings"][0],
        "native_forecast_rows": np.asarray(len(histories)),
    }
    applied = np.r_[0, applied]
    for name, index in groups.items():
        result[name] = _gather(raw["forecast"], index)
        _diagnostics(result, name, raw, index, applied)
    if signed_errors_c is not None:
        result["signed_errors_c"] = signed_errors_c
    if sweep:
        result["sweep_magnitudes_c"] = sweep_magnitudes
    if embedding:
        result.update(_gain_controls(model, history, histories, raw, primary, interior[0], signed))
    if fixed_controls is True or (fixed_controls == "if_switched" and np.any(raw["diff"][primary] != raw["diff"][0])):
        result.update(_fixed_controls(model, history, histories, raw, primary))
    return result


@torch.no_grad()
def engineering_checks(model, history, truth, *, history_hours=None, truth_hours=None, origin_hour=None):
    """Verify native coordinates, exact edit support, and public/batch/zero-edit parity."""
    history, truth = np.asarray(history, dtype=np.float32), np.asarray(truth, dtype=np.float32)
    if history.shape != (CONTEXT,) or truth.shape != (HORIZON,) or not np.isfinite(truth[:24]).all():
        raise ValueError("Engineering checks need the same raw context and target shape as inference")
    values, applied = raw_edits(history, np.array([33, 34, 33]), np.array([-0.5, 0.5, 0.0]))
    batch = np.concatenate((history[None], values))
    edited = _predict(model, batch, capture_token=True)
    tail = (-len(batch)) % model.batch_size
    stock = model.public(np.concatenate((batch, np.repeat(batch[-1:], tail, axis=0))))[:len(batch)].transpose(0, 2, 1)
    np.testing.assert_allclose(edited["forecast"], stock, atol=TOLERANCE_C, rtol=TOLERANCE_C)
    np.testing.assert_allclose(edited["forecast"][0], edited["forecast"][-1], atol=2e-6, rtol=0)
    singleton = native_clean(model, values[0])[0]
    np.testing.assert_allclose(singleton, edited["forecast"][1], atol=TOLERANCE_C, rtol=TOLERANCE_C)
    stock_singleton = model.public([history])[0].T
    replay = _predict(model, history[None], replacement=edited["token"][0:1])["forecast"][0]
    np.testing.assert_allclose(replay, stock[0], atol=TOLERANCE_C, rtol=TOLERANCE_C)
    coords = coordinates(model.net, len(history))
    np.testing.assert_array_equal(coords["lead"], np.arange(1, HORIZON + 1))
    lead_hours = None
    if history_hours is not None or truth_hours is not None or origin_hour is not None:
        if history_hours is None or truth_hours is None or origin_hour is None:
            raise ValueError("Provide history hours, target hours and first forecast hour together")
        # Hour indexes or UTC datetimes both work in this hourly comparison.
        first = np.asarray(origin_hour)
        is_datetime = np.issubdtype(first.dtype, np.datetime64)
        step = np.timedelta64(1, "h") if is_datetime else 1
        np.testing.assert_array_equal(history_hours, first + np.arange(-CONTEXT, 0) * step)
        np.testing.assert_array_equal(truth_hours, first + (coords["lead"] - 1) * step)
        lead_hours = [str(truth_hours[i]) for i in (0, 23, 31, 32, 63)]
    return {
        "parity_max_abs_c": float(np.max(np.abs(edited["forecast"] - stock))),
        "batch_parity_max_abs_c": float(np.max(np.abs(edited["forecast"][1] - singleton))),
        "unpadded_singleton_vs_working_batch_max_abs_c": float(np.max(np.abs(stock_singleton - stock[0]))),
        "zero_edit_max_abs_c": float(np.max(np.abs(edited["forecast"][0] - edited["forecast"][-1]))),
        "embedding_clean_parity_max_abs_c": float(np.max(np.abs(replay - stock[0]))),
        "applied_errors_c": applied.tolist(),
        "last_input_to_first_target_checked": lead_hours is not None,
        "target_hours_leads_1_24_32_33_64": lead_hours,
        "output_receiver_at_leads_1_32_33": coords["receiver_token"][[0, 31, 32]].tolist(),
        "source_token_at_lags_33_34": coords["source_token"][END_LAGS - 1].tolist(),
    }


def benchmark(model, history, sizes=(8, 33, 64)):
    """Time the exact native path, including diagnostics, on a warm real history."""
    native_clean(model, history)
    timings = []
    for size in sizes:
        histories, _ = raw_edits(np.asarray(history, dtype=np.float32), np.full(size, 33), np.linspace(-1, 1, size))
        start = perf_counter()
        _predict(model, histories, pad_batch=False)
        seconds = perf_counter() - start
        timings.append({"rows": size, "seconds": seconds, "seconds_per_row": seconds / size})
    return {**model.settings(), "measurements": timings}


def cached_case(path, identity, *, require=()):
    """Return a case only when the atomic archive matches the frozen run identity."""
    try:
        with np.load(path, allow_pickle=False) as archive:
            if archive["cache_version"].item() != CACHE_VERSION or archive["identity"].item() != identity:
                return None
            result = {key: archive[key] for key in archive.files if key not in ("cache_version", "identity")}
        q = len(result["quantiles"])
        forecast = result["clean"]
        edited = result["edited"]
        if (
            any(key not in result for key in require)
            or
            q != 9 or result["history"].shape != (CONTEXT,) or result["truth"].shape != (HORIZON,)
            or result["magnitudes_c"].shape != (4,) or result["interior_lags"].shape != (3, 2)
            or forecast.shape != (HORIZON, q) or edited.shape != (2, 4, 2, 2, HORIZON, q)
            or result["edited_applied_c"].shape != (2, 4, 2, 2)
            or result["clean_pre_sort_crossings"].shape != (HORIZON,)
            or not np.isfinite(forecast).all() or not np.isfinite(edited).all()
        ):
            return None
        optional_shapes = {
            "near_edited": edited.shape,
            "same_edited": edited.shape,
            "signed_edited": (2, 4, 1, 2, HORIZON, q),
            "sweep": (PATCH, 2, 2, HORIZON, q),
            "embedding_forecasts": (len(EMBEDDING_ARMS), *edited.shape),
            "fixed_forecasts": (len(FIXED_ARMS), *edited.shape),
        }
        if any(result[key].shape != shape for key, shape in optional_shapes.items() if key in result):
            return None
        return result
    except (OSError, KeyError, TypeError, ValueError, EOFError, BadZipFile):
        return None


def save_case(path, identity, result):
    """Commit a complete case archive atomically for safe retry at shard boundaries."""
    save(Path(path), cache_version=np.asarray(CACHE_VERSION), identity=np.asarray(identity), **result)
