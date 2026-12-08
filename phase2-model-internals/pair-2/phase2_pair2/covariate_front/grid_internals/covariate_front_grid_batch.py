"""Batch frozen intervention arms while preserving same-start scale and masks."""

from contextlib import ExitStack
from unittest.mock import patch

import numpy as np
import torch

from phase2_pair2._32_root_cause.saliency import scaled_with_fixed_state
from phase2_pair2.covariate_front.generalization.covariate_front_generalization import CONTEXT, HORIZON
from phase2_pair2.covariate_front.trace.covariate_front_trace import PATCH, Q50, array
from phase2_pair2.covariate_front.trace.covariate_front_trace_run import series
from phase2_pair2.covariate_front.upwind.covariate_front_upwind_boundary import reverse_prefix
from phase2_pair2.covariate_front.upwind.covariate_front_upwind_hooks import scale_state
from phase2_pair2.covariate_front.upwind.covariate_front_upwind_route import route
from phase2_pair2.covariate_front.upwind.covariate_front_upwind_transport import replay
from phase2_pair2.pilot.tirex2_internal_maps import finite_scale

from .covariate_front_grid_interventions import assert_gap, past_input, pulse_inputs, q50, score_case

PAST_ARMS = ("past_observed", "past_shifted", "past_observed_native_scale", "past_shifted_native_scale")
ISSUANCE_ARMS = ("pulse_issuance_observed", "pulse_issuance_shifted")
PULSE_ARMS = tuple(f"pulse_{clock}_{donor}" for clock in ("fitted", "center", "early", "late", "issuance")
                   for donor in ("observed", "shifted")) + (
                       "pulse_blocked_observed", "pulse_blocked_shifted", "pulse_recovery", "pulse_removal",
                   )


@torch.no_grad()
def batch_levels(model, inputs, references, receiver, *, block=False, capture_prefix=None, replace_prefix=None):
    net = model.net
    items = list(map(series, inputs))
    length, batch, args, kwargs = net._prepare_input(items, HORIZON, net.tta_diff, pad_context=True)
    if references:
        _, ref, _, meta = net._prepare_input(list(map(series, references)), HORIZON, net.tta_diff, pad_context=True)
        assert torch.equal(batch["x"].isfinite(), ref["x"].isfinite())
        assert torch.equal(batch["target_mask"], ref["target_mask"])
        assert torch.equal(batch["group_vector"], ref["group_vector"])
        torch.testing.assert_close(batch["x"][batch["target_mask"]], ref["x"][ref["target_mask"]], equal_nan=True)
        assert kwargs["diff_masks"] == meta["diff_masks"]
        _, reference = finite_scale(net.scaler, ref["x"])
        scale = lambda x: scaled_with_fixed_state(net.scaler, x, reference)
    else:
        scale = lambda x: finite_scale(net.scaler, x)

    with ExitStack() as stack:
        stack.enter_context(patch.object(net.scaler, "scale", scale))
        if block:
            stack.enter_context(route(model, "known_forward"))
        if capture_prefix is not None or replace_prefix is not None:
            for index, layer in enumerate(net.stack):
                def prefix_hook(index):
                    calls = 0

                    def prehook(_, args):
                        nonlocal calls
                        calls += 1
                        if calls != 2:
                            return
                        (tokens,) = args
                        assert tokens.shape[0] == len(items)
                        prefix = tokens.shape[1]-receiver-1
                        if capture_prefix is not None:
                            capture_prefix[index] = tokens[:, :prefix].clone()
                        if replace_prefix is not None:
                            edited = tokens.clone()
                            edited[:, :prefix] = replace_prefix[index]
                            return (edited,)

                    return prehook

                stack.enter_context(layer.time_mixer.rev_cell.register_forward_pre_hook(prefix_hook(index)))
        raw = net(batch)[..., :-PATCH][..., -net.future_len:][..., :length]
    outputs = net._prepare_output(items, raw, length, *args, preserve_grad=True, **kwargs)
    return np.stack([array(forecast[0, Q50]) for forecast in outputs])


def replay_batch(model, grid, rows, receiver):
    histories, truths, metadata, forecasts = {}, {}, {}, {}
    native_inputs = []
    for row in rows:
        key, j, col = row.start_id, row.o, grid.cols[row.point_id]
        histories[key] = grid.temp[j-CONTEXT:j, col]
        truths[key] = grid.temp[j:j+HORIZON, col]
        native_inputs.append((histories[key], None, None))
        metadata[key] = {"start_id": key}
    native_batch = batch_levels(model, native_inputs, None, receiver)
    for row, native in zip(rows, native_batch, strict=True):
        forecasts[row.start_id] = {"native": native}

    matched_past, past_keys, pulse, pulse_keys, issuance = [], [], [], [], {}
    for row in rows:
        key = row.start_id
        col = grid.cols[row.point_id]
        pair, meta = past_input(grid, row, histories[key], col)
        metadata[key].update(meta)
        if pair:
            matched_past.extend(pair)
            past_keys.append(key)
        arms, meta = pulse_inputs(grid, row, histories[key], col)
        metadata[key].update(meta)
        if "pulse_center_observed" in arms:
            pulse.append(arms)
            pulse_keys.append(key)
        elif arms:
            issuance[key] = arms
    if matched_past:
        ref = [matched_past[i | 1] for i in range(len(matched_past))]
        fixed = batch_levels(model, matched_past, ref, receiver).reshape(-1, 2, HORIZON)
        native = batch_levels(model, matched_past, None, receiver).reshape(-1, 2, HORIZON)
        for key, held, raw in zip(past_keys, fixed, native, strict=True):
            forecasts[key].update(zip(PAST_ARMS, (*held, *raw), strict=True))

    if pulse:
        names = tuple(pulse[0])
        inputs = [arm[name] for arm in pulse for name in names]
        references = [arm["pulse_empty"] for arm in pulse for _ in names]
        prefixes = {}
        natural = batch_levels(model, inputs, references, receiver, capture_prefix=prefixes).reshape(
            -1, len(names), HORIZON)
        centers = ("pulse_center_observed", "pulse_center_shifted")
        center = [arm[name] for arm in pulse for name in centers]
        center_ref = [arm["pulse_empty"] for arm in pulse for _ in centers]
        opposite = [i*len(names)+names.index(name) for i in range(len(pulse)) for name in centers[::-1]]
        replacement = {layer: hidden[opposite] for layer, hidden in prefixes.items()}
        swapped = batch_levels(model, center, center_ref, receiver, replace_prefix=replacement).reshape(
            -1, 2, HORIZON)
        block_names = (*centers, "pulse_empty")
        blocked_inputs = [arm[name] for arm in pulse for name in block_names]
        blocked_ref = [arm["pulse_empty"] for arm in pulse for _ in block_names]
        blocked = batch_levels(model, blocked_inputs, blocked_ref, receiver, block=True).reshape(-1, 3, HORIZON)
        for key, raw, exchanged, silent, arms in zip(pulse_keys, natural, swapped, blocked, pulse, strict=True):
            native = forecasts[key]["native"]
            baseline = raw[0]
            meta = metadata[key]
            block_gap = float(abs(silent[0]-silent[1]).max())
            meta["batched_blocked_gap"] = block_gap
            if block_gap > 1e-4:
                fixed, _ = scale_state(model, arms["pulse_empty"])
                silent = np.stack([replay(model, arms[name], reverse=False, fixed_state=fixed)[0][Q50]
                                   for name in block_names])
            meta["blocked_gap"] = assert_gap(silent[0], silent[1], atol=1e-4)
            expected = raw[[names.index(name) for name in centers]]
            maximum = float(abs(expected-exchanged[::-1]).max())
            meta["batched_prefix_swap_gap"] = maximum
            if maximum > .015:
                fixed, _ = scale_state(model, arms["pulse_empty"])
                intact = [reverse_prefix(model, arms[name], "neutral_known", receiver, fixed) for name in centers]
                donor = [entry[2] for entry in intact]
                scalar = [reverse_prefix(model, arms[name], "neutral_known", receiver, fixed, donor[1-index])[0][Q50]
                          for index, name in enumerate(centers)]
                scalar_expected = np.stack([entry[0][Q50] for entry in intact])
                assert_gap(np.stack(scalar[::-1]), scalar_expected, atol=1e-4)
                exchange_base = q50(model, arms["pulse_empty"], fixed)
                recovery, removal = scalar[1]-exchange_base, scalar[0]-exchange_base
                verified = scalar_expected
                verified_exchanged = np.stack(scalar[::-1])
            else:
                recovery, removal = exchanged[1]-baseline, exchanged[0]-baseline
                verified, verified_exchanged = expected, exchanged[::-1]
            for name, actual, other in zip(centers, verified, verified_exchanged, strict=True):
                meta[f"{name}_swap_gap"] = assert_gap(actual, other, atol=.015)
            forecasts[key].update({name: native+(values-baseline) for name, values in zip(names[1:], raw[1:], strict=True)})
            forecasts[key].update(pulse_blocked_observed=native+(silent[0]-silent[2]),
                                  pulse_blocked_shifted=native+(silent[1]-silent[2]),
                                  pulse_recovery=native+recovery,
                                  pulse_removal=native+removal)
    if issuance:
        names = ("pulse_empty", *ISSUANCE_ARMS)
        inputs = [arm[name] for arm in issuance.values() for name in names]
        references = [arm["pulse_empty"] for arm in issuance.values() for _ in names]
        fitted = batch_levels(model, inputs, references, receiver).reshape(-1, len(names), HORIZON)
        for key, (baseline, *values) in zip(issuance, fitted, strict=True):
            native = forecasts[key]["native"]
            forecasts[key].update({name: native+curve-baseline for name, curve in zip(ISSUANCE_ARMS, values, strict=True)})
    output = [record for row in rows for record in score_case(
        row, histories[row.start_id], truths[row.start_id], forecasts[row.start_id])]
    return output, list(metadata.values())
