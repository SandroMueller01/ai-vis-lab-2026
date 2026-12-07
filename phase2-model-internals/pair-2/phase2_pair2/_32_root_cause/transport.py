"""Finite slot transport, native recurrent decomposition, and paired replay."""

from contextlib import ExitStack, contextmanager
from importlib import import_module
from time import perf_counter
from unittest.mock import patch

import numpy as np
import torch

from phase2_pair2.pilot.tirex2_internal_maps import (
    gate_saliency,
    memory_flow,
    temporal_coefficients,
    trace_mlstm,
    trace_slstm,
)

from .core import AGES, HORIZON, LEADS, PATCH, PRIMARY_AMPLITUDE, coordinates, observe

DETAIL_SLOTS = (1, 2, 16, 24)
DETAIL_LEADS = (6, 24, 33)
HEAD_MODES = ("native", "remove", "restore", "sham_remove", "sham_restore", "joint_remove", "joint_restore")
SECOND_MODES = ("second_remove", "second_restore", "second_sham_remove", "second_sham_restore")


def _head_interface(mixer):
    if mixer.cell_type == "mlstm":
        return mixer.fwd_cell.multihead_norm
    return mixer.fwd_cell.group_norm


def _interfaces(net):
    stages = {"embedding": (net.input_patch_embedding, False)}
    heads = {}
    for layer, block in enumerate(net.stack):
        mixer = block.time_mixer
        stages[f"{layer}/mixer_in"] = (mixer, True)
        stages[f"{layer}/temporal"] = (mixer.fwd_cell, False)
        stages[f"{layer}/ffn"] = (mixer.ffn, False)
        stages[f"{layer}/residual"] = (mixer, False)
        heads[layer] = (_head_interface(mixer), True)
    stages["stack_norm"] = (net.stack_out_norm, False)
    stages["output_patch"] = (net.output_patch_embedding, False)
    return stages, heads


@contextmanager
def _capture(interfaces):
    with ExitStack() as stack:
        yield {key: stack.enter_context(observe(module, before=before)) for key, (module, before) in interfaces.items()}


def _values(captures):
    if any(len(values) != 1 for values in captures.values()):
        raise RuntimeError("The transport trace expects one univariate forward call per interface")
    return {key: values[0] for key, values in captures.items()}


@contextmanager
def _slot_probe(model, token, slots, signed_amplitudes):
    def edit(_, args):
        tensor = args[0].clone()
        rows = torch.arange(len(slots), device=tensor.device)
        tensor[rows, token, PATCH - slots] += signed_amplitudes.to(tensor)
        return (tensor,)

    with model.net.input_patch_embedding.register_forward_pre_hook(edit):
        yield


def _slot_grid(slots):
    slots = torch.tensor(slots, dtype=torch.long)
    # Adjacent minus/plus rows keep a pair inside the activation batch.
    return slots.repeat_interleave(2), torch.tensor([-1.0, 1.0]).repeat(len(slots)) * PRIMARY_AMPLITUDE


def _gradient_trace(model, history, stages, heads, leads, slstm_detail=None):
    embedding = model.net.input_patch_embedding

    def as_leaf(_, args, tokens):
        return tokens.detach().requires_grad_()

    with ExitStack() as stack:
        stack.enter_context(embedding.register_forward_hook(as_leaf))
        trace = stack.enter_context(_capture(stages | heads))
        slstm_calls = None
        if slstm_detail is not None:
            slstm_calls = stack.enter_context(trace_slstm(slstm_detail))
        forecast, branch = model.predict([history], preserve_grad=True)
    values = _values(trace)
    grads = {key: [] for key in values}
    gates = []
    for lead in leads:
        score = forecast[0, 4, lead - 1]
        result = torch.autograd.grad(score, list(values.values()), allow_unused=True, retain_graph=True)
        for (key, value), gradient in zip(values.items(), result, strict=True):
            grads[key].append((torch.zeros_like(value) if gradient is None else gradient.detach()).float()[0])
        if slstm_calls is not None and lead in DETAIL_LEADS:
            gates.append(gate_saliency(score, slstm_calls[0]))
    return (
        {key: value.detach().float()[0] for key, value in values.items()},
        {key: torch.stack(gradient) for key, gradient in grads.items()},
        forecast.detach().float()[0, 4],
        bool(branch[0]),
        torch.stack(gates) if gates else None,
    )


@torch.no_grad()
def _profile(model, history, tokens, stages, heads, gradients, keep_layers):
    slot, amp = _slot_grid(range(1, PATCH + 1))
    # Keep only compact signed projections and norms from each batch.
    values = {
        name: []
        for name in (
            "forecast",
            "stage_norm",
            "stage_projection",
            "head_projection",
            "head_norm",
        )
    }
    rows_per_batch = min(16, 2 * max(1, model.batch_size // 2))
    names = list(stages)
    paired = {layer: [] for layer in keep_layers}
    for token in tokens:
        batches = {key: [] for key in values}
        paired_batches = {layer: [] for layer in keep_layers}
        for start in range(0, len(slot), rows_per_batch):
            end = start + rows_per_batch
            with _capture(stages | heads) as trace, _slot_probe(model, token, slot[start:end], amp[start:end]):
                forecast, _ = model.predict([history] * len(slot[start:end]))
            acts = _values(trace)
            difference = {key: (value[1::2].float() - value[::2].float()) / 2 for key, value in acts.items()}
            for layer in keep_layers:
                paired_batches[layer].append(acts[layer].float())
            batches["forecast"].append(forecast[:, 4].reshape(-1, 2, HORIZON))
            batches["stage_norm"].append(torch.stack([difference[key].norm(dim=-1) for key in names], dim=1))
            batches["stage_projection"].append(
                torch.stack([torch.einsum("stc,ltc->slt", difference[key], gradients[key]) for key in names], dim=1)
            )
            batches["head_projection"].append(
                torch.stack([torch.einsum("sthd,lthd->shl", difference[key], gradients[key]) for key in heads], dim=1)
            )
            batches["head_norm"].append(
                torch.stack([difference[key].square().sum(dim=(1, 3)).sqrt() for key in heads], dim=1)
            )
        for key, batch_values in batches.items():
            values[key].append(torch.cat(batch_values))
        for layer in keep_layers:
            paired[layer].append(torch.cat(paired_batches[layer]))
    return {key: torch.stack(array).numpy() for key, array in values.items()}, paired


def select_paths(records, max_paths=2):
    """Freeze discovery head ranking, the edge-interior contrast and same-layer shams.

    All scores are weather-block balanced. Each candidate is projected into the
    final forecast before taking the absolute response of a slot.
    """
    blocks = {}
    for metadata, archive in records:
        if metadata.get("split") != "discovery":
            continue
        complete = archive["transport_complete"].astype(bool)
        if not complete.any():
            continue
        profiles = archive["head_projection"][complete]
        order = np.asarray(archive["transport_lead"])
        primary = profiles[..., order <= 24]
        primary = np.abs(primary).mean(axis=-1)
        edge = primary[:, :2].mean(axis=(0, 1)) - primary[:, 2:].mean(axis=(0, 1))
        norms = archive["head_norm"][complete].mean(axis=(0, 1))
        blocks.setdefault(metadata["block"], []).append((edge, norms))
    if not blocks:
        raise ValueError("Head selection requires discovery transport archives")
    contrast, norms = np.mean([np.mean(rows, axis=0) for rows in blocks.values()], axis=0)
    paths = []
    for order in np.argsort(-contrast.ravel(), kind="stable")[:max_paths]:
        layer, head = (int(value) for value in np.unravel_index(order, contrast.shape))
        alternatives = np.asarray([h for h in range(contrast.shape[1]) if h != head])
        match = alternatives[np.argmin(np.abs(norms[layer, alternatives] - norms[layer, head]))]
        paths.append(
            {
                "layer": layer,
                "head": head,
                "sham_head": int(match),
                "projected_edge_minus_interior_c": float(contrast[layer, head]),
            }
        )
    return {
        "discovery_blocks": len(blocks),
        "paths": paths,
        "score": "block-balanced mean of absolute forecast projections at slots 1–2 minus slots 3–32",
    }


def _selected_paths(metadata):
    paths = metadata.get("transport_paths", [])
    if isinstance(paths, dict):
        paths = paths["paths"]
    selected = []
    for value in paths:
        if isinstance(value, dict):
            selected.append((value["layer"], value["head"], value["sham_head"]))
        else:
            layer, head = value
            selected.append((layer, head, (head + 1) % 4))
    return selected


@contextmanager
def _head_edit(module, update):
    def edit(_, args):
        out = args[0].clone()
        for head, (value, replace) in update.items():
            if replace:
                out[:, :, head] = value.to(out)
            else:
                out[:, :, head] += value.to(out)
        return (out,)

    with module.register_forward_pre_hook(edit):
        yield


@torch.no_grad()
def _replay(model, history, tokens, paths, clean, heads, profile, paired, *, separate_second=False):
    slots, amp = _slot_grid(range(1, PATCH + 1))
    batch_size = min(16, model.batch_size)
    results = [profile["forecast"]]
    norm_errors = []
    modes = HEAD_MODES if len(paths) > 1 else HEAD_MODES[:-2]
    if separate_second and len(paths) > 1:
        modes += SECOND_MODES
    for mode in modes[1:]:
        replay = []
        errors = []
        is_remove = mode.endswith("remove")
        is_sham = "sham" in mode
        if mode.startswith("second"):
            giving = paths[1:2]
        elif mode.startswith("joint"):
            giving = paths
        else:
            giving = paths[:1]
        for age, token in enumerate(tokens):
            batches = []
            for start in range(0, len(slots), batch_size):
                end = start + batch_size
                count = len(slots[start:end])
                edits = {}
                for layer, head, sham in giving:
                    observed = paired[layer][age][start:end]
                    baseline = clean[layer][None, :, head]
                    perturbed = observed[:, :, head]
                    if is_sham:
                        source = observed[:, :, sham] - clean[layer][None, :, sham]
                        desired = (perturbed - baseline).norm(dim=(1, 2))
                        actual = source.norm(dim=(1, 2))
                        scale = torch.where(actual > 1e-8, desired / actual.clamp_min(1e-8), 0.0)
                        matched = source * scale[:, None, None]
                        errors.append((desired - matched.norm(dim=(1, 2))).abs())
                        edits.setdefault(layer, {})[sham] = (-matched if is_remove else matched, False)
                    else:
                        value = baseline if is_remove else perturbed
                        edits.setdefault(layer, {})[head] = (value, True)
                with ExitStack() as stack:
                    if is_remove:
                        stack.enter_context(_slot_probe(model, token, slots[start:end], amp[start:end]))
                    for layer, updates in edits.items():
                        stack.enter_context(_head_edit(heads[layer][0], updates))
                    output, _ = model.predict([history] * count)
                batches.append(output[:, 4])
            replay.append(torch.cat(batches).reshape(PATCH, 2, HORIZON))
        results.append(torch.stack(replay).numpy())
        if errors:
            norm_errors.extend(errors)
    return {
        "replay_modes": np.asarray(modes),
        "replay_forecast": np.stack(results),
        "replay_head_path": np.asarray(paths, dtype=int),
        "sham_norm_max_abs_error": max([float(error.max()) for error in norm_errors], default=0.0),
    }


def _slstm_arrays(calls):
    states = {}
    for name in ("i", "f", "z", "o", "c", "n", "m", "y"):
        states[name] = torch.stack([step[name].detach() for step in calls], dim=1).float()
    previous = torch.nn.functional.pad(states["c"][:, :-1], (0, 0, 0, 0, 1, 0))
    states["iz"] = states["i"] * states["z"]
    states["retained"] = states["f"] * previous
    return states


def _s_write_maps(states, clean_gradient, source_tokens):
    terms = []
    for source in source_tokens:
        source_write = states["iz"][:, source : source + 1]
        shape = source_write.shape
        start = torch.ones(shape, dtype=source_write.dtype, device=source_write.device)
        retention = torch.cat((start, states["f"][:, source + 1 :].cumprod(dim=1)), dim=1)
        contribution = source_write * retention * states["o"][:, source:] / states["n"][:, source:]
        projected = torch.einsum("vthd,lthd->vlht", contribution, clean_gradient[:, source:])
        terms.append(torch.nn.functional.pad(projected, (source, 0)))
    return torch.stack(terms, dim=-1)


def _m_delta_maps(calls, clean_gradient, receiver_count):
    coefficients = temporal_coefficients(calls)
    values = calls["v"].float()
    hidden = calls["h"].float()
    # Validate all receivers used by the requested forecast. The remaining
    # placeholders can accumulate large values without reaching any score here.
    coefficients = coefficients[..., :receiver_count, :receiver_count]
    values = values[..., :receiver_count, :]
    hidden = hidden[..., :receiver_count, :]
    clean_gradient = clean_gradient[:, :receiver_count]
    torch.testing.assert_close(coefficients @ values, hidden, atol=3e-3, rtol=3e-3)
    a, v = coefficients[:1], values[:1]
    da, dv = coefficients[1:] - a, values[1:] - v
    clean_gradient = clean_gradient.transpose(1, 2)

    def project(route, value):
        # Gradient coordinates are [lead, head, receiver, channel].
        directional = torch.einsum("vhsd,lhtd->vlhts", value, clean_gradient)
        return directional * route[:, None]

    products = [a @ dv, da @ v, da @ dv]
    torch.testing.assert_close(sum(products), coefficients[1:] @ values[1:] - a @ v, atol=1e-5, rtol=1e-3)
    projected = torch.stack((project(a, dv), project(da, v), project(da, dv)))
    return projected, coefficients, ((coefficients @ values - hidden).abs().max())


@torch.no_grad()
def _details(model, history, selected, source, source_tokens, gradients):
    layers = model.net.stack
    m_layer = next((layer for layer, _, _ in selected if layers[layer].time_mixer.cell_type == "mlstm"), 0)
    s_layer = next((layer for layer, _, _ in selected if layers[layer].time_mixer.cell_type == "slstm"), 1)
    m_cell = layers[m_layer].time_mixer.fwd_cell
    s_cell = layers[s_layer].time_mixer.fwd_cell
    lead_rows = [LEADS.index(lead) for lead in DETAIL_LEADS]
    slots, amp = _slot_grid(DETAIL_SLOTS)
    slots = torch.cat((torch.tensor([1]), slots))
    amp = torch.cat((torch.zeros(1), amp))
    with (
        trace_slstm(s_cell) as slstm,
        trace_mlstm(m_cell) as mlstm,
        _slot_probe(model, source, slots, amp),
    ):
        model.predict([history] * len(slots))
    states = _slstm_arrays(slstm[0])
    _, reconstructed = memory_flow(slstm[0])
    torch.testing.assert_close(reconstructed, states["y"][0], atol=3e-4, rtol=3e-4)
    signed_writes = _s_write_maps(states, gradients[s_layer][lead_rows], source_tokens)
    joined = torch.stack([value.mean(dim=-1) for value in states.values()], dim=1)
    receiver_count = int(coordinates(model.net, len(history))["receiver_token"][-1]) + 1
    m_maps, routing, m_error = _m_delta_maps(mlstm[0], gradients[m_layer][lead_rows], receiver_count)
    return {
        "detail_slot": np.asarray(DETAIL_SLOTS),
        "detail_lead": np.asarray(DETAIL_LEADS),
        "detail_layer": np.asarray([m_layer, s_layer]),
        "detail_source_token": np.asarray(source_tokens),
        "detail_probe_source_token": source,
        "slstm_state_name": np.asarray(list(states)),
        "slstm_state_clean": joined[0].numpy(),
        "slstm_state_delta": (joined[1:] - joined[0]).numpy(),
        "slstm_write_clean": signed_writes[0].numpy(),
        "slstm_write_delta": (signed_writes[1:] - signed_writes[0]).numpy(),
        "slstm_reconstruction_max_abs_error": (reconstructed - states["y"][0]).abs().max().item(),
        "mlstm_term_names": np.asarray(["value", "routing", "interaction"]),
        "mlstm_projected_delta": m_maps.numpy(),
        "mlstm_routing_clean": routing[0].numpy(),
        "mlstm_routing_delta": (routing[1:] - routing[0]).numpy(),
        "mlstm_reconstruction_max_abs_error": m_error.item(),
    }, (s_layer, s_cell, states, slots, amp)


@torch.no_grad()
def _state_replay(model, history, source, details, selected):
    s_layer, cell, states, slots, amp = details
    heads = [head for layer, head, _ in selected if layer == s_layer]
    if not heads:
        return {}
    head = heads[0]
    kernel = import_module("tirex2.model.component.kernel.slstm_torch")
    original_pointwise = kernel.slstm_torch_pointwise
    original_recurrence = cell.recurrence
    forecasts = []
    for mode in ("remove", "restore"):
        use_perturbed = mode == "remove"
        target = slice(0, 1) if use_perturbed else slice(1, None)

        def recurrence(*args, donor=target, **kwargs):
            token = 0

            def pointwise(wx, ry, bias, previous):
                nonlocal token
                states_out = original_pointwise(wx, ry, bias, previous)
                if token == source:
                    for state_name, live in zip(("y", "c", "n", "m"), states_out, strict=True):
                        live[:, head] = states[state_name][donor, source, head]
                token += 1
                return states_out

            with patch.object(kernel, "slstm_torch_pointwise", pointwise):
                return original_recurrence(*args, **kwargs)

        with ExitStack() as stack:
            stack.enter_context(patch.object(cell, "recurrence", recurrence))
            if use_perturbed:
                stack.enter_context(_slot_probe(model, source, slots[1:], amp[1:]))
            output, _ = model.predict([history] * (len(slots) - 1))
        forecasts.append(output[:, 4].reshape(len(DETAIL_SLOTS), 2, HORIZON).numpy())
    return {
        "state_replay_q50": np.stack(forecasts),
        "state_replay_names": np.asarray(["remove", "restore"]),
        "state_replay_layer_head": np.asarray([s_layer, head]),
    }


def run_case(model, history, metadata, *, pilot_archive=None):
    """Return one context's signed transport arrays.

    Stage projections use [age, slot, stage, lead, receiver]. Head projections
    use [age, slot, layer, head, lead]. The recurrence maps retain explicit
    receiver and source axes. The detailed finite probe dimension interleaves
    minus and plus for each entry of detail_slot.
    """
    del pilot_archive
    table = coordinates(model.net, len(history))
    ages = tuple(metadata.get("transport_ages", (1,)))
    if any(age not in AGES for age in ages):
        raise ValueError(f"Transport ages must come from {AGES}")
    tokens = int(table["receiver_token"][0]) - np.asarray(ages)
    if any((table["patch_age"] == age).sum() < PATCH for age in ages):
        raise ValueError("Transport requires a full older input patch")
    stages, heads = _interfaces(model.net)
    paths = _selected_paths(metadata)
    detailed = bool(metadata.get("transport_detail", metadata.get("split") == "smoke"))
    slstm_layer = next(
        (layer for layer, _, _ in paths if model.net.stack[layer].time_mixer.cell_type == "slstm"),
        1,
    )
    started = perf_counter()
    with torch.enable_grad():
        clean, gradients, forecast, branch, saliency = _gradient_trace(
            model,
            history,
            stages,
            heads,
            LEADS,
            model.net.stack[slstm_layer].time_mixer.fwd_cell if detailed else None,
        )
    gradient_done = perf_counter()
    profile, paired = _profile(model, history, tokens, stages, heads, gradients, {layer for layer, _, _ in paths})
    profiling_done = perf_counter()
    with torch.no_grad():
        presence = model.embedding_inputs(model.prepare([history]))[0, tokens, PATCH:].bool()
    arrays = {
        **profile,
        "transport_age": np.asarray(ages),
        "transport_source_token": tokens,
        "transport_receiver_token": table["receiver_token"],
        "transport_output_slot": table["output_slot"],
        "transport_lead": np.asarray(LEADS),
        "transport_slot": np.arange(1, PATCH + 1),
        "transport_stage_name": np.asarray(list(stages)),
        "transport_layer_type": np.asarray([block.time_mixer.cell_type for block in model.net.stack]),
        "transport_amplitude": PRIMARY_AMPLITUDE,
        "clean_q50": forecast.numpy(),
        "realized_diff": branch,
        "transport_complete": presence.all(dim=-1).numpy(),
        "transport_slot_present": presence.flip(-1).numpy(),
    }
    if paths:
        arrays.update(
            _replay(
                model,
                history,
                tokens,
                paths,
                clean,
                heads,
                profile,
                paired,
                separate_second=bool(metadata.get("transport_state_replay")),
            )
        )
    replay_done = perf_counter()
    if detailed:
        write_tokens = int(table["receiver_token"][0]) - np.asarray(AGES)
        details, state_material = _details(model, history, paths, tokens[0], write_tokens, gradients)
        arrays.update(details, slstm_gate_saliency=saliency.numpy())
        if metadata.get("transport_state_replay"):
            arrays.update(_state_replay(model, history, tokens[0], state_material, paths))
    arrays["transport_timing_names"] = np.asarray(["lead_gradients", "finite_layer_trace", "head_replay", "detail"])
    arrays["transport_timing_seconds"] = np.diff([started, gradient_done, profiling_done, replay_done, perf_counter()])
    return arrays
