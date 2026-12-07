"""Measure and interchange TiRex-2 input embedding responses at fixed tokens."""

from time import perf_counter
from unittest.mock import patch

import numpy as np
import torch

from phase2_pair2.pilot.tirex2_internal_maps import finite_scale

from .core import (
    AGES,
    FLOOR,
    HORIZON,
    LEADS,
    PATCH,
    PRIMARY_AMPLITUDE,
    SCALED_AMPLITUDES,
    coordinates,
    observe,
)

NORM_FLOOR = 1e-8
EDGE = (0, 1)
INTERIOR = (15, 23)
OTHER_INTERIOR = (11, 19)
SHIFT_SLOTS = 8
PRIMARY = (
    "native",
    "equal_norm",
    "norm_swap",
    "direction_swap",
    "full_swap",
    "residual_swap",
    "mlp_swap",
    "sham",
    "norm_restore",
    "direction_flatten",
    "direction_restore",
)
EXTENDED = ("second_swap", "phase_residual", "phase_mlp", "phase_full")
RAW_TERMS = (
    "full",
    "fixed_token",
    "input_location",
    "input_scale",
    "output_location",
    "output_scale",
    "anchor",
    "residual",
)


def branch_values(embedding, inputs):
    if embedding.use_layer_norm:
        raise ValueError("This decomposition requires the pinned input block without output normalization")
    residual = embedding.residual_layer(inputs)
    nonlinear = embedding.dropout(embedding.output_layer(embedding.act(embedding.hidden_layer(inputs))))
    return residual, nonlinear


def branch_jacobians(embedding, reference):
    """Return analytic [age, slot, feature] derivatives of the two branches."""
    if embedding.use_layer_norm or embedding.training:
        raise ValueError("Expected the pinned input embedding in evaluation mode")
    columns = torch.arange(PATCH - 1, -1, -1)
    residual = embedding.residual_layer.weight[:, columns].T
    hidden = embedding.hidden_layer(reference).detach().requires_grad_()
    slope = torch.autograd.grad(embedding.act(hidden).sum(), hidden)[0]
    nonlinear = torch.einsum(
        "dh,ah,hs->asd",
        embedding.output_layer.weight,
        slope,
        embedding.hidden_layer.weight[:, columns],
    )
    return residual.expand_as(nonlinear).float(), nonlinear.float()


def scale_with(scaler, x, loc, scale, binary):
    valid = ~x.isnan()
    clean = torch.where(valid, x, 0)
    normalized = (clean - loc) / scale
    if scaler.use_arcsinh:
        squashed = normalized.asinh()
        normalized = squashed if binary is None else torch.where(binary, normalized, squashed)
    return torch.where(valid, normalized, torch.full_like(normalized, torch.nan))


def raw_decomposition(model, history, tokens, coords, *, branch=None, pad_context=True):
    """Separate input and output scaler/anchor contributions using one clean graph."""
    net = model.net
    leaf = torch.tensor(history, requires_grad=True)
    prepared = model.prepare([leaf], branch=branch, pad_context=pad_context)
    anchor = prepared[3]["transform_params"][0]["last_values"].clone()
    prepared[3]["transform_params"][0]["last_values"] = anchor
    scaler = net.scaler
    scaled_nodes = []
    output_states = []

    def scale(x):
        normalized, (loc, spread, binary) = finite_scale(scaler, x)
        # Reuse the native arcsinh and presence convention with independent statistics paths.
        fixed = scale_with(scaler, x, loc.detach(), spread.detach(), binary)
        with_location = scale_with(scaler, x, loc, spread.detach(), binary)
        scaled_nodes.extend((normalized, fixed, with_location))
        output_states.extend((loc.clone(), spread.clone()))
        return normalized, (*output_states, binary)

    embedding = net.input_patch_embedding
    with (
        patch.object(scaler, "scale", scale),
        observe(embedding) as z,
        observe(embedding, before=True) as x,
        observe(net.output_patch_embedding) as head,
        observe(net.output_patch_embedding, before=True) as head_input,
    ):
        result = model.predict_prepared(prepared, preserve_grad=True)
    reference = x[0].detach()[0, tokens]
    residual, nonlinear = branch_jacobians(embedding, reference)
    norm, fixed, loc = scaled_nodes
    grad_kwargs = {"retain_graph": True, "allow_unused": True, "materialize_grads": True}

    def vjp(output, upstream):
        return torch.autograd.grad(output, leaf, upstream, **grad_kwargs)[0]

    raw, forecast_grad, scaled_grad, head_grad, normalized_grad = [], [], [], [], []
    for h in LEADS:
        score = result[0, 4, h - 1]
        grad, readout, input_grad, g_norm, go_loc, go_scale, ga, g_head = torch.autograd.grad(
            score,
            (leaf, z[0], x[0], norm, *output_states, anchor, head_input[0]),
            **grad_kwargs,
        )
        direct = vjp(fixed, g_norm)
        input_loc = vjp(loc, g_norm) - direct
        input_scale = vjp(norm, g_norm) - direct - input_loc
        output_loc = vjp(output_states[0], go_loc)
        output_scale = vjp(output_states[1], go_scale)
        inverse_anchor = vjp(anchor, ga)
        reconstruction = direct + input_loc + input_scale + output_loc + output_scale + inverse_anchor
        torch.testing.assert_close(reconstruction, grad, rtol=2e-3, atol=2e-5)
        if not torch.isfinite(grad[leaf.isfinite()]).all():
            raise ValueError(f"Nonfinite raw gradient at lead {h}")
        raw.append(
            torch.stack(
                (
                    grad,
                    direct,
                    input_loc,
                    input_scale,
                    output_loc,
                    output_scale,
                    inverse_anchor,
                    grad - reconstruction,
                )
            ).flip((-1,))
        )
        forecast_grad.append(readout[0, tokens].float())
        scaled_grad.append(input_grad[0, tokens, :PATCH].flip((-1,)).float())
        receiver = int(coords["receiver_token"][h - 1])
        channel = int(coords["output_slot"][h - 1] - 1)
        head_grad.append(g_head[0, receiver].float())
        gn = torch.autograd.grad(head[0][0, receiver, 4 * PATCH + channel], z[0], **grad_kwargs)[0]
        normalized_grad.append(gn[0, tokens].float())

    g = torch.stack(forecast_grad, dim=1)
    slot_derivative = torch.einsum("ahd,asd->ahs", g, residual + nonlinear)
    autograd_derivative = torch.stack(scaled_grad, dim=1)
    torch.testing.assert_close(slot_derivative, autograd_derivative, rtol=2e-3, atol=2e-5)
    return {
        "jacobian_residual": residual.detach().numpy(),
        "jacobian_mlp": nonlinear.detach().numpy(),
        "jacobian_readout": g.detach().numpy(),
        "jacobian_normalized_readout": torch.stack(normalized_grad, dim=1).detach().numpy(),
        "jacobian_head_input": torch.stack(head_grad).detach().numpy(),
        "jacobian_scaled": autograd_derivative.detach().numpy(),
        "raw_term_names": np.asarray(RAW_TERMS),
        "raw_terms": torch.stack(raw, dim=1).detach().numpy(),
        "raw_lag": coords["lag"],
        "diff": np.asarray(prepared[3]["diff_masks"][0][0]),
        "clean_forecast": result[0, 4].detach().numpy(),
        "embedding_reference": reference.numpy(),
    }


def permutation(first, second):
    order = np.arange(PATCH)
    order[list(first)], order[list(second)] = order[list(second)], order[list(first)]
    return order.tolist()


def unit_vectors(vector):
    length = torch.linalg.vector_norm(vector, dim=-1, keepdim=True)
    return vector / length.clamp_min(NORM_FLOOR), length


def embedding_responses(embedding, reference, amplitude):
    """Keep the negative and positive displacement vectors as separate arms."""
    positions = torch.arange(PATCH - 1, -1, -1)
    edits = torch.zeros(2, PATCH, reference.numel(), dtype=reference.dtype)
    edits[0, torch.arange(PATCH), positions] = -amplitude
    edits[1, torch.arange(PATCH), positions] = amplitude
    base_res, base_mlp = branch_values(embedding, reference)
    changed_res, changed_mlp = branch_values(embedding, reference + edits)
    return edits, changed_res - base_res, changed_mlp - base_mlp


def intervention_vectors(residual, nonlinear):
    """All transforms use the same plus/minus response arms and clean token."""
    full = residual + nonlinear
    direction, amount = unit_vectors(full)
    swap = permutation(EDGE, INTERIOR)
    sham = permutation(INTERIOR, OTHER_INTERIOR)
    target = amount.median(dim=1, keepdim=True).values
    equal = direction * target
    restore = equal.clone()
    restore[:, EDGE] = full[:, EDGE]
    flattened = direction.clone()
    mixed, _ = unit_vectors(direction[:, EDGE] + direction[:, INTERIOR])
    flattened[:, EDGE] = mixed
    flattened[:, INTERIOR] = mixed
    recovered = flattened.clone()
    recovered[:, EDGE] = direction[:, EDGE]
    return {
        "native": full,
        "equal_norm": equal,
        "norm_swap": direction * amount[:, swap],
        "direction_swap": direction[:, swap] * amount,
        "full_swap": full[:, swap],
        "residual_swap": residual[:, swap] + nonlinear,
        "mlp_swap": residual + nonlinear[:, swap],
        "sham": full[:, sham],
        "norm_restore": restore,
        "direction_flatten": flattened * amount,
        "direction_restore": recovered * amount,
        "second_swap": full[:, permutation(EDGE, OTHER_INTERIOR)],
        "phase_residual": residual.roll(SHIFT_SLOTS, dims=1) + nonlinear,
        "phase_mlp": residual + nonlinear.roll(SHIFT_SLOTS, dims=1),
        "phase_full": full.roll(SHIFT_SLOTS, dims=1),
    }


def replay_native(model, history, token, edits, receivers, branch):
    """Capture native output channels at both receivers for the clean-slot probe."""
    net = model.net
    with (
        observe(net.output_patch_embedding, before=True) as head_input,
        observe(net.output_patch_embedding) as normalized,
    ):
        forecast = model.scaled_probes(history, token, edits.flatten(0, 1), branch=branch)
    hidden = torch.cat(head_input)[:, receivers].reshape(2, PATCH, len(receivers), -1)
    centered_norm = torch.linalg.vector_norm((hidden[1] - hidden[0]).float() / 2, dim=-1)
    normalized = torch.cat(normalized)[:, receivers].reshape(2, PATCH, len(receivers), -1, PATCH)
    return forecast.reshape(2, PATCH, HORIZON), centered_norm, normalized


def replay_edits(model, history, token, transforms, native_forecast, names, branch):
    """Only materialize distinct activation rows; copy native responses at untouched slots."""
    results = {name: native_forecast.clone() for name in names}
    native = transforms["native"]
    unique_rows = {}
    locations = []
    for name in names:
        if name == "native":
            continue
        vector = transforms[name]
        changed = torch.any((vector - native).abs() > 1e-7, dim=-1)
        for arm, slot in torch.nonzero(changed).tolist():
            row = vector[arm, slot].contiguous()
            key = row.numpy().tobytes()
            index = unique_rows.setdefault(key, (len(unique_rows), row))[0]
            locations.append((name, arm, slot, index))
    if unique_rows:
        edits = torch.stack([row for _, row in unique_rows.values()])
        counterfactual = model.scaled_probes(history, token, edits, at_embedding=True, branch=branch)
        for name, arm, slot, index in locations:
            results[name][arm, slot] = counterfactual[index]
    return torch.stack([results[name] for name in names])


@torch.no_grad()
def verify_replay(model, history, token, edits, native, branch):
    """Verify exact replay and quantify error from rounding an additive replay."""
    flat_ind = [0, INTERIOR[0], PATCH, PATCH + INTERIOR[0]]
    embedding = model.net.input_patch_embedding
    inputs = edits.flatten(0, 1)[flat_ind]
    with observe(embedding) as observed:
        actual = model.scaled_probes(history, token, inputs, branch=branch)
    target = torch.cat(observed)[:, token].clone()
    with observe(embedding) as clean:
        model.scaled_probes(history, token, torch.zeros_like(inputs), branch=branch)
    observed_deltas = target - torch.cat(clean)[:, token]
    approximate_deltas = native.flatten(0, 1)[flat_ind]
    torch.testing.assert_close(observed_deltas, approximate_deltas, rtol=1e-3, atol=2e-6)
    targets = iter(target.split(model.batch_size))

    def replace(_, args, out):
        edited = out.clone()
        edited[:, token] = next(targets)
        return edited

    with embedding.register_forward_hook(replace):
        replay = model.scaled_probes(history, token, torch.zeros_like(inputs), branch=branch)
    torch.testing.assert_close(replay, actual, rtol=0, atol=2e-6)
    additive = model.scaled_probes(
        history,
        token,
        approximate_deltas,
        at_embedding=True,
        branch=branch,
    )
    additive_error = (additive - actual).abs()
    return (replay - actual).abs().max().item(), additive_error[:, :24].max().item(), additive_error.max().item()


def masking_factorial(model, history, token, reference, branch):
    """Independent value-to-fill and presence-to-zero probes at each complete token slot."""
    eye = torch.eye(PATCH).flip((0,))
    fill = (model.net.nan_mask_value - reference[:PATCH]).flip((0,))[:, None]
    value = torch.cat((eye * fill, torch.zeros_like(eye)), dim=1)
    present = torch.cat((torch.zeros_like(eye), -eye), dim=1)
    edits = torch.cat((value, present, value + present))
    return model.scaled_probes(history, token, edits, branch=branch).reshape(3, PATCH, HORIZON).numpy()


@torch.no_grad()
def column_dose(model, history, branch, *, count=2):
    """Paired natural-input projection weight edits at edge and sham columns.

    weight_forecast axes are [edit, dose, probe, lead]. Probe 0 is clean, then
    32 cooling rows and 32 warming rows in newest-first slot order, each 0.25 °C.
    weight_clean_token_drift axes are [edit, dose, source token].
    """
    net = model.net
    layer = net.input_patch_embedding.residual_layer
    weights = layer.weight[:, :PATCH].T.flip(0).float()
    directions, lengths = unit_vectors(weights)
    target = lengths.median()
    edge_change = ((target - lengths[list(EDGE)]) * directions[list(EDGE)]).T.contiguous()
    sham_direction = directions[list(INTERIOR)].T.contiguous()
    # Sham distributes the same Frobenius-dose across two interior columns.
    sham_change = sham_direction * edge_change.norm(dim=0)
    reference = model.embedding_inputs(model.prepare([history], branch=branch))[0]
    reference_tokens = net.input_patch_embedding(reference)
    probe_slots = np.arange(PATCH)
    rows = np.broadcast_to(history, (2 * PATCH + 1, len(history))).copy()
    rows[1 + probe_slots, -1 - PATCH - probe_slots] -= 0.25
    rows[1 + PATCH + probe_slots, -1 - PATCH - probe_slots] += 0.25
    forecasts, drift = [], []
    doses = np.linspace(0.0, 0.5, count + 1)
    for columns, change in ((EDGE, edge_change), (INTERIOR, sham_change)):
        columns = [PATCH - 1 - index for index in columns]
        group, token_drift = [], []
        for dose in doses:

            def edit(_, args, out, *, columns=columns, change=change, dose=dose):
                return out + (args[0][..., columns].float() @ (change * dose).T).to(out)

            with layer.register_forward_hook(edit):
                output = []
                for chunk in np.array_split(rows, 1 + len(rows) // model.batch_size):
                    values, _ = model.predict(list(chunk), branch=branch)
                    output.append(values[:, 4].float())
                group.append(torch.cat(output))
                token_drift.append(
                    torch.linalg.vector_norm(net.input_patch_embedding(reference) - reference_tokens, dim=-1)
                )
        forecasts.append(torch.stack(group))
        drift.append(torch.stack(token_drift))
    return {
        "weight_edit_names": np.array(["edge", "sham"]),
        "weight_doses": doses,
        "weight_forecast": torch.stack(forecasts).numpy(),
        "weight_clean_token_drift": torch.stack(drift).numpy(),
    }


def run_case(model, history, metadata, *, pilot_archive=None):
    """Save embedding/readout Jacobians and signed finite counterfactuals.

    forecast axes are [scaled amplitude, intervention, patch age, sign arm,
    slot, lead]. The two arms are cooling then warming. The full and detail
    profiles run the primary grid at 0.125 and repeat native and norm-equalized
    probes at neighboring amplitudes. Detail limits finite probes to age one.
    """
    start = perf_counter()
    profile = metadata.get("profile", "screen")
    if profile not in {"screen", "confirm", "full", "detail", "core", "gradient"}:
        raise ValueError(f"Unknown embedding profile {profile}")
    history = np.asarray(history, dtype=np.float32)
    coords = coordinates(model.net, len(history))
    tokens = coords["receiver_token"][0] - np.asarray(AGES)
    result = raw_decomposition(model, history, tokens, coords)
    derivative_seconds = perf_counter() - start
    branch = bool(result["diff"])
    reference = torch.from_numpy(result.pop("embedding_reference"))
    valid = reference[:, PATCH:].bool().all(-1).numpy()
    interventions = ("native",) if profile in {"screen", "gradient"} else PRIMARY
    detailed = profile in {"full", "detail"}
    if detailed:
        interventions = PRIMARY + EXTENDED
    amplitudes = SCALED_AMPLITUDES if detailed else (PRIMARY_AMPLITUDE,)
    forecast = np.full((len(amplitudes), len(interventions), len(AGES), 2, PATCH, HORIZON), np.nan, np.float32)
    receivers = np.unique(coords["receiver_token"])
    normalized = np.full((len(AGES), 2, PATCH, len(receivers), model.net.num_quantiles, PATCH), np.nan, np.float32)
    pre_head = np.full((len(AGES), PATCH, len(receivers)), np.nan, np.float32)
    replay_error = np.full(len(AGES), np.nan, np.float32)
    additive_error = np.full((len(AGES), 2), np.nan, np.float32)
    vanishing = np.full((len(amplitudes), len(AGES), 2, PATCH), False, dtype=bool)

    with torch.no_grad():
        for ai, amplitude in enumerate(amplitudes):
            for pi, token in enumerate(tokens):
                if not valid[pi] or profile == "gradient" or (profile in {"screen", "core", "detail"} and pi > 0):
                    continue
                edits, residual, nonlinear = embedding_responses(
                    model.net.input_patch_embedding, reference[pi], amplitude
                )
                transforms = intervention_vectors(residual, nonlinear)
                _, amount = unit_vectors(transforms["native"])
                vanishing[ai, pi] = amount.squeeze(-1).numpy() <= NORM_FLOOR
                # Save the normalized patch before output rescaling/sorting/integration.
                if amplitude == PRIMARY_AMPLITUDE:
                    native, hidden, pre = replay_native(model, history, token, edits, receivers, branch)
                    pre_head[pi], normalized[pi] = hidden.numpy(), pre.numpy()
                    exact, at_24h, at_64h = verify_replay(model, history, token, edits, transforms["native"], branch)
                    replay_error[pi] = exact
                    additive_error[pi] = at_24h, at_64h
                    names = interventions
                else:
                    native = model.scaled_probes(history, token, edits.flatten(0, 1), branch=branch)
                    native = native.reshape(2, PATCH, HORIZON)
                    names = ("native", "equal_norm")
                values = replay_edits(model, history, token, transforms, native, names, branch)
                forecast[ai, [interventions.index(name) for name in names], pi] = values.numpy()

        if detailed and valid[0]:
            result["mask_factorial_names"] = np.asarray(["fill", "presence", "joint"])
            result["mask_factorial_forecast"] = masking_factorial(model, history, tokens[0], reference[0], branch)
            result.update(column_dose(model, history, branch))
    result.update(
        {
            "ages": np.asarray(AGES),
            "leads": coords["lead"],
            "jacobian_leads": np.asarray(LEADS),
            "slots": np.arange(1, PATCH + 1),
            "source_tokens": tokens,
            "receiver_tokens": coords["receiver_token"],
            "output_slots": coords["output_slot"],
            "valid_patch": valid,
            "interventions": np.asarray(interventions),
            "amplitudes": np.asarray(amplitudes),
            "forecast": forecast,
            "replay_max_abs_c": replay_error,
            "additive_replay_max_abs_c": additive_error,
            "additive_replay_lead_windows": np.asarray([24, 64]),
            "vanishing_norm": vanishing,
            "native_pre_head_norm": pre_head,
            "native_normalized_forecast": normalized,
            "permutation": np.asarray(permutation(EDGE, INTERIOR)) + 1,
            "phase_shift_slots": np.asarray(SHIFT_SLOTS),
            "derivative_seconds": np.asarray(derivative_seconds),
            "seconds": np.asarray(perf_counter() - start),
        }
    )
    return result


def figure2(records, calibration_records=None):
    from .embedding_figures import figure2 as draw

    return draw(records, calibration_records=calibration_records)


def figure3(records):
    from .embedding_figures import figure3 as draw

    return draw(records)


def detail_controls(records):
    """Return descriptive calibration, branch-phase, mask and weight summaries."""
    rows = []

    def summarize(response, edge=EDGE):
        profile = np.abs(response[:, :24]).mean(axis=1)
        mean = float(profile.mean())
        excess = float(profile[list(edge)].mean() - mean)
        return {
            "mean_abs_c": mean,
            "excess_c": excess,
            "ratio": 1 + excess / mean if mean >= FLOOR else np.nan,
            "edge_first_slot": int(edge[0] + 1),
            "peak_slot": int(profile.argmax() + 1),
        }

    def centered(arms):
        return (arms[1] - arms[0]) / 2

    for metadata, archive in records:
        if "weight_forecast" not in archive:
            continue
        case = {key: metadata.get(key) for key in ("case_id", "block", "cohort", "split", "profile")}
        names = archive["interventions"].astype(str).tolist()
        primary = np.flatnonzero(np.isclose(archive["amplitudes"], PRIMARY_AMPLITUDE))[0]
        native = centered(archive["forecast"][primary, names.index("native"), 0])
        shift = int(archive["phase_shift_slots"])
        shifted_reference = np.roll(native, shift, axis=0)
        jacobian = archive["jacobian_scaled"][0].T
        for ai, amplitude in enumerate(archive["amplitudes"]):
            for name in ("native", "equal_norm"):
                result = centered(archive["forecast"][ai, names.index(name), 0])
                slope_error = result[:, archive["jacobian_leads"] - 1] / amplitude - jacobian
                rows.append(
                    {
                        **case,
                        "control": "amplitude",
                        "method": name,
                        "scaled_amplitude": amplitude,
                        **summarize(result),
                        "mean_absolute_slope_error": float(np.abs(slope_error).mean()) if name == "native" else np.nan,
                    }
                )
        for name in ("phase_residual", "phase_mlp", "phase_full"):
            result = centered(archive["forecast"][primary, names.index(name), 0])
            rows.append(
                {
                    **case,
                    "control": "phase",
                    "method": name,
                    "scaled_amplitude": PRIMARY_AMPLITUDE,
                    **summarize(result, edge=tuple((slot + shift) % PATCH for slot in EDGE)),
                    "shift_slots": shift,
                    "shift_similarity": float(np.corrcoef(result.flat, shifted_reference.flat)[0, 1]),
                    "shift_max_abs_error_c": float(np.max(np.abs(result - shifted_reference))),
                }
            )
        clean = archive["clean_forecast"]
        for name, result in zip(archive["mask_factorial_names"], archive["mask_factorial_forecast"]):
            rows.append({**case, "control": "mask", "method": name.item(), **summarize(result - clean)})
        joint = archive["mask_factorial_forecast"][2] - archive["mask_factorial_forecast"][:2].sum(axis=0) + clean
        rows.append({**case, "control": "mask", "method": "interaction", **summarize(joint)})
        for group, name in enumerate(archive["weight_edit_names"]):
            unedited = archive["weight_forecast"][group, 0, 0]
            for index, dose in enumerate(archive["weight_doses"]):
                result = archive["weight_forecast"][group, index]
                response = (result[1 + PATCH :] - result[1 : 1 + PATCH]) / 2
                rows.append(
                    {
                        **case,
                        "control": "weight",
                        "method": name.item(),
                        "dose": dose,
                        **summarize(response),
                        "clean_forecast_max_abs_c": float(np.abs(result[0] - unedited).max()),
                        "clean_token_max_norm": float(archive["weight_clean_token_drift"][group, index].max()),
                    }
                )
    return rows
