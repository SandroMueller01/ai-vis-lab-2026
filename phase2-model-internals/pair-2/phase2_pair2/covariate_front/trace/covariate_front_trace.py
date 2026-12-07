"""Native eager TiRex-2 traces and paired interventions for cold-front covariates."""

from contextlib import ExitStack, contextmanager
from time import perf_counter
from unittest.mock import patch

import numpy as np
import torch

from phase2_pair2._32_root_cause.core import coordinates, observe
from phase2_pair2._32_root_cause.saliency import scaled_with_fixed_state
from phase2_pair2.pilot.tirex2_internal_maps import (
    differentiable_forecast,
    finite_scale,
    gate_saliency,
    memory_flow,
    temporal_coefficients,
    trace_mlstm,
    trace_slstm,
)

HORIZON = 24
PATCH = 32
Q50 = 4
FAMILIES = ("pressure", "upstream", "past_warning", "future_warning")
STAGES = ("embedding", "temporal", "reverse", "cross_variate", "target_recurrence", "pre_head", "raw_patch")
CUTS = ("embedding", "temporal", "reverse", "cross_variate", "target_recurrence", "pre_head")


def array(tensor):
    return tensor.detach().float().cpu().numpy()


def cooling(values):
    """Mean of leads +1–+6 minus mean of leads +7–+13."""
    return values[..., :6].mean(-1) - values[..., 6:13].mean(-1)


def aten_contributions(module, normalized, group, targets, output):
    """Value contribution by token, head, query row and key row after WO."""
    def projected(linear):
        return linear(normalized).unflatten(-1, (module.n_heads, module.kv_proj_dim)).transpose(1, 2)

    q, k, v = (projected(layer) for layer in (module.WQ, module.WK, module.WV))
    if module.use_qk_norm:
        q = torch.nn.functional.rms_norm(q, (module.kv_proj_dim,))
        k = torch.nn.functional.rms_norm(k, (module.kv_proj_dim,))
    same_group = group[:, None] == group[None, :]
    allowed = same_group & (targets[:, None] | ~targets[None, :])
    weight = ((q @ k.transpose(-1, -2)) * module.scale).masked_fill(~allowed, -torch.inf).softmax(-1)
    wo = module.WO.weight.reshape(-1, module.n_heads, module.kv_proj_dim)
    # [token, head, query variate, key variate, output dim]
    contrib = torch.einsum("thqk,thkd,ohd->thqko", weight, v, wo)
    reconstructed = contrib.sum(dim=(1, 3))
    if module.WO.bias is not None:
        reconstructed = reconstructed + module.WO.bias
    torch.testing.assert_close(reconstructed, output, atol=1e-4, rtol=2e-4)
    return allowed, weight, contrib


def routing(net, series):
    _, batch, _, kwargs = net._prepare_input([series], HORIZON, net.tta_diff, pad_context=True)
    raw = batch["x"]
    target = batch["target_mask"]
    known = (~raw[:, -net.future_len:].isnan().all(-1)) & ~target
    return raw, batch["group_vector"], target, known, bool(kwargs["diff_masks"][0][0])


def prepare_levels(net, series):
    return net._prepare_input([series], HORIZON, net.tta_diff, pad_context=True)


def forward_levels(net, series, *, fixed_state=None):
    """Use the native entry point while retaining branch and group metadata."""
    length, batch, args, kwargs = prepare_levels(net, series)
    scaler = net.scaler

    def scale(x):
        if fixed_state is None:
            return finite_scale(scaler, x)
        return scaled_with_fixed_state(scaler, x, fixed_state)

    with patch.object(scaler, "scale", scale):
        raw = net(batch)[..., :-PATCH][..., -net.future_len:][..., :length]
    forecast = net._prepare_output([series], raw, length, *args, preserve_grad=True, **kwargs)[0][0]
    return forecast, bool(kwargs["diff_masks"][0][0])


@contextmanager
def stages(net, *, recurrent=False, attention=False):
    """Observe at native resolution. Recurrent trace is isolated to the current process."""
    captured = {}
    aten = {}
    recurrent_calls = {}
    with ExitStack() as stack:
        def watch(name, module, before=False):
            if before:
                captured[name] = stack.enter_context(observe(module, before=True))
            else:
                values = captured.setdefault(name, [])

                def record(_, args, out):
                    values.append(out)
                    # BiXLSTM recombines directional outputs in place.
                    return out.clone()

                stack.enter_context(module.register_forward_hook(record))

        watch("scaled", net.input_patch_embedding, before=True)
        watch("embedding", net.input_patch_embedding)
        watch("pre_head", net.stack_out_norm)
        watch("raw_patch", net.output_patch_embedding)
        for layer, block in enumerate(net.stack):
            for name, module in (
                ("temporal", block.time_mixer.fwd_cell),
                ("cross_variate", block.variate_mixer.attn),
                ("variate_output", block.variate_mixer),
            ):
                watch(f"{name}_{layer}", module)
            if block.time_mixer.rev_cell is not block.time_mixer.fwd_cell:
                watch(f"reverse_{layer}", block.time_mixer.rev_cell)
            if attention:
                aten[layer] = []

                def record(module, args, kwargs, output, layer=layer):
                    with torch.no_grad():
                        aten[layer].append(aten_contributions(
                            module, args[0], kwargs["group_vector"], kwargs["target_mask"], output
                        ))

                stack.enter_context(block.variate_mixer.attn.register_forward_hook(record, with_kwargs=True))
        if recurrent:
            for layer in (0, 1):
                mixer = net.stack[layer].time_mixer
                tracer = trace_mlstm if layer == 0 else trace_slstm
                recurrent_calls[(layer, "fwd")] = stack.enter_context(tracer(mixer.fwd_cell))
                if mixer.rev_cell is not mixer.fwd_cell:
                    recurrent_calls[(layer, "rev")] = stack.enter_context(tracer(mixer.rev_cell))
        yield captured, aten, recurrent_calls


def latest_rows(model, series, *, retain_graph=False, detail=False):
    net = model.net
    with stages(net, recurrent=detail, attention=True) as (captured, attention, recurrence), torch.set_grad_enabled(
        retain_graph
    ):
        forecast, branch = forward_levels(net, series)
    nodes = {key: values[0] for key, values in captured.items() if values}
    for layer, block in enumerate(net.stack):
        if block.time_mixer.rev_cell is block.time_mixer.fwd_cell:
            calls = captured[f"temporal_{layer}"]
            if len(calls) == 2:
                nodes[f"reverse_{layer}"] = calls[1]
            if (layer, "fwd") in recurrence and len(recurrence[layer, "fwd"]) == 2:
                recurrence[layer, "fwd"], recurrence[layer, "rev"] = (
                    recurrence[layer, "fwd"][:1], recurrence[layer, "fwd"][1:]
                )
    _, group, target, known, _ = routing(net, series)
    result = {
        "group": group,
        "target": target,
        "known": known,
        "forecast": forecast,
        "branch": branch,
        "stages": nodes,
        "attention": {k: v[0] for k, v in attention.items() if v},
        "recurrence": recurrence,
    }
    return result


def compare_stages(first, second, n_layers, receiver):
    """Raw movement and the recipient-gradient projection in cooling-score °C."""
    natural = second["stages"]
    names = ("embedding", "pre_head", "raw_patch")
    names += tuple(
        f"{stage}_{layer}" for stage in ("temporal", "reverse", "cross_variate", "variate_output")
        for layer in range(n_layers)
    )
    selected = {name: natural[name] for name in names if name in natural}
    grad = torch.autograd.grad(
        cooling(second["forecast"][Q50]), tuple(selected.values()), retain_graph=True, allow_unused=True
    ) if second["forecast"].requires_grad else [None] * len(selected)
    raw, aligned, receiver_delta = {}, {}, {}
    for (name, value), gradient in zip(selected.items(), grad, strict=True):
        delta = first["stages"][name].detach().float() - value.detach().float()
        movement = delta.square().mean(-1).sqrt()
        projection = (delta * gradient.detach()).sum(-1) if gradient is not None else torch.zeros_like(movement)
        if name.startswith(("cross_variate_", "variate_output_")):
            delta, movement, projection = delta.transpose(0, 1), movement.T, projection.T
        if name.startswith("reverse_"):
            delta, movement, projection = delta.flip(1), movement.flip(1), projection.flip(1)
        raw[name], receiver_delta[name] = array(movement), array(delta[:, receiver])
        if gradient is not None:
            aligned[name] = array(projection)
    return raw, aligned, receiver_delta


def recurrent_details(trace, receiver, *, gates=False):
    """Save signed native maps with every reverse index returned to chronological order."""
    out, errors = {}, {}
    score = cooling(trace["forecast"][Q50])
    for (layer, direction), calls in trace["recurrence"].items():
        if not calls:
            continue
        if len(calls) != 1:
            raise RuntimeError(f"Expected one isolated recurrent call at {layer}/{direction}")
        call = calls[0]
        if direction == "rev":
            row_ids = torch.where(trace["known"])[0].tolist()
        else:
            row_ids = list(range(len(trace["group"])))
        for row, original_row in enumerate(row_ids):
            key = f"{layer}_{direction}_row{original_row}"
            if layer == 0:
                coeff = temporal_coefficients(call)[row]
                value = call["v"][row].float()
                reconstruction = coeff @ value
                executed = call["h"][row].float()
                torch.testing.assert_close(reconstruction, executed, atol=3e-3, rtol=3e-3)
                # Average signed value contribution over value dimensions, retaining heads.
                weights = coeff
                memory = coeff * value.mean(-1)[:, None, :]
                if direction == "rev":
                    weights, memory = weights.flip((-2, -1)), memory.flip((-2, -1))
                out[key + "_coeff"] = array(weights)
                out[key + "_signed_value"] = array(memory)
            else:
                flow, reconstruction = memory_flow(call, row=row)
                executed = torch.stack([step["y"][row].detach() for step in call])
                torch.testing.assert_close(reconstruction, executed, atol=3e-4, rtol=3e-4)
                gate = torch.stack([torch.stack([step[x][row].float().mean() for step in call]) for x in "ifzo"])
                sensitivity = gate_saliency(score, call, row=row) if gates else None
                if direction == "rev":
                    flow, gate = flow.flip((0, 1)), gate.flip(1)
                    if sensitivity is not None:
                        sensitivity = sensitivity.flip(1)
                out[key + "_memory"] = array(flow)
                out[key + "_gate"] = array(gate)
                if sensitivity is not None:
                    out[key + "_gate_saliency"] = array(sensitivity)
            errors[key] = (reconstruction - executed).abs().max().item()
    return out, errors


def quantile_crossings(forecast):
    return int(np.count_nonzero(np.diff(array(forecast), axis=0) < 0))


def preflight(model, series):
    """Public parity, exact no-op, prepared groups, gradients and finite steps."""
    net = model.net
    started = perf_counter()
    x, p, f = (series.target, series.past_covariates, series.future_covariates)
    leaf = [a.detach().clone().requires_grad_() if a is not None else None for a in (x, p, f)]
    public = model.wrapper.forecast([series], prediction_length=HORIZON, output_type="numpy")[0][0]
    native = differentiable_forecast(net, leaf[0], past_covariates=leaf[1], future_covariates=leaf[2])[0]
    np.testing.assert_allclose(array(native), public, atol=3e-4, rtol=3e-4)
    grads = torch.autograd.grad(cooling(native[Q50]), [a for a in leaf if a is not None])
    for a, g in zip([a for a in leaf if a is not None], grads, strict=True):
        assert torch.isfinite(g[a.isfinite()]).all()
    with net.input_patch_embedding.register_forward_hook(lambda _, args, out: out), torch.no_grad():
        untouched, branch = forward_levels(net, series)
    np.testing.assert_allclose(array(untouched), public, atol=3e-4, rtol=3e-4)
    _, group, target, known, _ = routing(net, series)
    return {
        "parity_max_abs_c": float(np.max(np.abs(array(native) - public))),
        "no_op_max_abs_c": float(np.max(np.abs(array(untouched) - public))),
        "diff": branch,
        "groups": group.int().tolist(),
        "target_rows": torch.where(target)[0].tolist(),
        "known_rows": torch.where(known)[0].tolist(),
        "quantile_crossings": quantile_crossings(untouched),
        "seconds": perf_counter() - started,
    }


def replace_feature(recipient_value, donor_value, rows, tokens, *, transpose=False, unchanged=False):
    """Copy only the selected branch states into the recipient; preserve residuals."""
    writable = recipient_value.transpose(0, 1) if transpose else recipient_value
    source = donor_value.transpose(0, 1) if transpose else donor_value
    output = writable.clone()
    row = torch.as_tensor(rows).reshape(-1, 1)
    token = torch.as_tensor(tokens).reshape(1, -1)
    output[row, token] = writable[row, token] if unchanged else source[row, token]
    return output.transpose(0, 1) if transpose else output


def intervention(model, series, recipient, donor, *, site, receiver, cue_tokens, sham=False, no_op=False):
    net = model.net
    stages_r, stages_d = recipient["stages"], donor["stages"]
    cov_rows = torch.where(~recipient["target"])[0].tolist()
    target_rows = [0]
    first = net.stack[0].time_mixer
    second = net.stack[1].time_mixer
    if site == "cross_variate":
        module = net.stack[0].variate_mixer.attn
        token = receiver - 2 if sham else receiver
        _, _, source = donor["attention"][0]
        _, _, dest = recipient["attention"][0]
        delta = (source - dest).sum(1)[receiver, 0, cov_rows].sum(0)
        if no_op:
            delta = torch.zeros_like(delta)

        def edit(_, args, out):
            out = out.clone()
            out[token, 0] += delta
            return out
    else:
        all_tokens = list(range(stages_r["embedding"].shape[1]))
        match site:
            case "embedding":
                module, key, rows, tokens = net.input_patch_embedding, "embedding", cov_rows, cue_tokens
            case "temporal":
                module, key, rows, tokens = first.fwd_cell, "temporal_0", cov_rows, all_tokens
            case "reverse":
                module, key, rows, tokens = first.rev_cell, "reverse_0", list(range(int(recipient["known"].sum()))), all_tokens
                if not rows:
                    return None
            case "target_recurrence":
                module, key, rows, tokens = second.fwd_cell, "temporal_1", target_rows, all_tokens
            case "pre_head":
                module, key, rows, tokens = net.stack_out_norm, "pre_head", target_rows, [receiver]
            case _:
                raise ValueError(f"Unknown intervention {site}")
        if sham:
            # Recipient replacement at matched token count, shifted away from the receiver/cue.
            # Whole-branch interventions have no valid equal-size temporal sham.
            if tokens == all_tokens:
                return None
            earlier = [max(0, t - 2) for t in tokens]

            def edit(_, args, out):
                delta = stages_d[key][rows][:, tokens] - stages_r[key][rows][:, tokens]
                writable = out.clone()
                writable[torch.as_tensor(rows)[:, None], torch.as_tensor(earlier)[None, :]] += delta
                return writable
        else:
            def edit(_, args, out):
                return replace_feature(out, stages_d[key], rows, tokens, unchanged=no_op)

    if site in ("temporal", "reverse", "target_recurrence"):
        direction = 1 if site == "reverse" and first.rev_cell is first.fwd_cell else 0
        edit_direction = edit
        calls = 0

        def edit(*args):
            nonlocal calls
            selected = calls == direction
            calls += 1
            if selected:
                return edit_direction(*args)

    with torch.no_grad(), module.register_forward_hook(edit):
        forecast, branch = forward_levels(net, series)
    return forecast, branch


def reverse_block(model, series):
    """Zero native reverse-cell outputs; retain future masks, inputs and normalization."""
    with torch.no_grad(), ExitStack() as stack:
        for block in model.net.stack:
            mixer = block.time_mixer

            def blocker(shared):
                calls = 0

                def edit(_, args, output):
                    nonlocal calls
                    calls += 1
                    if not shared or calls == 2:
                        return torch.zeros_like(output)

                return edit

            stack.enter_context(mixer.rev_cell.register_forward_hook(blocker(mixer.rev_cell is mixer.fwd_cell)))
        return forward_levels(model.net, series)


def signed_input_jacobian(forecast, leaves):
    rows = []
    observed = torch.cat([x.isfinite() for x in leaves], dim=0)
    for lead in range(HORIZON):
        gradients = torch.autograd.grad(forecast[Q50, lead], leaves, retain_graph=True)
        values = torch.cat(gradients, dim=0)
        assert torch.isfinite(values[observed]).all()
        rows.append(array(values.masked_fill(~observed, torch.nan)))
    return np.stack(rows), observed.numpy()


def run_trace(model, make, actual, sham, key, *, detail=False, jacobian=False):
    """Save signed values, branch checks, paired replacement/removal and routing paths."""
    net = model.net
    start = perf_counter()
    actual_ts, sham_ts = make(actual), make(sham, grad=True)
    full_gradient = jacobian or detail
    a = latest_rows(model, actual_ts, detail=detail)
    b = latest_rows(model, sham_ts, retain_graph=full_gradient, detail=detail)
    np.testing.assert_array_equal(a["known"], b["known"])
    np.testing.assert_array_equal(a["target"], b["target"])
    np.testing.assert_array_equal(a["group"], b["group"])
    raw_a, _, _, _, _ = routing(net, actual_ts)
    raw_b, _, _, _, _ = routing(net, sham_ts)
    np.testing.assert_array_equal(raw_a.isfinite(), raw_b.isfinite())
    coords = coordinates(net, len(actual[0]))
    receiver = int(coords["receiver_token"][0])
    assert (coords["receiver_token"][:HORIZON] == receiver).all()
    sa, sb = (x["stages"]["scaled"] for x in (a, b))
    np.testing.assert_array_equal(array(sa[..., PATCH:]), array(sb[..., PATCH:]))
    changed = np.flatnonzero((~np.isclose(raw_a[1:].detach().numpy(), raw_b[1:].detach().numpy(), equal_nan=True)).any(0))
    cue_tokens = list(np.unique(changed // PATCH))
    assert len(cue_tokens) > 0
    values = {
        "actual_forecast": array(a["forecast"]),
        "sham_forecast": array(b["forecast"]),
        "known_rows": a["known"].numpy(),
        "group": a["group"].numpy(),
        "target_mask": a["target"].numpy(),
        "cue_tokens": np.asarray(cue_tokens, dtype=int),
        "scaled_true": array(sa),
        "scaled_sham": array(sb),
        "raw_true": array(raw_a),
        "raw_sham": array(raw_b),
    }
    raw, aligned, delta = compare_stages(a, b, len(net.stack), receiver)
    for name, lookup in (("movement", raw), ("aligned", aligned), ("receiver_delta", delta)):
        values.update({f"{name}_{k}": v for k, v in lookup.items()})
    for layer in a["attention"]:
        allowed, weight_a, contrib_a = a["attention"][layer]
        _, weight_b, contrib_b = b["attention"][layer]
        values["attention_mask"] = allowed.numpy()
        values[f"attention_weights_{layer}"] = array(weight_a[:, :, 0] - weight_b[:, :, 0])
        delta_a = contrib_a[:, :, 0, 1:] - contrib_b[:, :, 0, 1:]
        values[f"attention_values_{layer}"] = array(delta_a.square().mean(-1).sqrt())
        if full_gradient:
            gradient = torch.autograd.grad(
                cooling(b["forecast"][Q50]), b["stages"][f"cross_variate_{layer}"], retain_graph=True
            )[0]
            values[f"attention_projected_{layer}"] = array((delta_a * gradient[:, None, 0, None]).sum(-1))
    recon = {}
    if detail:
        for arm, trace in (("actual", a), ("sham", b)):
            rec, checks = recurrent_details(trace, receiver, gates=arm == "sham")
            values.update({f"{arm}_recurrent_{k}": v for k, v in rec.items()})
            recon[arm] = checks

    report = []
    for arm, baseline in (("actual", a), ("sham", b)):
        report.append((arm, "natural", baseline["forecast"], baseline["branch"], b["forecast"]))
    for site in CUTS:
        for arm, base_pack, donor_pack, ts in (
            ("recovery", b, a, sham_ts),
            ("removal", a, b, actual_ts),
        ):
            edited = intervention(model, ts, base_pack, donor_pack, site=site, receiver=receiver, cue_tokens=cue_tokens)
            if edited is not None:
                report.append((arm, site, *edited, base_pack["forecast"]))
        unchanged = intervention(
            model, sham_ts, b, a, site=site, receiver=receiver, cue_tokens=cue_tokens, no_op=True
        )
        if unchanged is not None:
            torch.testing.assert_close(unchanged[0], b["forecast"], atol=3e-4, rtol=3e-4)
        control = intervention(model, sham_ts, b, a, site=site, receiver=receiver, cue_tokens=cue_tokens, sham=True)
        if control is not None:
            report.append(("sham_site", site, *control, b["forecast"]))
    if key == "future_warning":
        with torch.no_grad():
            _, fixed = finite_scale(net.scaler, raw_b)
            for name, ts, baseline in (("actual", actual_ts, a), ("sham", sham_ts, b)):
                with torch.no_grad():
                    fc, branch = forward_levels(net, ts, fixed_state=fixed)
                report.append((name, "fixed_scaling", fc, branch, baseline["forecast"]))
                fc, branch = reverse_block(model, ts)
                report.append((name, "reverse_block", fc, branch, baseline["forecast"]))

    if jacobian:
        leaves = [sham_ts.target, sham_ts.past_covariates]
        values["grad"], values["observed"] = signed_input_jacobian(b["forecast"], leaves)
        values["grad_cooling"] = cooling(values["grad"].transpose(1, 2, 0))
        values.update({f"coord_{k}": v for k, v in coords.items()})
        # Compare largest covariate-gradient entry at a fixed lead across perturbation sizes.
        lead = 11
        idx = np.unravel_index(np.nanargmax(np.abs(values["grad"][lead, 1:])), values["grad"][lead, 1:].shape)
        tensor_index, hour = (int(idx[0]), int(idx[1]))
        fd_rows = []
        for epsilon in (0.0625, 0.25, 1.0):
            predictions = []
            for sign in (-1, 1):
                plus = [x.copy() if x is not None else None for x in sham]
                plus[1][tensor_index, hour] += sign * epsilon
                with torch.no_grad():
                    fc, _ = forward_levels(net, make(plus))
                predictions.append(float(fc[Q50, lead]))
            fd_rows.append((epsilon, (predictions[1] - predictions[0]) / (2 * epsilon)))
        values["fd_steps_slopes"] = np.asarray(fd_rows)
        values["fd_location"] = np.array([lead + 1, tensor_index + 1, len(sham[0]) - hour])
        values["fd_gradient"] = values["grad"][lead, tensor_index + 1, hour]

    summaries = []
    for arm, site, forecast, branch, baseline in report:
        out, base = array(forecast), array(baseline)
        values[f"forecast_{arm}_{site}"] = out
        summaries.append({
            "arm": arm, "site": site,
            "cooling_c": float(cooling(out[Q50])),
            "delta_cooling_c": float(cooling(out[Q50] - base[Q50])),
            "diff": branch, "quantile_crossings": quantile_crossings(forecast),
            **{f"lead_{lead}_q50_c": float(out[Q50, lead - 1]) for lead in range(1, 25)},
            **{f"lead_{lead}_delta_c": float(out[Q50, lead - 1] - base[Q50, lead - 1]) for lead in range(1, 25)},
        })
    return values, summaries, {"seconds": perf_counter() - start, "reconstruction_max_error": recon}
