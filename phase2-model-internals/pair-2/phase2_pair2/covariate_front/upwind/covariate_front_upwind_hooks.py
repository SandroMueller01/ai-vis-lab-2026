"""Trace and edit the cue rows at TiRex-2's executed variate attention."""

from contextlib import ExitStack
from dataclasses import dataclass

import numpy as np
import torch

from phase2_pair2.covariate_front.trace.covariate_front_trace import (
    Q50,
    array,
    aten_contributions,
    forward_levels,
    prepare_levels,
)
from phase2_pair2.covariate_front.trace.covariate_front_trace_run import series
from phase2_pair2.pilot.tirex2_internal_maps import finite_scale


@dataclass
class Edge:
    weights: torch.Tensor
    values: torch.Tensor
    keys: torch.Tensor
    parts: torch.Tensor

    def cue(self, rows):
        return self.parts[:, :, rows].sum((1, 2))

    def mass(self, rows):
        return self.weights[:, :, rows].sum(-1)


def window_score(values, onset, before):
    return values[..., onset-before:onset].mean(-1) - values[..., onset:onset+7].mean(-1)


def scale_state(model, inputs):
    _, batch, _, options = prepare_levels(model.net, series(inputs))
    _, state = finite_scale(model.net.scaler, batch["x"])
    return state, bool(options["diff_masks"][0][0])


def capture(model, inputs, tokens, onset, before, *, grad=False, fixed_state=None):
    """Retain the target query and the two edited time tokens at each layer."""
    net = model.net
    nodes, edges, modules = {}, {}, {}
    ts = series(inputs, grad=grad)

    def watch(stack, name, module, *, before=False, transpose=False):
        modules[name] = module, transpose

        def remember(_, args, out=None):
            nodes[name] = args[0] if before else out

        hook = module.register_forward_pre_hook if before else module.register_forward_hook
        stack.enter_context(hook(remember))

    with torch.set_grad_enabled(grad), ExitStack() as stack:
        watch(stack, "scaled_patch", net.input_patch_embedding, before=True)
        watch(stack, "embedding", net.input_patch_embedding)
        watch(stack, "pre_head", net.stack_out_norm)
        watch(stack, "raw", net.output_patch_embedding)
        for layer, block in enumerate(net.stack):
            watch(stack, f"temporal_{layer}", block.time_mixer)
            watch(stack, f"attention_{layer}", block.variate_mixer.attn, transpose=True)

            def remember(module, args, kwargs, out, layer=layer):
                with torch.no_grad():
                    x = args[0][tokens]
                    _, weights, contribution = aten_contributions(
                        module, x, kwargs["group_vector"], kwargs["target_mask"], out[tokens]
                    )
                    k, v = (projection(x).unflatten(-1, (module.n_heads, module.kv_proj_dim)).transpose(1, 2)
                            for projection in (module.WK, module.WV))
                    if module.use_qk_norm:
                        k = torch.nn.functional.rms_norm(k, (module.kv_proj_dim,))
                    edges[layer] = Edge(weights[:, :, 0], v, k, contribution[:, :, 0])

            stack.enter_context(block.variate_mixer.attn.register_forward_hook(remember, with_kwargs=True))
        fc, diff = forward_levels(net, ts, fixed_state=fixed_state)
        derivatives = {}
        if grad:
            leaves = [node for node in nodes.values() if node.requires_grad]
            score = window_score(fc[Q50], onset, before)
            gradients = torch.autograd.grad(score, [*leaves, ts.past_covariates], allow_unused=True)
            derivatives = {name: g for name, g in zip(
                (name for name, node in nodes.items() if node.requires_grad), gradients[:-1], strict=True
            ) if g is not None}
            derivatives["inputs"] = gradients[-1]
    cuts, compact_grad = {}, {}
    for key, node in nodes.items():
        transpose = modules[key][1]
        cuts[key] = (node.transpose(0, 1) if transpose else node)[:, tokens].detach().clone()
        if key in derivatives:
            item = derivatives[key].transpose(0, 1) if transpose else derivatives[key]
            compact_grad[key] = item[:, tokens].detach().clone()
    if "inputs" in derivatives:
        compact_grad["inputs"] = derivatives["inputs"].detach()
    return array(fc.detach()), diff, edges, cuts, compact_grad, modules


@torch.no_grad()
def edit(model, inputs, operations, *, fixed_state=None):
    """Add projected edge or activation differences at explicit rows and tokens."""
    with ExitStack() as stack:
        for module, transpose, rows, tokens, delta in operations:
            def patch_output(_, args, out, transpose=transpose, rows=rows, tokens=tokens, delta=delta):
                writable = (out.transpose(0, 1) if transpose else out).clone()
                writable[torch.as_tensor(rows)[:, None], torch.as_tensor(tokens)[None, :]] += delta
                return writable.transpose(0, 1) if transpose else writable

            stack.enter_context(module.register_forward_hook(patch_output))
        fc, branch = forward_levels(model.net, series(inputs), fixed_state=fixed_state)
    return array(fc), branch


def attention_edits(model, layer, recipient, donor, rich_rows, donor_rows):
    """Keep the other projected contributions fixed for the edge and value edits."""
    module = model.net.stack[layer].variate_mixer.attn
    cue_total = recipient.cue(rich_rows)
    donor_total = donor.cue(donor_rows)
    rw = recipient.weights
    own_mass = recipient.mass(rich_rows)
    desired_mass = donor.mass(donor_rows)
    tiny = torch.finfo(rw.dtype).eps
    complement_scale = (1 - desired_mass) / (1 - own_mass).clamp_min(tiny)
    cue_scale = desired_mass / own_mass.clamp_min(tiny)
    weight_scale = complement_scale[:, :, None].expand_as(rw).clone()
    weight_scale[:, :, rich_rows] = cue_scale[:, :, None]
    new_weights = rw * weight_scale
    torch.testing.assert_close(new_weights.sum(-1), torch.ones_like(own_mass), atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(new_weights[:, :, rich_rows].sum(-1), desired_mass, atol=1e-6, rtol=1e-5)
    mass = (recipient.parts * (weight_scale - 1)[..., None]).sum((1, 2))
    reshaped = module.WO.weight.reshape(-1, module.n_heads, module.kv_proj_dim)
    value_difference = donor.values[:, :, donor_rows] - recipient.values[:, :, rich_rows]
    values = torch.einsum("thk,thkd,ohd->to", rw[:, :, rich_rows], value_difference, reshaped)
    return {
        "edge": donor_total - cue_total,
        "mass": mass,
        "values": values,
    }, float((1 - complement_scale).mean())


def finite_input(model, actual, sham, trace, onset, before):
    """Check the input derivative with symmetric edits at several sizes."""
    a, b = actual[1], sham[1]
    np.testing.assert_array_equal(np.isfinite(a), np.isfinite(b))
    delta = np.where(np.isfinite(a), a - b, 0)
    gradient = array(trace[4]["inputs"])
    projected = float((gradient * delta).sum())
    checks = []
    for eps in (0.01, 0.05, 0.2):
        up, _ = edit(model, (sham[0], b + eps * delta, sham[2]), [])
        down, _ = edit(model, (sham[0], b - eps * delta, sham[2]), [])
        central = float(window_score(up[Q50] - down[Q50], onset, before) / (2 * eps))
        checks.append({"step": eps, "central_c": central, "projected_c": projected})
    near = min(abs(check["central_c"] - projected) for check in checks[:2])
    return {"steps": checks, "agrees": near <= 0.002 + 0.15 * abs(projected)}
