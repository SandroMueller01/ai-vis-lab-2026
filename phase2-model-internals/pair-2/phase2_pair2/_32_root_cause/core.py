"""Shared TiRex-2 32-slot coordinates, probes, and verification."""

from contextlib import ExitStack, contextmanager
from time import perf_counter
from unittest.mock import patch

import numpy as np
import torch

from phase2_pair2.pilot.pilot_experiments import PATCH, Model
from phase2_pair2.pilot.tirex2_internal_maps import (
    finite_scale,
    memory_flow,
    temporal_coefficients,
    trace_mlstm,
    trace_slstm,
)

AGES = (1, 2, 4, 8)
LEADS = (1, 6, 12, 24, 31, 32, 33, 34)
HORIZON = 64
FLOOR = 1e-4  # Degrees Celsius in a centered half-difference.
SCALED_AMPLITUDES = (0.0625, 0.125, 0.25)
PRIMARY_AMPLITUDE = 0.125


def coordinates(net, length, pad_context=True):
    """Trace input lag and output channel indices with the native tokenizer."""
    lag = torch.arange(-length, 0, dtype=torch.float32)
    padded = net._fix_context_size(
        HORIZON, torch.nn.functional.pad(lag[None], (0, HORIZON), value=torch.nan), pad_context
    )
    inputs, state = net.tokenizer.input_transform(padded)
    count = state["len"]
    indices = torch.arange(count * PATCH).reshape(1, 1, count, PATCH)
    flat = net.tokenizer.output_transform(indices, state)[0, 0]
    lead_index = flat[:-PATCH][-net.future_len :][:HORIZON]
    receivers, channels = (lead_index // PATCH).numpy(), (lead_index % PATCH).numpy()
    token, column = np.where(np.isfinite(inputs[0].numpy()))
    raw_lag = -inputs[0, token, column].numpy().astype(int)
    by_lag = np.argsort(raw_lag)
    np.testing.assert_array_equal(raw_lag[by_lag], np.arange(1, length + 1))
    np.testing.assert_array_equal(PATCH - column[by_lag], (raw_lag[by_lag] - 1) % PATCH + 1)
    np.testing.assert_array_equal(receivers, receivers[0] + np.arange(HORIZON) // PATCH)
    np.testing.assert_array_equal(channels, np.arange(HORIZON) % PATCH)
    if pad_context:
        assert receivers[0] == 63
    return {
        "lag": raw_lag[by_lag],
        "raw_hour": length - raw_lag[by_lag],
        "scaled_column": column[by_lag],
        "slot": PATCH - column[by_lag],
        "source_token": token[by_lag],
        "patch_age": receivers[0] - token[by_lag],
        "lead": np.arange(1, HORIZON + 1),
        "receiver_token": receivers,
        "output_slot": channels + 1,
    }


@contextmanager
def observe(module, *, before=False):
    """Capture a live input or output for the lifetime of one forward."""
    values = []
    if before:
        handle = module.register_forward_pre_hook(lambda _, args: values.append(args[0]))
    else:
        handle = module.register_forward_hook(lambda _, args, out: values.append(out))
    with handle:
        yield values


class ExperimentModel(Model):
    """Scoped access to the pinned model's native preparation and readout."""

    def public(self, history, *, pad_context=True):
        return np.stack(
            self.wrapper.forecast(
                [self.series(x) for x in history],
                prediction_length=HORIZON,
                output_type="numpy",
                batch_size=self.batch_size,
                pad_context=pad_context,
                tta_sign_flip=False,
                tta_diff=self.net.tta_diff,
            )
        )[:, 0]

    def prepare(self, target, *, branch=None, pad_context=True):
        samples = [self.series(x) if isinstance(x, np.ndarray) else self.series_tensor(x) for x in target]
        post = self.net.postprocessor
        with ExitStack() as stack:
            if branch is not None:
                branches = np.broadcast_to(np.asarray(branch, dtype=bool), (len(samples),))
                stack.enter_context(
                    patch.object(
                        post,
                        "_detect_trends",
                        lambda x, lengths: torch.as_tensor(branches.copy(), device=x.device),
                    )
                )
            _, batch, args, kwargs = self.net._prepare_input(
                samples,
                HORIZON,
                True if branch is not None else self.net.tta_diff,
                pad_context=pad_context,
            )
        return samples, batch, args, kwargs

    @staticmethod
    def series_tensor(x):
        from tirex2 import TimeseriesType

        return TimeseriesType(x.reshape(1, -1), None, None)

    def predict_prepared(self, prepared, *, preserve_grad=False):
        samples, batch, args, kwargs = prepared
        forecast = self.net(batch)[..., :-PATCH][..., -self.net.future_len :][..., :HORIZON]
        output = self.net._prepare_output(
            samples,
            forecast,
            HORIZON,
            *args,
            preserve_grad=preserve_grad,
            **kwargs,
        )
        return torch.cat(output)

    def predict(self, histories, *, branch=None, pad_context=True, preserve_grad=False):
        prepared = self.prepare(histories, branch=branch, pad_context=pad_context)
        return self.predict_prepared(prepared, preserve_grad=preserve_grad), np.asarray(
            prepared[3]["diff_masks"], dtype=bool
        )[:, 0]

    def embedding_inputs(self, prepared):
        with observe(self.net.input_patch_embedding, before=True) as inputs:
            self.net._prepare_forward(prepared[1])
        return inputs[0]

    @torch.no_grad()
    def scaled_probes(self, history, token, edits, *, at_embedding=False, pad_context=True, branch=None):
        """Apply one direct input-space or embedding-space delta per batch row."""
        results = []
        module = self.net.input_patch_embedding
        for edit in edits.split(self.batch_size):

            def change(values, edit=edit):
                updated = values.clone()
                updated[:, token] += edit.to(updated)
                return updated

            def before(_, args):
                return (change(args[0]),)

            def after(_, args, out):
                return change(out)

            register = module.register_forward_hook if at_embedding else module.register_forward_pre_hook
            with register(after if at_embedding else before):
                output, _ = self.predict([history] * len(edit), branch=branch, pad_context=pad_context)
            results.append(output[:, 4].float())
        return torch.cat(results)


def smoke_case(model, history, *, pad_context=True):
    """Verify public parity, native replay, gradient paths, and recurrent traces."""
    start = perf_counter()
    net = model.net
    embedding = net.input_patch_embedding
    h = np.asarray(history, dtype=np.float32)
    coords = coordinates(net, len(h), pad_context)
    token = int(coords["receiver_token"][0] - 1)
    with torch.no_grad():
        stock = model.public([h], pad_context=pad_context)[0]
        with embedding.register_forward_hook(lambda _, args, out: out):
            hooked, branch = model.predict([h], pad_context=pad_context)
        replay_start = perf_counter()
        values = model.embedding_inputs(model.prepare([h], pad_context=pad_context))[0, token].repeat(4, 1)
        edits = torch.zeros_like(values)
        edits[0, 31], edits[1, 31], edits[2, 15], edits[3, 15] = (-0.125, 0.125, -0.125, 0.125)
        native = model.scaled_probes(h, token, edits, pad_context=pad_context)
        delta = embedding(values + edits) - embedding(values)
        replay = model.scaled_probes(h, token, delta, at_embedding=True, pad_context=pad_context)
        replay_seconds = perf_counter() - replay_start
    torch.testing.assert_close(hooked[0], torch.from_numpy(stock), atol=3e-4, rtol=3e-4)
    torch.testing.assert_close(native, replay, atol=3e-4, rtol=3e-4)
    leaf = torch.tensor(h, requires_grad=True)
    scaler_out = []

    def split_scale(x):
        values, (loc, scale, binary) = finite_scale(net.scaler, x)
        # Clone output branches after the same statistics have fed the input transform.
        scaler_out.extend((loc.clone(), scale.clone()))
        return values, (*scaler_out, binary)

    with (
        patch.object(net.scaler, "scale", split_scale),
        trace_slstm(model.slstm) as slstm,
        trace_mlstm(model.mlstm) as mlstm,
        observe(embedding) as embedded,
    ):
        prepared = model.prepare([leaf], pad_context=pad_context)
        anchor = prepared[3]["transform_params"][0]["last_values"]
        result = model.predict_prepared(prepared, preserve_grad=True)
    torch.testing.assert_close(result.detach()[0], hooked[0], atol=3e-4, rtol=3e-4)
    raw, bypass, errors = [], [], []
    for lead in (1, 24, 33):
        score = result[0, 4, lead - 1]
        nodes = (embedded[0], *scaler_out, anchor)
        grad, *responses = torch.autograd.grad(score, (leaf, *nodes), retain_graph=True, allow_unused=True)
        contributions = []
        for node, response in zip(nodes, responses):
            term = (
                torch.autograd.grad(node, leaf, grad_outputs=response, retain_graph=True)[0]
                if (response is not None)
                else torch.zeros_like(leaf)
            )
            contributions.append(term)
        if not torch.isfinite(grad[leaf.isfinite()]).all():
            raise ValueError(f"Nonfinite raw gradient at lead {lead}")
        # Output scaler and inverse-level anchor remain graph paths around the embedding.
        raw.append(grad.detach())
        reconstructed = sum(contributions)
        torch.testing.assert_close(reconstructed, grad, atol=2e-6, rtol=2e-5)
        errors.append((grad - reconstructed).abs().max().item())
        bypass.append(sum(contributions[1:]).abs().max().item())
    _, hidden = memory_flow(slstm[0])
    torch.testing.assert_close(
        hidden,
        torch.stack([state["y"][0].detach() for state in slstm[0]]),
        atol=3e-4,
        rtol=3e-4,
    )
    coeff = temporal_coefficients(mlstm[0])
    torch.testing.assert_close(coeff @ mlstm[0]["v"].float(), mlstm[0]["h"].float(), atol=3e-3, rtol=3e-3)
    return {
        "length": len(h),
        "pad_context": pad_context,
        "diff": bool(branch[0]),
        "parity_max_abs_c": (hooked[0] - torch.from_numpy(stock)).abs().max().item(),
        "native_replay_max_abs_c": (native - replay).abs().max().item(),
        "max_raw_gradient": torch.stack(raw).abs().max().item(),
        "max_non_token_gradient_by_lead": bypass,
        "max_gradient_reconstruction_error_by_lead": errors,
        "forecast_receiver_plus_1": int(coords["receiver_token"][0]),
        "forecast_receiver_plus_33": int(coords["receiver_token"][32]),
        "approx_seconds_per_probe_forward": replay_seconds / (2 * len(edits)),
        "seconds": perf_counter() - start,
    }


def synthetic_cases(length=672, count=4, seed=1907):
    """Deterministic continuous waveforms at three sample cadences."""
    rng = np.random.default_rng(seed)
    for replicate in range(count):
        phase = rng.uniform(0, 24)
        for cadence in (0.5, 1.0, 2.0):
            t = -np.arange(length, 0, -1) * cadence
            baseline = 10 + 0.6 * np.sin(2 * np.pi * t / 13 + phase)
            wave = 6 * np.sin(2 * np.pi * (t + phase) / 24)
            pulse = 4 * np.exp(-0.5 * ((t + 144) / 8) ** 2)
            for name, x in (
                ("stationary", baseline),
                ("daily", baseline + wave),
                ("cooling", baseline - pulse),
                ("warming", baseline + pulse),
            ):
                yield (
                    {
                        "case_id": f"{name}_{replicate}_{cadence:g}",
                        "block": f"synthetic_{replicate}",
                        "cohort": name,
                        "phase_hour": phase,
                        "cadence_hours": cadence,
                    },
                    x.astype(np.float32),
                )
    yield (
        {
            "case_id": "trend_calibration",
            "block": "synthetic_trend",
            "cohort": "trend",
            "phase_hour": 0.0,
            "cadence_hours": 1.0,
        },
        np.linspace(14, -4, length, dtype=np.float32),
    )
