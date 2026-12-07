#!/usr/bin/env python3
"""Run matched synthetic warning experiments with the pinned TiRex-2 forecast path."""

import argparse
import hashlib
import json
import os
from contextlib import ExitStack
from pathlib import Path
from time import perf_counter

os.environ.setdefault("TORCHDYNAMO_DISABLE", "1")

import numpy as np
import torch

from phase2_pair2._32_root_cause.core import coordinates
from phase2_pair2.paths import EXPERIMENTS
from phase2_pair2.pilot.pilot_cases import HORIZON, ROOT, Weather
from phase2_pair2.pilot.pilot_experiments import CHECKPOINT_REVISION, CHECKPOINT_SHA256, Model, synthetic_flags
from phase2_pair2.pilot.run_phase2_pilot import DEFAULT_DATA, save, write_json

EXPERIMENT = EXPERIMENTS / "covariate_front/warning"
CACHE = ROOT / "data/tirex2-covariate-front/warning"
SEED = 281903
CONTEXT = 2048
ONSET_LEAD = 7
COUNTS = (0, 1, 2, 4, 8, 16)
ROUTES = ("Past pulse", "Future warning", "Future marker")
STAGES = ("layer 0 covariate reverse cell", "layer 0 target attention", "target pre-head")
VARIANTS = (
    "reference",
    "regular",
    "older",
    "closer spacing",
    "historical jitter",
    "false alarms",
    "narrower query",
    "earlier query",
)
MIN_EFFECT = 0.25  # Degrees Celsius in the cooling-score contrast.


def forecast_inputs(model, history, flag, route):
    if route == "Past pulse":
        return model.series(history, past=flag[None, : len(history)])
    return model.series(history, future=flag[None, : len(history) + HORIZON])


def cooling(forecasts):
    """The two score windows end immediately before and start at the query onset."""
    return forecasts[..., : ONSET_LEAD - 1].mean(axis=-1) - forecasts[..., ONSET_LEAD - 1 : 13].mean(axis=-1)


def backgrounds(data, count):
    """Choose nonoverlapping real time blocks and independent simulated diurnal contexts."""
    weather = Weather(data, data / "tirex2_forecasts.npz")
    span = CONTEXT + HORIZON + 96
    n_real = count // 2
    for index in range(count):
        rng = np.random.default_rng(np.random.SeedSequence([SEED, index, 0]))
        if index < count - n_real:
            time = np.arange(span)
            daily = 2 * np.sin(2 * np.pi * time / 24 + rng.uniform(0, 2 * np.pi))
            slow = 1.4 * np.sin(2 * np.pi * time / rng.uniform(95, 220) + rng.uniform(0, 2 * np.pi))
            noise = np.convolve(rng.normal(0, 0.25, span + 4), [0.1, 0.2, 0.4, 0.2, 0.1], mode="valid")
            yield index, "diurnal", f"diurnal-{index}", (12 + daily + slow + noise).astype(np.float32)
        else:
            block = index - (count - n_real)
            edges = np.linspace(0, len(weather.times), n_real + 1, dtype=int)
            start = edges[block] + (edges[block + 1] - edges[block] - span) // 2
            if start < edges[block]:
                raise ValueError(f"Real-weather block {block} cannot provide a full independent context")
            vectors = weather.raw[start : start + span]
            observed = np.isfinite(vectors)
            eligible = np.flatnonzero((observed.mean(axis=0) >= 0.95) & observed[-224:].all(axis=0))
            if not len(eligible):
                raise ValueError(f"No sufficiently observed station in real-weather block {block}")
            station = int(rng.choice(eligible))
            identifier = f"INCA-{weather.point_ids[station]}-{weather.times[start].isoformat()}"
            yield index, "INCA background", identifier, vectors[:, station].copy()


def drop_shape(typical, amplitude):
    """Front anomaly with a quick fall, a cold period and recovery inside 44 hours."""
    if typical:
        return -amplitude * np.interp(
            np.arange(44), [0, 1, 3, 5, 14, 23, 31, 43], [0.08, 0.32, 0.82, 1, 0.92, 0.63, 0.28, 0]
        )
    return -amplitude * np.hanning(88)[44:]


def add_drop(series, onset, shape):
    if onset < len(series):
        span = min(len(series) - onset, len(shape))
        series[onset : onset + span] += shape[:span]


def spans(onsets, route, *, narrower=False, earlier=False):
    if route == "Past pulse":
        start, stop = -12, -11
    elif route == "Future warning":
        start, stop = (-6, 0) if narrower else (-12, 0)
    else:
        start, stop = 0, 3
    shift = -3 if earlier else 0
    return [(int(onset) + start + shift, int(onset) + stop + shift) for onset in onsets]


def set_spans(flag, pairs):
    for start, stop in pairs:
        if not 0 <= start < stop <= len(flag):
            raise ValueError(f"Flag outside recorded input at {start}:{stop}")
        flag[start:stop] = 1


def history_schedule(index, count, variant):
    rng = np.random.default_rng(np.random.SeedSequence([SEED, index, 1]))
    slots = 148 + np.arange(16) * 112 + rng.integers(-6, 7, 16)
    selected = rng.permutation(16)[:count]
    starts = slots[selected]
    # The eight-event sensitivity designs cross recency and spacing one at a time.
    if variant in ("regular", "older", "closer spacing"):
        center = 1032 - 120 * (variant == "older")
        width = 137 if variant == "closer spacing" else 194
        starts = center + np.arange(-3, 5) * width - width // 2 + rng.integers(-6, 7, 8)
    shifts = rng.choice([-48, 48], len(starts))
    sham = starts + shifts
    jitter = rng.choice([-3, 3], count) if variant == "historical jitter" else np.zeros(count, dtype=int)
    if len(starts) > 1 and np.any(np.diff(np.sort(sham + jitter)) < 12):
        sham = starts + shifts[0]
    # The alternative warning has the same hour of day and is separated from inserted drops.
    if len(starts) and np.min(np.abs(sham[:, None] - starts[None, :])) < 48:
        raise ValueError("An unmatched warning falls too close to an inserted drop")
    false = slots[np.setdiff1d(np.arange(16), selected)] if variant == "false alarms" else np.empty(0, dtype=int)
    return starts, sham, jitter, false


def warning_conditions(model, index, kind, base, *, sensitivity):
    onset = CONTEXT + ONSET_LEAD - 1
    variants = VARIANTS if sensitivity else ("reference",)
    records, simulations, histories, flags = [], [], [], []
    amplitudes = np.random.default_rng(np.random.SeedSequence([SEED, index, 2])).uniform(4, 8, 16)
    for variant in variants:
        counts = COUNTS if variant == "reference" else (8,)
        routes = ROUTES if variant == "reference" else ("Future warning",)
        for count in counts:
            start, sham, jitter, false = history_schedule(index, count, variant)
            history = base[:CONTEXT].copy()
            for prior, amplitude in zip(start, amplitudes, strict=False):
                add_drop(history, prior, drop_shape(kind == "INCA background", amplitude))
            np.testing.assert_array_equal(history[-96:], base[CONTEXT - 96 : CONTEXT])
            for route in routes:
                for pairing, events in (("paired", start), ("shuffled", sham)):
                    historical = np.zeros(CONTEXT + HORIZON, np.float32)
                    set_spans(historical, spans(events + jitter, route) + spans(false, route))
                    for active in (False, True):
                        flag = historical.copy()
                        if active:
                            pairs = spans(
                                [onset], route, narrower=variant == "narrower query", earlier=variant == "earlier query"
                            )
                            set_spans(flag, pairs)
                        records.append((variant, count, route, pairing, active))
                        simulations.append(forecast_inputs(model, history, flag, route))
                        histories.append(history)
                        flags.append(flag)
    return (
        np.array(
            records, dtype=[("variant", "U20"), ("count", "i1"), ("route", "U20"), ("pairing", "U8"), ("active", "?")]
        ),
        simulations,
        np.stack(histories),
        np.stack(flags),
    )


def stage_forecast(model, series, receiver):
    """Record executed receiver activations with interleaved two-row forecast groups."""
    net = model.net
    batch_size = model.batch_size
    outputs, branches, stage_outputs = [], [], []
    for left in range(0, len(series), batch_size):
        batch = series[left : left + batch_size]
        block = net.stack[0]
        calls, attention, pre_head, layout = [], [], [], []

        def observe_layout(_, args, kwargs, layout=layout):
            target = kwargs["target_mask"]
            known = kwargs["known_covariate_mask"]
            groups = kwargs["group_vector"]
            actual = torch.arange(len(target), device=target.device)
            torch.testing.assert_close(target, actual % 2 == 0)
            torch.testing.assert_close(groups - groups[0], (actual // 2).to(groups))
            layout.append(known[~target].cpu().numpy())

        with ExitStack() as stack:
            stack.enter_context(block.register_forward_pre_hook(observe_layout, with_kwargs=True))
            stack.enter_context(
                block.time_mixer.fwd_cell.register_forward_hook(
                    lambda _, args, out, calls=calls: calls.append(
                        out[:, out.shape[1] - 1 - receiver].detach().cpu().numpy()
                    )
                )
            )
            stack.enter_context(
                block.variate_mixer.attn.register_forward_hook(
                    lambda _, args, out, attention=attention: attention.append(
                        out[receiver, ::2].detach().cpu().numpy()
                    )
                )
            )
            stack.enter_context(
                net.output_patch_embedding.register_forward_pre_hook(
                    lambda _, args, pre_head=pre_head: pre_head.append(args[0][::2, receiver].detach().cpu().numpy())
                )
            )
            forecast, differenced = model.forecast(batch)
        assert len(layout) == len(pre_head) == len(attention) == 1
        known = layout[0]
        reverse = np.full_like(pre_head[0], np.nan)
        if known.any():
            assert len(calls) == 2 and len(calls[1]) == known.sum()
            reverse[known] = calls[1]
        else:
            assert len(calls) == 1
        outputs.append(forecast)
        branches.append(differenced)
        stage_outputs.append(np.stack((reverse, attention[0], pre_head[0]), axis=1))
    return np.concatenate(outputs), np.concatenate(branches), np.concatenate(stage_outputs)


def control_inputs(model, kind, base):
    """Both controls prescribe a large contemporaneous cooling signal."""
    onset = CONTEXT + ONSET_LEAD - 1
    shape = drop_shape(kind == "INCA background", 11)
    target = base[:CONTEXT].copy()
    earlier_target = target.copy()
    add_drop(earlier_target, CONTEXT - 10, shape)
    cue = np.zeros(CONTEXT + HORIZON, np.float32)
    # A continuous future covariate has carried same-hour target anomalies throughout the history.
    for prior in np.arange(160, 1861, 128):
        add_drop(target, prior, shape)
        add_drop(cue, prior, shape)
    known = cue.copy()
    add_drop(known, onset, shape)
    return [
        model.series(base[:CONTEXT]),
        model.series(earlier_target),
        model.series(target, future=cue[None]),
        model.series(target, future=known[None]),
    ]


def controls(model, kind, base):
    forecast, branches = model.forecast(control_inputs(model, kind, base))
    if not np.isfinite(forecast).all():
        raise ValueError("A positive-control forecast is nonfinite")
    return forecast.reshape(2, 2, 3, HORIZON), branches.reshape(2, 2)


def spatial_edge_control(model, kind, name, base, protocol, destination):
    from phase2_pair2.covariate_front.trace.covariate_front_trace import Q50
    from phase2_pair2.covariate_front.upwind.covariate_front_upwind_hooks import capture, edit, window_score

    layer = protocol["layer"]
    token = protocol["token"]
    receiver = protocol["receiver"]
    onset = ONSET_LEAD - 1
    control, native = [
        (ts.target[0].numpy(), None, ts.future_covariates.numpy())
        for ts in control_inputs(model, kind, base)[-2:]
    ]
    actual = capture(model, native, [token], onset, 6)
    shifted = capture(model, control, [token], onset, 6)
    delta = actual[2][layer].cue([1]) - shifted[2][layer].cue([1])
    module, transpose = actual[-1][f"attention_{layer}"]
    records = {"aligned": actual[0][Q50], "shifted": shifted[0][Q50]}
    for arm, inputs, site, amount in (
        ("removal", native, token, -delta), ("recovery", control, token, delta),
        ("off_route", control, token - 2, delta),
    ):
        output, _ = edit(model, inputs, [(module, transpose, [0], [site], amount[None])])
        records[arm] = output[Q50]
    write_json(destination, {
        "case_id": name, "context_hours": CONTEXT, "contrast": "known continuous cue at onset minus neutral future",
        "layer": layer, "token": token, "receiver": receiver, "onset_lead": ONSET_LEAD,
        "q50_by_lead_c": {arm: values.tolist() for arm, values in records.items()},
        "mean_c": float((records["aligned"] - records["shifted"]).mean()),
        "cooling_c": {arm: float(window_score(values, onset, 6)) for arm, values in records.items()},
    })


def slot_conditions(model, index, kind, base, receiver):
    """Issue repeatedly around one fixed pulse and drop; cross every lag with all 24 leads."""
    pulse = CONTEXT
    onset = pulse + 12
    temperature = base.copy()
    add_drop(temperature, onset, drop_shape(kind == "INCA background", 6))
    flag = np.zeros(len(base), dtype=np.float32)
    # A fixed historical schedule supplies matched past examples before every issuance.
    starts, _, _, _ = history_schedule(index, 8, "reference")
    for prior in starts:
        add_drop(temperature, prior, drop_shape(kind == "INCA background", 6))
    set_spans(flag, spans(starts, "Past pulse"))
    signalled = flag.copy()
    signalled[pulse] = 1
    forecasts, branches, stages = [], [], []
    for lag in range(1, 97):
        origin = pulse + lag
        history = temperature[origin - CONTEXT : origin].copy()
        for signal in (flag, signalled):
            past = signal[origin - CONTEXT : origin].copy()
            forecasts.append(model.series(history, past=past[None]))
    forecast, branches, stages = stage_forecast(model, forecasts, receiver)
    return forecast.reshape(96, 2, 3, HORIZON), branches.reshape(96, 2), stages.reshape(96, 2, len(STAGES), -1)


def verification(model, base, receiver):
    rng = np.random.default_rng(SEED)
    history = base[:CONTEXT]
    flag = np.zeros(CONTEXT + HORIZON, np.float32)
    flag[rng.choice(np.arange(100, 1900), size=20, replace=False)] = 1
    flag[CONTEXT : CONTEXT + 6] = 1
    samples = [forecast_inputs(model, history, flag, route) for route in ROUTES]
    exact, exact_branch = model.forecast(samples)
    traced, traced_branch, activations = stage_forecast(model, samples, receiver)
    np.testing.assert_allclose(traced, exact, rtol=0, atol=1e-6)
    np.testing.assert_array_equal(exact_branch, traced_branch)
    assert np.isfinite(activations[:, 1:]).all()
    assert np.isnan(activations[0, 0]).all() and np.isfinite(activations[1:, 0]).all()
    previous_batch = model.batch_size
    try:
        model.batch_size = 1
        one, one_branch = model.forecast(samples)
    finally:
        model.batch_size = previous_batch
    np.testing.assert_array_equal(one_branch, exact_branch)
    batch_error = float(np.max(np.abs(one - exact)))
    if batch_error > 0.02:
        raise ValueError(f"Batched forecasts exceeded the 0.02 °C parity tolerance: {batch_error:.4f} °C")
    return {"batched_max_abs_quantile_c": batch_error, "hook_max_abs_quantile_c": float(np.max(np.abs(exact - traced)))}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA)
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=Path.home() / ".cache/huggingface/hub/models--NX-AI--TiRex-2/snapshots" / CHECKPOINT_REVISION,
    )
    parser.add_argument("--out", type=Path, default=CACHE)
    parser.add_argument("--backgrounds", type=int, default=8, choices=(2, 4, 6, 8))
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--shard-index", type=int, default=0)
    parser.add_argument("--shard-count", type=int, default=1)
    parser.add_argument("--suite", choices=("evidence", "slots", "all"), default="all")
    parser.add_argument("--smoke", action="store_true", help="Verify instrumented forecast parity and controls only")
    parser.add_argument("--spatial-edge", type=Path, help="Frozen upwind protocol for the continuous-cue control")
    args = parser.parse_args()
    if min(args.threads, args.batch_size) < 1 or not 0 <= args.shard_index < args.shard_count:
        parser.error("Require positive execution settings and a shard index below the shard count")
    torch.set_num_threads(args.threads)
    model = Model(args.checkpoint, args.batch_size)
    coords = coordinates(model.net, CONTEXT)
    receiver = int(coords["receiver_token"][0])
    assert int(coords["output_slot"][HORIZON - 1]) == HORIZON
    study = list(backgrounds(args.data, args.backgrounds))
    if args.spatial_edge:
        _, kind, name, base = study[0]
        protocol = json.loads(args.spatial_edge.read_text())
        spatial_edge_control(model, kind, name, base, protocol, args.spatial_edge.with_name("known_future_positive.json"))
        return
    if args.smoke:
        _, kind, _, base = study[0]
        checked = verification(model, base, receiver)
        positive, _ = controls(model, kind, base)
        print(
            "verified",
            checked,
            "positive-control mean response C",
            (positive[:, 1, 1] - positive[:, 0, 1]).mean(axis=1),
            flush=True,
        )
        return
    design = {
        "settings": model.settings(),
        "sha256": CHECKPOINT_SHA256,
        "seed": SEED,
        "backgrounds": args.backgrounds,
        "onset_lead": ONSET_LEAD,
        "counts": COUNTS,
        "routes": ROUTES,
        "variants": VARIANTS,
        "stages": STAGES,
        "minimum_meaningful_c": MIN_EFFECT,
        "context": CONTEXT,
        "receiver": receiver,
        "source_order": ["temperature", "warning"],
    }
    design["background_ids"] = [identifier for _, _, identifier, _ in study]
    design["software_sha256"] = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    write_json(args.out / "design.json", design)
    digest = hashlib.sha256(Path(__file__).read_bytes())
    digest.update(repr(design).encode())
    for index, kind, identifier, base in study:
        if index % args.shard_count != args.shard_index:
            continue
        start = perf_counter()
        design_id = hashlib.sha256(digest.digest() + base.tobytes()).hexdigest()
        evidence_file = args.out / f"evidence-{index}.npz"
        slot_file = args.out / f"slots-{index}.npz"
        suites = (("evidence", evidence_file), ("slots", slot_file))
        for suite, filename in suites:
            if args.suite not in (suite, "all"):
                continue
            if suite == "slots" and index not in (0, args.backgrounds // 2):
                continue
            if filename.exists():
                with np.load(filename) as cached:
                    if cached["design_id"].item() == design_id:
                        continue
            if suite == "evidence":
                settings, warnings, history, flags = warning_conditions(model, index, kind, base, sensitivity=True)
                forecast, branch, stages = stage_forecast(model, warnings, receiver)
                control, control_branch = controls(model, kind, base)
                checks = verification(model, base, receiver) if index in (0, args.backgrounds // 2) else {}
                arrays = {
                    "settings": settings,
                    "history": history,
                    "flag": flags,
                    "control": control,
                    "control_branch": control_branch,
                }
                if checks:
                    write_json(args.out / f"verification-{index}.json", checks)
                if index == 0:
                    save(args.out / "original-pilot.npz", **synthetic_flags(model))
            else:
                forecast, branch, stages = slot_conditions(model, index, kind, base, receiver)
                arrays = {
                    "lag": np.arange(1, 97),
                    "slot": coords["slot"][:96],
                    "age": coords["patch_age"][:96],
                    "lead": np.arange(1, HORIZON + 1),
                }
            if not np.isfinite(forecast).all() or not np.isfinite(stages[..., 1:, :]).all():
                raise ValueError(f"Nonfinite forecast or observed target state for {identifier}")
            elapsed = perf_counter() - start
            save(
                filename,
                identifier=identifier,
                kind=kind,
                design_id=design_id,
                base=base,
                forecast=forecast,
                branch=branch,
                stages=stages,
                elapsed_s=elapsed,
                **arrays,
            )
            print(f"{suite} {index} {identifier}: {elapsed:.1f} s", flush=True)


if __name__ == "__main__":
    main()
