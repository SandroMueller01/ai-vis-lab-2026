"""Test distributed transfer and reverse routing in the frozen checkpoint."""

import argparse
from contextlib import ExitStack, contextmanager
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from phase2_pair2.covariate_front.covariate_front_vienna import Vienna
from phase2_pair2.covariate_front.covariate_front_weather import Weather15, cluster_stats
from phase2_pair2.covariate_front.trace.covariate_front_trace import (
    HORIZON,
    array,
    aten_contributions,
    forward_levels,
    preflight,
)
from phase2_pair2.covariate_front.trace.covariate_front_trace_run import CHECKPOINT, ROOT, series
from phase2_pair2.pilot.pilot_experiments import CHECKPOINT_SHA256, Model
from phase2_pair2.pilot.run_phase2_pilot import write_json

from .covariate_front_upwind import OUT, Sample, grid_sample, pilot_cases, record, vienna_sample
from .covariate_front_upwind_cases import CONTEXT, SpatialCases

FOLLOWUP = OUT / "followup"
LAYOUTS = ("past", "force_reverse", "force_combine", "neutral_known", "known_forward", "known_combine")


@contextmanager
def route(model, condition, *, layers=None):
    """Change reverse-cell selection or output while keeping embedded inputs fixed."""
    if condition not in LAYOUTS:
        raise ValueError(f"Unknown routing condition {condition}")
    layers = range(len(model.net.stack)) if layers is None else layers
    with ExitStack() as stack:
        for index in layers:
            mixer = model.net.stack[index].time_mixer
            if condition.startswith("force") or condition == "known_forward":
                def select(_, args):
                    x, reverse = args
                    if condition == "known_forward":
                        return x, reverse[:0]
                    if reverse.numel():
                        raise ValueError("Forced reverse expects past-only covariates")
                    return x, torch.arange(1, x.shape[0], device=x.device)

                stack.enter_context(mixer.register_forward_pre_hook(select))
            if condition.endswith("combine"):
                def second_call():
                    calls = 0

                    def mute(_, args, out):
                        nonlocal calls
                        calls += 1
                        if calls == 2:
                            return torch.zeros_like(out)

                    return mute

                stack.enter_context(mixer.rev_cell.register_forward_hook(second_call()))
        yield


def known_inputs(inputs, fill=0):
    target, past, _ = inputs
    future = np.full((len(past), HORIZON), fill, dtype=past.dtype)
    return target, None, np.concatenate((past, future), axis=1)


@torch.no_grad()
def forecast(model, inputs, condition="past", *, layers=None):
    with route(model, condition, layers=layers):
        fc, branch = forward_levels(model.net, series(inputs))
    return array(fc), branch


def route_pair(model, sample):
    results = []
    ordinary = {}
    for layout in LAYOUTS:
        for name, inputs in zip(("aligned", "shifted"), sample.pair, strict=True):
            if layout.startswith("known") or layout == "neutral_known":
                inputs = known_inputs(inputs)
            fc, branch = forecast(model, inputs, layout)
            ordinary[name, layout] = fc
            results.append(record(sample, name, fc, variant=layout, diff=branch))
    for layout, names in (
        ("past", ("aligned", "shifted")), ("neutral_known", ("aligned", "shifted")),
    ):
        for name in names:
            np.testing.assert_array_less(-1e-5, np.diff(ordinary[name, layout], axis=0))
    return results


@torch.no_grad()
def attention_trace(model, inputs, *, projected=False):
    captured, edges = {}, {}
    with ExitStack() as stack:
        for layer, block in enumerate(model.net.stack):
            def watch(module, args, kwargs, output, layer=layer):
                captured[layer] = output[:, 0].clone()
                if projected:
                    _, _, contribution = aten_contributions(
                        module, args[0], kwargs["group_vector"], kwargs["target_mask"], output
                    )
                    edges[layer] = contribution[:, :, 0, 1:].sum((1, 2))

            stack.enter_context(block.variate_mixer.attn.register_forward_hook(watch, with_kwargs=True))
        fc, branch = forward_levels(model.net, series(inputs))
    return array(fc), branch, captured, edges


@torch.no_grad()
def swap(model, inputs, sites, donor, *, scale=None, shift=0):
    with ExitStack() as stack:
        for layer, tokens in sites:
            def patch_output(_, args, output, layer=layer, tokens=tokens):
                edited = output.clone()
                if scale is None:
                    edited[tokens - shift, 0] = donor[layer][tokens]
                else:
                    edited[tokens - shift, 0] += scale * donor[layer][tokens]
                return edited

            attn = model.net.stack[layer].variate_mixer.attn
            stack.enter_context(attn.register_forward_hook(patch_output))
        fc, branch = forward_levels(model.net, series(inputs))
    return array(fc), branch


def distributed(model, sample, receiver):
    actual, sham = sample.pair
    a, _, donor, cue_a = attention_trace(model, actual, projected=True)
    b, _, native, cue_b = attention_trace(model, sham, projected=True)
    layers = len(donor)
    patches = torch.arange(len(donor[0]))
    represented = torch.arange(receiver - CONTEXT // 32 + 1, receiver + 1)
    groups = {
        "all_target_output": (range(layers), patches),
        "earlier_tokens": (range(layers), represented[:-1]),
        "receiver_all_layers": (range(layers), represented[-1:]),
        "after_receiver": (range(layers), patches[receiver+1:]),
        "early_layers": (range(4), represented),
        "middle_layers": (range(4, 8), represented),
        "late_layers": (range(8, layers), represented),
    }
    out = []
    for arm, fc in (("aligned", a), ("shifted", b)):
        out.append(record(sample, arm, fc, variant="distributed"))
    for name, (ls, ts) in groups.items():
        sites = [(layer, ts) for layer in ls]
        from_sham, d_b = swap(model, sham, sites, donor)
        from_actual, d_a = swap(model, actual, sites, native)
        forward_delta = {layer: donor[layer] - native[layer] for layer in ls}
        effect = float(sum(forward_delta[i][ts].square().sum() for i in ls).sqrt())
        out.extend([
            record(sample, "recovery", from_sham, variant=name, diff=d_b, state_delta_norm=effect),
            record(sample, "removal", from_actual, variant=name, diff=d_a, state_delta_norm=effect),
        ])
        if name == "all_target_output":
            np.testing.assert_allclose(from_sham, a, rtol=0, atol=1e-5)
            np.testing.assert_allclose(from_actual, b, rtol=0, atol=1e-5)
            noop, _ = swap(model, actual, sites, donor)
            np.testing.assert_allclose(noop, a, rtol=0, atol=1e-5)
        if name == "after_receiver":
            np.testing.assert_allclose(from_sham, b, rtol=0, atol=1e-5)
            np.testing.assert_allclose(from_actual, a, rtol=0, atol=1e-5)
    delta = {i: cue_a[i] - cue_b[i] for i in range(layers)}
    for label, inputs, sign in (("edge_recovery", sham, 1), ("edge_removal", actual, -1), ("edge_add", actual, 1)):
        fc, branch = swap(model, inputs, [(i, represented) for i in range(layers)], delta, scale=sign)
        out.append(record(sample, label, fc, variant="all_projected_edges", diff=branch))
    earlier = [(layer, represented[2:]) for layer in range(layers)]
    control, branch = swap(model, actual, earlier, delta, scale=1, shift=2)
    attributed, attributed_branch = swap(model, actual, earlier, delta, scale=1)
    out.extend([
        record(sample, "edge_add", attributed, variant="matched_patch_support", diff=attributed_branch),
        record(sample, "off_route", control, variant="matched_patch_support", diff=branch),
    ])
    return out


def drop(series, hour, amplitude, width=9):
    # A two-hour fall, a cold minimum, and a gradual recovery.
    shape = np.interp(np.arange(width), [0, 2, width-1], [0, -amplitude, 0])
    stop = min(len(series), hour + width)
    if stop > hour:
        series[hour:stop] += shape[:stop-hour]


def synthetic(rng, index, ctx, lead, lag, amplitude):
    length = ctx + HORIZON
    t = np.arange(length)
    weather = 10 + 3*np.cos(2*np.pi*t/24 + index) + np.cumsum(rng.normal(0, 0.06, length))
    source = 3*np.cos(2*np.pi*t/24 + index) + rng.normal(0, .13, length)
    target = weather.copy()
    for previous in range(lag + 32, ctx - 56, 83):
        drop(target, previous, amplitude)
        drop(source, previous-lag, amplitude)
    native = source.copy()
    drop(target, ctx + lead, amplitude)
    drop(native, ctx + lead - lag, amplitude)
    name = f"synthetic-{index}-{ctx}-{lead}-{lag}-{amplitude}"
    return Sample(name, f"synthetic-{index}", "synthetic", lead, target[ctx:].astype(np.float32),
                  target[:ctx].astype(np.float32), native[None, :ctx].astype(np.float32),
                  source[None, :ctx].astype(np.float32)), native[None].astype(np.float32), source[None].astype(np.float32)


def synthetic_batch(model, *, seeds=(29871, 45403), context=CONTEXT):
    result = []
    for index, seed in enumerate(seeds):
        for lag in (0, 6, 12, 24, 42):
            for amplitude in (4, 8):
                lead = 8
                sample, active, muted = synthetic(np.random.default_rng(seed), index, context, lead, lag, amplitude)
                for layout in ("past", "force_reverse", "force_combine", "neutral_known", "oracle_known", "oracle_forward"):
                    if layout == "oracle_known":
                        actual, sham = ((sample.target, None, x) for x in (active, muted))
                        condition = "neutral_known"
                    elif layout == "oracle_forward":
                        actual, sham = ((sample.target, None, x) for x in (active, muted))
                        condition = "known_forward"
                    else:
                        actual, sham = sample.pair
                        if layout == "neutral_known":
                            actual, sham = known_inputs(actual), known_inputs(sham)
                        condition = layout
                    for arm, inputs in (("aligned", actual), ("shifted", sham)):
                        values, branch = forecast(model, inputs, condition)
                        result.append(record(sample, arm, values, variant=layout, diff=branch,
                                             lag=lag, drop=amplitude, onset_lead=lead + 1,
                                             first_changed_hour=lead-lag+1))
    return result


def estimate(pairs, variants):
    cols = ("cooling_c", "onset_mae_c", "pre_q50_c", "post_q50_c")
    groups = ["case_id", "system", "cohort", *variants]
    p = pairs.pivot(index=groups, columns="arm", values=list(cols))
    values = (p.xs("aligned", axis=1, level="arm") - p.xs("shifted", axis=1, level="arm")).reset_index()
    labels = [*variants, "cohort"]
    records = []
    for key, frame in values.groupby(labels, dropna=False):
        for metric in cols:
            records.append({**dict(zip(labels, key, strict=True)), "metric": metric,
                            **cluster_stats(frame[metric], frame.system)})
    result = pd.DataFrame(records)
    return values, result


def samples(args):
    chosen = pd.read_csv(OUT / "trace_cases.csv")
    if args.scope == "historical":
        from .covariate_front_upwind_history import HISTORY, WIND

        weather = Weather15(HISTORY, external_wind=WIND)
        chosen = pd.read_csv(OUT / "historical_cases.csv")
    else:
        weather = Weather15(args.data)
    spatial = SpatialCases(weather)
    for row in chosen[chosen.split.eq(args.scope)].itertuples(index=False):
        yield grid_sample(spatial, row)
    if args.scope == "discovery":
        vienna = Vienna(args.grid, args.data)
        for row in pilot_cases().itertuples(index=False):
            yield vienna_sample(vienna, row)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("test", choices=["route", "distributed", "synthetic"])
    parser.add_argument("--scope", choices=["discovery", "frozen_replay", "historical"], default="discovery")
    parser.add_argument("--data", type=Path, default=ROOT / "data/austria_15km")
    parser.add_argument("--grid", type=Path, default=ROOT / "data/austria_5km")
    parser.add_argument("--checkpoint", type=Path, default=CHECKPOINT)
    parser.add_argument("--out", type=Path, default=FOLLOWUP)
    parser.add_argument("--threads", type=int, default=2)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(args.threads)
    model = Model(args.checkpoint, 4)
    receiver, _ = model.mapping()
    records, checks = [], {}
    prefix = args.out / f"{args.test}_{args.scope}"
    if args.test == "synthetic":
        records = synthetic_batch(model)
    else:
        for sample in samples(args):
            print(f"{args.test}: {sample.name}", flush=True)
            test = route_pair(model, sample) if args.test == "route" else distributed(model, sample, receiver)
            if args.test == "route" and not checks:
                checks = {"past": preflight(model, series(sample.pair[0])),
                          "known": preflight(model, series(known_inputs(sample.pair[0])))}
            records.extend(test)
            pd.DataFrame(records).to_csv(prefix.with_suffix(".csv"), index=False)
    table = pd.DataFrame(records)
    table.to_csv(prefix.with_suffix(".csv"), index=False)
    if args.test != "distributed":
        context = ["variant"] if args.test == "route" else ["variant", "lag", "drop", "onset_lead", "first_changed_hour"]
        values, estimates = estimate(table, context)
        values.to_csv(prefix.with_name(prefix.name + "_effects.csv"), index=False)
        estimates.to_csv(prefix.with_name(prefix.name + "_estimates.csv"), index=False)
    write_json(prefix.with_name(prefix.name + "_settings.json"),
               {"model": model.settings(), "checkpoint": CHECKPOINT_SHA256, "checks": checks})


if __name__ == "__main__":
    main()
