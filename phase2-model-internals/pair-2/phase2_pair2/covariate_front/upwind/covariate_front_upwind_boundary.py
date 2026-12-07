"""Intervene on covariate reverse-cell inputs ahead of the forecast receiver."""

import argparse
from contextlib import ExitStack
from hashlib import file_digest
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from phase2_pair2.covariate_front.covariate_front_weather import Weather15, cluster_stats
from phase2_pair2.covariate_front.trace.covariate_front_trace import array, forward_levels
from phase2_pair2.covariate_front.trace.covariate_front_trace_run import CHECKPOINT, ROOT, series
from phase2_pair2.pilot.pilot_experiments import CHECKPOINT_SHA256, Model
from phase2_pair2.pilot.run_phase2_pilot import write_json

from .covariate_front_upwind import grid_sample, record
from .covariate_front_upwind_cases import CONTEXT, SpatialCases
from .covariate_front_upwind_fresh_data import FRESH
from .covariate_front_upwind_hooks import scale_state
from .covariate_front_upwind_route import FOLLOWUP, estimate, known_inputs, route, samples, synthetic
from .covariate_front_upwind_timing import embed, pulse_data
from .covariate_front_upwind_transport import cue_input, replay

REPLICATION_SEEDS = (14207, 28124, 33823, 44619, 57230, 69832, 74177, 88708)


def prefix_hook(prefixes, layer, receiver, replacement, selected):
    calls = 0

    def watch(_, args):
        nonlocal calls
        calls += 1
        if calls != 2:
            return
        (reversed_tokens,) = args
        prior = reversed_tokens.shape[1] - receiver - 1
        prefixes[layer] = reversed_tokens[:, :prior].clone()
        if replacement is not None and layer in selected:
            out = reversed_tokens.clone()
            out[:, :prior] = replacement[layer]
            return (out,)

    return watch


@torch.no_grad()
def reverse_prefix(model, inputs, condition, receiver, fixed, replacement=None, selected=None):
    prefixes = {}
    selected = range(len(model.net.stack)) if selected is None else selected
    with route(model, condition), ExitStack() as stack:
        for i, block in enumerate(model.net.stack):
            stack.enter_context(block.time_mixer.rev_cell.register_forward_pre_hook(
                prefix_hook(prefixes, i, receiver, replacement, selected)
            ))
        values, branch = forward_levels(model.net, series(inputs), fixed_state=fixed)
    assert len(prefixes) == len(model.net.stack)
    return array(values), branch, prefixes


def boundary(model, sample, receiver, *, expanded=False, state_path=None):
    a, b = sample.pair
    fixed, _ = scale_state(model, b)
    arms = ["aligned", "shifted"]
    inputs = dict(zip(arms, (a, b), strict=True))
    neutral = {name: known_inputs(inputs_) for name, inputs_ in inputs.items()}
    donors = {
        label: {arm: reverse_prefix(model, group[arm], condition, receiver, fixed) for arm in arms}
        for label, group, condition in (("missing", inputs, "force_reverse"),
                                         ("neutral", neutral, "neutral_known"))
    }
    if state_path is not None:
        state_path.parent.mkdir(exist_ok=True)
        states = {}
        for condition, by_arm in donors.items():
            for arm, (_, _, prefixes) in by_arm.items():
                for layer, values in prefixes.items():
                    # The forecast patch closest to the receiver is last in reverse order.
                    states[f"{condition}_{arm}_{layer}"] = array(values[:, -1])
                    states[f"{condition}_{arm}_{layer}_norm"] = array(values.square().mean(dim=(0, 2)).sqrt())
        np.savez_compressed(state_path, **states)
    out = []
    for arm in arms:
        with torch.no_grad():
            native, branch = forward_levels(model.net, series(inputs[arm]), fixed_state=fixed)
        out.append(record(sample, arm, array(native), variant="native", diff=branch))
        for label, pairs in donors.items():
            fc, branch, _ = pairs[arm]
            out.append(record(sample, arm, fc, variant=label, diff=branch))
        for source, target in (("neutral", "missing"), ("missing", "neutral")):
            donor = donors[source][arm][2]
            group = inputs if target == "missing" else neutral
            condition = "force_reverse" if target == "missing" else "neutral_known"
            fc, branch, _ = reverse_prefix(model, group[arm], condition, receiver, fixed, donor)
            difference = float(np.abs(fc - donors[source][arm][0]).max())
            np.testing.assert_allclose(fc, donors[source][arm][0], atol=2e-5, rtol=0)
            out.append(record(sample, arm, fc, variant=f"{source}_into_{target}", diff=branch,
                              parity_max_abs_c=difference))
        common = donors["neutral"]["shifted"][2]
        fc, branch, _ = reverse_prefix(model, inputs[arm], "force_reverse", receiver, fixed, common)
        out.append(record(sample, arm, fc, variant="common_neutral_into_missing", diff=branch))
        if not expanded:
            continue
        for label, subset in (("first_layer", range(1)), ("early", range(4)), ("middle", range(4, 8)),
                              ("late", range(8, 12))):
            fc, branch, _ = reverse_prefix(model, inputs[arm], "force_reverse", receiver, fixed,
                                           donors["neutral"][arm][2], subset)
            out.append(record(sample, arm, fc, variant=f"neutral_{label}", diff=branch))
    return out


def pulse_route(model, spatial, row, receiver):
    """Localize the response to a retrospective pulse in the known-input route."""
    sample = grid_sample(spatial, row)
    local, observed, _, common = pulse_data(spatial, row)
    a = cue_input(sample.target, embed(local, observed, int(row.onset), common))
    b = cue_input(sample.target, local)
    fixed, _ = scale_state(model, b)
    natural = {arm: reverse_prefix(model, inputs, "neutral_known", receiver, fixed)
               for arm, inputs in (("aligned", a), ("shifted", b))}
    result = []
    blocked = {}
    for arm, inputs in (("aligned", a), ("shifted", b)):
        native, diff, _ = natural[arm]
        result.append(record(sample, arm, native, variant="native", diff=diff))
        after_block, branch = replay(model, inputs, reverse=False, fixed_state=fixed)
        blocked[arm] = after_block
        result.append(record(sample, arm, after_block, variant="reverse_blocked", diff=branch))
    np.testing.assert_allclose(blocked["aligned"], blocked["shifted"], atol=1e-5, rtol=0)
    for label, layers in (("all", range(12)), ("first", range(1)), ("early", range(4)), ("middle", range(4, 8)),
                          ("late", range(8, 12))):
        for arm, source, inputs in (("recovery", "aligned", b), ("removal", "shifted", a)):
            fc, branch, _ = reverse_prefix(
                model, inputs, "neutral_known", receiver, fixed, natural[source][2], layers
            )
            result.append(record(sample, arm, fc, variant=f"prefix_{label}", diff=branch))
            if label == "all":
                np.testing.assert_allclose(fc, natural[source][0], atol=2e-5, rtol=0)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("scope", choices=["discovery", "synthetic_replay", "frozen_replay", "historical", "fresh",
                                          "pulse_discovery"])
    parser.add_argument("--out", type=Path, default=FOLLOWUP)
    parser.add_argument("--data", type=Path, default=ROOT / "data/austria_15km")
    parser.add_argument("--grid", type=Path, default=ROOT / "data/austria_5km")
    parser.add_argument("--checkpoint", type=Path, default=CHECKPOINT)
    parser.add_argument("--threads", type=int, default=2)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(args.threads)
    model = Model(args.checkpoint, 4)
    receiver, _ = model.mapping()
    out = args.out / f"boundary_{args.scope}"
    records = []
    if args.scope == "pulse_discovery":
        spatial = SpatialCases(Weather15(args.data))
        cases = pd.read_csv(FOLLOWUP.parent / "trace_cases.csv").query("split == 'discovery'")
        for row in cases.itertuples(index=False):
            print(f"Pulse routing: {row.case_id}", flush=True)
            records.extend(pulse_route(model, spatial, row, receiver))
        pd.DataFrame(records).to_csv(out.with_suffix(".csv"), index=False)
        return
    if args.scope == "synthetic_replay":
        batches = (synthetic(np.random.default_rng(seed), i, CONTEXT, 8, 24, 8)[0]
                   for i, seed in enumerate(REPLICATION_SEEDS))
    elif args.scope == "discovery":
        synthetic_cases = [synthetic(np.random.default_rng(seed), i, CONTEXT, 8, 24, 8)[0]
                           for i, seed in enumerate((29871, 45403))]
        batches = [*synthetic_cases, *samples(args)]
    elif args.scope == "fresh":
        spatial = SpatialCases(Weather15(FRESH))
        cases = pd.read_csv(args.out / "fresh_cases.csv")
        batches = (grid_sample(spatial, row) for row in cases.itertuples(index=False))
    else:
        batches = samples(args)
    for sample in batches:
        print(f"Boundary {args.scope}: {sample.name}", flush=True)
        path = args.out / "boundary_states" / f"{args.scope}_{sample.name}.npz" if args.scope == "fresh" else None
        records.extend(boundary(model, sample, receiver, expanded=args.scope == "discovery", state_path=path))
        pd.DataFrame(records).to_csv(out.with_suffix(".csv"), index=False)
    effects, summaries = estimate(pd.DataFrame(records), ["variant"])
    effects.to_csv(out.with_name(out.name + "_effects.csv"), index=False)
    summaries.to_csv(out.with_name(out.name + "_estimates.csv"), index=False)
    counters = []
    for metric in ("cooling_c", "onset_mae_c", "pre_q50_c", "post_q50_c"):
        joined = effects.pivot(index=["case_id", "system", "cohort"], columns="variant", values=metric).reset_index()
        for variant in ("neutral", "common_neutral_into_missing"):
            for reference in ("missing", "native"):
                for cohort, group in joined.groupby("cohort"):
                    counters.append({"variant": variant, "reference": reference, "cohort": cohort, "metric": metric,
                                     **cluster_stats(group[variant] - group[reference], group.system)})
    pd.DataFrame(counters).to_csv(out.with_name(out.name + "_interactions.csv"), index=False)
    with Path(__file__).open("rb") as stream:
        checksum = file_digest(stream, "sha256").hexdigest()
    write_json(out.with_name(out.name + "_settings.json"),
               {"model": model.settings(), "checkpoint": CHECKPOINT_SHA256, "code_sha256": checksum,
                "synthetic_replay_seeds": list(REPLICATION_SEEDS) if args.scope == "synthetic_replay" else [],
                "target_onset_hour": 8, "synthetic_upwind_lead_hours": 24, "neutral_future_value": 0})


if __name__ == "__main__":
    main()
