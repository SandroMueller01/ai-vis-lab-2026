"""Confirm a late covariate-to-target cut ranked on the detailed discovery case."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from phase2_pair2.covariate_front.covariate_front_weather import Weather15
from phase2_pair2.pilot.pilot_experiments import Model
from phase2_pair2.pilot.run_phase2_pilot import write_json

from .covariate_front_trace import (
    FAMILIES,
    Q50,
    array,
    aten_contributions,
    cooling,
    forward_levels,
    latest_rows,
    preflight,
    recurrent_details,
    reverse_block,
)
from .covariate_front_trace_run import CACHE, CHECKPOINT, OUT, ROOT, front_inputs, series

RECEIVER = 63


def freeze(args):
    examples = []
    cases = pd.read_csv(args.out / "trace_cases.csv")
    case = cases[cases.split.eq("discovery")].case_id.iloc[0]
    for family in FAMILIES:
        with np.load(args.cache / f"{case}_{family}.npz") as pack:
            by_layer = {int(key.rsplit("_", 1)[-1]): np.abs(pack[key][RECEIVER].sum())
                        for key in pack if key.startswith("attention_projected_")}
            examples.append(pd.Series(by_layer, name=family))
    scores = pd.concat(examples, axis=1)
    # Normalize within each family before ranking a single common candidate.
    rank = scores.rank(ascending=False).mean(axis=1)
    choice = int(rank.sort_values(kind="stable").index[0])
    path = args.out / "late_cut_protocol.json"
    frozen = {
        "discovery_case": case, "layer": choice, "receiver": RECEIVER,
        "ranking": "mean within-family absolute cooling projection rank at the receiver",
        "projection_c_at_receiver": {str(k): {f: float(v) for f, v in rows.items()}
                                     for k, rows in scores.iterrows()},
        "primary_contrast": "cue versus sham; target receiver receives the matched donor difference in covariate values only",
        "sham": "same projected contribution moved two tokens earlier",
        "minimum_effect_c": .2,
        "synthetic_replays": ["evidence-0", "evidence-4"],
    }
    if path.exists() and json.loads(path.read_text()) != frozen:
        raise ValueError(f"{path} differs from prospective protocol")
    write_json(path, frozen)


@torch.no_grad()
def donor_and_forecast(model, attention, ts):
    captured = []
    sl = slice(RECEIVER, RECEIVER + 1)

    def capture(mod, args, kwargs, output):
        _, _, contribution = aten_contributions(
            mod, args[0][sl], kwargs["group_vector"], kwargs["target_mask"], output[sl]
        )
        captured.append(contribution[0, :, 0, 1:].sum((0, 1)))

    with attention.register_forward_hook(capture, with_kwargs=True):
        fc, branch = forward_levels(model.net, ts)
    return fc, branch, captured[0]


@torch.no_grad()
def change(model, attention, ts, delta, token):
    def edit(_, args, out):
        data = out.clone()
        data[token, 0] += delta
        return data

    with attention.register_forward_hook(edit):
        return forward_levels(model.net, ts)


def cut(model, actual, sham, layer, *, synthetic=False):
    net = model.net
    attention = net.stack[layer].variate_mixer.attn
    cue, control = series(actual), series(sham)
    ac, ba, pa = donor_and_forecast(model, attention, cue)
    sc, _bs, ps = donor_and_forecast(model, attention, control)
    delta = pa - ps
    observed = {
        "natural": (ac, ba, sc),
        "recovery": (*change(model, attention, control, delta, RECEIVER), sc),
        "removal": (*change(model, attention, cue, -delta, RECEIVER), ac),
        "sham_site": (*change(model, attention, control, delta, RECEIVER - 2), sc),
    }
    noop, _ = change(model, attention, control, torch.zeros_like(delta), RECEIVER)
    torch.testing.assert_close(noop, sc, atol=3e-4, rtol=3e-4)
    if synthetic:
        blocked_cue, blocked_branch = reverse_block(model, cue)
        blocked_sham, _ = reverse_block(model, control)
        observed["reverse_block"] = blocked_cue, blocked_branch, blocked_sham
    results = []
    for arm, (fc, branch, base) in observed.items():
        response = array(fc[Q50] - base[Q50])
        results.append({
            "layer": layer, "arm": arm, "delta_cooling_c": float(cooling(response)),
            "differenced": branch, "contribution_rms": float(delta.square().mean().sqrt()),
            **{f"lead_{h}_delta_c": float(response[h - 1]) for h in range(1, 25)},
        })
    return results


def warning_examples(cache):
    for identifier in ("evidence-0", "evidence-4"):
        path = cache.parent / "warning" / f"{identifier}.npz"
        with np.load(path) as arrays:
            s = arrays["settings"]
            match = (s["variant"] == "reference") & (s["count"] == 16) & (s["route"] == "Future warning") & (
                s["pairing"] == "paired"
            )
            on = np.flatnonzero(match & s["active"]).item()
            off = np.flatnonzero(match & ~s["active"]).item()
            assert np.array_equal(arrays["history"][on], arrays["history"][off], equal_nan=True)
            a = (arrays["history"][on], None, arrays["flag"][on][None])
            b = (arrays["history"][off], None, arrays["flag"][off][None])
            yield identifier, a, b


@torch.no_grad()
def audit_quantile_ordering(model, args):
    """Distinguish raw head quantile disagreements from sorted public output."""
    cases = pd.read_csv(args.out / "trace_cases.csv")
    case = next(cases[cases.split.eq("discovery")].itertuples(index=False))
    weather = Weather15(args.data)
    samples = [(case.case_id, f, *front_inputs(weather, case, f)) for f in FAMILIES]
    samples.extend((name, "future_warning", a, b) for name, a, b in warning_examples(args.cache))
    records = []
    for case_id, family, actual, sham in samples:
        raw = []
        final = []

        def capture(_, _args, tensor, raw=raw):
            # One receiver emits native +1…+32; only the 24 forecast leads are scored.
            raw.append(array(tensor[0, RECEIVER]).reshape(len(model.net.quantiles), 32)[:, :24])

        with model.net.output_patch_embedding.register_forward_hook(capture):
            branches = []
            for inputs in (actual, sham):
                levels, branch = forward_levels(model.net, series(inputs))
                final.append(array(levels))
                branches.append(branch)
        for arm, patch, output, diff in zip(("actual", "sham"), raw, final, branches, strict=True):
            raw_crosses = np.diff(patch, axis=0) < 0
            records.append({
                "case_id": case_id, "family": family, "arm": arm, "differenced": diff,
                "raw_adjacent_quantile_crossings": int(raw_crosses.sum()),
                "raw_leads_with_any_crossing": int(raw_crosses.any(0).sum()),
                "raw_median_channel_changed_rank_at_leads": int((patch.argsort(axis=0)[Q50] != Q50).sum()),
                "final_sorted_adjacent_quantile_crossings": int((np.diff(output, axis=0) < 0).sum()),
            })
    pd.DataFrame(records).to_csv(args.out / "quantile_order_audit.csv", index=False)
    target, past, _ = front_inputs(weather, case, "pressure")[0]
    _, _, known = front_inputs(weather, case, "future_warning")[0]
    ramp = np.linspace(-50, 50, len(target), dtype=np.float32)
    probe = series((target + ramp, past, known))
    # preflight enables gradients in its wrapper. Restore global grad for that check.
    with torch.enable_grad():
        qa = preflight(model, probe)
    if not qa["diff"]:
        raise ValueError("Synthetic trend did not exercise the differencing branch")
    traced = latest_rows(model, probe, detail=True)
    _, reconstruction = recurrent_details(traced, RECEIVER)
    write_json(args.out / "differenced_preflight.json", {
        "case_id": case.case_id, "inputs": "weather target with a strong added ramp, past pressure and future marker",
        **qa, "reconstruction_max_error": reconstruction,
    })


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["freeze", "run", "audit"])
    parser.add_argument("--out", type=Path, default=OUT)
    parser.add_argument("--cache", type=Path, default=CACHE)
    parser.add_argument("--data", type=Path, default=ROOT / "data/austria_15km")
    parser.add_argument("--checkpoint", type=Path, default=CHECKPOINT)
    parser.add_argument("--scope", choices=["discovery", "confirmation", "synthetic"], default="discovery")
    parser.add_argument("--threads", type=int, default=1)
    args = parser.parse_args()
    if args.command == "freeze":
        freeze(args)
        return
    layer = json.loads((args.out / "late_cut_protocol.json").read_text())["layer"]
    torch.set_num_threads(args.threads)
    model = Model(args.checkpoint, 4)
    if args.command == "audit":
        audit_quantile_ordering(model, args)
        return
    path = args.out / f"late_cut_{args.scope}.csv"
    records = pd.read_csv(path).to_dict("records") if path.exists() else []
    finished = {(i["case_id"], i["family"]) for i in records}

    def replay(case_id, family, a, b, system):
        if (case_id, family) in finished:
            return
        print(f"Layer {layer} {case_id} {family}", flush=True)
        for record in cut(model, a, b, layer, synthetic=args.scope == "synthetic"):
            records.append({
                "case_id": case_id, "family": family, "system": system, "split": args.scope, **record
            })
        temp = path.with_suffix(".tmp")
        pd.DataFrame(records).to_csv(temp, index=False)
        temp.replace(path)

    if args.scope == "synthetic":
        for name, a, b in warning_examples(args.cache):
            replay(name, "future_warning", a, b, name)
        return
    weather = Weather15(args.data)
    cases = pd.read_csv(args.out / "trace_cases.csv")
    for case in cases[cases.split.eq(args.scope)].itertuples(index=False):
        for family in FAMILIES:
            recoil = front_inputs(weather, case, family)
            replay(case.case_id, family, *recoil, case.system)


if __name__ == "__main__":
    main()
