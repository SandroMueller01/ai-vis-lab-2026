"""Measure how matched western weather rows alter an upstream cue's transfer."""

import argparse
from contextlib import ExitStack
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from phase2_pair2.covariate_front.covariate_front_vienna import Vienna
from phase2_pair2.pilot.pilot_experiments import CHECKPOINT_SHA256, Model
from phase2_pair2.pilot.run_phase2_pilot import write_json

from .covariate_front_trace import HORIZON, Q50, array, aten_contributions, forward_levels
from .covariate_front_trace_run import CHECKPOINT, OUT, ROOT, series

CONTEXT = 672
RECEIVER = 63
PROTOCOL = {
    "context_hours": CONTEXT,
    "lead_at_reported_drop": 13,
    "selection": "Vienna cases with observed cooling upwind, local cooling still absent, and a matched weather-system split.",
    "cue": "three issuance-time upwind trailing three-hour temperature changes, aligned versus 24h earlier on the most recent 24h, taking the common mask",
    "background": "cue alone, or with the same 27 variables as the A3b western replay, or those rows shifted 24h earlier",
    "contrast": "within each background compare the same upstream cue rows against their time-shifted sham",
    "checkpoint_sha256": CHECKPOINT_SHA256,
}


@torch.no_grad()
def receiver_contributions(model, inputs, cue_rows):
    """Inspect one token to limit memory with 30 input covariates."""
    captured = []
    with ExitStack() as stack:
        for index, block in enumerate(model.net.stack):
            def record(module, args, kwargs, output, index=index):
                window = slice(RECEIVER, RECEIVER + 1)
                _, weights, contributions = aten_contributions(
                    module, args[0][window], kwargs["group_vector"], kwargs["target_mask"], output[window]
                )
                cue_total = contributions[0, :, 0, cue_rows, :].sum((0, 1))
                captured.append((index, array(cue_total), float(weights[0, :, 0, cue_rows].sum(-1).mean())))

            stack.enter_context(block.variate_mixer.attn.register_forward_hook(record, with_kwargs=True))
        fc, branch = forward_levels(model.net, series(inputs))
    return array(fc[Q50]), branch, captured


def common_support(early, later):
    mask = np.isfinite(early) & np.isfinite(later)
    return np.where(mask, early, np.nan), np.where(mask, later, np.nan)


def compare(model, case, vienna):
    target, timeline = vienna.inputs(case.drop_time, CONTEXT + 24, controls=True)
    target = target[-CONTEXT:]
    cue = timeline["upwind_cooling"][:, -CONTEXT:].copy()
    shifted = timeline["shifted_upwind_cooling"][:, -CONTEXT:].copy()
    cue[:, -24:], shifted[:, -24:] = common_support(cue[:, -24:], shifted[:, -24:])
    shifted[:, :-24] = cue[:, :-24]
    western = timeline["west_weather"]
    background, altered = common_support(western[:, -CONTEXT:], western[:, :CONTEXT])
    comparisons = []
    for label, weather in (("cooling_alone", np.empty((0, CONTEXT))), ("plus_western_weather", background),
                           ("plus_shifted_western_weather", altered)):
        donor = np.concatenate((weather, cue))
        sham = np.concatenate((weather, shifted))
        np.testing.assert_array_equal(np.isfinite(donor), np.isfinite(sham))
        ids = np.arange(len(weather) + 1, len(weather) + 1 + len(cue))
        level, branch, trace = receiver_contributions(model, (target, donor, None), ids)
        control, control_branch, control_trace = receiver_contributions(model, (target, sham, None), ids)
        for (i, vector, weight), (j, base, base_weight) in zip(trace, control_trace, strict=True):
            assert i == j
            comparisons.append({
                "rank": case.rank, "split": case.split, "system": case.system, "arm": label, "layer": i,
                "original_weather_rows": len(weather), "upstream_rows": len(cue),
                "cooling_attention_mass_aligned": weight, "cooling_attention_mass_shifted": base_weight,
                "cue_contribution_delta_rms": np.sqrt(np.mean((vector-base)**2)),
                "q50_delta_drop_c": level[12] - control[12], "diff_aligned": branch, "diff_shifted": control_branch,
                **{f"lead_{h}_delta_c": level[h-1] - control[h-1] for h in range(1, HORIZON+1)},
            })
    return comparisons


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=OUT)
    parser.add_argument("--cases", type=Path, default=OUT.parent / "vienna/cases.csv")
    parser.add_argument("--grid", type=Path, default=ROOT / "data/austria_5km")
    parser.add_argument("--grid15", type=Path, default=ROOT / "data/austria_15km")
    parser.add_argument("--checkpoint", type=Path, default=CHECKPOINT)
    parser.add_argument("--threads", type=int, default=1)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    cases = pd.read_csv(args.cases, parse_dates=["drop_time"])
    cases = cases[cases.upwind_cooling_observed & ~cases.local_cooling_observed &
                  cases.split.isin(["discovery", "confirmation"])].sort_values("split", ascending=False)
    write_json(args.out / "vienna_transfer_protocol.json", {**PROTOCOL, "ranks": cases["rank"].tolist()})
    torch.set_num_threads(args.threads)
    model = Model(args.checkpoint, 4)
    vienna = Vienna(args.grid, args.grid15)
    records = []
    for case in cases.itertuples(index=False):
        print(f"Tracing Vienna case {case.rank}", flush=True)
        records.extend(compare(model, case, vienna))
    pd.DataFrame(records).to_csv(args.out / "vienna_transfer.csv", index=False)


if __name__ == "__main__":
    main()
