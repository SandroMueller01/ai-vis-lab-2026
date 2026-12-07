#!/usr/bin/env python3
"""Equalize past-warning embedding deltas while holding the issued target fixed."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from phase2_pair2.pilot.pilot_experiments import CHECKPOINT_REVISION
from phase2_pair2.pilot.run_phase2_pilot import DEFAULT_DATA, save, write_json

from .covariate_front_warning import (
    CACHE,
    CONTEXT,
    EXPERIMENT,
    Model,
    add_drop,
    backgrounds,
    cooling,
    drop_shape,
    history_schedule,
    set_spans,
    spans,
    stage_forecast,
)

# Compare the newest-patch attention peak seen in the sweep with a weaker interior
# slot. Backgrounds 1 and 5 were excluded from the lag sweep used to nominate it.
SLOTS = (2, 10)
BACKGROUNDS = (0, 1, 5)


def compare(model, receiver, base, index, kind):
    origin = CONTEXT + 6
    exact = base.copy()
    starts, _, _, _ = history_schedule(index, 8, "reference")
    flag = np.zeros(len(base), dtype=np.float32)
    set_spans(flag, spans(starts, "Past pulse"))
    for onset in starts:
        add_drop(exact, onset, drop_shape(kind == "INCA background", 6))
    window = slice(origin - CONTEXT, origin)
    temperature = exact[window]
    off = flag[window].copy()
    warning = np.repeat(off[None], 3, axis=0)
    warning[1, -SLOTS[0]] = 1
    warning[2, -SLOTS[1]] = 1
    cases = [model.series(temperature, past=values[None]) for values in warning]
    embedding = model.net.input_patch_embedding
    assert model.net.scaler.binaryaware
    scaled_tokens = []
    embedded_tokens = []
    with (
        embedding.register_forward_pre_hook(lambda _, args: scaled_tokens.append(args[0][1::2].detach().cpu().clone())),
        embedding.register_forward_hook(
            lambda _, args, out: embedded_tokens.append(out[1::2, receiver].detach().cpu().clone())
        ),
    ):
        actual, branches, stage = stage_forecast(model, cases, receiver)
    assert len(scaled_tokens) == len(embedded_tokens) == 1
    scaled, embedded = scaled_tokens[0], embedded_tokens[0]
    assert torch.all(scaled[:, :, 32:] == scaled[:1, :, 32:])
    for row, slot in enumerate(SLOTS, start=1):
        affected = torch.nonzero(scaled[row] != scaled[0])
        torch.testing.assert_close(affected, torch.tensor([[receiver, 32 - slot]]))
        assert (scaled[row, receiver, 32 - slot] - scaled[0, receiver, 32 - slot]).item() == 1.0
    delta = embedded[1:] - embedded[:1]
    norms = delta.norm(dim=1)
    common = norms.prod().sqrt()
    replacements = torch.cat((delta[:1] * 0, delta, delta / norms[:, None] * common))
    forecasts, outputs = [], []
    for edit in replacements:

        def intervene(_, args, out, edit=edit):
            edited = out.clone()
            edited[1, receiver] = edited[1, receiver] + edit.to(edited)
            return edited

        with embedding.register_forward_hook(intervene):
            quantiles, diff, target = stage_forecast(model, cases[:1], receiver)
        np.testing.assert_array_equal(diff, branches[:1])
        forecasts.append(quantiles[0])
        outputs.append(target[0])
    np.testing.assert_allclose(forecasts[:3], actual, atol=0.02, rtol=0)
    return {
        "forecast": np.stack(forecasts),
        "native": actual,
        "receiver": np.stack(outputs),
        "native_receiver": stage,
        "embedding_delta": delta.numpy(),
        "embedding_norm": norms.numpy(),
        "shared_norm": common.item(),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--cache", type=Path, default=CACHE)
    parser.add_argument("--out", type=Path, default=EXPERIMENT)
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=Path.home() / ".cache/huggingface/hub/models--NX-AI--TiRex-2/snapshots" / CHECKPOINT_REVISION,
    )
    args = parser.parse_args()
    torch.set_num_threads(1)
    design = json.loads((args.cache / "design.json").read_text())
    if design["backgrounds"] != 8:
        raise ValueError("The embedding follow-up uses the frozen eight-background design")
    model = Model(args.checkpoint, 4)
    out = []
    for index, kind, identifier, base in backgrounds(args.data, design["backgrounds"]):
        if index not in BACKGROUNDS:
            continue
        result = compare(model, design["receiver"], base, index, kind)
        save(args.cache / f"slot-embedding-{index}.npz", slots=SLOTS, **result)
        median = result["forecast"][1:, 1] - result["forecast"][:1, 1]
        l2 = np.linalg.norm(result["receiver"][1:, 1] - result["receiver"][:1, 1], axis=-1)
        out.append(
            {
                "background": identifier,
                "selection": "discovery" if index == 0 else "follow-up",
                "native_embedding_norms": result["embedding_norm"].tolist(),
                "shared_embedding_norm": result["shared_norm"],
                "cooling_score_change_c": cooling(median).tolist(),
                "mean_absolute_q50_change_c": np.abs(median).mean(axis=-1).tolist(),
                "target_attention_l2": l2.tolist(),
                "any_native_forecast_replay_difference_c": float(
                    np.abs(result["forecast"][:3] - result["native"]).max()
                ),
            }
        )
    write_json(
        args.out / "slot_embedding.json",
        {
            "slots": SLOTS,
            "results": out,
            "array_order": ["native slot 2", "native slot 10", "equalized slot 2", "equalized slot 10"],
        },
    )
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
