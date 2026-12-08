"""Check whether target-only q50 uses partial local cooling before issue."""

import os
from unittest.mock import patch

os.environ.setdefault("TORCHDYNAMO_DISABLE", "1")

import numpy as np
import pandas as pd
import torch

from phase2_pair2._32_root_cause.core import ExperimentModel
from phase2_pair2._32_root_cause.saliency import scaled_with_fixed_state
from phase2_pair2.covariate_front.generalization.covariate_front_generalization import CONTEXT, DEV
from phase2_pair2.covariate_front.trace.covariate_front_trace import Q50
from phase2_pair2.covariate_front.trace.covariate_front_trace_run import CHECKPOINT
from phase2_pair2.pilot.tirex2_internal_maps import finite_scale

from .covariate_front_grid_internals import EVIDENCE, LEADS, front_metrics, native_grid, starts

SEED = 681022


@torch.no_grad()
def edit_target(model, observed, shifted, receiver):
    original = model.prepare([observed])
    donor_branch = bool(original[3]["diff_masks"][0][0])
    placebo = model.prepare([shifted], branch=donor_branch)
    torch.testing.assert_close(original[1]["x"].isfinite(), placebo[1]["x"].isfinite())
    _, state = finite_scale(model.net.scaler, original[1]["x"])
    curves, nodes = {}, {}
    net = model.net
    with patch.object(net.scaler, "scale", lambda x: scaled_with_fixed_state(net.scaler, x, state)):
        for name, prepared in (("original", original), ("shifted", placebo)):
            def capture(_, args, output, name=name):
                nodes[name] = output[:, receiver].clone()

            with net.stack_out_norm.register_forward_hook(capture):
                curves[name] = model.predict_prepared(prepared)[0, Q50, :24].numpy()
        for name, donor, prepared in (("restored", "original", placebo), ("removed", "shifted", original)):
            def replace(_, args, output, donor=donor):
                changed = output.clone()
                changed[:, receiver] = nodes[donor]
                return changed

            with net.stack_out_norm.register_forward_hook(replace):
                curves[name] = model.predict_prepared(prepared)[0, Q50, :24].numpy()
    return curves


def main():
    rows = starts(DEV)
    subset = rows.loc[rows.kind.eq("front") & rows.onset.le(6) & ~rows.local_visible
                      & rows.lc_3h.between(-3, -1) & rows.lc_anomaly.le(-.7)]
    sample = subset.sample(frac=1, random_state=SEED).drop_duplicates("system").head(24)
    wide = native_grid(DEV)
    torch.set_num_threads(1)
    model = ExperimentModel(CHECKPOINT, 4)
    receiver, _ = model.mapping()
    out = []
    for row in sample.itertuples(index=False):
        column = wide[row.point_id].to_numpy(np.float32)
        target = column[row.o-CONTEXT:row.o].copy()
        other = target.copy()
        prior = target[-28:-24]
        if not np.isfinite(prior).all():
            continue
        # Apply the previous day's change over the last three hours after matching the issue level.
        other[-4:-1] = target[-1] + prior[:-1] - prior[-1]
        truth = column[row.o:row.o+24]
        values = edit_target(model, target, other, receiver)
        for arm, curve in values.items():
            own = other if arm in ("shifted", "restored") else target
            onset, mae, bias, status = front_metrics(own[None], curve[None], truth[None], np.array([row.onset]))
            out.append({"start_id": row.start_id, "system": row.system, "block": row.block,
                        "observed_onset": row.onset, "arm": arm, "onset": onset[0], "mae": mae[0],
                        "bias": bias[0], "status": status[0],
                        **dict(zip(LEADS, curve, strict=True))})
    output = pd.DataFrame(out)
    if output.empty:
        raise ValueError("No visible precursor cases with matched support")
    pivot = output.pivot(index="start_id", columns="arm", values=LEADS)
    for a, b in (("original", "restored"), ("shifted", "removed")):
        np.testing.assert_allclose(pivot.xs(a, axis=1, level="arm"), pivot.xs(b, axis=1, level="arm"),
                                   atol=1e-4, rtol=0)
    output.to_csv(EVIDENCE / "target-only-precursor.csv", index=False)


if __name__ == "__main__":
    main()
