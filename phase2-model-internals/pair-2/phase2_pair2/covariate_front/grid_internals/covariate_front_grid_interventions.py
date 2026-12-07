"""Run matched past-input and retrospective pulse edits on frozen starts."""

import argparse
import json
from pathlib import Path
from time import perf_counter
from types import SimpleNamespace

import numpy as np
import pandas as pd
import torch

from phase2_pair2.covariate_front.generalization.covariate_front_generalization import (
    CONTEXT,
    DEV,
    HORIZON,
    OUT,
    Grid,
    angle_diff,
    frozen_design,
    pool,
    sha,
    verify_archive,
    write_json,
)
from phase2_pair2.covariate_front.trace.covariate_front_trace import Q50, array, forward_levels, routing
from phase2_pair2.covariate_front.trace.covariate_front_trace_run import CHECKPOINT, series
from phase2_pair2.covariate_front.upwind.covariate_front_upwind_boundary import reverse_prefix
from phase2_pair2.covariate_front.upwind.covariate_front_upwind_hooks import attention_edits, capture, edit, scale_state
from phase2_pair2.covariate_front.upwind.covariate_front_upwind_route import known_inputs, swap
from phase2_pair2.covariate_front.upwind.covariate_front_upwind_timing import OFFSETS, embed, pulse_data
from phase2_pair2.covariate_front.upwind.covariate_front_upwind_transport import cue_input, replay
from phase2_pair2.pilot.pilot_experiments import CHECKPOINT_SHA256, Model
from phase2_pair2.source_provenance import source_digest

from .covariate_front_grid_internals import (
    ARCHIVES,
    EVIDENCE,
    LEADS,
    TRUTH,
    WORK,
    front_metrics,
    starts,
)

SEED = 479612
OFFSET = 3
MINIMUM = 0.20


def native_files(work, archive):
    root = work / "native" / archive
    return sorted(root.glob("*/*/*.parquet"))


def draw(rows, n, keys, seed):
    groups = list(rows.groupby(keys, dropna=False, sort=True))
    sizes = np.array([len(group) for _, group in groups])
    budget = min(n, len(rows))
    count = np.ones(len(groups), dtype=int)
    if len(groups) > budget:
        raise ValueError(f"{budget} draws cannot cover {len(groups)} sampling strata")
    priority = np.sqrt(np.array([group.target_weight.sum() for _, group in groups]))
    while count.sum() < budget:
        count[np.argmax(np.where(count < sizes, priority / (1 + count), -1))] += 1
    rng = np.random.default_rng(seed)
    output = []
    for stratum, ((_, group), size, take) in enumerate(zip(groups, sizes, count, strict=True)):
        ordered = group.sort_values(["system", "issue_hour", "point_id"])
        selection = np.floor((np.arange(take) + rng.uniform()) * size / take).astype(int)
        output.append(ordered.iloc[selection].assign(
            stratum=stratum, stratum_size=size, stratum_draws=take, sample_p=take/size))
    sample = pd.concat(output).sort_values(["issue_hour", "point_id"])
    return sample.assign(model_weight=sample.target_weight/sample.sample_p)


def sample(archive, work, n, stage):
    rows = starts(archive)
    probes = pd.read_parquet(work / "probes" / f"{archive}.parquet",
                             columns=["start_id", "thermal_clock"])
    rows = rows.merge(probes, validate="one_to_one", on="start_id")
    rows["has_cue"] = rows.cue_age_h.notna()
    rows["rule_accepted"] = rows.fitted_arrival.notna()
    rows["verified_band"] = rows.lead.fillna("quiet")
    keys = ["verified_band", "has_cue", "rule_accepted"]
    if stage == "confirmation":
        native = pd.concat([pd.read_parquet(path, columns=["start_id", "native_status"])
                            for path in native_files(work, archive)])
        rows = rows.merge(native, how="left", validate="one_to_one", on="start_id")
        if rows.loc[rows.kind.eq("front"), "native_status"].isna().any():
            raise ValueError(f"Native front replay incomplete for {archive}")
        rows["native_status"] = rows.native_status.fillna("quiet")
        keys = ["region", "target_class", "verified_band", "has_cue", "native_status"]
        front = rows.kind.eq("front")
        quiet_draws = round(n * .28)
        a = draw(rows.loc[front], n-quiet_draws, keys, SEED + ARCHIVES.index(archive))
        b = draw(rows.loc[~front], quiet_draws, keys, SEED + ARCHIVES.index(archive) + 71)
        return pd.concat((a, b)).sort_values(["issue_hour", "point_id"])
    return draw(rows, n, keys, SEED + ARCHIVES.index(archive))


def past_input(grid, row, target, col):
    j = row.o
    geom = grid.geometry(col)
    source = None
    if np.isfinite(row.cue_source_id):
        source = grid.cols[int(row.cue_source_id)]
    elif row.wind_speed_ms >= .5:
        candidates, _ = pool(grid, j, geom, row.wind_from)
        if len(candidates.nodes):
            source = candidates.nodes[np.argmin(abs(geom[0][candidates.nodes] - 90))]
    if source is None:
        return None, {}
    a = grid.temp[j-CONTEXT:j, source].copy()
    b = a.copy()
    prev = grid.temp[j-88:j-24, source]
    common = np.isfinite(a[-64:]) & np.isfinite(prev)
    if common.sum() < 58:
        return None, {}
    a[-64:] = np.where(common, a[-64:], np.nan)
    b[-64:] = np.where(common, prev, np.nan)
    assert np.array_equal(np.isfinite(a), np.isfinite(b))
    pairs = ((target, a[None], None), (target, b[None], None))
    meta = {"past_source": int(grid.ids[source]), "source_km": geom[0][source],
            "source_angle": angle_diff(geom[1][source], row.wind_from), "source_common_hours": int(common.sum()),
            "past_rms": float(np.sqrt(np.mean((a[-64:][common]-b[-64:][common])**2)))}
    return pairs, meta


@torch.no_grad()
def q50(model, inputs, fixed=None):
    forecast, _ = forward_levels(model.net, series(inputs), fixed_state=fixed)
    return array(forecast[Q50])


def assert_gap(a, b, atol=3e-5):
    np.testing.assert_allclose(a, b, atol=atol, rtol=0)
    return float(abs(a-b).max())


def checks(model, inputs, prediction):
    state = routing(model.net, series(inputs))
    raw, _, target, known, _ = state
    assert target.tolist() == [True] + [False]*(len(raw)-1)
    assert not raw[target, -model.net.future_len:].isfinite().any()
    assert known.sum().item() == (0 if inputs[2] is None else len(inputs[2]))
    public, _ = model.forecast([series(inputs)], [Q50])
    return assert_gap(public[0, 0], prediction, atol=1e-3)


def past_edits(model, pair, receiver, *, expanded=False, edges=False, preflight=False):
    a, b = pair
    fixed, differenced = scale_state(model, b)
    raw_a, _, _, _, branch_a = routing(model.net, series(a))
    raw_b, _, _, _, branch_b = routing(model.net, series(b))
    assert branch_a == branch_b == differenced
    assert torch.equal(raw_a.isfinite(), raw_b.isfinite())
    torch.testing.assert_close(raw_a[0], raw_b[0], equal_nan=True)
    tokens = torch.arange(receiver-1, receiver+1)
    off = tokens-2
    probes = torch.cat((off, tokens))
    if expanded or edges or preflight:
        A = capture(model, a, probes, 0, 0, fixed_state=fixed)
        B = capture(model, b, probes, 0, 0, fixed_state=fixed)
        curves = {"past_observed": A[0][Q50], "past_shifted": B[0][Q50]}
    else:
        A = B = None
        curves = {"past_observed": q50(model, a, fixed), "past_shifted": q50(model, b, fixed)}
    curves.update(past_observed_native_scale=q50(model, a), past_shifted_native_scale=q50(model, b))
    trace = {}
    if A is not None:
        layers = tuple(A[2])
        modules = A[5]
        for stage in ("scaled_patch", "embedding", "temporal_0", "temporal_3", "temporal_7",
                      "temporal_11", "pre_head", "raw"):
            m = 0 if stage in ("pre_head", "raw") else 1
            lhs, rhs = A[3][stage][m, -2:], B[3][stage][m, -2:]
            trace[f"{stage}_relative_rms"] = float(
                (lhs-rhs).square().mean().sqrt()/rhs.square().mean().sqrt().clamp_min(1e-6))
        directions = ((b, A, B, 1, "recovery"), (a, B, A, -1, "removal"))
        for inputs, donor, recipient, _, arm in directions:
            def patch(name, rows, at, delta):
                return (*modules[name], rows, at, delta)
            if expanded:
                for name, row_index in (("embedding", 1), ("temporal_0", 1), ("pre_head", 0)):
                    delta = donor[3][name][row_index:row_index+1, -2:] - recipient[3][name][row_index:row_index+1, -2:]
                    curves[f"{name}_{arm}"] = edit(model, inputs, [
                        patch(name, [row_index], tokens, delta)
                    ], fixed_state=fixed)[0][Q50]
            projected = []
            off_route = []
            for layer in layers:
                delta = donor[2][layer].cue([1])[-2:] - recipient[2][layer].cue([1])[-2:]
                projected.append(patch(f"attention_{layer}", [0], tokens, delta[None]))
                off_route.append(patch(f"attention_{layer}", [0], off, delta[None]))
                if arm == "recovery":
                    trace[f"edge_{layer}_delta_rms"] = float(delta.square().mean().sqrt())
                    trace[f"edge_{layer}_absolute_rms"] = float(A[2][layer].cue([1])[-2:].square().mean().sqrt())
                    trace[f"edge_{layer}_mass"] = float(A[2][layer].mass([1])[-2:].mean())
            curves[f"edge_{arm}"] = edit(model, inputs, projected, fixed_state=fixed)[0][Q50]
            curves[f"off_route_{arm}"] = edit(model, inputs, off_route, fixed_state=fixed)[0][Q50]
            if expanded:
                for kind in ("mass", "values"):
                    ops = []
                    for layer in layers:
                        delta, _ = attention_edits(model, layer, recipient[2][layer], donor[2][layer], [1], [1])
                        ops.append(patch(f"attention_{layer}", [0], tokens, delta[kind][-2:][None]))
                    curves[f"{kind}_{arm}"] = edit(model, inputs, ops, fixed_state=fixed)[0][Q50]
    if expanded:
        for inputs, name in ((a, "observed"), (b, "shifted")):
            forced, _, _ = reverse_prefix(model, inputs, "force_reverse", receiver, fixed)
            curves[f"forced_{name}"] = forced[Q50]
            neutral = known_inputs(inputs)
            curve, _, prefixes = reverse_prefix(model, neutral, "neutral_known", receiver, fixed)
            curves[f"neutral_{name}"] = curve[Q50]
            if name == "shifted":
                common_prefix = prefixes
        for inputs, name in ((a, "observed"), (b, "shifted")):
            curve, _, _ = reverse_prefix(model, inputs, "force_reverse", receiver, fixed, common_prefix)
            curves[f"common_prefix_{name}"] = curve[Q50]
    if preflight:
        from phase2_pair2.covariate_front.upwind.covariate_front_upwind_route import attention_trace
        y_a, _, donor, _ = attention_trace(model, a)
        y_b, _, recipient, _ = attention_trace(model, b)
        full = torch.arange(next(iter(donor.values())).shape[0])
        all_tokens = [(layer, full) for layer in donor]
        post_tokens = [(layer, full[full > receiver]) for layer in donor]
        trace["wrapper_past_gap"] = checks(model, a, y_a[Q50])
        trace["whole_target_recovery_gap"] = assert_gap(swap(model, b, all_tokens, donor)[0][Q50], y_a[Q50])
        trace["whole_target_removal_gap"] = assert_gap(swap(model, a, all_tokens, recipient)[0][Q50], y_b[Q50])
        trace["same_state_gap"] = assert_gap(swap(model, a, all_tokens, donor)[0][Q50], y_a[Q50])
        trace["post_receiver_gap"] = assert_gap(swap(model, b, post_tokens, donor)[0][Q50], y_b[Q50])
        trace["hook_cleanup_gap"] = assert_gap(q50(model, a), y_a[Q50])
    return curves, trace


def pulse_inputs(grid, row, target, col):
    if not np.isfinite(row.cue_source_id):
        return {}, {}
    j = row.o
    donor = grid.cols[int(row.cue_source_id)]
    age = int(row.cue_age_h)
    source_hours = j-age+OFFSETS
    local, observed, shifted, common = pulse_data(
        grid, SimpleNamespace(selected_up=donor, o=j, col=col, cue_arrival=-age))
    assert (source_hours[common] < j).all()
    fitted = int(np.clip(np.round(row.thermal_clock), 1, 12)) - 1
    center = int(row.onset) - 1 if row.kind == "front" else fitted
    clocks = {"fitted": fitted, "center": center, "early": center-OFFSET, "late": center+OFFSET}
    issuance_support = common & (fitted + OFFSETS >= 0) & (fitted + OFFSETS < HORIZON)
    if not np.any(abs(observed[issuance_support]-shifted[issuance_support]) > 1e-6):
        return {}, {}
    arms = {"pulse_empty": cue_input(target, local)}
    arms.update({
        f"pulse_issuance_{arm}": cue_input(target, embed(local, values, fitted, issuance_support))
        for arm, values in (("observed", observed), ("shifted", shifted))
    })
    meta = {"issuance_pulse_hours": int(issuance_support.sum()), "pulse_launched_at": fitted+1}
    for clock in clocks.values():
        dst = clock + OFFSETS
        common &= (dst >= 0) & (dst < HORIZON)
    if not np.any(abs(observed[common]-shifted[common]) > 1e-6):
        return arms, meta
    meta.update(pulse_hours=int(common.sum()), pulse_rms=float(np.sqrt(np.mean(observed[common]**2))),
                pulse_center=center+1, pulse_zero_offset_supported=bool(common[OFFSETS == 0].item()))
    arms.update({
        f"pulse_{name}_{arm}": cue_input(target, embed(local, values, clock, common))
        for name, clock in clocks.items()
        for arm, values in (("observed", observed), ("shifted", shifted))
    })
    return arms, meta



def pulse_edits(model, grid, row, target, col, receiver, native, *, expanded=False, preflight=False):
    inputs, meta = pulse_inputs(grid, row, target, col)
    if not inputs:
        return {}, {}
    empty = inputs.pop("pulse_empty")
    fixed, _ = scale_state(model, empty)
    baseline = q50(model, empty, fixed)
    curves = {name: native + (q50(model, arm, fixed)-baseline) for name, arm in inputs.items()}
    if (expanded or preflight) and "pulse_center_observed" in inputs:
        a, b = [inputs[f"pulse_center_{arm}"] for arm in ("observed", "shifted")]
        natural = [reverse_prefix(model, item, "neutral_known", receiver, fixed) for item in (a, b)]
        blocked = [replay(model, item, reverse=False, fixed_state=fixed)[0][Q50] for item in (a, b)]
        meta["blocked_gap"] = assert_gap(*blocked)
        blocked_empty = replay(model, empty, reverse=False, fixed_state=fixed)[0][Q50]
        for name, values in zip(("observed", "shifted"), blocked, strict=True):
            curves[f"pulse_blocked_{name}"] = native + (values-blocked_empty)
        for label, inputs, index in (("recovery", b, 0), ("removal", a, 1)):
            restored = reverse_prefix(model, inputs, "neutral_known", receiver, fixed, natural[index][2])[0][Q50]
            meta[f"pulse_{label}_gap"] = assert_gap(restored, natural[index][0][Q50])
            curves[f"pulse_{label}"] = native + (restored-baseline)
        if preflight:
            meta["wrapper_known_gap"] = checks(model, a, q50(model, a))
            meta["pulse_cleanup_gap"] = assert_gap(q50(model, a, fixed), natural[0][0][Q50])
    return curves, meta


def run_case(model, grid, row, receiver, stage, preflight):
    j, col = row.o, grid.cols[row.point_id]
    target, truth = grid.temp[j-CONTEXT:j, col], grid.temp[j:j+HORIZON, col]
    native = q50(model, (target, None, None))
    forecast = {"native": native}
    expanded = stage == "discovery"
    meta = {}
    if preflight:
        meta["wrapper_native_gap"] = checks(model, (target, None, None), native)
    pair, source = past_input(grid, row, target, col)
    if pair:
        forecasted, trace = past_edits(model, pair, receiver, expanded=expanded, edges=True, preflight=preflight)
        forecast.update(forecasted)
        meta.update(source, **trace)
        if expanded:
            pressure = grid.raw["P0"][j-CONTEXT-3:j, col]
            background = pressure[3:] - pressure[:-3]
            rich = [(x, np.vstack((p, background)), z) for x, p, z in pair]
            fixed, rich_branch = scale_state(model, rich[1])
            assert rich_branch == scale_state(model, pair[1])[1]
            forecast.update(rich_observed=q50(model, rich[0], fixed), rich_shifted=q50(model, rich[1], fixed))
    pulse, pulse_meta = pulse_edits(model, grid, row, target, col, receiver, native,
                                   expanded=True, preflight=preflight)
    forecast.update(pulse)
    meta.update(pulse_meta)
    return score_case(row, target, truth, forecast), {"start_id": row.start_id, **meta}


def score_case(row, target, truth, forecast):
    native = forecast["native"]
    values = np.stack(list(forecast.values()))
    if not np.isfinite(values).all():
        raise ValueError(f"Nonfinite intervention forecast at {row.start_id}")
    timing, mae, bias, statuses = front_metrics(np.broadcast_to(target, (len(values), CONTEXT)),
                                                values, truth, np.full(len(values), row.onset))
    compare = np.lib.stride_tricks.sliding_window_view(values-native, 7, axis=1).mean(-1).min(-1)
    record = [{"start_id": row.start_id, "arm": name, "predicted_onset": onset, "mae": error,
               "bias": mean, "status": status, "min_7h_delta": minimum,
               **dict(zip(LEADS, curve, strict=True)), **dict(zip(TRUTH, truth, strict=True))}
              for name, onset, error, mean, status, minimum, curve in zip(
                  forecast, timing, mae, bias, statuses, compare, values, strict=True)]
    return record


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("discovery", "screen", "confirmation"))
    parser.add_argument("archive", choices=ARCHIVES)
    parser.add_argument("--draws", required=True, type=int)
    parser.add_argument("--sample-only", action="store_true")
    parser.add_argument("--shard-count", type=int, default=1)
    parser.add_argument("--shard-index", type=int, default=0)
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--case-batch-size", type=int, default=4)
    parser.add_argument("--work", type=Path, default=WORK)
    parser.add_argument("--checkpoint", type=Path, default=CHECKPOINT)
    args = parser.parse_args()
    if (args.stage != "confirmation") != (args.archive == DEV):
        parser.error("Use development for discovery and the historical archives for confirmation")
    root = args.work / args.stage / args.archive
    root.mkdir(exist_ok=True, parents=True)
    sample_path = root / "sample.parquet"
    if args.sample_only:
        frame = sample(args.archive, args.work, args.draws, args.stage)
        if sample_path.exists():
            pd.testing.assert_frame_equal(pd.read_parquet(sample_path), frame)
        else:
            frame.to_parquet(sample_path, index=False)
        return
    protocol = EVIDENCE / ("confirmation.json" if args.stage == "confirmation" else "protocol.md")
    if args.stage == "confirmation":
        frozen = json.loads(protocol.read_text())
        if frozen["samples"][args.archive] != sha(sample_path):
            raise ValueError("Frozen sample changed")
        for name, digest in frozen["scripts"].items():
            if source_digest(name) != digest:
                raise ValueError(f"{name} changed after confirmation freeze")
    frame = pd.read_parquet(sample_path)
    if len(frame) != args.draws:
        raise ValueError("Requested draw count and saved sample disagree")
    verify_archive(frozen_design(OUT), args.archive)
    grid = Grid(args.archive)
    torch.set_num_threads(args.threads)
    model = Model(args.checkpoint, 4)
    receiver, _ = model.mapping()
    dest = root / f"shard-{args.shard_index:02}"
    dest.mkdir(exist_ok=True)
    spec = {"sample": sha(sample_path), "script": source_digest(Path(__file__).name), "protocol": sha(protocol),
            "model": model.settings(), "checkpoint_sha256": CHECKPOINT_SHA256,
             "shard": args.shard_index, "shards": args.shard_count, "receiver": int(receiver),
            "case_batch_size": args.case_batch_size}
    manifest = dest / "manifest.json"
    if manifest.exists():
        previous = json.loads(manifest.read_text())
        differences = {name for name in previous.keys() | spec.keys() if previous.get(name) != spec.get(name)}
        tracks = frozen.get("prior_shard_protocols", []) if args.stage == "confirmation" else []
        if differences and (differences - {"script", "protocol"} or previous["protocol"] not in tracks):
            raise ValueError(f"Different run in {dest}")
    write_json(manifest, spec)
    started = perf_counter()
    if args.stage == "confirmation":
        order = np.random.default_rng(SEED + 2907 + ARCHIVES.index(args.archive)).permutation(len(frame))
        frame = frame.iloc[order[:frozen["evaluation_starts_per_archive"]]]
    sub = frame.iloc[args.shard_index::args.shard_count]
    if args.stage in ("screen", "confirmation"):
        from .covariate_front_grid_batch import ISSUANCE_ARMS, PAST_ARMS, PULSE_ARMS, replay_batch

        past_arms = frozen["required_past_arms"] if args.stage == "confirmation" else PAST_ARMS
        pulse_arms = frozen["required_pulse_arms"] if args.stage == "confirmation" else PULSE_ARMS
        expected = set(past_arms) | set(pulse_arms) | {"native"}
        preflight_path = dest / "preflight.json"
        if not preflight_path.exists():
            candidates = sub.loc[sub.has_cue & sub.kind.eq("front") & sub.onset.ge(4)]
            check_row = candidates.iloc[0] if len(candidates) else sub.iloc[0]
            _, meta = run_case(model, grid, next(pd.DataFrame([check_row]).itertuples(index=False)),
                               receiver, "confirmation", True)
            write_json(preflight_path, meta)
        width = args.case_batch_size
    else:
        width = 1
    for i in range(0, len(sub), width):
        output, diagnostics = dest / f"{i:04}.parquet", dest / f"{i:04}.json"
        if output.exists() and diagnostics.exists():
            continue
        rows = list(sub.iloc[i:i+width].itertuples(index=False))
        if args.stage in ("screen", "confirmation"):
            forecasts, meta = replay_batch(model, grid, rows, receiver)
            for record in meta:
                arms = {r["arm"] for r in forecasts if r["start_id"] == record["start_id"]}
                required = {"native"}
                if "past_source" in record:
                    required.update(past_arms)
                if "pulse_hours" in record:
                    required.update(pulse_arms)
                elif "issuance_pulse_hours" in record:
                    required.update(ISSUANCE_ARMS)
                if arms != required or not arms <= expected:
                    raise ValueError(f"Frozen arms differ for {record['start_id']}")
        else:
            result, record = run_case(model, grid, rows[0], receiver, args.stage,
                                      i < 2 or (i < 32 and rows[0].has_cue and rows[0].kind == "front" and i % 4 == 0))
            forecasts, meta = result, [record]
        tmp = output.with_suffix(".tmp")
        pd.DataFrame(forecasts).to_parquet(tmp, index=False)
        tmp.replace(output)
        write_json(diagnostics, meta)
        if i % 16 == 0 or i + width >= len(sub):
            print(f"{args.stage} {args.archive} shard {args.shard_index}: "
                  f"{min(i+width,len(sub))}/{len(sub)} starts in {perf_counter()-started:.1f} s", flush=True)



if __name__ == "__main__":
    main()
