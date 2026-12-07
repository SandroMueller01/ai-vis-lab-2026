"""Run spatial cold-front discovery, freeze a target edge, and replay it."""

import argparse
import json
import subprocess
from dataclasses import dataclass
from hashlib import file_digest
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from phase2_pair2.covariate_front.covariate_front_vienna import Vienna
from phase2_pair2.covariate_front.covariate_front_weather import HORIZON, Weather15, cluster_stats, trailing_change
from phase2_pair2.covariate_front.trace.covariate_front_trace import Q50, array, preflight
from phase2_pair2.covariate_front.trace.covariate_front_trace_run import (
    CHECKPOINT,
    MANIFEST,
    ROOT,
    post_front_control,
    series,
)
from phase2_pair2.covariate_front.trace.covariate_front_trace_vienna import common_support, compare
from phase2_pair2.pilot.pilot_experiments import CHECKPOINT_SHA256, Model
from phase2_pair2.pilot.run_phase2_pilot import write_json
from phase2_pair2.source_provenance import source_digest

from .covariate_front_upwind_cases import CONTEXT, SpatialCases, pick, ridge, travel_ridge
from .covariate_front_upwind_hooks import attention_edits, capture, edit, finite_input, scale_state

OUT = MANIFEST.parents[1] / "upwind"
MINIMUM = 0.20


@dataclass
class Sample:
    name: str
    system: str
    cohort: str
    onset: int
    truth: np.ndarray
    target: np.ndarray
    cue: np.ndarray
    sham: np.ndarray
    down: np.ndarray | None = None
    background: dict | None = None

    @property
    def before(self):
        return 4 if self.cohort == "pilot" else 6

    @property
    def pair(self):
        return (self.target, self.cue, None), (self.target, self.sham, None)


def digest(path):
    with path.open("rb") as f:
        return file_digest(f, "sha256").hexdigest()


def pilot_cases():
    return pd.read_csv(OUT.parent / "vienna/cases.csv", parse_dates=["drop_time", "local_arrival",
                                                                   "first_forecast_hour"]).query("rank in [3, 7]")


def vienna_sample(vienna, case):
    target, values = vienna.inputs(case.drop_time, CONTEXT + 24, controls=True)
    cue = values["upwind_cooling"][:, -CONTEXT:].copy()
    sham = cue.copy()
    cue[:, -24:], sham[:, -24:] = common_support(cue[:, -24:], values["shifted_upwind_cooling"][:, -24:])
    west = values["west_weather"]
    original, shifted = common_support(west[:, -CONTEXT:], west[:, :CONTEXT])
    truth = vienna.temperature.reindex(pd.date_range(case.first_forecast_hour, periods=HORIZON, freq="h")).to_numpy()
    onset = int((case.local_arrival - case.first_forecast_hour) / pd.Timedelta(hours=1))
    # Rank 7 starts four hours before diagnosed onset. Use the same four pre-hours for both pilots.
    return Sample(f"Vienna-{case.rank}", case.system, "pilot", onset, truth, target[-CONTEXT:], cue, sham,
                  background={"west_27": original, "shifted_west_27": shifted, "west_9": original[:9],
                              "west_18": original[:18]})


def grid_sample(spatial, row):
    target, cue, sham, down = spatial.inputs(row)
    truth = spatial.temp[row.o:row.o+HORIZON, row.col]
    return Sample(row.case_id, str(row.system), row.cohort, int(row.onset), truth, target, cue, sham, down)


def score(sample, output):
    q = output[Q50]
    j = sample.onset
    pre, post = q[j-sample.before:j], q[j:j+7]
    observed_post = sample.truth[j:j+7]
    return {"cooling_c": float(pre.mean() - post.mean()), "pre_q50_c": float(pre.mean()),
            "post_q50_c": float(post.mean()), "onset_mae_c": float(np.abs(post - observed_post).mean()),
            "post_bias_c": float((post - observed_post).mean())}


def record(sample, arm, output, *, layer=-1, part="", variant="", diff=None, **extra):
    return {"case_id": sample.name, "system": sample.system, "cohort": sample.cohort, "arm": arm, "layer": layer,
            "part": part, "variant": variant, "onset_index": sample.onset, "before_h": sample.before, "diff": diff,
            **score(sample, output), **extra,
            **{f"lead_{i+1}": value for i, value in enumerate(output[Q50])}}


def save_pair(out, sample, variant, a, b, tokens):
    destination = out / "states"
    destination.mkdir(exist_ok=True)
    arrays = {"tokens": np.asarray(tokens), "target": sample.target, "truth": sample.truth,
              "aligned_input": sample.cue, "shifted_input": sample.sham, "onset": np.asarray(sample.onset)}
    for arm, run in (("aligned", a), ("shifted", b)):
        arrays[f"{arm}_q50"] = run[0][Q50]
        for key, node in run[3].items():
            arrays[f"{arm}_{key}"] = array(node)
        for layer, edge in run[2].items():
            arrays[f"{arm}_weights_{layer}"] = array(edge.weights)
            arrays[f"{arm}_key_{layer}"] = array(edge.keys)
            arrays[f"{arm}_value_{layer}"] = array(edge.values)
            arrays[f"{arm}_cue_{layer}"] = array(edge.cue(list(range(edge.weights.shape[-1] - len(sample.cue),
                                                                     edge.weights.shape[-1]))))
    np.savez_compressed(destination / f"{sample.name}_{variant}.npz", **arrays)


def base_trace(model, sample, tokens, out, *, variant="cue_alone", background=None, grad=True, fixed=False):
    a, b = sample.pair
    cue_rows = list(range(1, len(sample.cue) + 1))
    if background is not None:
        a = (a[0], np.concatenate((background, a[1])), None)
        b = (b[0], np.concatenate((background, b[1])), None)
        cue_rows = [i + len(background) for i in cue_rows]
    np.testing.assert_array_equal(a[0], b[0])
    np.testing.assert_array_equal(np.isfinite(a[1]), np.isfinite(b[1]))
    a_scale, a_diff = scale_state(model, a)
    b_scale, b_diff = scale_state(model, b)
    assert a_diff == b_diff
    use_state = b_scale if fixed else None
    traced = capture(model, a, tokens, sample.onset, sample.before, fixed_state=use_state)
    sham = capture(model, b, tokens, sample.onset, sample.before, grad=grad, fixed_state=use_state)
    a_fc, diff, actual_edges, a_nodes, _, _ = traced
    b_fc, _, sham_edges, b_nodes, b_grad, _ = sham
    if background is None:
        save_pair(out, sample, variant, traced, sham, tokens)
    rows = []
    qa = {
        "mask_counts": np.isfinite(a[1]).sum(axis=1).tolist(), "differenced": diff,
        "max_loc_change": float((a_scale[0] - b_scale[0]).abs().max()),
        "max_scale_change": float((a_scale[1] - b_scale[1]).abs().max()),
        "aligned_quantile_crossings": int((np.diff(a_fc, axis=0) < 0).sum()),
        "shifted_quantile_crossings": int((np.diff(b_fc, axis=0) < 0).sum()),
    }
    for i, raw in enumerate((a_nodes["raw"], b_nodes["raw"])):
        patch = array(raw[0, -1].reshape(-1, 32)[:, :HORIZON])
        qa[f"raw_{i}_crossings"] = int((np.diff(patch, axis=0) < 0).sum())
        qa[f"raw_{i}_median_rank_changes"] = int((patch.argsort(axis=0)[Q50] != Q50).sum())
    for name in a_nodes:
        selection = cue_rows if name in ("scaled_patch", "embedding") or name.startswith("temporal_") else [0]
        if name.startswith("temporal_"):
            selections = [("cue", selection), ("target", [0])]
        else:
            selections = [("cue" if selection == cue_rows else "target", selection)]
        for row_type, selected in selections:
            d = a_nodes[name][selected] - b_nodes[name][selected]
            direction = (d * b_grad[name][selected]).sum((0, 2)) if name in b_grad else torch.full(
                (len(tokens),), torch.nan
            )
            for i, token in enumerate(tokens):
                rows.append({"stage": name, "region": row_type, "token": token,
                             "rms": float(d[:, i].square().mean().sqrt()), "projection_c": float(direction[i])})
    for layer, edge in actual_edges.items():
        control = sham_edges[layer]
        d = edge.cue(cue_rows) - control.cue(cue_rows)
        full = b_grad.get(f"attention_{layer}")
        for i, token in enumerate(tokens):
            rows.append({"stage": f"edge_{layer}", "region": "edge", "token": token,
                         "rms": float(d[i].square().mean().sqrt()),
                         "projection_c": float(d[i] @ full[0, i]) if full is not None else np.nan,
                         "mass": float(edge.mass(cue_rows)[i].mean()),
                         "sham_mass": float(control.mass(cue_rows)[i].mean()),
                         "cue_norm": float(edge.cue(cue_rows)[i].norm()),
                         "sham_norm": float(control.cue(cue_rows)[i].norm()),
                         "key_delta_rms": float((edge.keys[i, :, cue_rows] - control.keys[i, :, cue_rows])
                                                .square().mean().sqrt()),
                         "value_delta_rms": float((edge.values[i, :, cue_rows] - control.values[i, :, cue_rows])
                                                  .square().mean().sqrt())})
    return (a, b), (traced, sham), rows, qa, cue_rows


def operation(modules, stage, rows, tokens, delta):
    return (*modules[stage], rows, tokens, delta)


def natural(sample, runs, variant="cue_alone"):
    return [record(sample, name, r[0], variant=variant, diff=r[1]) for name, r in zip(
        ("aligned", "shifted"), runs, strict=True)]


def candidate_edges(rows, tokens):
    frame = pd.DataFrame(rows)
    receiver = frame[(frame.region == "edge") & frame.token.eq(tokens[-1])]
    source = frame[(frame.region == "edge") & frame.token.eq(tokens[0])]
    sites = []

    for section in (receiver, source):
        index = section.projection_c.abs().idxmax()
        sites.append(int(frame.loc[index, "stage"].split("_")[1]))
    return sorted({0, *sites})


def weather_cuts(model, sample, inputs, runs, cue_rows, layers, tokens, *, part=None):
    a, b = inputs
    ta, tb = runs
    modules = ta[-1]
    result = []
    indexes = {"source": [0], "receiver": [1], "joint": [0, 1]}
    for layer in layers:
        delta = ta[2][layer].cue(cue_rows) - tb[2][layer].cue(cue_rows)
        key = f"attention_{layer}"
        for name, idx in indexes.items():
            if part is not None and name != part:
                continue
            nominal = [tokens[i] for i in idx]
            d = delta[idx].unsqueeze(0)
            definitions = [
                ("recovery", b, nominal, d), ("removal", a, nominal, -d),
                ("rescue", a, nominal, d), ("off_route", a, [t - 2 for t in nominal], d),
                ("no_op", a, nominal, torch.zeros_like(d)),
            ]
            if part is None:
                definitions.extend([("rescue_half", a, nominal, 0.5 * d), ("rescue_double", a, nominal, 2 * d)])
            for arm, inputs_, tt, perturb in definitions:
                forecast, branch = edit(model, inputs_, [operation(modules, key, [0], tt, perturb)])
                if arm == "no_op":
                    np.testing.assert_allclose(forecast, ta[0], atol=3e-4, rtol=3e-4)
                result.append(record(sample, arm, forecast, layer=layer, part=name, diff=branch,
                                     state_delta_norm=float(perturb.norm()),
                                     native_edge_norm=float(ta[2][layer].cue(cue_rows)[idx].norm())))
    return result


def stage_cuts(model, sample, inputs, runs, cue_rows, tokens, layers):
    a, b = inputs
    ta, tb = runs
    variants = [("embedding", cue_rows, [0, 1]), ("pre_head", [0], [1])]
    variants.extend((f"temporal_{k}", cue_rows, [0, 1]) for k in layers)
    variants.extend((f"temporal_{min(k+1, 11)}", [0], [1]) for k in layers)
    result = []
    for key, rows, tt in variants:
        if key.startswith("temporal_") and rows == [0] and key == "temporal_11" and 11 in layers:
            continue
        d = ta[3][key][rows][:, tt] - tb[3][key][rows][:, tt]
        part = f"{key}_{'target' if rows == [0] else 'cue'}"
        chosen = [tokens[i] for i in tt]
        for arm, values, shift, delt in (("recovery", b, 0, d), ("removal", a, 0, -d),
                                         ("off_route", b, -2, d)):
            forecast, branch = edit(model, values, [operation(ta[-1], key, rows, [t+shift for t in chosen], delt)])
            result.append(record(sample, arm, forecast, part=part, diff=branch, state_delta_norm=float(delt.norm())))
    return result


def vienna_competition(model, sample, native, tokens, layers, out):
    _, runs, _, _, cue_rows = native
    rows, stages, checks = [], [], {}
    for background, weather in sample.background.items():
        rich, rich_runs, maps, qa, rich_rows = base_trace(
            model, sample, tokens, out, variant=background, background=weather, grad=len(weather) == 27
        )
        rows.extend(natural(sample, rich_runs, background))
        stages.extend({"case_id": sample.name, "variant": background, **m} for m in maps)
        checks[background] = {"aligned": preflight(model, series(rich[0])),
                              "shifted": preflight(model, series(rich[1])), **qa}
        if len(weather) < 27:
            continue
        # Freeze the recipient scaling across the cue–sham pair within each layout.
        _, fixed, fixed_maps, fixed_qa, _ = base_trace(model, sample, tokens, out, variant=background + "_fixed",
                                                       background=weather, grad=False, fixed=True)
        rows.extend(natural(sample, fixed, background + "_fixed"))
        checks[background + "_fixed"] = fixed_qa
        stages.extend({"case_id": sample.name, "variant": background + "_fixed", **m} for m in fixed_maps)
        for layer in layers:
            for i, arm in enumerate(("aligned", "shifted")):
                dest, source = rich_runs[i][2][layer], runs[i][2][layer]
                deltas, redistribution = attention_edits(model, layer, dest, source, rich_rows, cue_rows)
                for variant, d in deltas.items():
                    output, diff = edit(model, rich[i], [operation(
                        rich_runs[i][-1], f"attention_{layer}", [0], [tokens[-1]], d[-1][None, None]
                    )])
                    rows.append(record(sample, f"{arm}_{variant}", output, layer=layer, part="receiver",
                                       variant=background, diff=diff, noncue_mass_reduction=redistribution
                                       if variant == "mass" else np.nan))
    _, fixed, fixed_maps, fixed_qa, _ = base_trace(model, sample, tokens, out, variant="cue_alone_fixed",
                                                   grad=False, fixed=True)
    rows.extend(natural(sample, fixed, "cue_alone_fixed"))
    checks["cue_alone_fixed"] = fixed_qa
    stages.extend({"case_id": sample.name, "variant": "cue_alone_fixed", **m} for m in fixed_maps)
    return rows, stages, checks


def synthetic_controls(model, sample, *, qa=None):
    """Make repeated spatial copies and expose the last event through two routes."""
    steps = CONTEXT + HORIZON
    t = np.arange(steps)
    anchor = CONTEXT + sample.onset
    records = []
    for lag in (8, 16, 24):
        for size in (3, 6):
            target = 12 + 2 * np.cos(2 * np.pi * t / 24)
            covariate = target.copy()
            reference = target.copy()
            for center in (*range(48, CONTEXT - 60, 72), anchor):
                width = 8 if size == 3 else 12
                shape = np.r_[np.linspace(0, -size, width//2 + 1)[1:], np.linspace(-size, 0, width - width//2)]
                target[center:center+width] += shape[:steps-center]
                covariate[center-lag:center-lag+width] += shape
                if center < anchor:
                    reference[center-lag:center-lag+width] += shape
            own = target[:CONTEXT]
            raw = trailing_change(covariate)[None]
            blank = trailing_change(reference)[None]
            obs = Sample(f"{sample.name}-synthetic", sample.system, "synthetic", sample.onset,
                         target[CONTEXT:], own, raw[:, :CONTEXT], blank[:, :CONTEXT])
            continuous, muted = raw.copy(), raw.copy()
            continuous[0, anchor:anchor+7] = -size * np.sin(np.linspace(0, np.pi, 7))
            muted[0, anchor:anchor+7] = 0
            for layout, a, b in (
                ("past_delayed_copy", (own, obs.cue, None), (own, obs.sham, None)),
                ("known_continuous", (own, None, continuous), (own, None, muted)),
            ):
                if qa is not None and layout not in qa:
                    qa[layout] = preflight(model, series(a))
                for name, data in zip(("aligned", "shifted"), (a, b), strict=True):
                    output, diff = edit(model, data, [])
                    records.append(record(obs, name, output, variant=layout, diff=diff, lag=lag, drop=size))
    return records


def baseline(layout, sample, model):
    forecasts = []
    for arm, inputs in (("target_only", (sample.target, None, None)), ("downwind", (sample.target, sample.down, None))):
        output, diff = edit(model, inputs, [])
        forecasts.append(record(sample, arm, output, variant=layout, diff=diff))
    return forecasts


def controls(model, spatial, out):
    rows = pd.read_csv(out / "trace_cases.csv").query("split == 'discovery' and cohort == 'front'")
    qa, forecasts = {}, []
    for row in rows.itertuples(index=False):
        sample = grid_sample(spatial, row)
        forecasts.extend(synthetic_controls(model, sample, qa=qa))
    sample = grid_sample(spatial, rows.iloc[0])
    qa["target_only"] = preflight(model, series((sample.target, None, None)))
    qa["downwind"] = preflight(model, series((sample.target, sample.down, None)))
    legacy = pd.read_csv(OUT.parent / "trace/trace_cases.csv")
    key = json.loads((OUT.parent / "trace/preflight.json").read_text())["case_id"]
    row = next(legacy[legacy.case_id.eq(key)].itertuples(index=False))
    positive, _ = post_front_control(model, spatial.weather, row)
    qa["observed_post_front"] = {"case_id": key, **positive}
    pd.DataFrame(forecasts).to_csv(out / "spatial_controls.csv", index=False)
    write_json(out / "spatial_controls_qa.json", qa)


def geo_file(spatial, cases, out):
    weather = spatial.weather
    geometry, lines = [], []
    for row in cases[cases.cohort.eq("front")].itertuples(index=False):
        for side, points in (("target", [row.col]), ("upwind", list(map(int, row.up.split()))),
                             ("downwind", list(map(int, row.down.split())))):
            for idx in points:
                point = weather.points.iloc[idx]
                geometry.append({"case_id": row.case_id, "side": side, "station": int(point.name), "x": point.x,
                                 "y": point.y, "wind_from": row.wind_from, "cue_arrival": row.cue_arrival,
                                 "onset": row.onset, "selected_up": idx == row.selected_up})
                for t in range(-48, HORIZON if side == "target" else 0):
                    lines.append({"case_id": row.case_id, "side": side, "station": int(point.name), "hour": t,
                                  "temperature": spatial.temp[row.o+t, idx]})
    pd.DataFrame(geometry).to_csv(out / "sites.csv", index=False)
    pd.DataFrame(lines).to_csv(out / "temperatures.csv", index=False)


def prepare(spatial, out):
    frame = spatial.scan(pilot_cases())
    cohort = pick(frame, spatial)
    prediction, results = ridge(spatial, frame)
    frame.to_csv(out / "cohort.csv", index=False)
    cohort.to_csv(out / "trace_cases.csv", index=False)
    prediction[["case_id", "system", "split", "outcome", "local", "upwind", "shifted", "downwind", "northwest"]].to_csv(
        out / "ridge_predictions.csv", index=False
    )
    results.to_csv(out / "ridge.csv", index=False)
    write_json(out / "travel_ridge.json", travel_ridge(spatial, frame))
    geo_file(spatial, cohort, out)


def discovery(model, spatial, args, tokens):
    out = args.out
    pilots = pilot_cases()
    vienna = Vienna(args.grid, args.data)
    legacy, forecasts, paths, qa, synth = [], [], [], {}, []
    discovery_cases = pd.read_csv(out / "trace_cases.csv").query("split == 'discovery'")
    samples = [grid_sample(spatial, row) for row in discovery_cases.itertuples(index=False)]
    for case in pilots.itertuples(index=False):
        legacy.extend(compare(model, case, vienna))
        samples.append(vienna_sample(vienna, case))
    pd.DataFrame(legacy).to_csv(out / "vienna_reproduction.csv", index=False)
    if (out / "discovery_qa.json").exists():
        qa = json.loads((out / "discovery_qa.json").read_text())
        forecasts = pd.read_csv(out / "discovery_forecasts.csv").to_dict("records")
        paths = pd.read_csv(out / "discovery_path.csv").to_dict("records")
        synth = pd.read_csv(out / "synthetic_forecasts.csv").to_dict("records")
    for sample in samples:
        if sample.name in qa:
            continue
        print(f"Discovery {sample.name}", flush=True)
        native = base_trace(model, sample, tokens, out)
        inputs, runs, rows, checks, cue_rows = native
        qa[sample.name] = {"native": checks, "aligned_preflight": preflight(model, series(inputs[0])),
                           "shifted_preflight": preflight(model, series(inputs[1])),
                           "finite_input": finite_input(model, *inputs, runs[1], sample.onset, sample.before)}
        paths.extend({"case_id": sample.name, "variant": "cue_alone", **row} for row in rows)
        layers = candidate_edges(rows, tokens) if qa[sample.name]["finite_input"]["agrees"] else [0]
        forecasts.extend(natural(sample, runs))
        forecasts.extend(weather_cuts(model, sample, inputs, runs, cue_rows, layers, tokens))
        if sample.cohort != "control":
            forecasts.extend(stage_cuts(model, sample, inputs, runs, cue_rows, tokens, layers))
            synth.extend(synthetic_controls(model, sample))
        if sample.down is not None:
            forecasts.extend(baseline("spatial", sample, model))
        if sample.background is not None:
            effects, maps, controls = vienna_competition(model, sample, native, tokens, layers, out)
            forecasts.extend(effects)
            paths.extend(maps)
            qa[sample.name]["background"] = controls
        pd.DataFrame(forecasts).to_csv(out / "discovery_forecasts.csv", index=False)
        pd.DataFrame(paths).to_csv(out / "discovery_path.csv", index=False)
        pd.DataFrame(synth).to_csv(out / "synthetic_forecasts.csv", index=False)
        write_json(out / "discovery_qa.json", qa)


def effects(forecasts):
    select = forecasts[forecasts.layer.ge(0) & forecasts.variant.fillna("").eq("")]
    aligned = forecasts[forecasts.arm.eq("aligned") & forecasts.variant.eq("cue_alone")].set_index("case_id")
    shifted = forecasts[forecasts.arm.eq("shifted") & forecasts.variant.eq("cue_alone")].set_index("case_id")
    fields = ("cooling_c", "onset_mae_c", "pre_q50_c", "post_q50_c")
    records = []
    for row in select.itertuples(index=False):
        ref = (shifted if row.arm == "recovery" else aligned).loc[row.case_id]
        effects_ = {f"delta_{field}": getattr(row, field) - ref[field] for field in fields}
        records.append({"case_id": row.case_id, "system": row.system, "cohort": row.cohort,
                        "layer": row.layer, "part": row.part, "arm": row.arm, "state_delta_norm": row.state_delta_norm,
                        **effects_})
    return pd.DataFrame(records)


def freeze(out, receiver):
    paths = pd.read_csv(out / "discovery_path.csv")
    cases = pd.read_csv(out / "trace_cases.csv")
    discovery_ids = cases.query("split == 'discovery' and cohort == 'front'").case_id
    qa = json.loads((out / "discovery_qa.json").read_text())
    verified = []
    for name in discovery_ids:
        audit = qa[name]["finite_input"]
        steps = audit if isinstance(audit, list) else audit["steps"]
        if all(np.sign(step["central_c"]) == np.sign(step["projected_c"]) for step in steps):
            verified.append(name)
    edges = paths[paths.case_id.isin(verified) & paths.region.eq("edge")]
    # Rank signed projections on cases whose input checks support the derivative.
    order = edges.groupby(["stage", "token"]).projection_c.agg(["mean", "count"])
    winner, token = order.assign(magnitude=lambda f: f["mean"].abs()).sort_values(
        ["count", "magnitude"], ascending=False
    ).index[0]
    layer = int(winner.split("_")[1])
    part = "receiver" if token == receiver else "source"
    observed = effects(pd.read_csv(out / "discovery_forecasts.csv"))
    path = out / "frozen_protocol.json"
    frozen = {
        "layer": layer, "token": int(token), "receiver": receiver, "part": part,
        "discovery_rank": "largest absolute mean signed edge projection across discovery front systems whose "
                          "raw input checks agree in sign at all three edit sizes; the projection ranks candidate "
                          "edges and is not an effect estimate",
        "finite_input_verified_cases": verified,
        "resampling": "weather-system, issue week and fixed 6-week calendar blocks; leave one system out",
        "discovery_at_site": observed[observed.case_id.isin(discovery_ids) & observed.layer.eq(layer)
                                     & observed.part.eq(part)].to_dict("records"),
        "minimum_cooling_c": MINIMUM, "before_hours": [-6, -1], "after_hours": [0, 6],
        "primary": "aligned q50 after adding one natural aligned-minus-shifted projected edge, versus native aligned",
        "validation": "one median cue-amplitude case per weather system; unchanged cut on March–April 2026 and "
                      "2023–25 archive; system and calendar-block resampling and leave-one-system-out",
        "win": "cooling gain >= 0.20 °C, interval and leave-one-system-out above zero, lower onset-hour MAE, "
               "post-onset q50 falls and changes more than pre-onset q50, off-route and non-front checks",
        "eligibility": "sustained trailing 3 h cooling anomaly relative to previous day; observed upwind by issuance "
                       "within 36 h, no local hit within 36 h, raw coverage >= 95%, local onset 6–17 hours after "
                       "first forecast hour, at least 1 °C observed cooling score",
        "manifest_sha256": digest(MANIFEST),
        "code_sha256": {name: source_digest(name) for name in (
            Path(__file__).name, "covariate_front_upwind_cases.py",
            "covariate_front_upwind_hooks.py",
        )},
        "checkpoint": CHECKPOINT_SHA256,
        "git_head": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
    }
    if path.exists() and json.loads(path.read_text()) != frozen:
        raise ValueError(f"{path} differs from the frozen protocol")
    write_json(path, frozen)


def validate(model, spatial, out, tokens, *, historical=False):
    scope = "historical" if historical else "frozen_replay"
    protocol = json.loads((out / "frozen_protocol.json").read_text())
    if historical:
        frame = spatial.historical()
        frame.to_csv(out / "historical_cohort.csv", index=False)
        selected = pick(frame, spatial)
        selected.to_csv(out / "historical_cases.csv", index=False)
        geo_file(spatial, selected, out / "historical")
    else:
        selected = pd.read_csv(out / "trace_cases.csv").query("split == 'frozen_replay'")
    rows, paths, qa = [], [], {}
    for row in selected.itertuples(index=False):
        sample = grid_sample(spatial, row)
        print(f"{scope}: {sample.name}", flush=True)
        data, runs, stages, checks, cue_rows = base_trace(model, sample, tokens, out, variant="cue_alone", grad=False)
        rows.extend(natural(sample, runs))
        rows.extend(weather_cuts(model, sample, data, runs, cue_rows, [protocol["layer"]], tokens, part=protocol["part"]))
        rows.extend(baseline("spatial", sample, model))
        paths.extend({"case_id": sample.name, "variant": "cue_alone", **stage} for stage in stages)
        qa[sample.name] = {"aligned": preflight(model, series(data[0])), "shifted": preflight(model, series(data[1])),
                           **checks}
    forecasts = pd.DataFrame(rows)
    contrast = effects(forecasts)
    timestamps = selected.set_index("case_id").issue
    summaries = []
    for (cohort, arm), sub in contrast.groupby(["cohort", "arm"]):
        issue = pd.to_datetime(sub.case_id.map(timestamps), utc=True)
        weeks = issue.dt.tz_localize(None).dt.to_period("W-SUN")
        six_weeks = ((issue - pd.Timestamp("2023-09-04", tz="UTC")).dt.days // 42).astype(str)
        for field in ["delta_cooling_c", "delta_onset_mae_c", "delta_pre_q50_c", "delta_post_q50_c"]:
            for name, cluster in (("system", sub.system), ("week", weeks), ("six_weeks", six_weeks)):
                summaries.append({"cohort": cohort, "arm": arm, "metric": field, "cluster": name,
                                  **cluster_stats(sub[field], cluster)})
    forecasts.to_csv(out / f"{scope}_forecasts.csv", index=False)
    contrast.to_csv(out / f"{scope}_effects.csv", index=False)
    pd.DataFrame(paths).to_csv(out / f"{scope}_path.csv", index=False)
    pd.DataFrame(summaries).to_csv(out / f"{scope}_estimates.csv", index=False)
    write_json(out / f"{scope}_qa.json", qa)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["prepare", "discover", "controls", "freeze", "replay", "confirm"])
    parser.add_argument("--out", type=Path, default=OUT)
    parser.add_argument("--data", type=Path, default=ROOT / "data/austria_15km")
    parser.add_argument("--grid", type=Path, default=ROOT / "data/austria_5km")
    parser.add_argument("--checkpoint", type=Path, default=CHECKPOINT)
    parser.add_argument("--threads", type=int, default=1)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    if args.command == "freeze":
        freeze(args.out, 63)
        return
    if args.command == "confirm":
        from .covariate_front_upwind_history import HISTORY, WIND

        (args.out / "historical").mkdir(exist_ok=True)
        spatial = SpatialCases(Weather15(HISTORY, external_wind=WIND))
    else:
        spatial = SpatialCases(Weather15(args.data))
    if args.command == "prepare":
        prepare(spatial, args.out)
        return
    torch.set_num_threads(args.threads)
    model = Model(args.checkpoint, 4)
    receiver, labels = model.mapping()
    tokens = [receiver - 1, receiver]
    assert receiver == 63 and labels[tokens].tolist() == [-64, -32]
    write_json(args.out / "model.json", {**model.settings(), "checkpoint_sha256": CHECKPOINT_SHA256,
                                        "tokens": tokens, "token_starts_before_issuance_h": labels[tokens].tolist()})
    if args.command == "discover":
        discovery(model, spatial, args, tokens)
    elif args.command == "controls":
        controls(model, spatial, args.out)
    else:
        validate(model, spatial, args.out, tokens, historical=args.command == "confirm")


if __name__ == "__main__":
    main()
