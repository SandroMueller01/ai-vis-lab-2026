"""Benchmark, shard and summarize the covariate-front TiRex-2 traces."""

import argparse
import json
from hashlib import sha256
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from tirex2 import TimeseriesType

from phase2_pair2.paths import EXPERIMENTS, ROOT
from phase2_pair2.pilot.pilot_experiments import CHECKPOINT_SHA256, Model
from phase2_pair2.pilot.run_phase2_pilot import save, write_json
from phase2_pair2.pilot.tirex2_internal_maps import CHECKPOINT_REVISION

from .covariate_front_trace import (
    CUTS,
    FAMILIES,
    HORIZON,
    Q50,
    array,
    forward_levels,
    latest_rows,
    preflight,
    recurrent_details,
    run_trace,
)

OUT = EXPERIMENTS / "covariate_front/trace"
MANIFEST = OUT.parent / "weather/manifest.csv"
CACHE = ROOT / "data/tirex2-covariate-front/trace"
CONTEXT = 1680
CHECKPOINT = Path.home() / ".cache/huggingface/hub" / "models--NX-AI--TiRex-2" / "snapshots" / CHECKPOINT_REVISION
PROTOCOL = {
    "context_hours": CONTEXT,
    "lead_hours": list(range(1, HORIZON + 1)),
    "receiver": 63,
    "minimum_cooling_effect_c": 0.2,
    "score": "mean q50 +1 to +6 minus mean q50 +7 to +13",
    "select": "Among eligible cases with both rings represented in the last six hours, choose the largest advance upstream cooling stratum if available, then a point at the median drop magnitude per system. Break ties by point ID and first forecast hour.",
    "cut_sites": CUTS,
    "confirmatory_response": "cooling (actual - sham), recovery in the sham, and removal in the cue, directionally aligned",
    "candidate_path": "layer 0 covariate-key value contributions at target query and token 63; future warning all-layer reverse block",
    "continuous_control": "replace the most recent 24h with values from one day earlier, on the shared finite support",
    "warning_control": "relocate the most recent past warning 24h earlier or toggle three-hour future marker off",
    "gate_saliency_reference": "recipient sham; local signed score at receiver with realized gates",
    "selection_note": "One station per weather system. These trace cases are chosen for engineering detail, separate from the Phase I replay aggregate.",
}


def series(inputs, grad=False):
    return TimeseriesType(*[
        torch.tensor(np.asarray(values)[None] if i == 0 else values, dtype=torch.float32, requires_grad=grad)
        if values is not None else None
        for i, values in enumerate(inputs)
    ])


def select_cases(input_path):
    original = pd.read_csv(input_path)
    candidates = original[
        original.cohort.eq("front") & original.eligible &
        original.ring_hours_near.gt(0) & original.ring_hours_far.gt(0)
    ]
    selected = []
    for _, subset in candidates.groupby(["split", "system"], sort=True):
        if subset.early_upstream.any():
            subset = subset[subset.early_upstream]
        center = subset.drop_c.median()
        selected.append(subset.assign(distance=np.abs(subset.drop_c - center)).sort_values(
            ["distance", "point_id", "o"]
        ).iloc[0].drop("distance"))
    if not selected:
        raise ValueError(f"No eligible trace cases in {input_path}")
    return pd.DataFrame(selected).reset_index(drop=True)


def front_inputs(weather, row, family):
    target = weather.history(row, safe=True)[0].copy()
    c = weather.columns[row.point_id]
    j = row.o
    if family in ("pressure", "upstream"):
        history = slice(j - CONTEXT, j)
        earlier = slice(j - 48, j - 24)
        if family == "pressure":
            # Use a three-hour tendency in hPa, as used in the Phase II pilot.
            p = weather.safe["P0"][:, c]
            original = (p[j-CONTEXT:j] - p[j-CONTEXT-3:j-3])[None]
            shifted = (p[earlier] - p[j-51:j-27])[None]
        else:
            original = weather.safe_up[:, history, c].copy()
            shifted = weather.safe_up[:, earlier, c].copy()
        sham = original.copy()
        shared = np.isfinite(original[:, -24:]) & np.isfinite(shifted)
        original[:, -24:] = np.where(shared, original[:, -24:], np.nan)
        sham[:, -24:] = np.where(shared, shifted, np.nan)
        return (target, original, None), (target, sham, None)
    if family == "past_warning":
        flags = weather.history(row, setup="B", safe=True)[1].copy()
        sham = flags.copy()
        anchor = row.onset_idx - row.o + CONTEXT - 12
        if not flags[0, anchor] or sham[0, anchor - 24]:
            raise ValueError("Invalid matched one-hour past warning")
        sham[0, anchor], sham[0, anchor - 24] = 0, 1
        return (target, flags, None), (target, sham, None)
    if family == "future_warning":
        marker = weather.history(row, setup="E", safe=True)[2].copy()
        sham = marker.copy()
        anchor = row.onset_idx - row.o + CONTEXT
        sham[0, anchor: anchor + 3] = 0
        return (target, None, marker), (target, None, sham)
    raise ValueError(f"Unknown family {family}")


def synthetic_marker():
    h = np.arange(CONTEXT)
    target = (12 + 2 * np.sin(2 * np.pi * h / 24)).astype(np.float32)
    warning = np.zeros((1, CONTEXT + HORIZON), dtype=np.float32)
    for start in np.linspace(96, CONTEXT - 84, 16).astype(int):
        target[start:start + 36] -= 6 * np.hanning(72)[36:]
        warning[0, start - 6:start] = 1
    muted = warning.copy()
    warning[0, CONTEXT:CONTEXT + 6] = 1
    return (target, None, warning), (target, None, muted)


def post_front_control(model, weather, row):
    post = row._replace(o=row.onset_idx + 7)
    values = weather.history(post, safe=True)[0].copy()
    reference = values.copy()
    # Use same UTC hours from the previous day, level-aligned at the last pre-drop observation.
    lead_in = reference[-8] - reference[-32]
    reference[-7:] = reference[-31:-24] + lead_in
    np.testing.assert_array_equal(np.isfinite(values), np.isfinite(reference))
    cooling_seen, replaced = (series((x, None, None)) for x in (values, reference))
    trace = latest_rows(model, cooling_seen, detail=True)
    maps, recon = recurrent_details(trace, receiver=63)
    with torch.no_grad():
        raw, _ = forward_levels(model.net, replaced)
    shift = array(trace["forecast"][Q50] - raw[Q50])
    return {"after_minus_scrubbed_c": shift.tolist(), "mean_c": float(shift.mean()), "reconstruction": recon}, maps


def discrete_checks(model, actual, sham):
    target, _, future = actual
    c = len(target)
    shift = future.copy()
    shift[0, c + 6:c + 9] = 0
    shift[0, c + 18:c + 21] = 1
    wide = future.copy()
    wide[0, c + 9:c + 12] = 1
    past_equiv = target, sham[2][:, :c], None
    samples = {
        "past_only_same_history": past_equiv,
        "neutral_future_same_history": sham,
        "marker_at_onset": actual,
        "marker_shifted_12h": (target, None, shift),
        "marker_twice_as_wide": (target, None, wide),
    }
    result = {}
    for key, inputs in samples.items():
        with torch.no_grad():
            output, branch = forward_levels(model.net, series(inputs))
        result[key] = {"q50": array(output[Q50]).tolist(), "diff": branch}
    return result


def continuous_checks(model, actual):
    """Weather-shaped last-24h pulse and a centered one-hour change, fixed mask."""
    target, past, _ = actual
    requests = {"base": actual}
    pulse = np.hanning(24).astype(np.float32)
    for sign, label in ((-1, "minus"), (1, "plus")):
        edited = past.copy()
        edited[:, -24:] += sign * pulse
        requests[f"pulse_{label}"] = target, edited, None
        edited = past.copy()
        edited[:, -6] += sign
        requests[f"one_hour_{label}"] = target, edited, None
    with torch.no_grad():
        return {key: array(forward_levels(model.net, series(vals))[0][Q50]).tolist()
                for key, vals in requests.items()}


def build_preflight(model, weather, row, out):
    cases = {
        "target_only": weather.history(row, safe=True),
        "past_only": front_inputs(weather, row, "pressure")[0],
        "future_known": front_inputs(weather, row, "future_warning")[0],
        "synthetic_future_known": synthetic_marker()[0],
    }
    qa = {}
    for name, inputs in cases.items():
        print(f"Preflight {name}", flush=True)
        ts = series(inputs)
        qa[name] = preflight(model, ts)
        trace = latest_rows(model, ts, detail=True)
        _, errors = recurrent_details(trace, receiver=63)
        qa[name]["reconstruction_max_error"] = errors
    post, maps = post_front_control(model, weather, row)
    save(out / "post_front_control.npz", **maps)
    data = {"case_id": row.case_id, "model": model.settings(), "hashes": CHECKPOINT_SHA256, "parity": qa,
            "discrete_arms": discrete_checks(model, *front_inputs(weather, row, "future_warning")),
            "pressure_magnitude_controls": continuous_checks(model, front_inputs(weather, row, "pressure")[0]),
            "post_front_control": post}
    write_json(out / "preflight.json", data)


def one_pair(model, a, b, name, key, *, detail, jacobian, cache, out, meta, scope):
    key_path = f"{name}_{key}"
    part = cache / f"{key_path}.npz"
    status = out / f"{key_path}.json"
    code_files = (Path(__file__), Path(__file__).with_name("covariate_front_trace.py"))
    identity = sha256(
        json.dumps({"meta": meta, "scope": scope, "detail": detail, "jacobian": jacobian, "protocol": PROTOCOL},
                   sort_keys=True).encode()
    )
    for source in code_files:
        identity.update(source.read_bytes())
    for example in (a, b):
        for x in example:
            if x is not None:
                identity.update(np.ascontiguousarray(x).tobytes())
    tag = identity.hexdigest()
    if part.exists() and status.exists() and json.loads(status.read_text()).get("identity") == tag:
        with np.load(part) as pack:
            if str(pack["identity"]) == tag:
                print(f"Cached {key_path}", flush=True)
                return
    print(f"Trace {key_path}", flush=True)
    arr, rows, info = run_trace(model, series, a, b, key, detail=detail, jacobian=jacobian)
    save(part, identity=np.asarray(tag), **arr)
    write_json(status, {"identity": tag, "case": meta, "family": key, "detail": detail, "jacobian": jacobian,
                        "timing_qa": info, "rows": rows})
    print(f"Complete {key_path}: {info['seconds']:.1f}s", flush=True)


def summarize(out):
    parts = out / "parts"
    files = sorted(parts.glob("*.json"))
    if not files:
        raise ValueError(f"No trace results at {parts}")
    rows, qa = [], []
    for f in files:
        p = json.loads(f.read_text())
        qa.append({"case": p["case"], "family": p["family"], "jacobian": p["jacobian"], **p["timing_qa"]})
        a, b = p["rows"][:2]
        rows.extend({"family": p["family"], **p["case"], **row} for row in p["rows"])
        rows.append({"family": p["family"], **p["case"], **a, "arm": "actual_minus_sham",
                     "cooling_c": a["cooling_c"] - b["cooling_c"]})
    pd.DataFrame(rows).to_csv(out / "interventions.csv", index=False)
    write_json(out / "run_checks.json", qa)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["freeze", "preflight", "run", "summarize"])
    parser.add_argument("--out", type=Path, default=OUT)
    parser.add_argument("--cache", type=Path, default=CACHE)
    parser.add_argument("--manifest", type=Path, default=MANIFEST)
    parser.add_argument("--data", type=Path, default=ROOT / "data/austria_15km")
    parser.add_argument("--checkpoint", type=Path, default=CHECKPOINT)
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--scope", choices=["discovery", "confirmation", "synthetic"], default="discovery")
    parser.add_argument("--families", nargs="+", choices=FAMILIES, default=FAMILIES)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--shard-index", type=int, default=0)
    parser.add_argument("--shard-count", type=int, default=1)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    if args.command == "summarize":
        summarize(args.out)
        return
    instructions = args.out / "trace_protocol.json"
    cases_file = args.out / "trace_cases.csv"
    if args.command == "freeze":
        cases = select_cases(args.manifest)
        protocol = {**PROTOCOL, "weather_manifest_sha256": sha256(args.manifest.read_bytes()).hexdigest()}
        if instructions.exists() and json.loads(instructions.read_text()) != json.loads(json.dumps(protocol)):
            raise ValueError("Frozen protocol differs. Choose a separate output directory for a new design.")
        write_json(instructions, protocol)
        cases.to_csv(cases_file, index=False)
        return
    if not instructions.exists() or not cases_file.exists():
        raise ValueError("Freeze the design before running trace cases.")
    if not 0 <= args.shard_index < args.shard_count or args.threads < 1:
        parser.error("Use positive threads and an available zero-based shard index")
    torch.set_num_threads(args.threads)
    model = Model(args.checkpoint, 4)
    parts = args.out / "parts"
    parts.mkdir(exist_ok=True)
    args.cache.mkdir(parents=True, exist_ok=True)
    if args.scope == "synthetic":
        meta = {"case_id": "synthetic_16", "split": "synthetic", "system": "synthetic"}
        one_pair(model, *synthetic_marker(), "synthetic_16", "future_warning", detail=True, jacobian=False,
                 cache=args.cache, out=parts, meta=meta, scope=args.scope)
        return
    from phase2_pair2.covariate_front.covariate_front_weather import Weather15

    weather = Weather15(args.data)
    rows = pd.read_csv(cases_file)
    rows = rows[rows.split.eq(args.scope)][:args.limit]
    first = rows.iloc[0].case_id
    if args.command == "preflight":
        build_preflight(model, weather, next(rows.itertuples(index=False)), args.out)
        return
    for row in rows.iloc[args.shard_index::args.shard_count].itertuples(index=False):
        meta = {key: getattr(row, key) for key in ("case_id", "split", "system", "point_id", "o", "onset")}
        for key in args.families:
            detailed = row.case_id == first and args.scope == "discovery"
            one_pair(model, *front_inputs(weather, row, key), row.case_id, key, detail=detailed,
                     jacobian=detailed and key in ("pressure", "upstream"), cache=args.cache, out=parts,
                     meta=meta, scope=args.scope)


if __name__ == "__main__":
    main()
