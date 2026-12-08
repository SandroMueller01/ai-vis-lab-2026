"""Run native-weather and additive-pulse TiRex-2 forecasts on frozen starts."""

import argparse
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import torch

from phase2_pair2.covariate_front.covariate_front_weather import trailing_change
from phase2_pair2.covariate_front.trace.covariate_front_trace import Q50
from phase2_pair2.covariate_front.trace.covariate_front_trace_run import CHECKPOINT
from phase2_pair2.covariate_front.upwind.covariate_front_upwind_hooks import scale_state
from phase2_pair2.covariate_front.upwind.covariate_front_upwind_recent import pulse
from phase2_pair2.covariate_front.upwind.covariate_front_upwind_transport import cue_input, replay
from phase2_pair2.pilot.pilot_experiments import CHECKPOINT_SHA256, Model
from phase2_pair2.source_provenance import source_digest

from .covariate_front_generalization import (
    ALERT_HORIZON,
    CONTEXT,
    EVIDENCE,
    HORIZON,
    OUT,
    REPLICATION,
    SEED,
    Grid,
    crossings,
    episodes,
    frozen_design,
    sha,
    verify_archive,
    write_json,
)
from .covariate_front_generalization_scores import BANDS, groups, load_starts, stat

WEATHER = ("P0", "wind", "P0_wind")
PULSES = ("single", "gated", "network")
CONTRASTS = (
    ("single", "native"), ("gated", "single"), ("network", "gated"), ("network", "native"),
    ("single", "single_shift"), ("gated", "gated_shift"), ("network", "network_shift"),
    *((w, f"{w}_shift") for w in WEATHER), *((w, "native") for w in WEATHER),
)


def stratified(rows, frozen):
    names = frozen["model_sample"]
    front = rows.kind.eq("front")
    gate = np.select([rows.agreement_arrival.notna(), rows.fitted_arrival.notna()],
                     ["agreement", "fitted"], default="neither")
    group = rows.assign(gate=gate, sample_lead=rows.lead.where(front, "quiet"))
    rng = np.random.default_rng(SEED)
    parts = []
    for (_, band, status), subset in group.groupby(["target_class", "sample_lead", "gate"]):
        limit = names["front"] if band != "quiet" else names["quiet_baseline" if status == "neither" else
                                                               "quiet_active"]
        take = min(len(subset), limit)
        drawn = rng.choice(subset.index, size=take, replace=False)
        parts.append(subset.loc[drawn].assign(stratum_size=len(subset), stratum_draws=take,
                                             sample_p=take/len(subset)))
    result = pd.concat(parts).sort_values(["issue_hour", "point_id"]).reset_index(drop=True)
    return result.assign(model_weight=result.target_weight/result.sample_p)


def past_pairs(grid, col, j, target):
    raw = grid.raw
    p0 = trailing_change(raw["P0"][j-CONTEXT-27:j, col])[None, :]
    u, v = (raw[name][j-CONTEXT-24:j, col] for name in ("UU", "VV"))
    wind = np.array([u, v, np.hypot(u, v)])
    for name, channels in zip(WEATHER, (p0, wind, np.vstack((p0[:, 3:], wind))), strict=True):
        real, shifted = channels[:, -CONTEXT:].copy(), channels[:, -CONTEXT:].copy()
        current, previous = channels[:, -24:], channels[:, -48:-24]
        common = np.isfinite(current) & np.isfinite(previous)
        real[:, -24:] = np.where(common, current, np.nan)
        shifted[:, -24:] = np.where(common, previous, np.nan)
        if not np.array_equal(np.isfinite(real), np.isfinite(shifted)):
            raise ValueError(f"{name} control has different finite support")
        yield name, Model.series(target, real), Model.series(target, shifted)


def sources(row, arm):
    arrays = [str(getattr(row, f"{arm}_source_{field}")).split("|") for field in ("indices", "offsets")]
    return [(int(node), int(offset), 0.) for node, offset in zip(*arrays, strict=True)]


def pulse_replays(model, grid, row, col, target, native):
    found = {arm: (native, native, False) for arm in PULSES}
    if not np.isfinite(row.fitted_arrival):
        return found
    clock = int(row.fitted_arrival)-1
    case = SimpleNamespace(o=row.o, col=col)
    single = pulse(grid, case, clock, sources(row, "fitted"))
    agreement = np.isfinite(row.agreement_arrival)
    network = None
    if agreement:
        assert row.agreement_arrival == row.fitted_arrival
        network = pulse(grid, case, clock, sources(row, "agreement"))
    local = next((p[0] for p in (single, network) if p is not None), None)
    if local is None:
        return found
    reference = cue_input(target, local)
    fixed, _ = scale_state(model, reference)
    empty = replay(model, reference, fixed_state=fixed)[0][Q50]
    for name, pulse_args in (("single", single), ("network", network)):
        if pulse_args is not None:
            curves = [native + (replay(model, cue_input(target, series), fixed_state=fixed)[0][Q50] - empty)
                      for series in pulse_args[1:]]
            found[name] = (*curves, True)
    if agreement:
        found["gated"] = found["single"]
    if not found["gated"][2]:
        found["network"] = (native, native, False)
    return found


def clock(hist, curve):
    joined = np.r_[hist[-64:], curve]
    change = trailing_change(joined)
    anomaly = change.copy()
    anomaly[24:] -= change[:-24]
    anomaly[:24] = np.nan
    detected = episodes(crossings(change, anomaly)) - 63
    valid = detected[(detected >= 1) & (detected <= ALERT_HORIZON)]
    return float(valid[0]) if len(valid) else np.nan


def measure(row, name, curve, native, target, truth, active):
    if not np.isfinite(curve).all():
        raise ValueError(f"Nonfinite q50 in {row.start_id}, {name}")
    error = np.nan
    if row.kind == "front":
        after = slice(int(row.onset)-1, int(row.onset)+6)
        error = float(np.mean(abs(curve[after]-truth[after])))
    arrival = clock(target, curve)
    lead_delta = np.convolve(curve-native, np.ones(7)/7, mode="valid")
    return {"start_id": row.start_id, "archive": row.archive, "resolution_km": row.resolution_km,
            "region": row.region, "target_class": row.target_class, "vienna": row.vienna,
            "kind": row.kind, "lead": row.lead, "onset": row.onset, "block": row.block, "system": row.system,
            "model_weight": row.model_weight, "arm": name, "entered_model": active,
            "onset_mae_c": error, "false_cooling": float(np.min(lead_delta) <= -.20),
            "minimum_mean_delta_c": float(np.min(lead_delta)), "forecast_arrival_h": arrival,
            "timely": bool(abs(arrival-row.onset) <= 3), "weather_timely": abs(row.agreement_arrival-row.onset) <= 3,
            **{f"q50_{h+1}": val for h, val in enumerate(curve)}}


def run_archive(archive, out, evidence, checkpoint, threads, batch_size):
    frozen = frozen_design(out, evidence)
    verify_archive(frozen, archive)
    sample = stratified(load_starts(out, archive), frozen)
    sample[["start_id", "archive", "point_id", "issue_hour", "target_class", "kind", "lead", "gate",
            "block", "target_weight", "stratum_size", "stratum_draws", "sample_p", "model_weight"]].to_csv(
        evidence / f"model-sample-{archive}.csv", index=False)
    checkpoint_dir = out / f"batches-{archive}"
    checkpoint_dir.mkdir(exist_ok=True)
    signature = {"freeze": sha(evidence / "freeze.json"), "input": sha(out / f"starts-{archive}.parquet"),
                 "model_script": source_digest(Path(__file__).name), "threads": threads, "batch_size": batch_size,
                 "sample": sample.start_id.tolist()}
    manifest = checkpoint_dir / "manifest.json"
    if manifest.exists() and json.loads(manifest.read_text()) != signature:
        raise ValueError(f"{archive} has batches from another run in {checkpoint_dir}")
    write_json(manifest, signature)
    grid = Grid(archive)
    torch.set_num_threads(threads)
    model = Model(checkpoint, batch_size)
    pins = out / f"pins-{archive}.json"
    files = []
    for start in range(0, len(sample), 8):
        destination = checkpoint_dir / f"start-{start:04d}.parquet"
        files.append(destination)
        if destination.exists():
            continue
        batch, jobs = [], []
        for row in sample.iloc[start:start+8].itertuples(index=False):
            col, j = grid.cols[row.point_id], row.o
            target, truth = grid.temp[j-CONTEXT:j, col], grid.temp[j:j+HORIZON, col]
            batch.append((row, col, target, truth))
            jobs.append(Model.series(target))
            for _, real, shifted in past_pairs(grid, col, j, target):
                jobs.extend((real, shifted))
        q50 = model.forecast(jobs, quantiles=[Q50])[0].reshape(len(batch), 1+2*len(WEATHER), HORIZON)
        output, parity = [], []
        for (row, col, target, truth), predictions in zip(batch, q50, strict=True):
            native = predictions[0]
            if start == 0:
                native_route = replay(model, (target, None, None))[0][Q50]
                np.testing.assert_allclose(native, native_route, atol=.01, rtol=0)
                parity.append(float(np.max(abs(native-native_route))))
            output.append(measure(row, "native", native, native, target, truth, True))
            for index, name in enumerate(WEATHER):
                for arm, curve in zip((name, f"{name}_shift"), predictions[1+2*index:3+2*index], strict=True):
                    output.append(measure(row, arm, curve, native, target, truth, True))
            for name, (real, shifted, active) in pulse_replays(model, grid, row, col, target, native).items():
                output.append(measure(row, name, real, native, target, truth, active))
                output.append(measure(row, f"{name}_shift", shifted, native, target, truth, active))
        if parity:
            write_json(pins, {"settings": model.settings(), "sha256": CHECKPOINT_SHA256,
                              "wrapper_route_max_q50_gap_c": max(parity)})
        temporary = destination.with_suffix(".tmp")
        pd.DataFrame(output).to_parquet(temporary, index=False)
        temporary.replace(destination)
        if start % 32 == 0 or start+8 >= len(sample):
            print(f"{archive}: {min(start+8, len(sample))}/{len(sample)} starts", flush=True)
    results = pd.concat(map(pd.read_parquet, files), ignore_index=True)
    temporary = out / f"model-{archive}.tmp"
    results.to_parquet(temporary, index=False)
    temporary.replace(out / f"model-{archive}.parquet")


def summarize(out, evidence):
    summaries, contrasts = [], []
    tables = [pd.read_parquet(out / f"model-{archive}.parquet") for archive in REPLICATION]
    for scope, rows in groups(pd.concat(tables, ignore_index=True)):
        for band in ("all", *BANDS, "quiet"):
            if band == "quiet":
                part = rows.loc[rows.kind.eq("quiet")]
                measures = ("false_cooling",)
            else:
                part = rows.loc[rows.kind.eq("front") & (rows.lead.eq(band) if band != "all" else True)]
                measures = ("onset_mae_c", "timely")
            keys = ["start_id", "block", "system", "model_weight"]
            for name, values in part.groupby("arm"):
                for metric in measures:
                    data = values[metric].to_numpy(dtype=float)
                    summaries.append({"scope": scope, "lead": band, "arm": name, "metric": metric,
                                      "count": int(data.sum()) if metric != "onset_mae_c" else None,
                                      "n_active": int(values.entered_model.sum()),
                                      **stat(values, data, "model_weight")})
            for metric in measures:
                pivot = part.pivot(index=keys, columns="arm", values=metric).reset_index()
                if pivot.empty:
                    continue
                for a, b in CONTRASTS:
                    diff = pivot[a].astype(float)-pivot[b].astype(float)
                    contrasts.append({"scope": scope, "lead": band, "arm": f"{a} − {b}", "metric": metric,
                                      **stat(pivot, diff.to_numpy(), "model_weight")})
                    if (a, b) == ("network", "gated"):
                        keep = part.loc[part.arm.eq("network") & part.entered_model, "start_id"]
                        accepted = pivot.loc[pivot.start_id.isin(keep)]
                        contrasts.append({"scope": scope, "lead": band, "arm": "network − gated (accepted)",
                                          "metric": metric, **stat(accepted, diff.loc[accepted.index].to_numpy(),
                                                                  "model_weight")})
            if band != "quiet":
                native = part.loc[part.arm.eq("native")]
                for name, sample in (("native", native), ("network", part.loc[part.arm.eq("network")])):
                    gap = sample.weather_timely.astype(float)-sample.timely.astype(float)
                    contrasts.append({"scope": scope, "lead": band, "arm": f"weather clock − {name}",
                                      "metric": "timely", **stat(sample, gap.to_numpy(), "model_weight")})
    pd.DataFrame(summaries).to_csv(evidence / "model_scores.csv", index=False)
    pd.DataFrame(contrasts).to_csv(evidence / "model_contrasts.csv", index=False)
    write_json(evidence / "model_pins.json", {archive: json.loads((out / f"pins-{archive}.json").read_text())
                                             for archive in REPLICATION})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", choices=(*REPLICATION, "summarize"))
    parser.add_argument("--out", default=OUT, type=Path)
    parser.add_argument("--evidence", default=EVIDENCE, type=Path)
    parser.add_argument("--checkpoint", default=CHECKPOINT, type=Path)
    parser.add_argument("--threads", default=2, type=int)
    parser.add_argument("--batch-size", default=8, type=int)
    args = parser.parse_args()
    if args.archive == "summarize":
        summarize(args.out, args.evidence)
    else:
        run_archive(args.archive, args.out, args.evidence, args.checkpoint, args.threads, args.batch_size)


if __name__ == "__main__":
    main()
