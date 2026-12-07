"""Replay frozen TiRex-2 forecasts and cold-front mechanism interventions."""

import argparse
import os
from pathlib import Path
from time import perf_counter

os.environ.setdefault("TORCHDYNAMO_DISABLE", "1")

import numpy as np
import pandas as pd
import torch

from phase2_pair2.covariate_front.generalization.covariate_front_generalization import (
    CONTEXT,
    DEV,
    HORIZON,
    OUT,
    frozen_design,
    sha,
    verify_archive,
    write_json,
)
from phase2_pair2.covariate_front.generalization.covariate_front_generalization_scores import load_starts
from phase2_pair2.covariate_front.trace.covariate_front_trace import Q50
from phase2_pair2.covariate_front.trace.covariate_front_trace_run import CHECKPOINT
from phase2_pair2.paths import EXPERIMENTS, ROOT
from phase2_pair2.pilot.pilot_experiments import CHECKPOINT_SHA256, Model
from phase2_pair2.source_provenance import source_digest

WORK = ROOT / "data/tirex2-front-grid-internals"
EVIDENCE = EXPERIMENTS / "covariate_front/grid_internals"
ARCHIVES = (DEV, "2022-23", "2025-26", "2025-26-vienna-5km")
HISTORICAL = ARCHIVES[1:3]
WEAK = 0.20
LEADS = [f"q50_{h}" for h in range(1, HORIZON + 1)]
TRUTH = [f"truth_{h}" for h in range(1, HORIZON + 1)]


def positions(histories, forecast):
    joined = np.concatenate((histories[:, -64:], forecast), axis=1)
    change = np.full_like(joined, np.nan)
    change[:, 3:] = joined[:, 3:] - joined[:, :-3]
    anomaly = np.full_like(joined, np.nan)
    anomaly[:, 24:] = change[:, 24:] - change[:, :-24]
    cross = np.zeros_like(joined, dtype=bool)
    cross[:, 1:] = (anomaly[:, 1:] <= -2) & (anomaly[:, :-1] <= -2) & (change[:, 1:] <= -2)
    recent = np.lib.stride_tricks.sliding_window_view(cross[:, 28:76], 37, axis=1)
    detected = recent[:, :, -1] & ~recent[:, :, :-1].any(axis=2)
    return np.where(detected.any(axis=1), detected.argmax(axis=1) + 1, np.nan)


def front_metrics(histories, curve, truth, onset):
    timing = positions(histories, curve)
    front = np.isfinite(onset)
    index = np.maximum(0, np.where(front, onset - 1, 0).astype(int))[:, None] + np.arange(7)
    error = np.take_along_axis(curve - truth, index, axis=1)
    mae = np.where(front, np.abs(error).mean(1), np.nan)
    bias = np.where(front, error.mean(1), np.nan)
    status = np.select(
        [~front, ~np.isfinite(timing), abs(timing - onset) > 3, bias >= WEAK],
        ["quiet", "no onset", "mistimed", "weak cooling"], default="hit",
    )
    return timing, mae, bias, status


def starts(archive):
    frame = load_starts(OUT, archive)
    if archive.endswith("5km"):
        paired = load_starts(OUT, "2025-26").loc[lambda f: f.vienna].set_index("issue_hour")
        frame[["system", "block"]] = paired.loc[frame.issue_hour, ["system", "block"]].to_numpy()
    return frame.reset_index(drop=True)


def native_grid(archive):
    from phase2_pair2.covariate_front.generalization.covariate_front_generalization import ARCHIVES as INPUTS
    from phase2_pair2.covariate_front.generalization.covariate_front_generalization import DATA

    source = DATA / INPUTS[archive][0] / "grid_long.parquet"
    data = pd.read_parquet(source, columns=["time", "point_id", "T2M"],
                           filters=[("point_id", "in", list(starts(archive).point_id.unique()))])
    return data.pivot(index="time", columns="point_id", values="T2M").sort_index()


def baseline(args, model):
    rows = starts(args.archive)
    if args.scope != "all":
        rows = rows[rows.kind.eq(args.scope)]
    rows = rows.sort_values(["point_id", "o"]).iloc[args.shard_index::args.shard_count]
    wide = native_grid(args.archive)
    temp = wide.to_numpy(np.float32)
    columns = {point: n for n, point in enumerate(wide.columns)}
    dest = args.work / "native" / args.archive / args.scope / f"shard-{args.shard_index:02}"
    dest.mkdir(parents=True, exist_ok=True)
    spec = {
        "cohort": sha(OUT / f"starts-{args.archive}.parquet"),
        "script": source_digest(Path(__file__).name), "scope": args.scope, "shards": args.shard_count,
        "shard": args.shard_index, "starts": len(rows), "checkpoint_sha256": CHECKPOINT_SHA256,
        "model": model.settings(),
    }
    manifest = dest / "manifest.json"
    if manifest.exists() and pd.read_json(manifest, typ="series").to_dict() != spec:
        raise ValueError(f"Different run in {dest}")
    write_json(manifest, spec)
    width = max(args.batch_size, 128)
    begin = perf_counter()
    for i in range(0, len(rows), width):
        file = dest / f"{i:06}.parquet"
        if file.exists():
            continue
        part = rows.iloc[i:i+width]
        o, c = part.o.to_numpy(), part.point_id.map(columns).to_numpy()
        hist = temp[o[:, None] + np.arange(-CONTEXT, 0), c[:, None]]
        truth = temp[o[:, None] + np.arange(HORIZON), c[:, None]]
        curves, diff = model.forecast([model.series(x) for x in hist], [Q50])
        curves = curves[:, 0]
        if not np.isfinite(curves).all() or not np.isfinite(truth).all():
            raise ValueError("Nonfinite native q50 or truth")
        timing, mae, bias, status = front_metrics(hist, curves, truth, part.onset.to_numpy())
        saved = pd.DataFrame({
            "start_id": part.start_id.to_numpy(), "native_onset": timing, "native_mae": mae,
            "native_bias": bias, "native_status": status, "target_differenced": diff,
            **dict(zip(LEADS, curves.T, strict=True)), **dict(zip(TRUTH, truth.T, strict=True)),
        })
        tmp = file.with_suffix(".tmp")
        saved.to_parquet(tmp, index=False)
        tmp.replace(file)
        if i % (width*4) == 0 or i + width >= len(rows):
            print(f"{args.archive} {args.scope} shard {args.shard_index}: "
                  f"{min(i+width,len(rows))}/{len(rows)} starts in {perf_counter()-begin:.1f} s", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", choices=ARCHIVES)
    parser.add_argument("--scope", choices=("all", "front", "quiet"), default="all")
    parser.add_argument("--work", type=Path, default=WORK)
    parser.add_argument("--checkpoint", type=Path, default=CHECKPOINT)
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--batch-size", type=int, default=48)
    parser.add_argument("--shard-count", type=int, default=1)
    parser.add_argument("--shard-index", type=int, default=0)
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    verify_archive(frozen_design(OUT), args.archive)
    baseline(args, Model(args.checkpoint, args.batch_size))


if __name__ == "__main__":
    main()
