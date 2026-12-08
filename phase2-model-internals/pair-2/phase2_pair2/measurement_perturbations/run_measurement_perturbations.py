#!/usr/bin/env python3
"""Run the staged TiRex-2 measurement perturbation study from the repository cache."""

import argparse
import json
import multiprocessing
import os
from concurrent.futures import ProcessPoolExecutor
from hashlib import file_digest, sha256
from pathlib import Path
from time import perf_counter
from types import SimpleNamespace

os.environ["TORCHDYNAMO_DISABLE"] = "1"

import numpy as np
import pandas as pd

from phase2_pair2.paths import EXPERIMENTS, ROOT
from phase2_pair2.pilot.run_phase2_pilot import DEFAULT_DATA, REVISION, atomic, save, write_json
from phase2_pair2.source_provenance import source_digest

DEFAULT_OUT = ROOT / "data/tirex2-measurement-perturbations"
DEFAULT_PILOT = EXPERIMENTS / "32_root_cause/case_split.csv"
DEFAULT_REPORT = EXPERIMENTS / "measurement_perturbations"
HF_CACHE = Path(os.environ.get("HF_HUB_CACHE", Path(os.environ.get("HF_HOME", Path.home() / ".cache/huggingface")) / "hub"))
DEFAULT_CHECKPOINT = HF_CACHE / "models--NX-AI--TiRex-2/snapshots" / REVISION

SEED = 1907
N_BOOTSTRAP = 4000
LEADS = 24
MODULES = (
    "measurement_perturbation_design.py",
    "measurement_perturbation_inference.py",
    "measurement_perturbation_statistics.py",
    "measurement_perturbation_figures.py",
    "root_cause_core.py",
    "root_cause_embedding.py",
    "root_cause_saliency.py",
    "pilot_experiments.py",
    "pilot_cases.py",
)
INFERENCE_MODULES = tuple(name for name in MODULES if name not in (
    "measurement_perturbation_design.py", "measurement_perturbation_statistics.py",
    "measurement_perturbation_figures.py",
))


def file_hash(path):
    with path.open("rb") as handle:
        return file_digest(handle, "sha256").hexdigest()


def content_hash(data):
    return sha256(json.dumps(data, sort_keys=True, allow_nan=False).encode()).hexdigest()


def read_json(path):
    return json.loads(path.read_text())


def write_csv(path, frame):
    atomic(path, lambda handle: handle.write(frame.to_csv(index=False).encode()))


def source_hashes(names):
    return {name: source_digest(name) for name in names}


def arguments():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("prepare", "pilot", "freeze", "evaluate", "report", "run"))
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--pilot-split", type=Path, default=DEFAULT_PILOT)
    parser.add_argument("--reference-dir", type=Path)
    parser.add_argument("--reference-grid", type=Path)
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument("--report-dir", type=Path, default=DEFAULT_REPORT)
    parser.add_argument("--cases-per-cohort", type=int, default=300)
    parser.add_argument("--subset-per-block", type=int, default=1)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--batch-size", type=int, default=33)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--shard-index", type=int, default=0)
    parser.add_argument("--shard-count", type=int, default=1)
    parser.add_argument("--pilot-report", action="store_true", help="Report engineering-pilot scores only.")
    args = parser.parse_args()
    if min(args.cases_per_cohort, args.subset_per_block, args.threads, args.batch_size, args.workers) < 1:
        parser.error("sample sizes, thread count, workers and batch size must be positive")
    if not 0 <= args.shard_index < args.shard_count:
        parser.error("require 0 <= shard index < shard count")
    if args.stage == "run" and args.shard_count != 1:
        parser.error("use the pilot and evaluate stages to distribute shards")
    if args.pilot_report and args.stage != "report":
        parser.error("--pilot-report is only available for the report stage")
    return args


def prepare(args):
    from .measurement_perturbation_design import prepare_design

    cases, _ = prepare_design(
        args.data, args.out, args.pilot_split,
        cases_per_cohort=args.cases_per_cohort, subset_per_block=args.subset_per_block, seed=SEED,
        reference_dir=args.reference_dir, reference_grid=args.reference_grid,
    )
    print(cases.groupby(["split", "cohort"]).agg(
        starts=("case_id", "size"), blocks=("block", "nunique")
    ).to_string(), flush=True)


def design(args):
    from .measurement_perturbation_design import read_design

    cases, details = read_design(args.out)
    if cases.case_id.duplicated().any():
        raise ValueError("Duplicate case IDs in the frozen design")
    return cases, details


def case_inputs(row):
    lags = np.array([[getattr(row, f"{variant}_lag_{i}") for i in (1, 2)]
                     for variant in ("match", "near", "solar")], dtype=float)
    lags = np.nan_to_num(lags, nan=-1).astype(int)
    doses = np.array([getattr(row, f"dose_{i}") for i in range(1, 5)], dtype=np.float32)
    signed = [getattr(row, f"signed_dose_{i}", np.nan) for i in range(1, 5)]
    return lags, doses, np.asarray(signed, dtype=np.float32) if np.isfinite(signed).all() else None


def case_address(args, row, identity):
    case_id = str(row.case_id)
    if not case_id or not all(c.isalnum() or c in "_-" for c in case_id):
        raise ValueError(f"Invalid case ID {case_id!r}")
    return args.out / "forecasts" / row.split / case_id[:2] / (case_id + ".npz"), f"{identity}:{case_id}"


def load_case(row, path, key):
    from .measurement_perturbation_inference import cached_case

    if row.match_lag_1 >= 0:
        required = []
        if row.split == "evaluation":
            required += ["near_edited", "same_edited"]
            if bool(row.sweep):
                required.append("sweep")
            if bool(row.embedding):
                required.extend(("embedding_forecasts", "embedding_native_parity_max_c", "embedding_clean_parity_max_c"))
            if np.isfinite(getattr(row, "signed_dose_1", np.nan)):
                required.append("signed_edited")
        return cached_case(path, key, require=required)
    if row.split != "pilot":
        raise ValueError(f"Evaluation case {row.case_id} has no primary match")
    try:
        with np.load(path, allow_pickle=False) as data:
            if data["identity"].item() != key:
                return None
            result = {name: data[name] for name in ("history", "truth", "quantiles", "clean")}
        return result if result["clean"].shape == (64, 9) and np.isfinite(result["clean"]).all() else None
    except (OSError, KeyError, ValueError):
        return None


def run_identity(args, split):
    protocol_file = args.out / "protocol.json"
    code = source_hashes(INFERENCE_MODULES)
    if split == "evaluation":
        protocol = read_json(protocol_file)
        if protocol["inference_code"] != code or protocol["design_sha256"] != file_hash(args.out / "cases.csv"):
            raise ValueError("The evaluation protocol differs from the frozen design or inference code")
        if protocol["analysis_code"] != analysis_hashes():
            raise ValueError("The scoring or figures have changed since the evaluation was frozen")
        if protocol["batch_size"] != args.batch_size or protocol["threads"] != args.threads:
            raise ValueError("Use the batch size and thread count in the frozen evaluation protocol")
        return content_hash(protocol)
    return content_hash({
        "design_sha256": file_hash(args.out / "cases.csv"),
        "inference_code": code,
        "batch_size": args.batch_size,
        "threads": args.threads,
        "checkpoint": REVISION,
    })


def analysis_hashes():
    return source_hashes((
        "measurement_perturbation_statistics.py", "measurement_perturbation_figures.py",
        "measurement_perturbation_report.py",
    ))


def initialize_worker(args):
    from .measurement_perturbation_design import load_weather
    from .measurement_perturbation_inference import make_model

    global worker_model, worker_weather
    worker_model = make_model(args.checkpoint, args.threads, args.batch_size)
    worker_weather = load_weather(args.data)


def infer_rows(args, rows, identity):
    from .measurement_perturbation_design import case_arrays
    from .measurement_perturbation_inference import native_clean, run_case, save_case

    pending = []
    for row in rows:
        path, key = case_address(args, row, identity)
        if load_case(row, path, key) is None:
            pending.append((row, path, key))
    if not pending:
        return 0
    initialize_worker(args)
    for index, (row, path, key) in enumerate(pending, 1):
        history, truth = case_arrays(worker_weather, row)
        lags, doses, signed = case_inputs(row)
        start = perf_counter()
        if (lags[0] < 0).any():
            if row.split != "pilot":
                raise ValueError(f"Evaluation case {row.case_id} has no primary match")
            model = worker_model
            forecasts = {
                "history": history, "truth": truth, "magnitudes_c": doses,
                "quantiles": model.net.quantiles.detach().cpu().numpy(),
                "clean": native_clean(model, history[None])[0],
            }
        else:
            evaluation = row.split == "evaluation"
            forecasts = run_case(
                worker_model, history, truth, lags, doses,
                controls=evaluation, sweep=evaluation and bool(row.sweep),
                embedding=evaluation and bool(row.embedding),
                signed_errors_c=signed if evaluation else None,
                fixed_controls="if_switched" if evaluation else False,
                sweep_magnitudes_c=[row.sweep_dose_1, row.sweep_dose_2] if evaluation and row.sweep else None,
            )
        forecasts["wall_seconds"] = np.asarray(perf_counter() - start)
        if "edited" in forecasts:
            save_case(path, key, forecasts)
        else:
            save(path, identity=np.asarray(key), **forecasts)
        if index == 1 or index % 10 == 0 or index == len(pending):
            print(f"{row.split} {row.case_id} {index}/{len(pending)} {forecasts['wall_seconds']:.2f} s", flush=True)
    return len(pending)


def infer(args, split):
    from .measurement_perturbation_design import verify_weather

    cases, details = design(args)
    verify_weather(args.data, details)
    identity = run_identity(args, split)
    rows = [SimpleNamespace(**row) for row in cases[cases.split.eq(split)].to_dict("records")]
    shard = rows[args.shard_index::args.shard_count]
    if args.workers == 1 or len(shard) <= 1:
        count = infer_rows(args, shard, identity)
    else:
        workers = min(args.workers, len(shard))
        with ProcessPoolExecutor(max_workers=workers, mp_context=multiprocessing.get_context("spawn")) as pool:
            jobs = [pool.submit(infer_rows, args, shard[i::workers], identity) for i in range(workers)]
            count = sum(job.result() for job in jobs)
    print(f"{split} shard {args.shard_index + 1}/{args.shard_count}: {count} new case archives", flush=True)


def load_forecasts(args, split):
    cases, _ = design(args)
    cases = cases[cases.split.eq(split)].reset_index(drop=True)
    identity = run_identity(args, split)
    results, missing = [], []
    for row in cases.itertuples(index=False):
        path, key = case_address(args, row, identity)
        result = load_case(row, path, key)
        if result is None:
            missing.append(row.case_id)
        else:
            results.append(result)
    if missing:
        raise RuntimeError(f"{split}: {len(missing)}/{len(cases)} missing or invalid forecasts ({', '.join(missing[:5])})")
    if not results:
        raise ValueError(f"No {split} cases in the frozen design")
    quantiles = results[0]["quantiles"]
    if any(not np.array_equal(item["quantiles"], quantiles) for item in results):
        raise ValueError("Native quantile levels differ between archives")
    return cases, results, quantiles


def stack(records, key):
    return np.stack([record[key] for record in records])


def preflight(args):
    from .measurement_perturbation_design import case_arrays
    from .measurement_perturbation_inference import benchmark, engineering_checks

    cases, _ = design(args)
    probe = cases[cases.split.eq("pilot") & cases.match_lag_1.ge(37)]
    if probe.empty:
        raise ValueError("The development design has no matched engineering cases")
    identity = run_identity(args, "pilot")
    path = args.out / "engineering.json"
    if path.exists() and read_json(path)["identity"] == identity:
        return
    initialize_worker(args)
    row = next(probe.itertuples(index=False))
    history, truth = case_arrays(worker_weather, row)
    hours = worker_weather.times.tz_localize(None).to_numpy(dtype="datetime64[h]")
    origin = np.datetime64(pd.Timestamp(row.origin).tz_convert(None), "h")
    checks = engineering_checks(
        worker_model, history, truth, history_hours=hours[row.o - len(history):row.o],
        truth_hours=hours[row.o:row.o + len(truth)], origin_hour=origin,
    )
    timings = benchmark(worker_model, history)
    write_json(path, {
        "identity": identity, "case_id": str(row.case_id), "settings": worker_model.settings(),
        "checks": checks, "benchmark": timings,
    })


def freeze(args):
    from .measurement_perturbation_report import json_value
    from .measurement_perturbation_statistics import development_bands, score

    cases, records, quantiles = load_forecasts(args, "pilot")
    engineering = read_json(args.out / "engineering.json")
    if engineering["identity"] != run_identity(args, "pilot"):
        raise ValueError("The engineering checks do not match the development run")
    bands = development_bands(cases, quantiles, stack(records, "truth"), stack(records, "clean"))
    mask = np.array(["edited" in item for item in records])
    matched = [item for item, keep in zip(records, mask) if keep]
    scores = score(
        cases.loc[mask].reset_index(drop=True), quantiles, stack(matched, "truth"), stack(matched, "clean"),
        stack(matched, "edited"), stack(matched, "magnitudes_c"), bands, n_bootstrap=N_BOOTSTRAP, seed=SEED,
    )
    write_csv(args.out / "pilot_primary.csv", scores.primary)
    planned, _ = design(args)
    evaluation = planned.loc[planned.split.eq("evaluation")]
    pilot_blocks = scores.primary.set_index(["cohort", "metric"]).n_blocks
    widths = {}
    for row in scores.primary.itertuples():
        if row.metric in bands and evaluation.cohort.eq(row.cohort).any():
            blocks = evaluation.loc[evaluation.cohort.eq(row.cohort), "block"].nunique()
            factor = np.sqrt(pilot_blocks.loc[row.cohort, row.metric] / blocks)
            widths.setdefault(row.cohort, {})[row.metric] = (row.high - row.low) * factor
    protocol = json_value({
        "design_sha256": file_hash(args.out / "cases.csv"),
        "engineering_sha256": file_hash(args.out / "engineering.json"),
        "checkpoint": REVISION,
        "batch_size": args.batch_size,
        "threads": args.threads,
        "inference_code": source_hashes(INFERENCE_MODULES),
        "analysis_code": analysis_hashes(),
        "n_bootstrap": N_BOOTSTRAP,
        "bootstrap_seed": SEED,
        "primary_leads": LEADS,
        "bands": bands,
        "quantiles": quantiles,
        "evaluation_starts": evaluation.groupby("cohort").size().to_dict(),
        "evaluation_blocks": evaluation.groupby("cohort").block.nunique().to_dict(),
        "pilot_median_seconds_per_matched_case": np.median(stack(matched, "wall_seconds")),
        "approximate_evaluation_interval_widths_from_pilot_blocks": widths,
        "branch_control_rule": "Rerun the affected case with fixed scaler and differencing when a primary edit switches the native differencing branch.",
        "embedding_batch_policy": "Preserve the native row order and physical batch composition during replay. Verify exact no-op and clean forecast parity for every embedding case.",
        "figures": {
            "examples": "Closest case to cohort median paired pinball loss change. Case-ID ties. Show lag 33 and its match with a positive second-stratum dose.",
            "dose": "four fixed magnitude strata; both signs displayed",
            "sweep": "prespecified block-balanced cases at typical and upper-range errors",
            "calibration": "all checkpoint quantiles plus q10–q90",
        },
    })
    path = args.out / "protocol.json"
    if path.exists() and read_json(path) != protocol:
        raise ValueError("The existing evaluation protocol differs. Use a new --out for a new protocol.")
    write_json(path, protocol)
    print(f"Frozen protocol {content_hash(protocol)}", flush=True)
    print(scores.primary.to_string(index=False), flush=True)


def main():
    args = arguments()
    if args.stage in ("prepare", "run"):
        prepare(args)
    if args.stage in ("pilot", "run"):
        if args.shard_index == 0:
            preflight(args)
        infer(args, "pilot")
    if args.stage in ("freeze", "run"):
        freeze(args)
    if args.stage in ("evaluate", "run"):
        infer(args, "evaluation")
    if args.stage in ("report", "run"):
        from .measurement_perturbation_report import report

        split = "pilot" if args.pilot_report else "evaluation"
        cases, records, quantiles = load_forecasts(args, split)
        _, details = design(args)
        report(args, split, cases, records, quantiles, details)


if __name__ == "__main__":
    main()
