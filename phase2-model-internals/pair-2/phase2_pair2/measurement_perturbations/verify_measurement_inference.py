"""Verify fresh measurement forecasts and reproduce sensitivity checks."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from itertools import repeat
from multiprocessing import get_context
from pathlib import Path

import numpy as np

from .measurement_perturbation_design import read_design
from .measurement_perturbation_inference import END_LAGS, _predict, make_model, raw_edits
from .measurement_perturbation_statistics import score
from .run_measurement_perturbations import DEFAULT_CHECKPOINT, DEFAULT_OUT, content_hash, read_json

EDIT_SHAPE = (2, 4, 2, 2)


def archive(root, row):
    return root / "forecasts/evaluation" / row.case_id[:2] / f"{row.case_id}.npz"


def compare_replay(frozen, fresh, cases):
    """Require the same archive fields and values, excluding wall-clock measurements."""
    for row in cases.itertuples(index=False):
        with (
            np.load(archive(frozen, row), allow_pickle=False) as prior,
            np.load(archive(fresh, row), allow_pickle=False) as replay,
        ):
            if set(prior.files) != set(replay.files):
                raise ValueError(f"{row.case_id} has different archived fields")
            for name in prior.files:
                if name != "wall_seconds":
                    np.testing.assert_array_equal(replay[name], prior[name], err_msg=f"{row.case_id} {name}")
            if row.embedding:
                np.testing.assert_array_equal(replay["embedding_native_parity_max_c"], 0)
                np.testing.assert_array_equal(replay["embedding_clean_parity_max_c"], 0)
    print(f"All {len(cases)} evaluation archives match exactly in every field except runtime.")


def primary_inputs(history, end_interior_lags, doses):
    lags = np.broadcast_to(end_interior_lags[:, None, None, :], EDIT_SHAPE)
    errors = doses[None, :, None, None] * np.array([-1, 1])[None, None, :, None]
    errors = np.broadcast_to(errors, EDIT_SHAPE)
    edited, applied = raw_edits(history, lags.ravel(), errors.ravel())
    return edited, applied.reshape(EDIT_SHAPE)


def infer(args, rows):
    model = make_model(args.checkpoint, threads=4, batch_size=33)
    # Swap the edge and interior row for every pair, stratum, and sign in the 33-row batch.
    swapped = np.arange(32).reshape(-1, 2)[:, ::-1].ravel()
    results = []
    for index, row in enumerate(rows, 1):
        output = args.output / "forecasts" / f"{row.case_id}.npz"
        if output.is_file():
            with np.load(output, allow_pickle=False) as data:
                results.append({name: data[name] for name in data.files})
            continue
        with np.load(archive(args.frozen, row), allow_pickle=False) as source:
            if source["identity"].item() != f"{args.protocol_id}:{row.case_id}":
                raise ValueError(f"{row.case_id} does not match the frozen evaluation protocol")
            history = source["history"]
            native_clean = source["clean"]
            native_edits = source["edited"]
            truth = source["truth"]
            lags = np.column_stack((END_LAGS, source["interior_lags"][0]))
            doses = (
                source["magnitudes_c"] if args.check == "row-order" else
                np.array([getattr(row, f"tight_dose_{i}") for i in range(1, 5)], dtype=np.float32)
            )
        edited, applied = primary_inputs(history, lags, doses)
        if args.check == "row-order":
            edited = edited[swapped]
        result = _predict(model, np.concatenate((history[None], edited)))
        clean, forecasts = result["forecast"][0], result["forecast"][1:]
        if args.check == "row-order":
            forecasts = forecasts[swapped]
        forecasts = forecasts.reshape(native_edits.shape)
        item = {
            "clean": clean, "edited": forecasts, "truth": truth, "doses": doses,
            "applied_errors_c": applied, "clean_diff": result["diff"][0],
            "n_branch_switches": np.count_nonzero(result["diff"] != result["diff"][0]),
            "n_pre_sort_crossings": result["crossings"].sum(),
            "max_clean_difference_c": np.max(np.abs(clean - native_clean)),
            "max_edit_difference_from_primary_c": np.max(np.abs(forecasts - native_edits)),
        }
        temp = output.with_suffix(".tmp.npz")
        np.savez_compressed(temp, **item)
        temp.replace(output)
        results.append(item)
        if index == 1 or index % 20 == 0 or index == len(rows):
            print(f"{args.check}: {row.case_id} {index}/{len(rows)}", flush=True)
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("check", choices=["replay", "row-order", "tight-reference"])
    parser.add_argument("--frozen", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument("--output", type=Path, required=True,
                        help="Directory holding the fresh replay, or a new directory for a sensitivity check.")
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    args.output = args.output.resolve()
    manifest, _ = read_design(args.frozen)
    cases = manifest[manifest.split.eq("evaluation")]
    if args.check == "replay":
        if args.output == args.frozen.resolve():
            parser.error("Use a separate directory for the fresh replay")
        compare_replay(args.frozen, args.output, cases)
        return
    identity = f"{args.check}:{args.frozen.resolve()}"
    marker = args.output / "source.txt"
    if args.workers < 1:
        parser.error("--workers must be positive")
    protocol = read_json(args.frozen / "protocol.json")
    args.protocol_id = content_hash(protocol)
    if protocol["batch_size"] != 33 or protocol["threads"] != 4:
        raise ValueError("This audit requires the frozen 33-row batch and four-thread configuration")
    if args.output.exists() and (not marker.is_file() or marker.read_text() != identity):
        parser.error("--output must be new or an existing directory for this exact check")
    (args.output / "forecasts").mkdir(parents=True, exist_ok=True)
    marker.write_text(identity)

    if args.check == "row-order":
        cases = cases[cases.embedding]
    cases = cases.reset_index(drop=True)
    rows = list(cases.itertuples(index=False))
    workers = min(args.workers, len(rows))
    chunks = [rows[i::workers] for i in range(workers)]
    if workers == 1:
        records = infer(args, rows)
    else:
        with ProcessPoolExecutor(max_workers=workers, mp_context=get_context("spawn")) as pool:
            batches = list(pool.map(infer, repeat(args), chunks))
        records = [batches[i % workers][i // workers] for i in range(len(rows))]

    truth, clean, edited, doses = (np.stack([item[key] for item in records])
                                   for key in ("truth", "clean", "edited", "doses"))
    result = score(
        cases, np.asarray(protocol["quantiles"]), truth, clean, edited, doses, protocol["bands"],
        n_bootstrap=protocol["n_bootstrap"], seed=protocol["bootstrap_seed"],
    )
    result.primary.to_csv(args.output / "primary.csv", index=False)
    diagnostics = cases[["case_id", "cohort", "block"]].copy()
    for key in ("clean_diff", "n_branch_switches", "n_pre_sort_crossings",
                "max_clean_difference_c", "max_edit_difference_from_primary_c"):
        diagnostics[key] = [item[key].item() for item in records]
    diagnostics.to_csv(args.output / "diagnostics.csv", index=False)
    print(result.primary[["cohort", "metric", "contrast", "low", "high", "verdict"]].to_string(index=False))


if __name__ == "__main__":
    main()
