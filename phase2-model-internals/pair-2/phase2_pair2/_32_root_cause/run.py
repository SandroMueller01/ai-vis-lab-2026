#!/usr/bin/env python3
"""Run the pinned TiRex-2 32-hour root-cause experiments."""

import argparse
import hashlib
import importlib
import json
import os
import platform
import sys
from contextlib import ExitStack
from pathlib import Path
from time import perf_counter

os.environ["TORCHDYNAMO_DISABLE"] = "1"

import numpy as np
import pandas as pd

from phase2_pair2.pilot.pilot_cases import CONTEXT, LONG, Weather, spreads
from phase2_pair2.pilot.run_phase2_pilot import DEFAULT_DATA, DEFAULT_OUTPUT, REVISION, atomic, save, write_json

OUT = DEFAULT_OUTPUT.parent / "tirex2-32-hour"
MIN_FORECAST_GAP = 72
SEED = 1907


def load_pilot(path):
    manifest = path / "cases.csv"
    design = json.loads((path / "design.json").read_text())
    with np.load(path / "design.npz") as arrays:
        signature = hashlib.sha256(manifest.read_bytes() + arrays["drop_shape"].tobytes()).hexdigest()
    if signature != design["manifest_id"]:
        raise ValueError("Phase II pilot manifest does not match the saved design")
    return pd.read_csv(manifest, dtype={"case_id": str}), signature


def split_cases(weather, discovery, count):
    """Freeze discovery, independent confirmation blocks and overlap annotations."""
    rng = np.random.default_rng(SEED)
    all_discovery = discovery.copy()
    front_blocks = discovery[discovery.exp10.eq("pre-front")].groupby("block").o.min().sort_values()
    # The 80 original replacements cover every available front. Reserve whole
    # events at four evenly spaced times before looking at any model response.
    held_fronts = set(front_blocks.iloc[np.linspace(1, len(front_blocks) - 2, 4, dtype=int)].index)
    held_weeks = set()
    for _, season in discovery[discovery.exp10.eq("ordinary")].groupby("season"):
        weeks = sorted(season.block.unique())
        held_weeks.update(rng.choice(weeks, size=min(2, len(weeks)), replace=False))
    origin_week = pd.to_datetime(discovery.origin, utc=True).dt.tz_localize(None).dt.to_period("W-SUN").astype(str)
    discovery = discovery[~discovery.block.isin(held_fronts | held_weeks) & ~origin_week.isin(held_weeks)]
    ordinary = weather.saved()
    ordinary = ordinary[
        ordinary.tag.eq("grid") & ordinary.event.eq("") & ordinary.change24.notna() & ordinary.block.isin(held_weeks)
    ].assign(exp10="ordinary")
    front = weather.near_front([-6], CONTEXT)
    front = front[front.block.isin(held_fronts)]
    front = front.loc[
        [weather.truth(row)[6] - weather.truth(row)[6:13].min() >= 2 for row in front.itertuples()]
    ].assign(exp10="pre-front")
    candidates = pd.concat([ordinary, front], ignore_index=True).drop_duplicates(["o", "point_id"])
    candidates["case_id"] = candidates.point_id.astype(str) + "_" + candidates.o.astype(str)
    candidates = candidates[~candidates.case_id.isin(all_discovery.case_id)].copy()
    origins = np.sort(discovery.o.unique())
    candidates["nearest_discovery_hours"] = np.abs(candidates.o.to_numpy()[:, None] - origins).min(axis=1)
    candidates["overlap_hours"] = (CONTEXT - candidates.nearest_discovery_hours).clip(lower=0)
    selected = []
    for _, cohort in candidates.groupby("exp10"):
        # Strata are picked before model scoring. First exhaust candidate blocks
        # with an entire context-length gap where available.
        distant = cohort[cohort.overlap_hours.eq(0)]
        near = cohort[cohort.overlap_hours.gt(0)].copy()
        near["has_72h_gap"] = near.nearest_discovery_hours.ge(MIN_FORECAST_GAP)
        preferred = spreads(distant, count, rng)
        # Choose an origin with a 72-hour buffer in each reserved block when
        # possible. A later embargo drops discovery starts near any selection.
        has_gap = set(near.loc[near.has_72h_gap, "block"])
        extra = spreads(near[near.has_72h_gap | ~near.block.isin(has_gap)], count - len(preferred), rng)
        selected.append(pd.concat([preferred, extra]))
    confirmation = pd.concat(selected, ignore_index=True) if selected else candidates
    if confirmation.empty or set(confirmation.exp10) != {"ordinary", "pre-front"}:
        raise ValueError("Both confirmation cohorts require eligible starts from reserved blocks")
    separation = np.abs(discovery.o.to_numpy()[:, None] - confirmation.o.to_numpy()).min(axis=1)
    discovery = discovery.loc[separation >= MIN_FORECAST_GAP].assign(
        split="discovery",
        nearest_discovery_hours=0,
        overlap_hours=0,
    )
    nearest = np.abs(confirmation.o.to_numpy()[:, None] - discovery.o.to_numpy()).min(axis=1)
    confirmation["nearest_discovery_hours"] = nearest
    confirmation["overlap_hours"] = np.maximum(0, CONTEXT - nearest)
    fields = [
        "case_id",
        "o",
        "point_id",
        "origin",
        "event",
        "block",
        "exp10",
        "season",
        "region",
        "utc_hour",
        "variability",
        "offset",
        "nearest_discovery_hours",
        "overlap_hours",
        "split",
    ]
    return pd.concat([discovery, confirmation.assign(split="confirmation")], ignore_index=True)[fields]


def read_split(out):
    manifest = out / "split.csv"
    design = json.loads((out / "design.json").read_text())
    if hashlib.sha256(manifest.read_bytes()).hexdigest() != design["split_id"]:
        raise ValueError("The case split differs from the frozen design")
    return pd.read_csv(manifest, dtype={"case_id": str}), design


def arguments():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["prepare", "smoke", "benchmark", "run"])
    parser.add_argument("--out", type=Path, default=OUT)
    parser.add_argument("--pilot-out", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA)
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=Path.home() / (f".cache/huggingface/hub/models--NX-AI--TiRex-2/snapshots/{REVISION}"),
    )
    parser.add_argument("--confirmation-per-cohort", type=int, default=20)
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--shard-index", type=int, default=0)
    parser.add_argument("--shard-count", type=int, default=1)
    parser.add_argument(
        "--split",
        choices=["discovery", "confirmation", "historical", "synthetic", "resolution", "context"],
        default="discovery",
    )
    parser.add_argument("--suite", choices=["embedding", "saliency", "transport"], default="embedding")
    parser.add_argument("--case-id", action="append", default=[])
    parser.add_argument(
        "--profile", choices=["gradient", "screen", "core", "detail", "full", "confirm"], default="screen"
    )
    parser.add_argument("--transport-plan", type=Path)
    parser.add_argument("--ages", type=int, nargs="+", choices=(1, 2, 4, 8))
    parser.add_argument("--max-cases", type=int)
    parser.add_argument("--one-per-block", action="store_true")
    parser.add_argument("--saliency-scope", choices=["atlas", "phase", "controls", "full", "all-lags"])
    parser.add_argument("--resolution-data", type=Path, default=DEFAULT_DATA.parent / "austria_5km")
    args = parser.parse_args()
    if min(args.threads, args.batch_size, args.confirmation_per_cohort) < 1:
        parser.error("threads, batch size and confirmation count must be positive")
    if not 0 <= args.shard_index < args.shard_count:
        parser.error("require 0 <= shard index < shard count")
    if args.max_cases is not None and args.max_cases < 1:
        parser.error("--max-cases must be positive")
    if args.split == "historical" and args.suite != "saliency":
        parser.error("The original replacement cohort is only used for historical saliency")
    return args


def weather_data(args):
    return Weather(args.data, args.data / "tirex2_forecasts.npz")


def prepare(args):
    if (args.out / "design.json").exists():
        _, design = read_split(args.out)
        print(f"Using frozen split {design['split_id']}", flush=True)
        return
    cases, pilot_id = load_pilot(args.pilot_out)
    discovery = cases[cases.exp10.notna()]
    split = split_cases(weather_data(args), discovery, args.confirmation_per_cohort)
    content = split.to_csv(index=False).encode()
    atomic(args.out / "split.csv", lambda f: f.write(content))
    write_json(
        args.out / "design.json",
        {
            "split_id": hashlib.sha256(content).hexdigest(),
            "pilot_manifest_id": pilot_id,
            "weather_input": str(args.data.resolve()),
            "historical_replacement_counts": discovery.exp10.value_counts().to_dict(),
            "discovery_counts": split.loc[split.split.eq("discovery"), "exp10"].value_counts().to_dict(),
            "confirmation_counts": split.loc[split.split.eq("confirmation"), "exp10"].value_counts().to_dict(),
            "min_origin_gap_hours": MIN_FORECAST_GAP,
            "prefer_history_gap_hours": CONTEXT,
            "resampling": "weather event or ordinary calendar week, with 28-day calendar sensitivity analysis",
            "dominance_min_fraction": 0.5,
            "bootstrap_seed": SEED,
            "floor_c": 1e-4,
            "primary_leads": list(range(1, 25)),
            "primary_scaled_amplitude": 0.125,
            "split_method": (
                "All eligible front blocks and saved ordinary weeks occur among the 80 replacements. "
                "Four front events and two ordinary weeks per season were reserved before model ranking. "
                "Confirmation uses different case IDs within those reserved blocks. "
                "Discovery excludes held-out blocks and starts within 72 hours of confirmation."
            ),
        },
    )
    print(
        split.groupby(["split", "exp10"])
        .agg(cases=("case_id", "size"), blocks=("block", "nunique"), max_overlap_hours=("overlap_hours", "max"))
        .to_string(),
        flush=True,
    )


def smoke(args, model):
    from .core import coordinates, smoke_case, synthetic_cases

    cases, pilot_id = load_pilot(args.pilot_out)
    weather = weather_data(args)
    records = []
    for row in cases[cases.pilot_order.notna()].sort_values("pilot_order").itertuples():
        result = smoke_case(model, weather.history(row))
        records.append({"case_id": row.case_id, **result})
        print(row.case_id, result, flush=True)
    for metadata, history in synthetic_cases(count=1):
        if metadata["cadence_hours"] == 1 and metadata["cohort"] != "trend":
            result = smoke_case(model, history)
            records.append({**metadata, **result})
            print(metadata["case_id"], result, flush=True)
    trending = np.linspace(14, -4, CONTEXT, dtype=np.float32)
    result = smoke_case(model, trending)
    assert result["diff"], "Trend smoke case must exercise inverse differencing"
    records.append({"case_id": "trend", **result})
    row = next(cases[cases.pilot_order.eq(0)].itertuples())
    for length in (672, 673, 1680):
        for padded in (True, False):
            save(args.out / "coordinates" / f"{length}_{int(padded)}.npz", **coordinates(model.net, length, padded))
            if not (length == CONTEXT and padded):
                result = smoke_case(model, weather.history(row, length), pad_context=padded)
                records.append({"case_id": row.case_id, **result})
    write_json(
        args.out / "smoke.json",
        {
            "pilot_manifest_id": pilot_id,
            **model.settings(),
            "platform": platform.platform(),
            "command": sys.argv,
            "checks": records,
        },
    )


def benchmark(args, model):
    """Measure shared forward layers and backpropagation on a warm CPU case."""
    from unittest.mock import patch

    import torch

    from phase2_pair2.pilot.tirex2_internal_maps import finite_scale

    from .core import LEADS, coordinates

    cases, _ = load_pilot(args.pilot_out)
    row = next(cases[cases.pilot_order.eq(0)].itertuples())
    history = weather_data(args).history(row)
    layer_times = []
    starts = {}

    def start(module, _):
        starts[module] = perf_counter()

    def end(module, args, out):
        layer_times.append(perf_counter() - starts[module])

    model.public([history])
    with ExitStack() as stack:
        for layer in model.net.stack:
            stack.enter_context(layer.register_forward_pre_hook(start))
            stack.enter_context(layer.register_forward_hook(end))
        stack.enter_context(patch.object(model.net.scaler, "scale", lambda x: finite_scale(model.net.scaler, x)))
        leaf = torch.tensor(history, requires_grad=True)
        t0 = perf_counter()
        forecast, _ = model.predict([leaf], preserve_grad=True)
        forward = perf_counter() - t0
    backward = {}
    for lead in LEADS:
        t0 = perf_counter()
        torch.autograd.grad(forecast[0, 4, lead - 1], leaf, retain_graph=True)
        backward[lead] = perf_counter() - t0
    probe_times = []
    token = int(coordinates(model.net, CONTEXT)["receiver_token"][0] - 1)
    for size in (1, 8, 32):
        edits = torch.zeros(size, 64)
        edits[torch.arange(size), 31 - torch.arange(size)] = 0.125
        t0 = perf_counter()
        model.scaled_probes(history, token, edits)
        seconds = perf_counter() - t0
        probe_times.append({"batch_rows": size, "wall_seconds": seconds, "seconds_per_probe": seconds / size})
    write_json(
        args.out / "benchmark.json",
        {
            "command": [sys.executable, *sys.argv],
            "case_id": row.case_id,
            **model.settings(),
            "platform": platform.platform(),
            "architecture": platform.machine(),
            "forward_seconds": forward,
            "forward_layer_seconds": layer_times,
            "backward_seconds_by_lead": backward,
            "probe_seconds": probe_times,
        },
    )


def resolution_cases(args, split):
    """Same-origin, nearest-cell 5 km check on reserved weather systems."""
    from phase2_pair2.pilot.pilot_cases import timestamps

    grid15 = pd.read_csv(args.data / "points_with_labels.csv").set_index("point_id")
    grid5 = pd.read_csv(args.resolution_data / "points_with_labels.csv").set_index("point_id")
    chosen = split[split.split.eq("confirmation")].drop_duplicates(["exp10", "block"]).copy()
    chosen["order"] = chosen.groupby("exp10").cumcount()
    pairs = []
    for row in chosen.sort_values(["order", "exp10"], kind="stable").itertuples(index=False):
        x, y = grid15.loc[row.point_id, ["x", "y"]]
        distance = np.hypot(grid5.x - x, grid5.y - y)
        point = int(distance.idxmin())
        pairs.append(
            {
                **row._asdict(),
                "paired_case_15km": row.case_id,
                "case_id": f"5km_{row.case_id}",
                "point_id": point,
                "cohort": row.exp10,
                "grid_spacing_km": 5,
                "point_distance_km": float(distance.loc[point] / 1000),
            }
        )
    data = pd.read_parquet(
        args.resolution_data / "grid_long.parquet",
        columns=["point_id", "time", "T2M"],
        filters=[("point_id", "in", list({row["point_id"] for row in pairs}))],
    )
    observed = {}
    for point, group in data.groupby("point_id"):
        observed[point] = pd.Series(group.T2M.to_numpy(), index=timestamps(group.time)).sort_index()
    result = []
    for metadata in pairs:
        origin = pd.Timestamp(metadata["origin"])
        times = pd.date_range(end=origin - pd.Timedelta(hours=1), periods=CONTEXT, freq="h")
        series = observed[metadata["point_id"]].reindex(times).interpolate(limit=3, limit_area="inside")
        if series.isna().all():
            raise ValueError(f"No matching 5 km weather record for {metadata['case_id']}")
        result.append((metadata, series.to_numpy(dtype=np.float32, copy=True)))
    return result


def run(args, model):
    from .core import coordinates, synthetic_cases

    suite = importlib.import_module(f".{args.suite}", __package__)
    split, design = read_split(args.out)
    verification = json.loads((args.out / "smoke.json").read_text())
    if verification["pilot_manifest_id"] != design["pilot_manifest_id"]:
        raise ValueError("Smoke verification used a different pilot manifest")
    if Path(design["weather_input"]) != args.data.resolve():
        raise ValueError("Use the weather grid used to prepare the split")
    settings = model.settings()
    if args.transport_plan:
        if args.suite != "transport":
            raise ValueError("--transport-plan belongs to the transport suite")
        transport = json.loads(args.transport_plan.read_text())
        if transport["split_id"] != design["split_id"]:
            raise ValueError("Transport plan was selected with a different case split")
    else:
        transport = {}
    if args.split == "confirmation" and args.suite == "transport" and not transport:
        raise ValueError("Freeze the transport paths from discovery before confirmation")
    if args.split == "synthetic":
        rows = list(synthetic_cases())
    elif args.split == "resolution":
        rows = resolution_cases(args, split)
    else:
        weather = weather_data(args)
        if args.split == "historical":
            cases, pilot_id = load_pilot(args.pilot_out)
            if pilot_id != design["pilot_manifest_id"]:
                raise ValueError("Historical cases must use the original pilot manifest")
            subset = cases[cases.exp10.notna()].copy()
        elif args.split == "context":
            chosen = split[split.split.eq("confirmation") & split.o.ge(LONG)].drop_duplicates("exp10")
            subset = pd.concat(
                [chosen.assign(context_length=length) for length in (CONTEXT + 1, LONG)],
                ignore_index=True,
            )
            subset["paired_case_672"] = subset.case_id
            subset["case_id"] += "_" + subset.context_length.astype(str)
        else:
            subset = split[split.split.eq(args.split)].copy()
        if args.one_per_block:
            subset = subset.drop_duplicates(["exp10", "block"])
        subset["order"] = subset.groupby("exp10").cumcount()
        subset = subset.sort_values(["order", "exp10"], kind="stable")
        rows = [
            ({**row._asdict(), "cohort": row.exp10}, None)
            for row in subset.drop(columns="order").itertuples(index=False)
        ]
    picked = [
        (metadata, history) for metadata, history in rows if not args.case_id or metadata["case_id"] in args.case_id
    ]
    if args.case_id and {metadata["case_id"] for metadata, _ in picked} != set(args.case_id):
        raise ValueError("Some case IDs do not occur in the requested split")
    directory = args.out / args.suite / args.split / args.profile
    for metadata, history in picked[: args.max_cases][args.shard_index :: args.shard_count]:
        metadata = {
            **metadata,
            "split": args.split,
            "profile": args.profile,
            "transport_detail": args.profile in {"full", "confirm"},
            "transport_state_replay": args.profile == "full",
            "saliency_scope": args.saliency_scope
            or {"screen": "atlas", "core": "phase", "confirm": "controls", "full": "full"}.get(args.profile),
        }
        if args.ages:
            metadata["transport_ages"] = args.ages
        if transport:
            metadata["transport_paths"] = transport
        case_id = metadata["case_id"]
        filename = directory / f"{case_id}.npz"
        signature = {
            "split_id": design["split_id"],
            "profile": args.profile,
            "ages": args.ages,
            "source": settings["source_revision"],
            "checkpoint": settings["checkpoint_revision"],
            "transport_paths": transport.get("paths"),
            "torch": settings["torch"],
            **({"saliency_scope": metadata["saliency_scope"]} if args.suite == "saliency" else {}),
            **({"resolution_data": str(args.resolution_data.resolve())} if args.split == "resolution" else {}),
        }
        with_path = args.pilot_out / "arrays" / f"{case_id}.npz"
        if filename.exists():
            with np.load(filename) as previous:
                if json.loads(previous["run_signature"].item()) != signature:
                    raise ValueError(f"{filename} uses other settings; choose another output directory")
            continue
        if history is None:
            from types import SimpleNamespace

            history = weather.history(SimpleNamespace(**metadata), metadata.get("context_length", CONTEXT))
        start = perf_counter()
        result = suite.run_case(model, history, metadata, pilot_archive=with_path if with_path.exists() else None)
        elapsed = perf_counter() - start
        coords = coordinates(model.net, len(history))
        clean_metadata = {
            key: (None if pd.isna(value) else value)
            for key, value in metadata.items()
            if key not in {"transport_paths", "transport_ages"}
        }
        save(
            filename,
            **result,
            history_c=history,
            **{f"coordinate_{key}": value for key, value in coords.items()},
            case_metadata=json.dumps(clean_metadata, allow_nan=False),
            run_signature=json.dumps(signature, sort_keys=True),
            run_command=np.asarray([sys.executable, *sys.argv]),
            hardware=platform.platform(),
            threads=model.settings()["torch_threads"],
            run_seconds=elapsed,
        )
        print(f"{args.suite} {args.split} {case_id} {elapsed:.2f} s", flush=True)


def main():
    args = arguments()
    if args.command == "prepare":
        prepare(args)
        return
    import torch

    from .core import ExperimentModel

    if torch.__version__ != "2.9.1+cpu":
        raise RuntimeError("The verified backend requires PyTorch 2.9.1+cpu")
    torch.set_num_threads(args.threads)
    model = ExperimentModel(args.checkpoint, args.batch_size)
    if args.command == "smoke":
        smoke(args, model)
    elif args.command == "benchmark":
        benchmark(args, model)
    else:
        run(args, model)


if __name__ == "__main__":
    main()
