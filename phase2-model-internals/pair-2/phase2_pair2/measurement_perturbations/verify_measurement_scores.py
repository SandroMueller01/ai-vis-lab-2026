#!/usr/bin/env python3
"""Verify the frozen measurement scores from INCA and archived quantiles."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from phase2_pair2.paths import EXPERIMENTS, ROOT

ARMS = ("original", "end", "interior")
METRICS = (
    "movement", "centered_movement", "mae", "pinball", "coverage",
    "lower_miss", "upper_miss", "width", "crossing",
)


def pinball_losses(truth, forecasts, levels):
    error = truth[..., None] - forecasts
    return np.where(error >= 0, levels * error, (levels - 1) * error)


def mean_features(forecasts, truth, original, levels, crossings=None):
    """Reduce any trial axes and the lead axis, keeping strict hit rates."""
    median = forecasts[..., 4]
    low, high = forecasts[..., 0], forecasts[..., -1]
    crossing = (np.diff(forecasts, axis=-1) < 0).any(axis=-1) if crossings is None else crossings > 0
    change = np.abs(median - original[:, 4]).mean()
    centered = np.abs(median[:, :, 1] - median[:, :, 0]).mean() / 2 if median.ndim == 4 else 0
    return np.r_[
        change, centered, np.abs(truth - median).mean(), pinball_losses(truth, forecasts, levels).mean(),
        ((low <= truth) & (truth <= high)).mean(),
        (truth < low).mean(), (truth > high).mean(), (high - low).mean(), crossing.mean(),
        (truth[..., None] < forecasts).reshape(-1, len(levels)).mean(axis=0),
    ]


def assert_boundary_rules(levels):
    forecast = np.broadcast_to(np.linspace(0, 8, 9), (2, 9))
    values = mean_features(forecast, np.array([0, 8]), forecast, levels)
    if values[METRICS.index("coverage")] != 1 or values[-9] != 0 or values[-1] != 0.5:
        raise AssertionError("Coverage must include both boundary ties, and quantile hits must exclude ties")


def extract_scores(out, data, cases, protocol, published):
    grid = pd.read_parquet(data / "grid_long.parquet", columns=["point_id", "time", "T2M"])
    grid["time"] = pd.to_datetime(grid.time, utc=True)
    times = pd.DatetimeIndex(grid.time.unique()).sort_values()
    grid = grid.set_index(["point_id", "time"]).T2M
    levels = np.array(protocol["quantiles"])
    np.testing.assert_allclose(levels, np.arange(1, 10) / 10, atol=3e-8, rtol=0)
    assert_boundary_rules(levels)
    identity = hashlib.sha256(json.dumps(protocol, sort_keys=True, allow_nan=False).encode()).hexdigest()
    assert not cases.case_id.duplicated().any()
    primary = []
    replay = []
    matched_leads = []
    sweeps = []
    ties = np.zeros((3, 2), dtype=int)
    for row in cases.itertuples(index=False):
        assert row.origin == times[row.o], row.case_id
        lead_times = pd.date_range(row.origin, periods=64, freq="h")
        observed = grid.reindex(pd.MultiIndex.from_product(([row.point_id], lead_times))).to_numpy()
        path = out / "forecasts/evaluation" / row.case_id[:2] / f"{row.case_id}.npz"
        with np.load(path, allow_pickle=False) as archive:
            assert archive["identity"].item() == f"{identity}:{row.case_id}"
            np.testing.assert_array_equal(observed, archive["truth"], err_msg=row.case_id)
            np.testing.assert_array_equal(archive["quantiles"], levels, err_msg=row.case_id)
            n_leads = protocol["primary_leads"]
            truth = observed[:n_leads].astype(float)
            assert np.isfinite(truth).all(), row.case_id
            clean_full = archive["clean"].astype(float)
            edited_full = archive["edited"].astype(float)
            clean, edited = clean_full[:n_leads], edited_full[..., :n_leads, :]
            crossings = archive["edited_pre_sort_crossings"][..., :n_leads]
            forecasts = (clean, edited[..., 0, :, :], edited[..., 1, :, :])
            crossing_counts = (
                archive["clean_pre_sort_crossings"][:n_leads], crossings[..., 0, :], crossings[..., 1, :],
            )
            for i, forecast in enumerate(forecasts):
                ties[i] += [(truth == forecast[..., 0]).sum(), (truth == forecast[..., -1]).sum()]
            primary.append([
                mean_features(forecast, truth, clean, levels, counts)
                for forecast, counts in zip(forecasts, crossing_counts, strict=True)
            ])
            changes = by_lead_changes(observed, clean_full, edited_full, levels, (0, 1, 2))
            matched_leads.append((row.cohort, row.block, changes))
            if row.sweep:
                changes = by_lead_changes(observed, clean_full, archive["sweep"].astype(float), levels, (2,))
                sweeps.append((row.cohort, row.block, changes))
            if row.embedding:
                np.testing.assert_array_equal(archive["embedding_native_parity_max_c"], 0)
                np.testing.assert_array_equal(archive["embedding_clean_parity_max_c"], 0)
                replays = dict(zip(archive["embedding_arms"], archive["embedding_forecasts"], strict=True))
                native = np.abs(edited[..., 4] - clean[:, 4]).mean(axis=(0, 1, 2, 4))
                movements = [native]
                for name in ("equalized", "sham", "restored"):
                    movement = np.abs(replays[name][..., :n_leads, 4].astype(float) - clean[:, 4])
                    movements.append(movement.mean(axis=(0, 1, 2, 4)))
                arm_means = np.array(movements)
                replay.append((row.cohort, row.block, arm_means[:, 0] - arm_means[:, 1]))
    print(f"Matched all {len(cases)} archive targets to 64 raw INCA hours each")
    print(f"Exact q10/q90 ties by original, edge and interior arm: {ties.tolist()}")
    verify_lead_panels(matched_leads, sweeps, published)
    return np.array(primary), replay, levels


def by_lead_changes(observed, clean, forecast, levels, axes):
    movement = np.abs(forecast[..., 4] - clean[:, 4]).mean(axis=axes)
    pinball = (
        pinball_losses(observed, forecast, levels).mean(axis=-1)
        - pinball_losses(observed, clean, levels).mean(axis=-1)
    ).mean(axis=axes)
    return np.stack((movement, pinball), axis=-1)


def verify_lead_panels(matched, sweep, published):
    leads = pd.read_csv(published / "matched_leads.csv")
    sweeps = pd.read_csv(published / "sweep.csv")
    for cohort in leads.cohort.unique():
        for records, table in ((matched, leads), (sweep, sweeps)):
            labels, values = zip(*[(block, values) for name, block, values in records if name == cohort], strict=True)
            values = np.array(values)
            blocks = np.array([values[np.asarray(labels) == name].mean(axis=0) for name in sorted(set(labels))])
            means = blocks.mean(axis=0)
            if records is matched:
                means = np.stack((means[0], means[0] - means[1], means[1]))
                order = ["arm", "lead", "metric"]
            else:
                order = ["slot", "stratum", "lead", "metric"]
                typical, upper = (
                    means[:2, :, :24, 0].mean(axis=(0, 2)) - means[2:, :, :24, 0].mean(axis=(0, 2))
                )
                print(f"{cohort} sweep slots 1–2 minus 3–32: {typical:+.8f} °C at typical dose, "
                      f"{upper:+.8f} °C at upper dose")
            published_cells = table.query("cohort == @cohort").sort_values(order)
            assert published_cells.n_cases.eq(len(values)).all()
            assert published_cells.n_blocks.eq(len(blocks)).all()
            if records is sweep:
                assert published_cells.lag.eq(published_cells.slot + 32).all()
            # The figure scorer computes per-lead pinball changes in float32.
            np.testing.assert_allclose(means.ravel(), published_cells.estimate, atol=3e-7, rtol=0)


def verify_pilot_bands(out, cases, levels, protocol):
    fields = ("design_sha256", "inference_code", "batch_size", "threads", "checkpoint")
    key = {field: protocol[field] for field in fields}
    identity = hashlib.sha256(json.dumps(key, sort_keys=True, allow_nan=False).encode()).hexdigest()
    scores = []
    for row in cases.itertuples(index=False):
        path = out / "forecasts/pilot" / row.case_id[:2] / f"{row.case_id}.npz"
        with np.load(path, allow_pickle=False) as archive:
            assert archive["identity"].item() == f"{identity}:{row.case_id}"
            np.testing.assert_array_equal(archive["quantiles"], levels, err_msg=row.case_id)
            n_leads = protocol["primary_leads"]
            truth = archive["truth"][:n_leads].astype(float)
            original = archive["clean"][:n_leads].astype(float)
            features = mean_features(original, truth, original, levels)
            scores.append((row.cohort, row.block, features[2], features[3]))
    scores = pd.DataFrame(scores, columns=["cohort", "block", "mae", "pinball"])
    blocks = scores.groupby(["cohort", "block"]).mean()
    for name in ("mae", "pinball"):
        np.testing.assert_allclose(0.01 * blocks[name].mean(), protocol["bands"][name], atol=1e-8, rtol=0)
    assert protocol["bands"]["calibration"] == 0.01
    print(f"Verified the practical score bands from all {len(cases)} development originals in {len(blocks)} blocks")


def block_samples(values, labels, protocol):
    blocks = np.array([values[np.asarray(labels) == label].mean(axis=0) for label in sorted(set(labels))])
    n = len(blocks)
    counts = np.random.default_rng(protocol["bootstrap_seed"]).multinomial(
        n, np.repeat(1 / n, n), size=protocol["n_bootstrap"],
    )
    samples = np.tensordot(counts / n, blocks, axes=(1, 0))
    return blocks, samples


def pooled_metrics(values, levels):
    scalars = dict(zip(METRICS, np.moveaxis(values[..., :len(METRICS)], -1, 0), strict=True))
    hits = values[..., len(METRICS):]
    return scalars | {"calibration": np.abs(hits - levels).mean(axis=-1), "hits": hits}


def compare_scores(table, point, samples, comparison, label, bands):
    for row in table.itertuples(index=False):
        estimate, boot = point[row.metric], samples[row.metric]
        end_delta, interior_delta = boot[:, 1] - boot[:, 0], boot[:, 2] - boot[:, 0]
        interval = np.quantile(boot[:, 1] - boot[:, 2], [0.025, 0.975])
        observed = [
            *estimate, estimate[1] - estimate[0], estimate[2] - estimate[0], estimate[1] - estimate[2],
            *np.quantile(end_delta, [0.025, 0.975]), *np.quantile(interior_delta, [0.025, 0.975]), *interval,
        ]
        published = [row.original, row.end, row.interior, row.end_delta, row.interior_delta, row.contrast,
                     row.end_low, row.end_high, row.interior_low, row.interior_high, row.low, row.high]
        np.testing.assert_allclose(observed, published, atol=1e-7, rtol=0, err_msg=f"{label} {row.metric}")
        if row.metric in bands:
            band = bands[row.metric]
            np.testing.assert_allclose(row.band, band)
            assert -band <= interval[0] <= interval[1] <= band
            assert row.verdict == "little practical effect"
        if row.metric == "movement":
            assert interval[0] > 0
        if row.metric in (*bands, "movement", "coverage"):
            print(f"{label} {comparison} {row.metric}: {observed[5]:+.8f} [{interval[0]:+.8f}, {interval[1]:+.8f}]")


def verify_cohorts(cases, values, replay, levels, protocol, published):
    primary = pd.read_csv(published / "primary.csv")
    intervals = pd.read_csv(published / "interval_metrics.csv")
    reliability = pd.read_csv(published / "reliability.csv")
    sensitivity = pd.read_csv(published / "sensitivity.csv")
    for cohort, group in cases.groupby("cohort"):
        assert len(group) == protocol["evaluation_starts"][cohort]
        assert group.block.nunique() == protocol["evaluation_blocks"][cohort]
        assert group.groupby("block").block_28d.nunique().eq(1).all()
        for column in ("block", "block_28d"):
            blocks, boot = block_samples(values[group.index], group[column], protocol)
            point = pooled_metrics(blocks.mean(axis=0), levels)
            samples = pooled_metrics(boot, levels)
            if column == "block":
                table = pd.concat((primary, intervals)).query("cohort == @cohort")
                by_arm = reliability.query("cohort == @cohort")
                for i, arm in enumerate(ARMS):
                    rows = by_arm.loc[by_arm.arm.eq(arm)].sort_values("quantile")
                    np.testing.assert_allclose(point["hits"][i], rows.hit_rate, atol=1e-12)
                    np.testing.assert_allclose(
                        np.quantile(samples["hits"][:, i], [0.025, 0.975], axis=0), [rows.low, rows.high],
                        atol=1e-12,
                    )
                rows = by_arm.query("arm == 'end_minus_interior'").sort_values("quantile")
                np.testing.assert_allclose(point["hits"][1] - point["hits"][2], rows.delta, atol=1e-12)
                np.testing.assert_allclose(
                    np.quantile(samples["hits"][:, 1] - samples["hits"][:, 2], [0.025, 0.975], axis=0),
                    [rows.delta_low, rows.delta_high], atol=1e-12,
                )
                if cohort == "pre_front":
                    leave_one = sensitivity.query("cohort == @cohort and method == 'leave one front out'")
                    print(f"{cohort} leave-one-front-out point-estimate ranges:")
                    for metric, rows in leave_one.groupby("metric"):
                        estimates = []
                        for i, label in enumerate(sorted(set(group.block))):
                            left = pooled_metrics(np.delete(blocks, i, axis=0).mean(axis=0), levels)[metric]
                            estimates.append(left[1] - left[2])
                            expected = rows.loc[rows.omitted_block.eq(label), "contrast"].item()
                            np.testing.assert_allclose(estimates[-1], expected, atol=1e-7, rtol=0)
                        if metric in (*protocol["bands"], "movement", "coverage"):
                            print(f"  {metric}: {min(estimates):+.8f} to {max(estimates):+.8f}")
            else:
                table = sensitivity.query("cohort == @cohort and method == '28-day blocks'")
            assert table.n_blocks.eq(len(blocks)).all() and table.n_cases.eq(len(group)).all()
            compare_scores(table, point, samples, column, cohort, protocol["bands"])
            if column == "block":
                print(f"{cohort} original coverage: {point['coverage'][0]:.6%}")
                for idx in group.index[:2]:
                    case = pooled_metrics(values[idx], levels)
                    print(f"  {cases.at[idx, 'case_id']} case contrasts "
                          + " ".join(f"{key}={case[key][1] - case[key][2]:+.8f}"
                                     for key in ("movement", "mae", "pinball", "coverage")))
        verify_replay(cohort, replay, protocol, published)


def verify_replay(cohort, replay, protocol, published):
    labels, movement = zip(*[(block, values) for name, block, values in replay if name == cohort], strict=True)
    blocks, samples = block_samples(np.array(movement), labels, protocol)
    assert len(labels) == len(blocks) == protocol["evaluation_blocks"][cohort]
    point = blocks.mean(axis=0)
    rows = pd.read_csv(published / "robustness.csv").query("cohort == @cohort and metric == 'movement'")
    for i, name in enumerate(("equalized", "sham", "restored"), start=1):
        row = rows.loc[rows.variant.eq(name)].iloc[0]
        delta = samples[:, i] - samples[:, 0]
        expected = [row.native_contrast, row.contrast, row.change_from_native, row.change_low, row.change_high]
        np.testing.assert_allclose(
            [point[0], point[i], point[i] - point[0], *np.quantile(delta, [0.025, 0.975])], expected,
            atol=1e-7, rtol=0,
        )
    recovery_rows = pd.read_csv(published / "mechanism_recovery.csv")
    recovery = recovery_rows.query("cohort == @cohort and metric == 'movement'").iloc[0]
    gain = point[3] - point[1]
    gain_draws = samples[:, 3] - samples[:, 1]
    removed = point[0] - point[1]
    removed_draws = samples[:, 0] - samples[:, 1]
    gain_interval = np.quantile(gain_draws, [0.025, 0.975])
    np.testing.assert_allclose([gain, *gain_interval], [recovery.change_from_native, recovery.change_low,
                               recovery.change_high], atol=1e-7, rtol=0)
    assert (removed_draws > 0).all() and gain_interval[0] > 0
    low, high = np.quantile(gain_draws / removed_draws, [0.025, 0.975])
    print(f"{cohort} restored minus equalized: {gain:+.8f} [{gain_interval[0]:+.8f}, {gain_interval[1]:+.8f}] °C")
    print(f"{cohort} recovered share of removed gap: {gain / removed:.2%} [{low:.2%}, {high:.2%}]")


def describe_timeline_cases(out, cases, values, levels, protocol):
    case_losses = pooled_metrics(values, levels)["pinball"]
    cases = cases.assign(pinball=case_losses[:, 1] - case_losses[:, 2])
    n_leads = protocol["primary_leads"]
    for cohort, group in cases.groupby("cohort"):
        distances = (group.pinball - group.pinball.median()).abs()
        selected = group.assign(distance=distances).sort_values(["distance", "case_id"]).iloc[0]
        case_id = selected.case_id
        path = out / "forecasts/evaluation" / case_id[:2] / f"{case_id}.npz"
        with np.load(path, allow_pickle=False) as archive:
            clean = archive["clean"][:n_leads].astype(float)
            truth = archive["truth"][:n_leads].astype(float)
            trial = archive["edited"][0, 1, 1, :, :n_leads].astype(float)
            changes = [mean_features(arm, truth, clean, levels) for arm in trial]
            applied = archive["edited_applied_c"][0, 1, 1]
        print(
            f"{cohort} timeline case {case_id}, {selected.origin:%Y-%m-%d %H:%M} UTC, "
            f"lag 33 vs {selected.match_lag_1}, applied °C {applied.tolist()}, "
            f"all-edit case pinball contrast {selected.pinball:+.8f} °C"
        )
        for name, metrics in zip(("edge", "interior"), changes, strict=True):
            print(f"  displayed {name} edit movement {metrics[0]:.8f}, MAE {metrics[2]:.8f}, "
                  f"pinball {metrics[3]:.8f} °C")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=ROOT / "data/tirex2-measurement-perturbations")
    parser.add_argument("--data", type=Path, default=ROOT / "data/austria_15km")
    parser.add_argument("--published", type=Path, default=EXPERIMENTS / "measurement_perturbations")
    args = parser.parse_args()
    protocol = json.loads((args.out / "protocol.json").read_text())
    with (args.out / "cases.csv").open("rb") as handle:
        assert hashlib.file_digest(handle, "sha256").hexdigest() == protocol["design_sha256"]
    cases = pd.read_csv(args.out / "cases.csv")
    cases["origin"] = pd.to_datetime(cases.origin, utc=True)
    evaluation = cases.query("split == 'evaluation'").reset_index(drop=True)
    values, replay, levels = extract_scores(args.out, args.data, evaluation, protocol, args.published)
    verify_pilot_bands(args.out, cases.query("split == 'pilot'"), levels, protocol)
    verify_cohorts(evaluation, values, replay, levels, protocol, args.published)
    describe_timeline_cases(args.out, evaluation, values, levels, protocol)


if __name__ == "__main__":
    main()
