"""Paired forecast scores with equal weather-block weights."""

from dataclasses import dataclass

import numpy as np
import pandas as pd

PRIMARY_LEADS = 24
METRICS = (
    "movement", "centered_movement", "mae", "pinball", "calibration",
    "coverage", "lower_miss", "upper_miss", "width", "crossing",
)
PRIMARY_METRICS = METRICS[:5]
INTERVAL_METRICS = METRICS[5:]
FEATURES_BEFORE_HITS = len(METRICS) - 1
ARM_NAMES = ("original", "end", "interior")
COHORT_NAMES = {"ordinary": "Ordinary", "pre_front": "Pre-front"}


@dataclass
class ScoreResult:
    primary: pd.DataFrame
    dose: pd.DataFrame
    sign: pd.DataFrame
    reliability: pd.DataFrame
    intervals: pd.DataFrame
    sensitivity: pd.DataFrame
    case_contrasts: pd.DataFrame
    lead: pd.DataFrame


def _quantile_indices(qlevels):
    qlevels = np.asarray(qlevels, dtype=np.float64)
    if qlevels.ndim != 1 or not np.all(np.diff(qlevels) > 0) or not np.all((qlevels > 0) & (qlevels < 1)):
        raise ValueError("Native quantile probabilities must be strictly increasing and in (0, 1).")
    indices = []
    for probability in (0.1, 0.5, 0.9):
        matches = np.flatnonzero(np.isclose(qlevels, probability, atol=1e-6, rtol=0))
        if len(matches) != 1:
            raise ValueError(f"Native quantiles must include q{probability * 100:.0f}.")
        indices.append(int(matches[0]))
    return indices


def _validate(cases, qlevels, truth, clean):
    if cases.empty or cases.case_id.duplicated().any():
        raise ValueError("Scoring requires nonempty, unique case IDs.")
    if cases[["cohort", "block", "origin"]].isna().any().any():
        raise ValueError("All scored cases must have a cohort, block, and origin.")
    if clean.shape != (*truth.shape, len(qlevels)) or truth.ndim != 2 or len(truth) != len(cases):
        raise ValueError("Expected aligned truth [case, lead] and clean forecasts [case, lead, quantile].")
    if truth.shape[1] < PRIMARY_LEADS or not np.isfinite(truth[:, :PRIMARY_LEADS]).all():
        raise ValueError("Primary leads +1–24 require complete verification observations.")
    if not np.isfinite(clean).all():
        raise ValueError("Original forecasts contain nonfinite quantiles.")
    return _quantile_indices(qlevels)


def _features(forecast, truth, median, qlevels, indices):
    """Return per-trial means over primary leads. Calibration is reduced later."""
    low, middle, high = indices
    error = truth[..., None] - forecast
    pinball = np.maximum(error * qlevels, error * (qlevels - 1))
    y = truth
    lower_miss = y < forecast[..., low]
    upper_miss = y > forecast[..., high]
    movement = np.abs(forecast[..., middle] - median).mean(axis=-1, dtype=np.float64)
    values = np.stack(
        [
            movement,
            np.zeros_like(movement),
            np.abs(error[..., middle]).mean(axis=-1, dtype=np.float64),
            pinball.mean(axis=(-2, -1), dtype=np.float64),
            (~lower_miss & ~upper_miss).mean(axis=-1),
            lower_miss.mean(axis=-1),
            upper_miss.mean(axis=-1),
            (forecast[..., high] - forecast[..., low]).mean(axis=-1, dtype=np.float64),
            (np.diff(forecast, axis=-1) < 0).any(axis=-1).mean(axis=-1),
        ],
        axis=-1,
    )
    # Strictly below the forecast for reliability. Interval boundaries are inclusive.
    return np.concatenate((values, (error < 0).mean(axis=-2)), axis=-1)


def _original_features(qlevels, truth, clean, indices, crossings=None):
    if crossings is not None and crossings.shape != clean.shape[:-1]:
        raise ValueError("Original pre-sort crossing counts must align with cases and leads.")
    clean = clean[:, :PRIMARY_LEADS]
    qlevels = np.asarray(qlevels, dtype=clean.dtype)
    features = _features(clean, truth[:, :PRIMARY_LEADS], clean[..., indices[1]], qlevels, indices)
    if crossings is not None:
        features[..., FEATURES_BEFORE_HITS - 1] = (crossings[:, :PRIMARY_LEADS] > 0).mean(axis=-1)
    return features


def _edited_features(qlevels, truth, clean, edited, indices, crossings=None):
    if crossings is not None and crossings.shape != edited.shape[:-1]:
        raise ValueError("Edited pre-sort crossing counts must align with cases, arms, and leads.")
    # Work in case slices to limit the memory footprint of per-quantile scores.
    qlevels = np.asarray(qlevels, dtype=clean.dtype)
    output = []
    for start in range(0, len(clean), 24):
        batch = slice(start, start + 24)
        forecast = edited[batch, ..., :PRIMARY_LEADS, :]
        if not np.isfinite(forecast).all():
            raise ValueError("Every primary edit requires finite quantiles through lead +24.")
        observed = truth[batch, None, None, None, None, :PRIMARY_LEADS]
        original = clean[batch, None, None, None, None, :PRIMARY_LEADS, indices[1]]
        features = _features(forecast, observed, original, qlevels, indices)
        if crossings is not None:
            crossing_frequency = (crossings[batch, ..., :PRIMARY_LEADS] > 0).mean(axis=-1)
            features[..., FEATURES_BEFORE_HITS - 1] = crossing_frequency
        if forecast.shape[3] == 2:
            medians = forecast[..., indices[1]]
            centered = (np.abs(medians[:, :, :, 1] - medians[:, :, :, 0]) / 2).mean(axis=-1)
            features[..., 1] = centered[:, :, :, None, :]
        else:
            features[..., 1] = np.nan
        output.append(features)
    return np.concatenate(output, axis=0)


def _weather_blocks(values, blocks):
    labels, inverse = np.unique(np.asarray(blocks, dtype=str), return_inverse=True)
    return labels, np.stack([values[inverse == i].mean(axis=0) for i in range(len(labels))])


def _weights(n_blocks, n_bootstrap, seed):
    rng = np.random.default_rng(seed)
    return rng.multinomial(n_blocks, np.full(n_blocks, 1 / n_blocks), size=n_bootstrap) / n_blocks


def _estimates(features, blocks, n_bootstrap, seed):
    labels, block_values = _weather_blocks(features, blocks)
    original = block_values.mean(axis=0)
    if len(labels) >= 2:
        boot = np.tensordot(_weights(len(labels), n_bootstrap, seed), block_values, axes=(1, 0))
    else:
        boot = np.full((1, *original.shape), np.nan)
    return original, boot, len(labels)


def _with_calibration(data, qlevels):
    """Compute calibration after pooling hits, separately in each replicate."""
    average_gap = np.abs(data[..., FEATURES_BEFORE_HITS:] - qlevels).mean(axis=-1, keepdims=True)
    return np.concatenate((data[..., :4], average_gap, data[..., 4:]), axis=-1)


def development_bands(cases, qlevels, truth, clean):
    """Freeze common relative-loss bands from the block-weighted development originals."""
    indices = _validate(cases, qlevels, truth, clean)
    features = _original_features(qlevels, truth, clean, indices)
    labels = cases["cohort"].astype(str) + "/" + cases["block"].astype(str)
    _, means = _weather_blocks(features, labels)
    original = means.mean(axis=0)
    return {"mae": float(original[2] * 0.01), "pinball": float(original[3] * 0.01), "calibration": 0.01}


def practical_verdict(low, high, band):
    if not np.isfinite(low) or not np.isfinite(high):
        return "unresolved"
    if low > band:
        return "harm"
    if high < -band:
        return "benefit"
    if low >= -band and high <= band:
        return "little practical effect"
    return "unresolved"


def _interval(samples):
    return np.quantile(samples, (0.025, 0.975), axis=0)


def _estimate_rows(estimate, boot, metrics, bands):
    original, end, interior = estimate
    end_delta = end - original
    interior_delta = interior - original
    contrast = end - interior
    end_low, end_high = _interval(boot[:, 1] - boot[:, 0])
    interior_low, interior_high = _interval(boot[:, 2] - boot[:, 0])
    low, high = _interval(boot[:, 1] - boot[:, 2])
    for i, metric in enumerate(metrics):
        band = bands.get(metric, np.nan)
        yield {
            "metric": metric, "original": original[i], "end": end[i], "interior": interior[i],
            "end_delta": end_delta[i], "end_low": end_low[i], "end_high": end_high[i],
            "interior_delta": interior_delta[i], "interior_low": interior_low[i], "interior_high": interior_high[i],
            "contrast": contrast[i], "low": low[i], "high": high[i], "band": band,
            "verdict": practical_verdict(low[i], high[i], band) if np.isfinite(band) else "",
        }


def _summary(values, blocks, qlevels, n_bootstrap, seed):
    estimate, boot, n_blocks = _estimates(values, blocks, n_bootstrap, seed)
    return _with_calibration(estimate, qlevels), _with_calibration(boot, qlevels), n_blocks


def _pooled_samples(edited_features, original_features):
    edits = edited_features.mean(axis=(1, 2, 3))
    return np.concatenate((original_features[:, None, :], edits), axis=1)


def _validate_edited(clean, edited):
    if (edited.ndim != 7 or len(edited) != len(clean) or edited.shape[1] != 2 or edited.shape[4] != 2
            or edited.shape[3] not in (1, 2) or edited.shape[-2:] != clean.shape[-2:]):
        raise ValueError("Expected edits [case, pair, dose, sign, arm, lead, quantile].")


def _reliability_rows(estimate, boot, qlevels):
    forecast_levels = slice(len(METRICS), None)
    clean_hits = estimate[0, forecast_levels]
    for arm, name in enumerate(ARM_NAMES):
        hits = estimate[arm, forecast_levels]
        low, high = _interval(boot[:, arm, forecast_levels])
        delta_low, delta_high = _interval(boot[:, arm, forecast_levels] - boot[:, 0, forecast_levels])
        for i, nominal in enumerate(qlevels):
            yield {
                "arm": name, "quantile": nominal, "hit_rate": hits[i], "low": low[i], "high": high[i],
                "delta": hits[i] - clean_hits[i], "delta_low": delta_low[i], "delta_high": delta_high[i],
            }
    differences = boot[:, 1, forecast_levels] - boot[:, 2, forecast_levels]
    low, high = _interval(differences)
    for i, nominal in enumerate(qlevels):
        yield {
            "arm": "end_minus_interior", "quantile": nominal,
            "hit_rate": np.nan, "low": np.nan, "high": np.nan,
            "delta": estimate[1, len(METRICS) + i] - estimate[2, len(METRICS) + i],
            "delta_low": low[i], "delta_high": high[i],
        }


def _dose_rows(features, original, doses, blocks, qlevels, bands, n_bootstrap, seed):
    n_doses, n_signs = features.shape[1:3]
    _, block_doses = _weather_blocks(doses, blocks)
    x = block_doses.mean(axis=0)
    # Shape [case, dose, sign, arm, feature], with the original repeated for each comparison.
    controls = np.broadcast_to(original[:, None, None, None, :], (*features.shape[:3], 1, original.shape[-1]))
    values = np.concatenate((controls, features), axis=3)
    dose_est, dose_boot, _ = _summary(values.mean(axis=2), blocks, qlevels, n_bootstrap, seed)
    sign_est, sign_boot, _ = _summary(values, blocks, qlevels, n_bootstrap, seed)
    dose_rows, sign_rows = [], []
    for dose in range(n_doses):
        meta = {"stratum": dose + 1, "mean_dose_c": x[dose]}
        dose_rows.extend(meta | row for row in _estimate_rows(dose_est[dose], dose_boot[:, dose], METRICS, bands))
        for sign in range(n_signs):
            sign_meta = meta | {"sign": (-1, 1)[sign] if n_signs == 2 else 0}
            sign_rows.extend(
                sign_meta | row
                for row in _estimate_rows(sign_est[dose, sign], sign_boot[:, dose, sign], METRICS, bands)
            )
    return dose_rows, sign_rows


def _sensitivity(cohort, cases, values, qlevels, bands, n_bootstrap, seed):
    output = []
    if "block_28d" in cases and cases.block_28d.notna().all():
        if cases.groupby("block").block_28d.nunique().gt(1).any():
            raise ValueError("Every primary weather block must stay intact in the 28-day sensitivity check.")
        estimate, boot, n_blocks = _summary(values, cases.block_28d, qlevels, n_bootstrap, seed)
        output.extend(
            {"cohort": cohort, "method": "28-day blocks", "omitted_block": "", "n_cases": len(cases),
             "n_blocks": n_blocks} | row
            for row in _estimate_rows(estimate, boot, METRICS, bands)
        )
    if cohort == "pre_front" and cases.block.nunique() >= 2:
        labels, block_values = _weather_blocks(values, cases.block)
        for i, label in enumerate(labels):
            pooled = np.delete(block_values, i, axis=0).mean(axis=0)
            estimate = _with_calibration(pooled, qlevels)
            for j, metric in enumerate(METRICS):
                output.append({
                    "cohort": cohort, "method": "leave one front out", "omitted_block": label,
                    "n_cases": int((cases.block.astype(str) != label).sum()), "n_blocks": len(labels) - 1,
                    "metric": metric, "original": estimate[0, j], "end": estimate[1, j],
                    "interior": estimate[2, j], "end_delta": estimate[1, j] - estimate[0, j],
                    "interior_delta": estimate[2, j] - estimate[0, j], "contrast": estimate[1, j] - estimate[2, j],
                    "band": bands.get(metric, np.nan), "verdict": "",
                })
    return output


def _nanmean(values, axis):
    count = np.isfinite(values).sum(axis=axis)
    total = np.nansum(values, axis=axis, dtype=np.float64)
    return np.divide(total, count, out=np.full(total.shape, np.nan), where=count > 0)


def _lead_features(qlevels, truth, clean, edited, middle, reduce_axes):
    """Per-case mean perturbation response and signed pinball change for each lead."""
    qlevels = np.asarray(qlevels, dtype=clean.dtype)
    # Broadcast the original across all edit dimensions.
    broadcast = (slice(None),) + (None,) * (edited.ndim - clean.ndim)
    output = []
    for start in range(0, len(clean), 12):
        batch = slice(start, start + 12)
        original = clean[batch][broadcast]
        forecast = edited[batch]
        y = truth[batch][broadcast][..., None]
        move = np.abs(forecast[..., middle] - original[..., middle])
        clean_error, edit_error = y - original, y - forecast
        clean_pinball = np.maximum(qlevels * clean_error, (qlevels - 1) * clean_error).mean(axis=-1)
        edit_pinball = np.maximum(qlevels * edit_error, (qlevels - 1) * edit_error).mean(axis=-1)
        output.append(np.stack((move.mean(axis=reduce_axes), (edit_pinball - clean_pinball).mean(axis=reduce_axes)), -1))
    return np.concatenate(output)


def _lead_weather_blocks(values, blocks):
    blocks = np.asarray(blocks, dtype=str)
    block_values = np.stack([_nanmean(values[blocks == name], axis=0) for name in np.unique(blocks)])
    return _nanmean(block_values, axis=0), np.isfinite(block_values).sum(axis=0), np.isfinite(values).sum(axis=0)


def _matched_lead_table(cases, qlevels, truth, clean, edited, middle):
    features = _lead_features(qlevels, truth, clean, edited, middle, (1, 2, 3))
    estimates = []
    for cohort, group in cases.groupby("cohort", sort=True):
        values = features[group.index]
        # Pair before estimating when verification is incomplete beyond +24.
        values = np.concatenate((values, (values[:, 0] - values[:, 1])[:, None]), axis=1)
        estimate, blocks, counts = _lead_weather_blocks(values, group.block)
        for arm, name in enumerate(("end", "interior", "end_minus_interior")):
            for metric, key in enumerate(("movement", "pinball")):
                estimates.extend(
                    {"cohort": cohort, "arm": name, "lead": lead, "metric": key,
                     "estimate": estimate[arm, lead - 1, metric], "n_blocks": blocks[arm, lead - 1, metric],
                     "n_cases": counts[arm, lead - 1, metric]}
                    for lead in range(1, clean.shape[1] + 1)
                )
    return pd.DataFrame(estimates)


def score(
    cases, qlevels, truth, clean, edited, doses, bands, *, n_bootstrap=4000, seed=1907,
    clean_crossings=None, edited_crossings=None,
):
    """Score paired edits, averaging case subsamples before resampling weather blocks.

    Forecast shape is [case, pair, dose, sign, arm, lead, quantile]. Pairs follow
    lags 33 and 34, signs follow minus and plus, and arms follow end and interior.
    Pass native pre-sort crossing counts for forecasts that the checkpoint sorts.
    """
    cases = cases.reset_index(drop=True)
    indices = _validate(cases, qlevels, truth, clean)
    _validate_edited(clean, edited)
    if doses.shape != (len(cases), edited.shape[2]) or not np.isfinite(doses).all():
        raise ValueError("Dose magnitudes must align with cases and trial strata.")
    if n_bootstrap < 2:
        raise ValueError("At least two bootstrap replicates are required.")
    original = _original_features(qlevels, truth, clean, indices, clean_crossings)
    features = _edited_features(qlevels, truth, clean, edited, indices, edited_crossings)
    values = _pooled_samples(features, original)
    primary, dose, sign, reliability, intervals, sensitivity = [], [], [], [], [], []
    for cohort, group in cases.groupby("cohort", sort=True):
        idx = group.index
        estimate, boot, n_blocks = _summary(values[idx], group.block, qlevels, n_bootstrap, seed)
        meta = {"cohort": cohort, "n_cases": len(group), "n_blocks": n_blocks}
        rows = list(_estimate_rows(estimate[:, :len(METRICS)], boot[..., :len(METRICS)], METRICS, bands))
        primary.extend(meta | row for row in rows if row["metric"] in PRIMARY_METRICS)
        intervals.extend(meta | row for row in rows if row["metric"] in INTERVAL_METRICS)
        reliability.extend(meta | row for row in _reliability_rows(estimate, boot, qlevels))
        dose_rows, sign_rows = _dose_rows(
            features[idx].mean(axis=1), original[idx], doses[idx], group.block, qlevels, bands, n_bootstrap, seed,
        )
        dose.extend(meta | row for row in dose_rows)
        sign.extend(meta | row for row in sign_rows)
        sensitivity.extend(_sensitivity(cohort, group, values[idx], qlevels, bands, n_bootstrap, seed))
    case_contrasts = cases.copy()
    case_metrics = _with_calibration(values, qlevels)
    for i, metric in enumerate(METRICS):
        case_contrasts[metric] = case_metrics[:, 1, i] - case_metrics[:, 2, i]
    return ScoreResult(
        pd.DataFrame(primary), pd.DataFrame(dose), pd.DataFrame(sign), pd.DataFrame(reliability),
        pd.DataFrame(intervals), pd.DataFrame(sensitivity), case_contrasts,
        _matched_lead_table(cases, qlevels, truth, clean, edited, indices[1]),
    )


def score_variants(cases, qlevels, truth, clean, edited, variants, bands, *, n_bootstrap=4000, seed=1907):
    """Estimate each contrast and its paired change from native on shared starts."""
    cases = cases.reset_index(drop=True)
    indices = _validate(cases, qlevels, truth, clean)
    _validate_edited(clean, edited)
    original = _original_features(qlevels, truth, clean, indices)
    native = _pooled_samples(_edited_features(qlevels, truth, clean, edited, indices), original)
    output = []
    for name, variant in variants.items():
        _validate_edited(clean, variant)
        valid = np.isfinite(variant[..., :PRIMARY_LEADS, :]).all(axis=(1, 2, 3, 4, 5, 6))
        if not valid.any():
            continue
        values = _pooled_samples(
            _edited_features(qlevels, truth[valid], clean[valid], variant[valid], indices), original[valid],
        )
        paired = np.stack((native[valid], values), axis=1)
        for cohort, group in cases.loc[valid].reset_index(drop=True).groupby("cohort", sort=True):
            estimate, boot, n_blocks = _summary(paired[group.index], group.block, qlevels, n_bootstrap, seed)
            native_contrast = estimate[0, 1] - estimate[0, 2]
            difference = boot[:, :, 1] - boot[:, :, 2]
            low, high = _interval(difference[:, 1] - difference[:, 0])
            meta = {"variant": name, "cohort": cohort, "n_cases": len(group), "n_blocks": n_blocks}
            for i, row in enumerate(_estimate_rows(estimate[1], boot[:, 1], METRICS, bands)):
                output.append(meta | row | {
                    "native_contrast": native_contrast[i], "change_from_native": row["contrast"] - native_contrast[i],
                    "change_low": low[i], "change_high": high[i],
                })
    return pd.DataFrame(output)


def score_sweep(cases, qlevels, truth, clean, sweep, doses):
    """Reduce a frozen 32-slot sweep with case and block support per map cell."""
    cases = cases.reset_index(drop=True)
    indices = _validate(cases, qlevels, truth, clean)
    if (sweep.shape != (len(cases), 32, 2, 2, *clean.shape[-2:])
            or doses.shape != (len(cases), 2) or not np.isfinite(sweep).all() or not np.isfinite(doses).all()):
        raise ValueError("Sweep needs both signs of typical and upper-range errors in all 32 slots.")
    features = _lead_features(qlevels, truth, clean, sweep, indices[1], (3,))
    rows = []
    for cohort, group in cases.groupby("cohort", sort=True):
        _, block_doses = _weather_blocks(doses[group.index], group.block)
        x = block_doses.mean(axis=0)
        estimate, blocks, counts = _lead_weather_blocks(features[group.index], group.block)
        for slot, dose, lead, metric in np.ndindex(estimate.shape):
            rows.append({
                "cohort": cohort, "slot": slot + 1, "lag": slot + 33, "lead": lead + 1,
                "stratum": ("typical", "upper")[dose], "mean_dose_c": x[dose],
                "metric": ("movement", "pinball")[metric], "estimate": estimate[slot, dose, lead, metric],
                "n_blocks": blocks[slot, dose, lead, metric], "n_cases": counts[slot, dose, lead, metric],
            })
    return pd.DataFrame(rows)
