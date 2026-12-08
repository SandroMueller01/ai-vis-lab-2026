"""Check whether a spatially consistent donor can support the fitted clock."""

from types import SimpleNamespace

import numpy as np
import pandas as pd
import torch

from phase2_pair2.covariate_front.covariate_front_vienna import separation
from phase2_pair2.covariate_front.covariate_front_weather import Weather15
from phase2_pair2.covariate_front.trace.covariate_front_trace import Q50
from phase2_pair2.covariate_front.trace.covariate_front_trace_run import CHECKPOINT
from phase2_pair2.pilot.pilot_experiments import Model

from .covariate_front_upwind import grid_sample, record
from .covariate_front_upwind_cases import SpatialCases
from .covariate_front_upwind_fresh_data import FRESH
from .covariate_front_upwind_hooks import scale_state
from .covariate_front_upwind_route import FOLLOWUP
from .covariate_front_upwind_timing import arrival_plane, embed, pulse_data
from .covariate_front_upwind_transport import cue_input, replay


def choose(spatial, row):
    anchor, support, speed, _ = arrival_plane(spatial, row)
    if anchor is None or not 0 <= anchor <= 17:
        return None, anchor, support
    c, j = row.col, row.o
    dist = spatial.distance[c]
    angle = separation(spatial.bearing[c], row.wind_from)
    radius = np.flatnonzero((dist >= 25) & (dist <= 240) & (angle <= 60))
    projected = dist[radius] * np.cos(np.deg2rad(angle[radius]))
    expected = anchor - projected / speed
    candidates = []
    for node, clock in zip(radius, expected, strict=True):
        if not -36 <= clock <= -1:
            continue
        temperature = spatial.anomaly[j-37:j, node]
        raw_change = spatial.change[j-36:j, node]
        is_arrival = (temperature[:-1] <= -2) & (temperature[1:] <= -2) & (raw_change <= -2)
        for t in np.flatnonzero(is_arrival):
            offset = int(t - 36)
            error = abs(offset - clock)
            if error <= 3:
                candidates.append((error, -abs(raw_change[t]), int(node), offset))
    if not candidates:
        return None, anchor, support
    error, _, node, offset = min(candidates)
    return (node, offset, error), anchor, support


def main():
    torch.set_num_threads(2)
    model = Model(CHECKPOINT, 4)
    spatial = SpatialCases(Weather15(FRESH))
    observations, forecasts = [], []
    for row in pd.read_csv(FOLLOWUP / "fresh_cases.csv").itertuples(index=False):
        selected, anchor, support = choose(spatial, row)
        observations.append({"case_id": row.case_id, "cohort": row.cohort, "clock": anchor,
                             "event_clock": row.onset, "stations": support, "donor_found": selected is not None})
        if selected is None:
            continue
        node, offset, error = selected
        sample = grid_sample(spatial, row)
        donor = SimpleNamespace(**{**row._asdict(), "selected_up": node, "cue_arrival": offset})
        baseline, pulse, sham, support_mask = pulse_data(spatial, donor)
        inputs = cue_input(sample.target, baseline)
        state, _ = scale_state(model, inputs)
        ref, _ = replay(model, inputs, fixed_state=state)
        native, branch = replay(model, (sample.target, None, None))
        forecasts.append(record(sample, "native", native, variant="reference", diff=branch))
        for arm, vector in (("aligned", pulse), ("shifted", sham)):
            future = embed(baseline, vector, anchor, support_mask)
            decoded, branch = replay(model, cue_input(sample.target, future), fixed_state=state)
            anchored = native.copy()
            anchored[Q50] += decoded[Q50] - ref[Q50]
            forecasts.append(record(sample, arm, anchored, variant="coherent_donor", diff=branch,
                                    predicted_anchor=anchor, donor_arrival=offset, donor_clock_error=error,
                                    donor_point_id=int(spatial.weather.points.index[node])))
    pd.DataFrame(observations).to_csv(FOLLOWUP / "coherent_donor_checks.csv", index=False)
    if forecasts:
        pd.DataFrame(forecasts).to_csv(FOLLOWUP / "coherent_donor_forecasts.csv", index=False)


if __name__ == "__main__":
    main()
