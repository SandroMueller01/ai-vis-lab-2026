# Inside TiRex-2 — Layer Explorer V2

## Quick upgrade (recommended)

1. Place `layerwise_explorer_v2.py` in `phase2-model-internals/pair-2/`, next to your existing executed notebook. Keep the V1 file if you want to compare designs.
2. If the original kernel is still active, add a new code cell at the end and run it:

```python
from layerwise_explorer_v2 import export_layerwise_explorer

explorer_path = export_layerwise_explorer(
    OUT, cases, states, X, Y, last, forecasts, y,
    layer_names, predictions, corrected, control_correction, folds,
)
print("Interactive explorer V2 saved to:", explorer_path)
```

3. From the repository root, open the new HTML:

```bash
open data/tirex2-phase2/layerwise/layerwise_explorer_v2.html
```

No new dependencies. V2 writes a different HTML filename and leaves V1 intact. No model inference or probe fitting is done by the exporter; it recalculates descriptive PCA and displays the existing held-out predictions. If the kernel is no longer active, use the existing notebook or the optional `Phase2_Layerwise_Interactive_V2.ipynb` and execute the analysis cells using `.venv-phase2` and `USE_CACHE = True`. This reuses the saved hidden-state cache if its fingerprint matches; it still loads/smoke-tests the model and fits the probes. The full inference only repeats if the cache cannot be reused. Stored notebook outputs are not live Python variables.

## Explore

- Select a block on the depth curve or in the persistent filter bar.
- Click **Compare blocks** and set primary B7 and comparison B10, or any two blocks. Compare the same cases across the two PCA views, forecast endpoints, paired-error distribution, held-out-quarter heatmap and cohort table.
- A positive paired difference means the comparison block has lower absolute error. A negative difference favors the primary block. Click an individual point to update the selected forecast; use the inspector link to jump back to its details.
- Expand any section to a near-full-viewport focus view; press Escape or Close to return. Presentation mode hides secondary filters and explanations while retaining the selected context and block controls.
- The weather colors are blue (cooling), grey (stable), orange (warming). Green and purple identify primary and comparison block predictions; the heatmap has a separate worse/better scale.
- The quarter heatmap retains all quarters; the cohort view retains all cohorts for the selected quarter. This is intentional and stated in the interface.

## Scientific notes

The analysis is conditional on a balanced, retrospective sample. PCA fits each block independently, so axes and distances cannot be compared directly across layers. The probe endpoints are not complete trajectories. The block comparison is exploratory and does not provide confidence intervals or independent validation. No training or inference occurs in the exporter. Case-level weather data and predictions are embedded in the resulting offline HTML; check data sharing policies before committing or publishing it. No model weights or raw 512-dimensional hidden states are embedded.

## Validation and AI4VIS

The original numerical analysis and recorded outputs are preserved; the setup imports also support the relocated pilot package. V2 was syntax-checked and tested in Chromium with synthetic 144-case arrays, including selecting blocks, switching diagnostics, filtering cohorts and quarters, case selection in both PCA views, expanding a panel, resetting, presentation mode, and a narrow mobile viewport. The browser test loaded the generated HTML content directly; the student subsequently generated and inspected the real-data dashboard locally and supplied it for case-level analysis. The saved dashboard is available alongside this guide; the relocated pilot package still needs a local compatibility check. This is a second iteration based on the student's feedback that V1 was too cramped. Document the design feedback and your own observations in the Phase II AI-interaction log.
