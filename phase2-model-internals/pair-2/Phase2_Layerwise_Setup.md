# Phase II — Layer-wise representations: setup and reproducibility

This notebook extends Max's `p2/initial-experiments` branch without editing his files. It uses the 144 published `skill_case` cases, 672 historical hours, and a 24-hour forecast. All outputs are created locally. The submitted notebooks retain the saved results from the local Phase II experiment; the HTML dashboard can be viewed without running the model.

## 1. Put the notebook in the right branch

From the existing repository root, check `git status` first. Preserve or commit any unrelated local work before switching branches. If your working tree is clean and the new branch does not already exist:

```bash
git fetch origin
git switch -c p2/layerwise-representations origin/p2/initial-experiments
```

If you have already made a branch for your Phase II work, incorporate Max's branch using your team's normal workflow instead. Do not reset or overwrite any local work.

Copy `Phase2_Layerwise_Representations.ipynb` into:

```
phase2-model-internals/pair-2/Phase2_Layerwise_Representations.ipynb
```

The notebook supports the original pilot files next to it and Max's relocated `phase2_pair2/pilot/` package. Keep the corresponding implementation and `experiments/reported_cases.csv` in place. The compatibility imports prefer the new package when present; test the setup, manifest and model smoke-test cells in the integrated branch before claiming reproducibility. This notebook reads the published manifest directly; there is no need to run Max's expensive intervention pipeline again.

Required weather file: `data/austria_15km/grid_long.parquet`. The notebook does not need `tirex2_forecasts.npz`, because it recomputes median forecasts with the same pinned model as the internal extraction. It verifies case timestamps, IDs and observed changes against Max's manifest.

## 2. Separate CPU environment on macOS

If you already have Max's pinned Phase II environment, use it and add `scikit-learn` and `ipykernel` if missing. Otherwise create a new environment rather than altering the Phase I `.venv`.

```bash
uv venv --python 3.11 .venv-phase2
uv pip install --python .venv-phase2/bin/python 'torch==2.9.1'
uv pip install --python .venv-phase2/bin/python \
  'tirex-2 @ git+https://github.com/NX-AI/tirex-2.git@9e9d19a1767845e986a084924ddb64eb1aa1c49a' \
  numpy pandas pyarrow matplotlib scikit-learn ipykernel huggingface_hub
.venv-phase2/bin/python -m ipykernel install --user \
  --name tirex-phase2 --display-name 'Python (TiRex Phase II)'
```

These are macOS-adapted commands based on Max's pinned source and CPU PyTorch version. His README uses a Linux CPU wheel index and exact numerical-library versions; the commands here let those numerical dependencies resolve for macOS. The original Phase II setup and actual checkpoint were used successfully on the student’s Mac. The relocated pilot package still needs a local compatibility check after integration. Do not install the older Phase I `requirements.txt` over this environment. If installing fails, keep the old environment intact and share the error.

## 3. Pinned model weights

If Max's exact snapshot is already cached, skip the download. Otherwise download only the two checkpoint files at his recorded revision:

```bash
.venv-phase2/bin/hf download NX-AI/TiRex-2 config.json model.safetensors \
  --revision 30788a311699acba7e6393ad9700ea7b7cb9bb2d
```

The notebook uses Max's loader and SHA-256 checks to validate these files and the installed model source commit. If the checkpoint is not in the default Hugging Face cache, edit `CHECKPOINT` in the first code cell. No hosted inference or paid API calls are made; the notebook runs the model on the local CPU. The setup commands do download public code/packages/model weights and may require network access.

## 4. Run in VS Code

Open the notebook inside the repository and select the `Python (TiRex Phase II)` kernel. Run the first three code cells separately: setup, manifest/data alignment, and model extraction smoke test. Confirm the printed case count is 144 and the smoke test passes. The notebook discovers the number of blocks and verifies the receiver mapping rather than hard-coding it. Then use **Restart Kernel and Run All** (or continue through remaining cells). Batch size defaults to 8. If hook calls or memory fail, try `BATCH_SIZE = 1`, restart and rerun. If real model tensor layouts differ, do not bypass the checks: share the exception.

The notebook creates `data/tirex2-phase2/layerwise/` with cached representations, CSV metrics, and three PNG plots. The cache is specific to the input sample, model settings and extraction version. To regenerate it, set `USE_CACHE = False`.

## 5. Interpret and share results

Review the held-out MAE curve and the per-quarter residual-probe gains before choosing a conclusion. A positive gain in one layer does not establish a causal bottleneck or a generalizable improvement. Compare against both calibrated-forecast and raw-history controls, report negative results, and discuss outcome-based sampling. Four time folds provide an exploratory consistency check, not independent confidence intervals.

Save the executed notebook and share it with your teammate or upload it for interpretation. Commit only the intended notebook, small selected outputs if needed, and AI-interaction documentation. Inspect `git status` and avoid committing environments, model weights, raw weather data or caches. Follow the team's PR workflow.

## 6. AI interaction log — suggested entry to adapt

Prompt: "How do TiRex-2's internal representations of temperature changes evolve across model layers, and how are they related to forecasting errors? ... let's work on that."

AI assistance: ChatGPT reviewed the uploaded branch and proposed extracting block outputs at the last context token, reusing Max's 144 published cases, using PCA for descriptive views and ridge probes for held-out decoding, and comparing against history, original-forecast and calibrated-forecast controls. It generated the notebook and setup instructions and tested the analysis pipeline with synthetic histories and mock model activations using the published case dates. The real model execution was not verified in the assistant environment. Record any subsequent changes, failures, results, and which suggestions you accepted or rejected based on your own experience.
