# AI Interaction Log — Phase II, AI-aided pair

Pair: Pair 2 (Nikolas Basios, Maximilian Fridrich), human-only in Phase I
Phase: II (model internals)

Keep this updated throughout Phase II, not reconstructed at the end.

## Key prompts used

(Log the prompts that actually shaped the analysis, not every message.)

## How AI suggestions affected analytical decisions

## Suggestions accepted / modified / rejected, and why

## Failure patterns observed

## Emerging best practices

---

## Nikolas Basios — Layer-wise representations and interactive visual exploration

**Pair:** Pair 2 (Nikolas Basios, Maximilian Fridrich), AI-aided in Phase II
**Period:** 6–7 December 2026
**AI tool:** ChatGPT (conversational coding, analysis and visualization assistance)
**Scope:** My contribution to Phase II; Max's own AI interactions need to be recorded separately in this shared log.

This entry was drafted with ChatGPT on 7 December from our conversation, the executed notebook, the visualization implementations and the generated dashboard. It is a retrospective reconstruction of the important interactions, not a complete contemporaneous transcript. Exact prompt excerpts are quoted as written where available; earlier prompts marked *paraphrased* summarize their intent. The entry should be reviewed by me and my teammate before submission.

### How I worked with the AI

I wanted to build on our Phase I observation that TiRex-2 underestimates strong temperature changes and on Max's Phase II work on input sensitivity, patch positions and recurrent memory. I supplied the repository snapshots, including Max's branch, so the assistant could propose a complementary investigation rather than duplicate his experiments.

The assistant proposed and implemented the layer-wise probing notebook, provided environment and Git instructions, generated the two versions of the interactive HTML explorer, and assisted with interpreting the outputs. I set up the local environment, downloaded the pinned model checkpoint, executed the notebook on my Mac, inspected the actual results, evaluated the visualization, requested design changes and manually committed and pushed the work. ChatGPT did not run the real TiRex-2 experiment on my computer or push directly to GitHub. Its implementation tests used synthetic data; the real notebook and HTML outputs were generated locally and subsequently shared with it for analysis. No paid inference API was used for TiRex-2.

### Key prompts used and how they shaped the investigation

| Step | Prompt / intent | AI contribution and resulting decision |
| --- | --- | --- |
| 1 — Research direction | *Paraphrased:* How can we investigate the evolution of predictive information through TiRex-2's internal layers, complementing Max's work? | The assistant suggested capturing the last-context-token state of every block and assessing linear decodability of future temperature change. I adopted this research direction instead of repeating Max's input interventions. |
| 2 — Reproducible implementation | *Paraphrased:* Help me set up the experiment in the existing repository and run it locally. | The assistant generated a Jupyter notebook and setup guide based on Max's model loader, case manifest and pinned versions. I created a separate branch and Python environment, selected the correct kernel and executed the notebook. |
| 3 — From static plots to exploration | “Yeah thats very interesting, but since this course is about visualization, I'd like to have a nicer visualization tool for this fact” | The assistant implemented V1, a self-contained HTML dashboard with a layer performance curve, PCA, individual forecast inspector, temporal heatmap and cohort comparison. My request shifted the emphasis from numerical evaluation to interactive visual analysis. |
| 4 — Critique the first design | “Oh yes this looks pretty nice but dont you think the dashboard looks a little bit cramped?” | I identified the problem of too many equally prominent views. The assistant proposed a stronger hierarchy, larger plots, a scrollable workspace, persistent filters, expandable charts and linked layer comparison. |
| 5 — Implement the redesign | “you're improvements sound good, let's try to implement them” | I accepted the proposed redesign. The assistant implemented V2, including linked side-by-side PCA, two probe endpoints and a paired-error distribution. No new model inference was needed to generate the redesigned visualization from existing analysis variables. |
| 6 — Evaluate V2 | “now its beautiful and clean” | After opening the real dashboard, I accepted V2's visual design. This was a qualitative usability assessment, not a formal user study. We proceeded to scientific exploration rather than continuing cosmetic changes. |
| 7 — Discover additional findings | “lets go” (in response to the proposed B7/B10, weather-group, temporal-robustness and PCA investigations) | I supplied a PDF export and then the original HTML. The assistant extracted the embedded predictions and PCA coordinates, performed paired case comparisons and identified examples and negative findings. |
| 8 — Share the tool | “I want to push my work on GitHub so he can read it already” | The assistant provided explicit staging, branch-push and read-only verification commands. I committed the six intended files and published my own branch, without merging into Max's branch or `main`. |
| 9 — Decide how to distribute it | “no we need everything in the same directory for the uni project because the teacher will only look at sandros” and “I think its better to leave it as a HTML, seems easier but Max can't open it” | I rejected a separate hosting repository and preferred the existing offline HTML file to additional hosting configuration. The dashboard remains in the shared project repository alongside the implementation and notebooks. |
| 10 — Interpret the research question | “did we have an answer why the cold fronts are so badly predicted” | The assistant combined Max's sensitivity findings with the layer-wise results, while distinguishing a plausible explanation from a proven causal mechanism. Our analysis does not show that one specific block causes cold-front failures. |

### How AI suggestions affected analytical decisions

The assistant proposed reusing the 144 `skill_case` examples from Max's manifest (48 strong cooling, 48 stable and 48 strong warming), a 672-hour context and 24-hour forecast. This made the experiments easier to compare and avoided rerunning Max's intervention pipeline. The generated notebook captures 512-dimensional representations at the last context token of all 12 model blocks using forward hooks; it does not modify model weights.

The initial analytical design combined two complementary techniques: PCA for descriptive representation-space visualization and ridge regression probes for evaluating predictive information. Instead of fitting and evaluating on the same observations, the notebook uses four held-out calendar quarters, with a 696-hour purge around the held-out origin range to prevent overlapping input/target time windows. Preprocessing is fitted on training cases only. The AI also suggested comparing hidden-only and augmented probes with persistence, the original forecast, simple historical features, a calibrated forecast and a raw-history control, and keeping residual correction as a separate task.

These choices helped make the experiment more informative than a single accuracy curve. They also made it possible to distinguish predictive information that is accessible to a linear decoder from information that TiRex-2 itself uses to produce a forecast. The selected ridge regularization is a heuristic, not a tuned optimum, and the balanced sample is retrospectively selected by the future outcomes. This remains an exploratory analysis, not a representative operational benchmark.

### Suggestions accepted / modified / rejected, and why

| Suggestion | Decision | Reason |
| --- | --- | --- |
| Reuse Max's manifest and model configuration | Accepted | Avoid duplicated work and keep model and sample definitions aligned. |
| Analyze all 12 blocks rather than only selected layers | Accepted | Investigate how decodability changes throughout the architecture. |
| Use held-out, temporally purged probes and multiple controls | Accepted | Reduce leakage and make representation gains interpretable relative to simpler alternatives. |
| Use independently fitted PCA views | Accepted with limits | Useful for exploration, but the axes and distances cannot be compared directly across blocks. |
| V1: place several coordinated views in a compact dashboard | Modified | I found it cramped; visual hierarchy and plot readability mattered more than fitting everything on one screen. |
| V2: larger charts, progressive disclosure, expandable views and presentation mode | Accepted | Better suited to scientific exploration and the final demonstration. |
| Add linked block comparison and paired-error view | Accepted | Reveals individual cases responsible for aggregate MAE differences. This is an analytical improvement, not only a cosmetic one. |
| Interpret the low-performing middle blocks as literal information loss | Not adopted | Probe performance depends on linearity, preprocessing and regularization; it is not evidence that information was destroyed or causally ignored. |
| Create a separate GitHub repository for hosting the dashboard | Rejected | I wanted all university deliverables together in the team's repository. Offline HTML is simpler and needs no server or model execution to inspect. |

### What changed through iterative visualization design

V1 supported the necessary views, but the compact layout made it harder to identify the main layer-wise pattern. My critique led to a redesign in which the performance curve became the full-width overview and the remaining views became a scrollable exploration workspace. V2 also added selectable primary/comparison blocks, linked case selection across independent PCA views, two decoded endpoints in the forecast inspector and a paired-error distribution grouped by weather cohort. Weather colors are consistent (blue for cooling, grey for stable, orange for warming); green and purple distinguish selected blocks. Quarter and cohort filters show subsets of the existing held-out predictions rather than retraining the probes. Explanations are collapsible and plots can be expanded for presentation.

The redesign illustrates a useful AI4VIS loop: **AI implementation → human inspection and critique → AI-generated alternatives → human acceptance → evaluation with real data → new analytical questions.** The most valuable change was not the increased whitespace alone, but the new ability to compare the very same cases across layers.

### Findings enabled by the interactive tool

The following results were recalculated from the actual embedded data in `layerwise_explorer_v2.html` while drafting this log. They refer to the 144 retrospectively selected cases, not to all weather forecasts.

- Linear decodability is non-monotonic across the 12 blocks. B7 has the highest MAE and B10 the lowest for both hidden-only and augmented direct-change probes in this sample.
- The augmented B7/B10 MAEs are 4.362/3.902 °C. The paired gain is 0.460 °C (10.5% relative to B7); B10 wins in 98 of 144 cases. The median gain is 0.471 °C, and excluding the 20 largest positive gains still leaves a mean gain of 0.178 °C. This is a descriptive sensitivity check, not a significance test.
- The advantage is greatest for strong warming: 41/48 cases improve, compared with 31/48 cooling and 26/48 stable cases. Cooling and warming together account for approximately 90% of the total paired improvement on this balanced sample.
- B10 outperforms B7 on average in each held-out quarter (approximately +0.065, +0.700, +0.513 and +0.495 °C in chronological order), but does not outperform the calibrated forecast in every quarter. Only one annual cycle is represented.
- The original model's overall MAE is 4.081 °C and the calibrated control's is 3.985 °C. B10's augmented gain over that control is just 0.083 °C. On cooling cases, the calibrated forecast (3.573 °C) is better than B10 (4.318 °C), although B10 improves upon the original (5.998 °C). The original is much better on stable cases (1.170 vs. 2.301 °C). These negative and conditional results are important for interpreting the probes.
- PCA projections of B7 and B10 explain only 15.6% and 17.0% of standardized-state variance in their first two components, respectively, and the groups overlap. Mean distance to the five nearest neighbours in each two-dimensional projection has almost no rank correlation with the corresponding augmented-probe absolute error (Spearman rho approximately -0.022 and +0.032). B10's isolation versus paired gain is also near zero. This applies only to the chosen 2D metric, not to the full 512-dimensional states.
- Linked case inspection identified useful contrasts: point 2164 on 4 June 2026, 10:00 UTC is the largest B10 improvement (4.137 °C), whereas point 1221 on 19 December 2025, 12:00 UTC is the largest B10 deterioration (-3.577 °C). Both are strong-cooling cases; neither alone establishes a general mechanism.

These findings extend the original aggregate curve by explaining how its differences are distributed across cases, groups and time periods. The comparison of B7 and B10 was selected after observing the depth curve, so it remains exploratory and requires independent confirmation.

### Failure patterns observed

- **Repository access:** ChatGPT could not reliably retrieve the live GitHub repository and initially relied on incomplete access. Supplying ZIP snapshots made the implementation work possible. Live branch state was later checked with `git fetch` and read-only Git commands on my machine rather than relying on the assistant's claims about GitHub.
- **Environment assumptions:** The earlier Phase I setup was different from Max's pinned Phase II setup. The correct Python environment and notebook kernel had to be selected. The checkpoint cache initially contained `model-config.yaml` and `model.ckpt`, whereas the new loader required `config.json` and `model.safetensors`. A targeted snapshot download fixed this. AI-generated setup guidance needed local verification.
- **Visual density:** V1's functional completeness did not ensure a usable layout. The assistant's first design needed my feedback about cramped plots and competing views.
- **Synthetic versus actual results:** The assistant's early browser tests and some previews used synthetic or illustrative data. Those were useful for checking interactions and appearance but could not establish the scientific findings. I generated and supplied the real dashboard before the detailed case-level conclusions were calculated. PDF export alone did not expose all case-level values; the original HTML did.
- **Overinterpretation risk:** Terms such as a representation “bottleneck” or “recovery of information” can sound causal even when the experiment only measures linear decodability. Strong-cooling cases are not automatically physically verified cold fronts. The evidence supports conditional differences in prediction and probe performance, not a proven internal cause of front forecasting failures. The modest gain over the calibrated control and the poor performance on stable cases constrain our conclusion.
- **Publication convenience versus requirements:** The assistant suggested a separate repository for a hosted dashboard, which did not fit my submission requirement. I kept all files together in the team's repository and chose the simpler offline HTML workflow.

### Emerging best practices

- Start with a clear analytical question and supply actual repository context, data definitions and existing teammate results before asking AI to implement a new experiment.
- Use AI to generate alternative visualization designs and interactions, but evaluate them yourself using real data. A technically working first design is not necessarily a good design.
- Keep descriptive projections, predictive probes and causal interventions conceptually separate. Show appropriate baselines and negative findings, not just the most successful block.
- Validate assumptions with smoke tests, pinned dependencies, held-out evaluation and actual numerical outputs. Treat AI-generated numerical claims and illustrative plots as unverified until they are checked against the data.
- Keep visualization generation separate from expensive model execution. Export a self-contained dashboard from cached or already-computed results, label the data and document limitations.
- Record important prompts and the reasons for accepting, modifying or rejecting suggestions as the project develops. Be explicit about which implementation and interpretation work was AI-generated and which decisions, execution and validation were performed by the student.
- Publish only intended project files on a separate development branch, verify the staged changes and remote commit, and obtain teammate review before merging. Do not commit model weights, environments or raw caches. Respect the source data's licensing and attribution requirements when sharing embedded case data.

### Reproducibility and artifacts

My implementation was published on branch [`p2/layerwise-representations`](https://github.com/SandroMueller01/ai-vis-lab-2026/tree/p2/layerwise-representations), commit `084704c8db0d7f7418001c27d2d00630374cd207`. The local and remote hashes matched when checked on 7 December. The following files are under `phase2-model-internals/pair-2/`:

- [Layer-wise analysis notebook](../phase2-model-internals/pair-2/Phase2_Layerwise_Representations.ipynb)
- [Interactive V2 notebook](../phase2-model-internals/pair-2/Phase2_Layerwise_Interactive_V2.ipynb)
- [Dashboard exporter](../phase2-model-internals/pair-2/layerwise_explorer_v2.py)
- [Offline dashboard](../phase2-model-internals/pair-2/layerwise_explorer_v2.html) — download and open in a browser.
- [V2 visualization documentation](../phase2-model-internals/pair-2/Layerwise_Explorer_V2_README.md)
- [Experiment setup instructions](../phase2-model-internals/pair-2/Phase2_Layerwise_Setup.md)

### Disclosure concerning Phase I

Pair 2 was assigned the human-only role in Phase I. However, I also used ChatGPT during Phase I for notebook development, troubleshooting and interpretation. My Phase I contribution therefore should not be described as entirely human-only. This Phase II log does not retroactively document every Phase I interaction or establish compliance with that assignment condition. I need to disclose the earlier assistance to the team and clarify with the course staff how it should be recorded in the submission. I cannot infer or report Max's individual AI use on his behalf.
