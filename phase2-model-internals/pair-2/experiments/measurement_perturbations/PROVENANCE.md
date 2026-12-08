# TiRex-2 measurement evaluation provenance

## Frozen inputs and execution

| Item | Recorded value |
| --- | --- |
| TiRex-2 source | `9e9d19a1767845e986a084924ddb64eb1aa1c49a` |
| Checkpoint revision | `30788a311699acba7e6393ad9700ea7b7cb9bb2d` |
| `model.safetensors` SHA-256 | `17760e4eee4c14e0d8bad8b9d9ce6f5076aaeeb9d956a88b8e95cf1493a1c176` |
| `config.json` SHA-256 | `e591152ebc5bd7245b5258cd26a52b57c1f6cfe60d6743111856ab0b12f7425e` |
| Evaluation and inference verification environment | CPython 3.11.18, Torch 2.9.1+cpu, NumPy 2.4.6, pandas 3.1.1, PyArrow 26.0.1, Matplotlib 3.11.2 |
| Backend | x86-64 AVX2, eager Torch with four threads per worker, oneDNN 3.7.1, MKL 2024.2 and OpenMP. Native TTA differencing enabled and sign flip disabled. |
| Model dimensions | 672 hourly temperatures left-padded to 2,048, 32 samples per token, 64 requested forecast leads and 320 native future padding positions. Primary scores use +1–24. |
| Batch shape | 33 rows per physical batch with native preprocessing on every row. Each short batch repeats its first real row for padding. |
| Frozen design ID | `00f8e6383b0233eaf26f49dbc663071227b56036b652f12768b9f1ecd412ef85` |
| Cases table SHA-256 | `8fafacafbabdb621a5babfec587db6ac295492aafc9b8fc1aafff60330f6e0bf` |
| Case identity and order | 40 development and 600 evaluation starts in the order of `cases.csv`. The [archive inventory](archive_inventory.csv) gives exact UTC origins, points, cohorts, blocks, forecast paths, identities and SHA-256. |

The raw INCA files and station reference inputs are individually hashed in the
[bundle manifest](summary.json) under `design.weather.inputs_sha256` and
`design.calibration.inputs_sha256`. The same manifest records eight frozen design table hashes,
inference and scoring module hashes, and the 19 table and figure hashes. The
[design audit](DESIGN_VERIFICATION.md) re-creates the design from the source weather records.
The [historical and root-cause audit](../32_root_cause/VERIFICATION.md) identifies which earlier
studies used different cases, preprocessing and model settings.

The native forecast list starts with the clean input. It then visits the lag-33 pair and the lag-34
pair, with stratum ascending, negative then positive error and edge then interior. Exact repeats
of an edit share one row and a zero error uses the clean row. Nearby, same-solar-hour and any
signed-reference or sweep interventions follow the primary rows. Replays preserve that physical
batch and the row indices from the native pass, including the clean reference. Each archive
records the number of unpadded rows when available and stores forecasts with lead and quantile
as the two innermost axes.

## Protocol sequence and repairs

The original run history is in the Codex chat “Implement notebook plan” from 5 December 2026.
Times below use Vienna local time (UTC+1). The manifest files remain in
`data/tirex2-measurement-perturbations/`. Protocol identities are SHA-256 of sorted JSON content.
Each saved forecast carries its protocol identity followed by its case ID.

| Preserved manifest | Protocol identity | Run evidence |
| --- | --- | --- |
| `protocol-pilot-review.json` | `788821f4489f2f2cc6b8fe7623771c42b4f77f3b7fe7e029ffeafc0951ea5128` | Pilot review copy at 13:12. Prior figure and report code. |
| `protocol-before-replay-fix.json` | `59a0cad23ea695d4ec09303d5e1da02d30a5f37e035e98d7918a87bc03d2ce11` | First evaluation attempt stopped in the embedding replay. The 13:13:37 inventory showed 31 caches from the interrupted run. |
| `protocol-before-identical-embedding-batches.json` | `63ddbf54fedce929991aa316aca4fe6f61515a8f385471718baa5a2669224279` | Refroze around 13:14 after the first replay fix. The rerun wrote all 600 evaluation cases. The first successful held-out `report` ran under this identity between the 13:28 progress count and the 13:35:14 result check. |
| `protocol.json` | `bbb469595a3421343f006282e554e98903666bd36fe975d51962f0cbf64c4760` | Final freeze at 13:38. Native-order replay repair and final held-out report completed around 13:41. |

The initial forecast batch padding and replay failed a parity assertion. The first fix let the
evaluation complete. The subsequent clean-only cross-case check still moved some CPU outputs by
up to **0.00638 °C** at the same physical batch size. A separate unpadded singleton probe moved
a forecast by **0.00358 °C**. The final implementation replaces the embedding in the native
physical batches, checks exact agreement for a no-op replacement and checks the clean row in all
three intervention arms. The historical repair separately recomputed the native primary rows
for all 46 embedding cases and checked them exactly against their archives before retaining the
600 native case records. The 46 repair files keep the preceding protocol identity. Their payloads
match the published archives exactly except for that identity. [Archive inventory](archive_inventory.csv)

The first and final reports print identical primary scores and 95% limits through six decimal
places. The repaired equalized movement contrast changed from −0.002216 to −0.002241 °C in
ordinary weather and from −0.003204 to −0.003220 °C before fronts. The restored contrast changed
from +0.000964 to +0.000942 °C and from +0.000260 to +0.000227 °C, respectively. These shifts are
under 0.00004 °C. Both cohorts retain positive native movement gaps, reductions under equalization
and partial recovery under restoration. [Published recovery estimates](mechanism_recovery.csv)

All four protocol copies agree on the case-table hash, practical margins, 4,000 replicates and
**bootstrap seed 1907**. The design record separately reports `resampling.bootstrap_seed = 1909`,
generated as the design seed plus two. The scoring runner takes the seed from the evaluation
protocol, which uses 1907. The independent reductions use 1907 and reproduce the published
intervals. The archived design and protocols retain their original bytes. [Independent scoring](SCORE_VERIFICATION.md)

## Reproduction checks

Cached forecasts reproduce all 19 files byte for byte in the pinned environment. The regenerated
`summary.json` contains identical values and checksums. On tmpfs the directory enumeration reverses
the order of the artifact hash keys, which changes the JSON bytes.

Fresh inference matched the archived case fields exactly except for runtime on ordinary case
`2731_5527` and pre-front case `1197_8235`. These first-per-cohort replay cases cover the paired
primary edits, full patch sweep and embedding interventions. Both engineering probes returned
exact public API, zero-edit and clean embedding replay parity in the prescribed batch and
verified the raw timestamps and token mapping. Their unpadded singleton differences were
0.00868 °C and 0.00689 °C. [Fresh representative diagnostics](representative_replay.json)

The fresh alternative-row-order run on the 46 replay cases reproduced the archived audit CSV
byte for byte. Swapping the two edit arms within the 33-row batch, then undoing the swap for
scoring, left clean quantiles exact. The largest individual edited quantile difference was
0.01176 °C in ordinary weather and 0.00905 °C before fronts. At cohort level, the
edge-minus-interior movement estimate shifted by −0.000013 °C and +0.000046 °C. The largest
shifts in first-day MAE, pinball loss and calibration contrasts across the two cohorts were
0.000049 °C, 0.000013 °C and 0.00362 pp. The movement direction and all six practical score
verdicts held on this replay subset. [Alternate-order scores](alternate_row_order_audit.csv) ·
[Case-level diagnostics](alternate_row_order_diagnostics.csv)

The separate fresh evaluation completed all 600 cases. Every stored field matched the corresponding frozen archive exactly, apart from wall-clock time. The regenerated primary scores and intervals matched the published bundle. The replay included all 46 embedding cases and their exact native no-op and clean parity checks.
