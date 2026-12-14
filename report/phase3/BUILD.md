# Reproduce Phase 3

Use main in the existing persona-associations checkout. The definitive inputs are the Phase 3 lock receipt, model-fit arrays, datasets and exact environment in the results directories. The report, atlas and all final SVG and PDF figures can be rebuilt from compact measurements without model inference. The external Ada remains necessary for the scientific numerical analysis. One Qwen cue required coherent remeasurement across four square matrices. `scripts/phase3_square_repair.py verify` restores the original row in memory and checks all four original compressed-file hashes without loading a model. The downstream TeX build uses the supplied vector pages.

## Rebuild the released artifacts

From the repository root with its existing virtual environment, run:

```bash
.venv/bin/python scripts/phase3_rebuild.py
```

The verifier extracts a fresh git archive on project-local scratch disk, removes the derived artifacts and runs the following sequence. The pinned local runtime and native Gephi Toolkit are the external software dependencies for this rebuild. No model checkpoint is copied into the verification tree.

```bash
.venv/bin/python scripts/phase3_square_repair.py verify
.venv/bin/python scripts/phase3.py analyze
.venv/bin/python scripts/phase3.py verify
.venv/bin/python scripts/phase3.py atlas
.venv/bin/python scripts/phase3_gephi.py
.venv/bin/python scripts/phase3_report.py
make -C report/phase3
.venv/bin/python scripts/phase3_pdf_audit.py
```

Use the baseline repository environment and its Phase 2 setup. Gephi Toolkit 0.10.1's all-in-one JAR is read from `.local/phase2/gephi-toolkit-0.10.1-all.jar` or `GEPHI_TOOLKIT_JAR`. Its expected SHA-256 is `3e4f5fd6c7d1d75c1e0bfbeae42cc58a1d22ae7c5d793a498e6c5842f22bf027`. Use OpenJDK, Inkscape and TeX Live with latexmk, Poppler and the fonts supplied for the earlier reports. The native Gephi previews show both 32 and 320 concepts. The dense rendering places labels at the shared node positions, in descending priority for the core cues and high incoming strength. The complete GEXF preserves all names. Native Java import is required for the Gephi check. Scientific estimates are calculated in CUDA float64 unless the scoring or projection code explicitly requests float32 or BF16.

## Reacquire the observations

The released acquisition stages are resumable by history or by a compact family bundle. Run a new acquisition in a separate copy of main, with its own empty Phase 3 result directory and the same GPU. Preserve the lock receipt and coefficients when replaying held-out acquisition. Each call first checks the Thunderbolt endpoint and isolates its UUID. The observation loader rejects changed checkpoint revision metadata.

Use the model authors' original checkpoint files in `.local/models`. The scoring runs load the published weights in BF16 on the Ada. The matched arithmetic tests reload the same checkpoint values and perform forward computations in FP32 with TF32 disabled. The comparison isolates arithmetic to the extent allowed by the different scoring implementations.

| Local folder | Official repository | Revision |
|---|---|---|
| 7B | Qwen/Qwen2.5-7B-Instruct | a09a35458c702b33eeacc393d103063234e8bc28 |
| phi-review | microsoft/Phi-4-mini-instruct | cfbefacb99257ffa30c83adab238a50856ac3083 |
| nemo | mistralai/Mistral-Nemo-Instruct-2407 | 04d8a90549d23fc6bd7f642064003592df51e9b3 |
| Hugging Face sentence-transformer cache | sentence-transformers/all-MiniLM-L6-v2 | c9745ed1d9f207416be6d2e6f8de32d1f16199bf |

Download with a revision-pinned `huggingface_hub.snapshot_download` or equivalent local-directory downloader that preserves official Hub metadata. Tokenizers and complete original weight shards are necessary for inference. The sentence encoder uses the pinned snapshot in the ordinary Hub cache. All models run locally.

1. Run `audit`, `discover MODEL pilot`, and `discover MODEL seed`. Primary development stages are Qwen and Phi, followed by `panels expand`, `discover MODEL expand`, `panels make`, `discover MODEL validate` and `panels validate`. NeMo has a separate seed/discovery validation and uses the fixed primary union.
2. Run `review MODEL` for both primary judges, `calibrate qwen`, `calibrate phi`, `calibrate nemo`, `calibrate semantic`, `calibrate events` and `calibrate balance`. Acquire `assay MODEL pilot`, primary `assay MODEL develop` and `validate`, with `nemo_dev` and `nemo_val` for the smaller third-model cohorts. Run primary `time MODEL pilot/develop/validate` as separate commands and `precision MODEL`. For Qwen FP32 use `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`.
3. Run `frontier MODEL` for Qwen and Phi and `dictionary_mass MODEL` for all three architectures before freezing. Run `.venv/bin/python scripts/phase3_batch.py prelock-rationale` and `prelock-advice` for the two local primary models. Run the `contracts` development verification. The original run froze the verified data and estimators, committed the receipt and protocol, and verified the remote revision before held-out measurement. Reusing the release only requires the committed frozen files. Never refit directions on held-out families.
4. The `heldout` and `heldout-advice` batch commands run all final acquisition stages, including `rationale MODEL evaluate`. Run `assay MODEL evaluate` on each primary model, `assay nemo replicate`, primary `assay MODEL anchors` and `controls`, and `time MODEL evaluate` on each architecture. Run primary `controls MODEL large` and `controls MODEL frequency`. After all assay observations exist, run `controls MODEL advice SPLIT` for both local coders and each develop/validate/evaluate split.
5. For the explicitly exploratory order remeasurement, run `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True .venv/bin/python scripts/phase3_order_precision.py qwen` and then repeat with `phi`. The source selection was published on main before these FP32 observations. `scripts/phase3_order_precision.py summarize` uses only the two compact FP32 bundles and temporal measurements. The atlas stage also regenerates this summary.
6. The issued square-input correction is specific to the archived Qwen P12 matrices. To reproduce it using the released original matrices or already repaired inputs, run `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True .venv/bin/python scripts/phase3_square_repair.py acquire`. The local BF16 and FP32 calculations use all 320 words in one prefix tree and one exact native logit vector per parent. The original affected entries and the source-file hashes are included in `square_repair/`.
7. Use the artifact rebuild sequence above. Raw full-width hidden tensors and per-history temporal restart files are unnecessary after packaging. The compact held-out arrays preserve full observed probabilities, fixed projections, internal cue cosines and completed responses.
