# Reproducing the Phase 8 experiments

## Starting point

The registration was published on main at `d067ac676e87b1e56ab53982478e8aec81e11344`. The earlier seven-phase release is `01f637fabc745a78ec1443326170505088119cbd`. The opening receipt records the local and remote registration IDs, freeze hash, UTC time, and absence of confirmatory observations at opening. The assignment file identifies the 384 evaluation families and every smaller panel. The eight development families V000 through V007 are a separate cohort.

## Runtime

Run commands at the repository root. The external NVIDIA RTX 5000 Ada Generation is isolated by UUID and checked against PCI address 00000000:2F:00.0 and 32,760 MiB of installed device memory. Every scientific module takes the shared `.local/ada.lock` before initializing CUDA. The working runtime used PyTorch 2.8.0+cu128, Transformers 4.57.1, NumPy 2.2.6, and a CUDA 12.8 runtime with NVIDIA driver 590.48.01. The scientific tensors used FP64. Both subject models used FP32, and TF32 was disabled.

The Python runner requires the project virtual environment at `.venv` and the existing import directory `.local/python`. Plotting used Matplotlib 3.10.7 and Pillow 12.3.0. The native network preview used Java 21 and the Gephi Toolkit 0.10.1 all-in-one JAR at `.local/phase2/gephi-toolkit-0.10.1-all.jar` or the path specified by `GEPHI_TOOLKIT_JAR`. The expected JAR SHA-256 is `3e4f5fd6c7d1d75c1e0bfbeae42cc58a1d22ae7c5d793a498e6c5842f22bf027`. Rendering used Inkscape 1.2.2, pdfTeX from TeX Live 2023, Latin Modern, DejaVu Sans, CJKutf8 with the Arphic gbsn Chinese font, and Poppler. The same library, font and rendering versions matter for byte-identical graphics.

## Offline reconstruction

Run the following from a released checkout on main, with the project runtime available.

```bash
python3 scripts/phase8_seal.py verify
.venv/bin/python scripts/phase8_reconstruct.py
.venv/bin/python -B -m unittest discover -s tests -p 'test_phase8_release.py'
```

The reconstruction extracts a fresh Git archive under `.local/phase8/rebuilds`. It retains the measured probabilities, natural completions, alternate-packing and teacher-forcing receipts, unrestricted response samples, stimulus and reviewer records, and the original provenance embedding summary. It rebuilds family assembly, reviewer calibration, historical replays, predictive maps, the design selected by the pilot power analysis, the ordinary and independent primary analyses, secondary studies, export tables, native graphs, standalone figures and both PDFs. The training refit checks all discrete selections, signed graph and ridge arrays and non-global statistics exactly. Floating-point reduction order in the global marginal model can change final digits. A locked-GPU check compares the full basis projector, effective coefficient matrix and historical per-family global scores to the registered fit. It requires absolute score and projector errors at most 1e-9 and the same tolerance scaled by the maximum coefficient for the effective map. The independently refitted hashes and observed errors are retained in the receipt. The prospective analyses then consume the five pre-observation training files exactly as published. The secondary control with identical observed and predicted supports uses a deterministic CUDA reduction when fitting its restricted global marginal basis. A separate hash comparison covers every other regenerated product, both compiled reports, all rendered pages and the entire inventory, including the raw observations. A verification run after sealing preserves the release’s original receipt and writes the new one inside the temporary reconstruction directory.

For a selected numerical result, `.venv/bin/python scripts/phase8.py MODULE [ARGUMENTS]` uses the same hardware lock. Examples include `inference`, `independent`, `geometry fresh`, `alignment historical`, `template_generalization fresh`, `support_cost fresh`, and `generated analyze qwen`. The independent primary analysis contracts explicit coefficients from the compact raw laws and enumerates the blocked null with its own implementation. `scripts/phase8_postprocess.py primary` verifies that all assigned lanes exist and runs both primary scorers. Its `secondary` mode resumes unrestricted samples and builds the remaining tables, graphs, and reports.

```bash
python3 scripts/phase8_gephi.py
.venv/bin/python scripts/phase8_figures.py historical
.venv/bin/python scripts/phase8_figures.py fresh
.venv/bin/python scripts/phase8_reports.py
.venv/bin/python scripts/phase8_pdf_audit.py release
```

Render outputs and contact sheets are under `.local/phase8/page_review`. The PDF audit checks every vector pair, PDF text bounds, and typesetting overflow. It reads the registered point and interval coordinates from the SVG using its own tick labels, checks the observed and theoretical Gaussian projection curves, compares the six familiar bar heights and their labels to raw probabilities, and verifies the printed decision rows and selected-case probabilities in the compiled PDFs. The visual inspection receipt records the final review.

## Raw inference and study materials

The original model cache, exact subject/writer revisions and native chat formatting come from the pinned Phase 4 configuration and the Phase 6 instrument. Original topic cards and independent rewrites were generated locally. Both quality reviewers are LLMs. The reviewer vote tables retain all control and stimulus judgments. The controlled fresh history uses the original six exchanges in two orders, the same eight neutral exchanges, and the same native factual answer within each contrast.

The acquisition lane was executed with `.venv/bin/python scripts/phase8_lanes.py evaluation` after the live opening check. Its 32-family blocks alternate subject checkpoints and its files permit resumption after interruption. Raw neural reacquisition requires the pinned model snapshots. Ordinary release verification and numerical reconstruction use the committed compact measurements and need no model download. The four named spellings per word are exact native events followed by the native assistant terminator. The separately binned complement may contain other words and longer native responses.

## Interpreting the released products

The analysis dictionary gives tensor axes and the difference between display support and analytical support. `primary.json` and `independent.json` contain the four registered decisions and their verification. `aggregate.json` and `tables/validated_links.csv` distinguish the exploratory historical omnibus result from its individually nominated links. `template_fresh.json` separately tests the historical template on the preassigned full panels. The aggregate and individual multiplicity families in this extension are distinct from the four registered decisions.

A source-side and target-side word set are disjoint when there is no common word between them. A strictly four-distinct-word pair additionally excludes both self-associations. Endpoint-disjoint census and display counts can include a self-association inside one set. The four-word omnibus and nominated-link tests use the stricter definition. The predictive graph uses two entirely disjoint word blocks and excludes diagonals on both sides.

Standalone PDF and SVG figures are in `figures/phase8`. In `networks` each compressed GEXF has matching node and edge tables. Auxiliary files contain the shared association positions and per-checkpoint module assignments. Native weights are nonnegative magnitudes. The signed-value attribute retains the coupling sign. The experimental report and atlas and their compilable TeX are in `report/phase8`.
