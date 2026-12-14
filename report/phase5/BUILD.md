# Reproducing Phase 5

The reference release is main 07848489a85fb234f39bcad644b6cb89dead8dba. A repository-local Python environment with the pinned project dependencies and one external RTX 5000 Ada are required. Use the earlier dependency and checkpoint instructions in the root README. The scripts verify the registered physical UUID fingerprint and PCI address before importing scientific modules and share the project-wide GPU lock. Never run two subjects on the device at once.

## Reconstruct the released science

From a clean checkout on main with the earlier Gephi 0.10.1 Toolkit JAR in the documented ignored cache, run the following. Rebuilding the main inference, visualizations and documents uses only released compact observations, the GPU, the Java toolkit and the LaTeX system. No model weights are needed for this path.

```sh
python3 scripts/phase5_seal.py verify
python3 scripts/phase5_reconstruct.py
```

Each run creates a new ignored directory under .local/phase5/rebuilds. It exports the committed tree, removes all derived targets in that copy, recomputes them, compares their SHA-256 hashes and rasterizes every rebuilt PDF page. The receipt records the scientific source commit. Only the available-memory field at process start can differ in hardware-bearing JSON files. The seal commit records the receipt itself.

## Reproduce acquisition

The original inputs live in data/phase5. The content-card and three writer transcripts include raw answers, retries and repairs. The 160 assigned evaluation families are fixed. Keep the committed freeze and opening receipts when replaying the released inputs. Existing family files are validated and skipped. For a fresh prospective study use new split identities and a new registration, rather than overwriting historical receipts.

Ordered development stages through scripts/phase5.py are material cards, the three material writers, translate, the three editorial passes, and material assemble. The blinded review stages are review qwen, review phi and review adjudicate. The core acquisition accepts model, split and lane, for example `acquire qwen development core`. Produce the two neutral root rankings with battery qwen and battery phi, then battery merge. Acquire both development pool lanes, run battery select, and validate the selected pool. Run features, theory, pilot_extra, precision for P000 on both primary models, calibration, properties, access development for each primary, and preflight. The optional 8B feasibility pilots and first-stage failures are archived separately. See the scripts and frozen registry for exact revisions, seeds, stages and family subsets.

WordNet 3.0 is distributed in the NLTK data wordnet.zip archive. The properties stage expects SHA-256 cbda5ea6eef7f36a97a43d4a75f85e07fccbb4f23657d27b4ccbc93e2646ab59 in .local/phase5/wordnet.zip. The corpus-frequency proxy uses the four Project Gutenberg files and hashes identified in configs/phase4.json. The MiniLM encoder revision is c9745ed1d9f207416be6d2e6f8de32d1f16199bf. The compact text features, calibration weights and counts are released. [WordNet distribution](https://github.com/nltk/nltk_data/blob/gh-pages/packages/corpora/wordnet.zip) · [MiniLM model](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2)

After the gate opens, core, pool and dense evaluation lanes use their registered family allocations. Access checks and precision P016 are secondary audits. Run inference, secondary, diagnostics, controls, audit, coverage, networks, figures, plates and reporting after acquisition. The coverage stage requires the primary decisions and the completed intervention and expanded measurements. Run scripts/phase5_gephi.py and make -C report/phase5 to build both internal PDFs. Run scripts/phase5_pdf_audit.py with the project interpreter to check embedded fonts, bounds, reported counts and bibliography links and to render full-page inspection images. The complete stage ordering and details of any repairs are in the research log. The independent GPU regression test runs directly with the pinned interpreter under the shared lock.
