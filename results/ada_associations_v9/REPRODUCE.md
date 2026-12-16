# Reproduce Phase 9

Start with the released main branch and its pinned local GPU environment. Keep at least 4 GB free in addition to the model cache. The numerical runners take the repository-wide physical Ada lock and check PCI 00000000:2F:00.0 and the hashed device identity. The retained source, natural answers and native event arrays support an offline rebuild. Original text authoring and the full inference acquisition are separate, more expensive operations.

## Verify and reconstruct the release

```bash
python3 scripts/phase9_seal.py verify
.venv/bin/python -m unittest discover -s tests -p test_phase9_release.py -v
python3 scripts/phase9_reconstruct.py
```

The release verifier checks every frozen input and the complete Phase 9 file inventory. In a Git checkout it also compares all eight older manifests directly with their bytes at the Phase 8 release commit.

The reconstruction program creates a fresh archive of the current main commit under the ignored local cache. It verifies the eight older manifests, the registration commit and all frozen inputs. It discards the new derived measurements, layouts, TeX sources, figures and PDFs inside this archive. It rebuilds the roster and matched stimuli from retained author transcripts, refits historical modes, observers and the independent lexical encoder, compares the historical fits, and restores the exact registered operands for scoring. It then rescans the raw records for each cohort, rebuilds all decision and diagnostic tables, reimports the signed GEXF exports through Gephi Toolkit and renders every report page and figure. The final check compares the products with the original archive. Rerunning a sealed release writes its new comparison receipt only to the ignored local rebuild directory.

The optional `python3 scripts/phase9_reconstruct.py --registration-only` selects the original opening commit itself and rebuilds its zero-candidate state. It checks the historical score tables, both independent decisions, the calibration and matching records, fitted observers, figures and full operand list. The retained `registration_reconstruction.json` records that check separately from the final full rebuild.

Required local dependencies are the project Python environment, the pinned Qwen/Phi tokenizers, the pinned sentence-transformers MiniLM snapshot and WordNet archive described in the preceding releases, the Gephi Toolkit 0.10.1 JAR, Java, Inkscape, LaTeX and Poppler. The Gephi wrapper checks its JAR digest. No subject-model generation is needed to recompute the scored results from retained measurements.

## Scientific entry points

The numerical entry point is `.venv/bin/python scripts/phase9.py MODULE [ARGUMENT]`. The device lock is acquired before importing the numerical module. The generation modules `material` and `matching` retain both authors’ output and both automated reviews. The `planning` module replays the Phase 8 substitution table exactly and estimates power. The `predictors` and `modes fit` modules train exclusively on earlier material. The `observation`, `templates` and `audit` modules accept phase 7, 8 or 9 and implement the primary and secondary tests. The `controls`, `identification`, `networks`, `interpret` and `modes` modules evaluate their separately defined estimands. `extensions` evaluates the intervention and vocabulary panels. `inventory` checks all natural facts and probability conservation.

The registered opening requires a clean published main and zero candidate observations. Its immutable receipt is retained. Use the existing release to reproduce the analyses. A newly proposed experiment requires its own registration and fresh sample. The original fixed acquisition schedule is recorded in `scripts/phase9_lanes.py`. Its native model pass uses four case/space forms, a native termination token, four ordered history cells per family and the supplementary complement.

The local subjects are Qwen2.5-7B-Instruct and Phi-4-mini-instruct. The original registration prints an incorrect Phi model name alongside the correct revision identifier. The dated correction supplies both publisher records. To repeat the independent offline comparison of the two installed snapshots, run `python3 scripts/phase9_checkpoint_identity.py`. [Checkpoint correction](../../plan/Phase_9_Checkpoint_Corrigendum.md) · [File digest receipt](checkpoint_identity.json)

The data dictionary explains array order, matching units and measurement units. All analytic figure data come from the GPU summaries. CPU software supplies page layout, drawing and independent file verification.
