# Rebuild the Phase 2 study

Run from the repository root on main. The Phase 1 release and its relative paths are inputs. The local environment uses the packages in `requirements.lock`, the pinned project-local model directories, Python 3, Java 21 and TeX Live. All study code isolates the physical 32 GB RTX 5000 Ada before importing Torch. Model weights, executable dependencies and unbundled restart points are excluded from the release.

## Reproduce acquisition

1. Verify the archive with `sha256sum --quiet -c results/ada_associations_v1/checksums.sha256`. Run `.venv/bin/python scripts/phase2.py archive`.
2. Generate the outcome-independent registry with `env PYTHONPATH=src:.local/python .venv/bin/python -m phase2.materials`. Run `scripts/phase2.py pilot MODEL` and `scripts/phase2.py pilot MODEL recover` with the project Python for each of `qwen` and `phi`. The initial three-candidate calibration remains separate. The original run also retained an initial development pass under anchors 0 and 1.
3. Execute `review qwen`, `review phi`, `review adjudicate`, `develop qwen`, `develop phi`, `check qwen`, `check phi`, `pilot qwen analogy`, `pilot phi analogy` and `temporal develop` through the same launcher. Atomic per-history and per-checkpoint artifacts support restart.
4. Rebuild the development-only freeze with `analysis freeze` in a copy containing development outcomes alone. The archived protocol and `freeze.json` fix the choices for reproduction. The original evaluation followed the main-branch protocol commit and remote readback.
5. Run `evaluate qwen`, `evaluate phi`, `evaluate qwen analogy`, `evaluate phi analogy`, `controls qwen` and `temporal evaluate`. The original acquisition preserves all 32 evaluation families and failures. For the fixed independent KV sensitivity, run `scripts/phase2_cache_audit.py qwen` and `scripts/phase2_cache_audit.py phi` with the project Python. For the D00 full-precision arithmetic follow-up, run `.venv/bin/python scripts/phase2_precision.py phi` and `env PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True .venv/bin/python scripts/phase2_precision.py qwen`. Qwen loads the FP32 shards directly after verifying the original checkpoint. These are descriptive sensitivity checks. Keep the registered panel fixed inside a partial acquisition.

## Rebuild from released measurements

```bash
.venv/bin/python scripts/phase2.py analysis
.venv/bin/python scripts/phase2.py check
.venv/bin/python scripts/phase2_primary_replay.py --compare
.venv/bin/python scripts/phase2.py atlas
.venv/bin/python scripts/phase2_supplement.py
.venv/bin/python scripts/phase2_cache_audit.py summarize
.venv/bin/python scripts/phase2_gephi.py
.venv/bin/python scripts/phase2_report.py
make -C report/phase2 all
.venv/bin/python scripts/phase2_pdf_audit.py
sha256sum --quiet -c results/ada_associations_v1/checksums.sha256
```

The numerical analysis and atlas graph reductions require the isolated GPU, including an offline rebuild. These commands do not load model weights. Native Gephi previews use the saved coordinates. The reference dense comparisons can be reproduced independently with `archive`. Regenerate the C03 interchange package with `atlas legacy`.

## Native Gephi

The release used Gephi Toolkit 0.10.1. Retrieve `org.gephi:gephi-toolkit:0.10.1:all` from Maven Central and place its jar in `.local/phase2/gephi-toolkit-0.10.1-all.jar`. Its SHA-256 is `3e4f5fd6c7d1d75c1e0bfbeae42cc58a1d22ae7c5d793a498e6c5842f22bf027`. The Toolkit imports the native GEXF columns even when their internal IDs are numeric. The audit resolves named attributes by title.

```bash
.venv/bin/python scripts/phase2_gephi.py --preview-only
```

All concept labels and four unrounded pass weights are available in the interchange files. Matplotlib/NetworkX produce the fixed-scale comparison plates and ForceAtlas2 positions. Gephi independently opens all selected exports and produces the native C03 preview. Inkscape prints the native SVG to vector PDF with a five-millimeter margin and a fixed creation date. The GEXF metadata record the protocol date on every rebuild.

For a full independent build, run `.venv/bin/python scripts/phase2_rebuild.py` from a committed release on main. It extracts a new Git archive into the ignored project cache, omits the derived targets, runs the device checks, rebuilds the numbers, all vector figures and both reports, and compares SHA-256 digests. `rebuild_receipt.json` records the tested revision.
