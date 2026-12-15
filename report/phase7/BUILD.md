# Reproducing Phase 7

The registration commit is `f0858875dbc1f3c77c23c5035ba02ada7f334fcc`. The opening receipt records that local and live GitHub main agreed before any of the 260 evaluation observations. The original Phase 6 release is `6f029aef1f09dab979e923550ee4b50269b3d81b`. The project uses one local NVIDIA RTX 5000 Ada Generation at PCI `00000000:2f:00.0`, fingerprint `02fceae24e39`, with the project-wide OS lock. Scientific code runs through `scripts/phase7.py` in the pinned project Python environment. Primary weights and compute use FP32 with TF32 disabled.

## Inputs

Clone the repository and use its existing environment setup from the root README and Phase 6 build guide. System rendering requires Poppler, TeX Live with latexmk and the packages imported in style.tex, Inkscape and Java. Python uses the project versions of PyTorch, NumPy, Matplotlib and Pillow. The study was executed with PyTorch 2.8.0+cu128. Subject or writer weights are required only to repeat neural measurements. For compact-data reconstruction the retained neural inputs include the source and rewrite records, reviewer votes, encoder-based proximity observations, and measured probabilities.

Cache the three licensed primary-source human comparison inputs at the versions pinned in `data/phase7/external_sources.json`. The script verifies file bytes. The original EAT resource and its JSON port are attributed to Kiss, Armstrong, Milroy and Piper and to Darius Kazemi, with public-sector information under the Open Government Licence. SWOW-EN18 aggregate statistics are attributed to De Deyne and colleagues and remain under CC BY-NC-ND 3.0. Phase 7 publishes only study-level SWOW comparisons. External source files remain in the ignored cache.

~~~sh
python3 scripts/phase7_external.py --fetch
python3 scripts/phase7_external.py
~~~

The WordNet 3.0 corpus zip used by the earlier phases belongs at `.local/phase5/wordnet.zip`. Its SHA-256 is `cbda5ea6eef7f36a97a43d4a75f85e07fccbb4f23657d27b4ccbc93e2646ab59`. The bundled Princeton license is in `data/phase7/WordNet-LICENSE.txt`. The NLTK data distribution hosts the corpus zip. The headless native Gephi Toolkit 0.10.1 all-in-one JAR belongs at `.local/phase2/gephi-toolkit-0.10.1-all.jar`, SHA-256 `3e4f5fd6c7d1d75c1e0bfbeae42cc58a1d22ae7c5d793a498e6c5842f22bf027`. Acquisition and verification of these same resources are also documented in the earlier build guides. [WordNet distribution](https://raw.githubusercontent.com/nltk/nltk_data/gh-pages/packages/corpora/wordnet.zip) · [Gephi Toolkit release](https://github.com/gephi/gephi-toolkit/releases/tag/v0.10.1)

## Complete compact-data rebuild

Run from the release repository on main with enough working space for one clean archive and rendered proofs. The following operations verify all prior releases, extract a new archive below the ignored cache, remove its derived products, reproduce from compact scientific inputs under the external-GPU lock, and compare each derived file, PDF and rendered page to that archive. Neural model weights are never loaded by the reconstruction. Writing a first-release receipt is a separate explicit option used during release preparation.

~~~sh
python3 scripts/phase7_seal.py verify
.venv/bin/python -m unittest discover -s tests -p 'test_*.py'
python3 scripts/phase7_reconstruct.py
~~~

The final seal covers the full Phase 7 release. Each prior manifest remains independently valid. The registration hash is checked against its historical Git commit and all registered files in the clean release archive. Finite directed matrices and probabilities use the generated NPZ dictionaries. H2 randomization uses seeded CUDA signs and its maximum-component conjunction. Whole-family uncertainty never counts edges as replicates.

## Selected scientific entry points

~~~sh
.venv/bin/python scripts/phase7.py audit
.venv/bin/python scripts/phase7.py populations
.venv/bin/python scripts/phase7.py observer
.venv/bin/python scripts/phase7.py inference
.venv/bin/python scripts/phase7.py independent
.venv/bin/python scripts/phase7.py mechanisms fresh
.venv/bin/python scripts/phase7.py compression fresh
.venv/bin/python scripts/phase7.py sensitivities fresh
~~~

The reconstruction script lists the complete dependency order, including all numerical tests and archived analyses. To rebuild figures and documents after deriving the numerical outputs, use the following commands. The figure audit independently reads plotted coordinates and printed case probabilities and renders every page and standalone figure for inspection.

~~~sh
.venv/bin/python scripts/phase7.py networks
.venv/bin/python scripts/phase7_plates.py
python3 scripts/phase7_gephi.py
python3 scripts/phase7_atlas.py
make -C report/phase7
.venv/bin/python scripts/phase7_pdf_audit.py
~~~

For independent visual inspection in Gephi, import a decompressed GEXF as a directed graph with self-loops. Disable automatic coordinate rescaling to read the supplied visual positions in their original units. The native audit compares every imported concept label, numeric node attribute, visual position, role color, directed edge and signed scientific weight against the file. The vector audit also checks every plotted node center and fill, every directed stroke width, the sign colors of all signed strokes and a common frame across matched panels.

## Repeating subject acquisition

The local subject revisions, exact factual questions, model-native templates and device guard are inherited from the Phase 4 and Phase 6 records. Study materials use NeMo and Qwen2.5-1.5B for source observations, independent Qwen2.5-7B and Phi-4-mini versions of every dialogue, Qwen3 and Phi for outcome-blind review, and all-MiniLM-L6-v2 at revision `c9745ed1d9f207416be6d2e6f8de32d1f16199bf` for independent semantic coordinates. Work from a separate study copy for a replication. The original released measurement of each family can be audited by its signature, matched token and exchange digests, and native complete-event direct checks. The normal runner resumes completed families and stores elapsed time and temperature from the original hardware run.

~~~sh
python3 scripts/phase7_lanes.py pilot
python3 scripts/phase7_lanes.py evaluation
~~~

The original opening receipt remains the historical record of the first acquisition. Repeating the same dialogue with the same weights tests numerical reproducibility. A new confirmatory replication requires an independently generated topic roster and separate pre-observation registration.
