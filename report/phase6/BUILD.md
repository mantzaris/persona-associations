# Building the Phase 6 reports and atlas

From the repository root, run the following on the registered external RTX 5000 Ada Generation with the project Python environment, Gephi Toolkit 0.10.1, a JDK, Inkscape, latexmk, Poppler, newtx and Source Sans installed.

~~~sh
python3 scripts/phase5_seal.py verify
python3 scripts/phase6_reconstruct.py
python3 scripts/phase6_seal.py verify
~~~

The reconstruction script works in a new archive beneath the ignored local cache, uses the same physical lock as acquisition and disables network model access. The current main branch must descend from the registration commit named in the release. Its temporary checkout has the published compact observations but no subject weights. The receipt records the source commit, derived targets and checks on every report and atlas page. Editing the documents alone requires only the released plots, tables and TeX.

~~~sh
make -C report/phase6
.venv/bin/python scripts/phase6_pdf_audit.py
~~~

To exercise all stored cue partitions and fitted candidates against poisoned target rows using the retained development measurements, run the following from the original checkout.

~~~sh
.venv/bin/python scripts/phase6.py integrity target-masks
~~~

The report and atlas sources include generated numerical tables and case text from the scientific summaries. The selected graph vertices can have different community IDs in each architecture. Cross-history display coordinates and display-only colors stay fixed across both. Native Gephi imports verify the absolute and signed scientific values before making any print-specific stroke transformation.

## Repeating neural acquisition

The local checkpoint structure and immutable revisions used by the subjects appear in configs/phase4.json. Existing model preparation commands and the project package lock are described in the root README and the Phase 4 and Phase 5 build guides. Phase 6 adds no remote inference service. The two source writers use the already pinned NeMo and Qwen2.5-1.5B checkpoints, the two independent rewriters use the Qwen2.5-7B and Phi-4-mini checkpoints, and the outcome-blind judges use the local Qwen3-8B and Phi checkpoints. The sentence encoder is sentence-transformers/all-MiniLM-L6-v2 at c9745ed1d9f207416be6d2e6f8de32d1f16199bf. It is loaded from its local Hub snapshot. The four book texts reuse the Phase 4 Project Gutenberg inputs and source hashes. The compact frequency table suffices for analysis. The expected Gephi Toolkit SHA-256 is 3e4f5fd6c7d1d75c1e0bfbeae42cc58a1d22ae7c5d793a498e6c5842f22bf027.

A neural replay should use a separate filesystem copy with the registered operands intact and fresh local working files. The historical opening receipt documents the original prospective experiment. Repeating an individual cell is a replication of that measurement. The subject runner validates the model file revisions, UUID fingerprint, PCI identity, FP32 parameter placement, TF32 settings and native probe offsets. The compact data retain model time and temperature from the original run. A different execution can give different time, memory and floating-point traces.

~~~sh
.venv/bin/python scripts/phase6.py assay qwen core evaluation N032
.venv/bin/python scripts/phase6.py assay phi core evaluation N032
~~~

The runner resumes an already complete family without changing it. To repeat a cell, start with its released family bundle absent only in the fresh replay copy. Original history digests and word menus must match. Schedules and splits are defined in the preregistered protocol. For a new prospective study, generate fresh materials and publish a separate prospective registration.

The report bibliography combines the frozen literature-review records with publisher titles, venues, pagination, and online-first dates in data/phase6/publication_details.json. The original study links remain attached to the paper titles. The PDF audit checks these links, the destinations of the report guide and atlas index, each printed preregistered decision, the plotted locations of the principal estimates and intervals, and the illustrated edge forecasts. It also reads the actual SVG arrows in all twelve case diagrams and checks their measured endpoints, direction, color, dash pattern and probability-change widths for each wording.
