# Reproducing the Phase 4 release

Work from main in the existing repository. The authoritative cohort, registration, compiled PDFs, figures and compact inputs are tracked. All scientific numerical stages use the single externally attached NVIDIA RTX 5000 Ada Generation at PCI 00000000:2f:00.0. The previous report documents the physical Thunderbolt enumeration. Every stage checks model/device identity and disables TF32. This 32 GB configuration uses FP32 for Qwen2.5-7B and Phi-4-mini and BF16 for Mistral NeMo 12B. The toolkit, plotting and text tools run locally.

## Regenerate statistics, figures and reports

Use the project virtual environment, the host TeX Live installation (including latexmk, newtx, Source Sans Pro), Poppler, Java and Inkscape. The native Gephi jar from Phase 2 is Gephi Toolkit 0.10.1, SHA-256 `3e4f5fd6c7d1d75c1e0bfbeae42cc58a1d22ae7c5d793a498e6c5842f22bf027`. Use the original venv and pinned repository-local Python dependencies. The clean-archive verifier can reuse the jar and runtime without copying any model weights. Run from the checkout root.

~~~sh
.venv/bin/python scripts/phase4_rebuild.py
~~~

The numerical and document steps can also be run individually.

~~~sh
.venv/bin/python scripts/phase4.py analysis
.venv/bin/python scripts/phase4_contracts.py evaluation
.venv/bin/python scripts/phase4.py audit
.venv/bin/python scripts/phase4.py atlas
.venv/bin/python scripts/phase4_gephi.py
.venv/bin/python scripts/phase4_report.py
make -C report/phase4
.venv/bin/python scripts/phase4_pdf_audit.py
~~~

## Reacquire from the registered material

The original local model folders are `.local/models/7B`, `.local/models/phi-review` and `.local/models/nemo`. The source is each publisher's Hugging Face repository at the exact revision in `configs/phase4.json`. Keep the Hub local-directory metadata to validate the revision. The pinned MiniLM sentence encoder uses revision c9745ed1d9f207416be6d2e6f8de32d1f16199bf. The Phase 3 build guide identifies the matching software environment. [Qwen checkpoint](https://huggingface.co/Qwen/Qwen2.5-7B-Instruct/tree/a09a35458c702b33eeacc393d103063234e8bc28) · [Phi checkpoint](https://huggingface.co/microsoft/Phi-4-mini-instruct/tree/cfbefacb99257ffa30c83adab238a50856ac3083) · [NeMo checkpoint](https://huggingface.co/mistralai/Mistral-Nemo-Instruct-2407/tree/04d8a90549d23fc6bd7f642064003592df51e9b3)

Use an isolated copy of main if repeating inference. Retain the original immutable freeze/open records and scientific inputs for replay. Remove existing copies of only the intended replay outputs in that separate checkout, since the acquisition stages resume existing work. Model weights, full public-domain books, activation caches and restart points remain outside Git. For the original four public-domain texts, IDs 11, 55, 74 and 35 have canonical UTF-8 downloads at `https://www.gutenberg.org/cache/epub/ID/pgID.txt`; hashes of the exact source copies are in the released configuration. Complete dialogue and attribution needed to run the study are already committed.

The two writer commands are `scripts/phase4.py author qwen` and `author phi`, followed by `materials`. The panel commands are `panel qwen`, `panel phi` and `panel combine`. The original calibration used `scripts/phase4_batch.py development` and `precision`, `scripts/phase4.py features`, `theory`, each primary `mechanism validate MODEL`, `scripts/phase4_material_check.py`, `scripts/phase4_contracts.py development` and `scripts/phase4.py calibrate`. Independent registration on main preceded all evaluation. Frozen fit arrays and decision rules can be reused directly.

The held-out batch is `scripts/phase4_batch.py evaluation`. Individual commands accept `acquire MODEL evaluation Fxx` to resume a particular family. Run `analysis` before gated `mechanism evaluate MODEL`. For each model run `auxiliary sampling MODEL`, `wide MODEL square`, `wide MODEL coverage` and `wide MODEL cases`. Each is invoked through `.venv/bin/python scripts/phase4.py`. The original `wide nemo coverage` stops at its probability-conservation assertion for F11. To reproduce the corrected supplementary audit, run `.venv/bin/python scripts/phase4_dictionary.py MODEL` separately for `nemo`, `qwen` and `phi`. This replays the failed batches for inspection, retains the original FP32 comparisons, and applies the registered rankings and stops using a common conditional distribution at every distinct native token prefix. Each run resumes at the last complete context. After the primary results and independent verification exist, `.venv/bin/python scripts/phase4_followup.py` orchestrates the complete corrected supplementary workflow, including the NeMo forensic comparisons. Timings and GPU allocator values vary between acquisitions; the clean verifier instead compares derived scientific and publication artifacts from the released compact observations.
