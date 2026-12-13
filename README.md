# Persona Associations

Measure how prior conversation changes concept relationships after the same model gives exactly the same factual answer. The local unquantized models are Qwen2.5-7B-Instruct and Qwen2.5-1.5B-Instruct. See the scientific and implementation documents in `plan/` and the dated decisions in `RESEARCH_LOG.md`.

## Local reproduction

Use Python 3.10 with the CUDA wheel versions in `requirements.txt`, the NVIDIA driver, a local RTX 5000 Ada with 32 GB, and TeX Live with latexmk. Set up an environment, then run from this checkout. The model preparation script downloads the frozen revisions from the official Qwen repositories to `.local/models/`. Allow about 19 GB for weights plus local reduced measurements. Its Hub metadata is used to check revision identity. The worker resolves the external GPU by UUID and rejects a missing or ambiguous device.

```sh
python scripts/prepare.py models
python scripts/study.py preflight
python scripts/study.py validate-inputs --model 1.5B
python scripts/study.py test --model 1.5B
python scripts/study.py test --model 7B
python scripts/study.py theory
python scripts/study.py pilot --model 1.5B
python scripts/study.py pilot --model 7B
python scripts/study.py develop --model 7B
python scripts/study.py freeze
python scripts/study.py evaluate --model 7B
python scripts/study.py replicate --model 1.5B
python scripts/study.py second --model 7B
python scripts/study.py controls --model 7B
python scripts/study.py dynamics --model 7B
python scripts/study.py analyze
python scripts/study.py intervene
python scripts/study.py plot
python scripts/study.py report
python scripts/study.py verify-release
```

Use `--dry-run` for unit IDs and `--out` to redirect compact outputs. Reruns verify the SHA-256 of each completed local unit. They recompute only damaged or missing exact matches. Model tensors, intermediate activations and raw responses remain in the ignored local directory. Source data for the vector figures are tracked. The host-only plotting and report stages can run offline. The user protocol and all repository publication use the single `main` branch.

## Automated review

The project uses local model agents for ratings, adjudication and a parser audit. See the dated plan amendment. No human recruitment or rating is part of the study. The separate reserve bank remains unused by the outcome models.
