# Reproducibility policy
Run Python 3.11 or 3.12 and install package extras. Capture python -VV and python -m pip freeze in an experiment log for published runs. Record git rev-parse HEAD and dirty state.
After Git init, run dvc init then dvc repro. Commit generated dvc.lock, params.yaml, dvc.yaml and DVC metadata. DVC creates output-specific ignore rules. The two stages intentionally do not depend on each other; G03 will introduce a physical link.
Git tracks code/config/small metrics; DVC caches large artifacts. Add a remote after obtaining access; use local config or environment variables for credentials. Never embed a token. For source datasets, record provenance/licence and use dvc add <path> only where appropriate.
