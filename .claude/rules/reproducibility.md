# Reproducibility
Use package functions and config parameters. Record commands, dependencies, seed (if stochastic), commit, metrics and pass/fail. Do not invent dvc.lock or test evidence. Update shared memory.
Long runs use genlc.resources.ResourceGuard and FingerprintedCheckpoint; report guard stops as RESOURCE_LIMITED and resume without raising budgets. New DVC stages declare the genlc import closure (genlc.dvc_deps); locks only from dvc repro. Freeze confirmation preregistrations (hash of prereg + module) before the first standard run.
