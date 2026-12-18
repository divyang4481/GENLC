# GENLC agent contract
Read memory/STATE.md, memory/DECISIONS.md, memory/EXPERIMENTS.md and research/ROADMAP.md at the start of each task. Read the relevant experiment specification before coding.
- Scope: nonradioactive, effective electron-spin/nuclear-spin/phonon models; no internal nuclear excitation or binding-energy engineering.
- Clearly distinguish hypotheses, model assumptions, synthetic results and external measurements. Never fabricate citations, metrics, test runs or claims of novelty.
- Treat source, configs, test cases and tracked evidence as canonical. Notebooks import src/genlc; avoid duplicated algorithms and hidden notebook state.
- Plan baselines, units, hypotheses, falsification criteria and fixed seeds before executing. Compare matched sizes and coupling assumptions. Report null/negative results.
- Default CPU; use the RTX 4050 6GB only if needed; no paid compute or remote upload without user approval.
- Run python -m unittest discover -s tests -v; reproduce via python -m genlc.run --params params.yaml --stage all or dvc repro after initialization.
- Never commit credentials, raw proprietary data, large generated artifacts or local chat logs. Configure DVC remotes separately. Do not push/merge without approval.
- For each task, update memory/STATE.md, append evidence or failed runs to memory/EXPERIMENTS.md, record material decisions in memory/DECISIONS.md. Keep memory compact and evidence-linked.
