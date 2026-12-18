# Evidence ledger
Record date, experiment ID, commit (or uncommitted snapshot), config, command, environment, output paths, metrics, status and caveats. Do not overwrite failed runs. No material results are claimed.

## Starter validation — 2026-12-18
- Snapshot: pre-Git starter archive; no commit hash yet.
- Runtime: Python 3.12.16, numpy 2.3.5, PyYAML 6.0.3, CPU.
- Commands: PYTHONPATH=src python -m unittest discover -s tests -v; PYTHONPATH=src python -m genlc.run --stage all.
- Outcome: 7/7 unit tests passed; both stages produced JSON. Both notebook code cells executed with matplotlib Agg in a standalone Python process (not a Jupyter kernel).
- G01: line/ring/square spectral gaps 0.03842944 / 0.15224093 / 0.58578644, equal 16 nodes but different degrees.
- G02: max P3 = 0.71698839 for full synthetic model, 0 for uncoupled/pair-only arms. Eigen residual 3.94e-16. Not an entanglement witness.
- Metrics: reports/geometry.json and reports/hybrid.json. Cached artifacts can be regenerated.
- DVC YAML parsed but DVC CLI and CI were not executed in this environment; remote unconfigured. No experimental material validation.

## G03 geometry-dependent coupling — 2026-12-18
- Snapshot: pre-Git workspace (no `.git` repository initialized).
- Runtime: Python 3.14.2, numpy 2.4.6, PyYAML 6.0.3, CPU (`seed: 42`).
- Commands: `$env:PYTHONPATH='src'; python -m unittest discover -s tests -v`; `$env:PYTHONPATH='src'; python -m genlc.run --params params.yaml --stage all`.
- Outcome: 13/13 unit tests passed (`1.085s`); all stages (`geometry`, `hybrid`, `coupling`) produced JSON outputs; `dvc.yaml` parsed cleanly (DVC CLI not run).
- Invariants: max Hermiticity error `0.0`, residual `1.99e-14`, orthogonality error `8.01e-15`, `c_hat` norm error `2.22e-16`, strain zero-mode coupling `0.0`.
- Mapping validity: `kappa_0 = 0.0` recovers G02 (`max_p3 = 0.730699` at `omega_pin = 1.05`, `0.716988` at `1.10`, `diff < 1e-15`); at `kappa_0 = 0.08` (`sigma_over_ge = 0.182`), `bright_eig_max_diff = 0.00861 < 0.01`; at `kappa_0 = 1.20` (`sigma_over_ge = 2.25`), mapping breaks down (`bright_eig_max_diff = 0.884`). Dispersive `omega_pin = 6.0` SW check agrees with exact 2-state projection within `7.92%` (`-0.009653` vs `-0.010483`).
- Matched-control result (null): Unmatched Arm U `max_p3_full` varies `0.7141` (`line`/`ring`) to `0.7905` (`square`/`torus`/`random_4reg`); under matched C2+C3 (`omega_p_eff = 1.10`, `G_e = 0.40`, `G_n = 0.12`), relative spread across all 5 geometries drops to `0.23%` (`displacement`) and `0.10%` (`strain`), and `torus` vs `random_4reg` differs by `2.25e-5` (`displacement`), `6.38e-4` (`strain`), `1.86e-6` (`N=36`), and `5.48e-8` in dispersive SW (`omega_pin = 6.0`).
- Metrics & artifacts: `reports/coupling.json` and `artifacts/coupling/effective_models.json` (plus updated `reports/geometry.json` and `reports/hybrid.json`).
- Caveats: Single-excitation lossless synthetic model; `P3` measures modal participation, not entanglement; no experimental material validation. Status: passed (null geometry result beyond effective parameters).

## G04 many-body spin/phonon model — 2026-12-18
- Snapshot: pre-Git workspace; updated `pyproject.toml` and added `requirements.txt` for conda `ml` simulation/plotting stack.
- Runtime: Python 3.14.2, numpy 2.4.6, scipy 1.17.1, qutip 5.3.0, matplotlib 3.10.9, sympy 1.14.0, PyYAML 6.0.3, CPU (`seed: 42`).
- Commands: `$env:PYTHONPATH='src'; python -m unittest discover -s tests -v`; `$env:PYTHONPATH='src'; python -m genlc.run --params params.yaml --stage all`.
- Outcome: 18/18 unit tests passed (`5.192s`, including QuTiP cross-check and G03 1-excitation recovery); all 4 stages ran cleanly; `dvc.yaml` valid YAML.
- Invariants & ablations: max Hermiticity error `0.0`, residual `1.33e-13`, trace error `3.33e-15`; `ep_only` `c_gs = 0.0`, `en_only` `s_en_gs = 0.0`.
- Convergence: Co-located ($d=0$) converges (`N_ph_max = 4->5`: `|dE_gs| = 7.06e-7`, `|dC_gs| = 5.46e-8`, `|dC_quench_max| = 0.00757`; `M = 3->4`: `|dE_gs| = 1.88e-11`). Separated (`torus`, $d=1$) ground state converges (`M = 4->5`: `|dE_gs| = 4.62e-6`, `|dS_en_gs| = 4.18e-5`), but separated `c_quench_max` fails convergence (`0.0736 -> 0.1873 -> 1.74e-16`).
- Physics result (null beyond matched parameters/boundary): Co-located `colocated_rabi` collapses across all 5 geometries (`c_gs` spread `2.82e-5`, `c_quench_max` spread `0.154%`, `s_en_gs` spread `0.091%`). Separated $d=1,2$ yields `c_gs = 0.0`, `torus` vs `random_4reg` `s_en_gs` diff `0.131%` ($d=1$) and `0.015%` ($d=2$); `5.84%` overall $d=2$ spread comes from `square` boundary site `site 2`.
- Metrics & artifacts: `reports/manybody.json` and `artifacts/manybody/manybody_results.json`. Status: passed (with unconverged separated long-time quench documented honestly).

## Conda `ml` environment verification — 2026-12-18
- Runtime: Conda env `ml` (`C:\Users\dpanc\miniconda3\envs\ml`), numpy 2.3.5, scipy 1.17.1, qutip 5.3.0, sympy 1.13.1, networkx 3.6.1, numba 0.63.1, pandas 2.3.3, matplotlib 3.10.8, seaborn 0.13.2, plotly 6.5.0, pytest 8.4.2.
- Commands: `pip install -r requirements.txt`; `pip install -e . --no-build-isolation`; `python -m unittest discover -s tests -v`; `python -m genlc.run --params params.yaml --stage all`; `python -m genlc.run --params params.yaml --stage manybody`.
- Outcome: 18/18 unit tests passed (`6.371s`); `all` and `manybody` stages exited `0`. Updated `README.md`.

## P0 Antigravity integration & G05 disorder and decoherence — 2026-12-18
- Commit base: `fb07475` (local uncommitted changes on `main`; no remote push/PR).
- Runtime: Python 3.14.2, numpy 2.4.6, scipy 1.17.1, qutip 5.3.0, PyYAML 6.0.3, CPU (`seed: 42`).
- Commands: `python scripts/sync_agent_skills.py --check`; `$env:PYTHONPATH='src'; python -m unittest discover -s tests -v`; `$env:PYTHONPATH='src'; python -m genlc.run --params params.yaml --stage open`; `$env:PYTHONPATH='src'; python -m genlc.run --params params.yaml --stage all`.
- Outcome: `sync_agent_skills.py --check` passed; 25/25 unit tests passed (`3.060s`); `open` stage (`44.17s`) and full 5-stage `all` run (`51s` elapsed) exited `0`.
- Invariants & ablations: `max_trace_error = 1.35e-14`, `max_hermiticity_error = 1.81e-13`, `min_density_eigenvalue = -1.36e-13`; `closed_unitary` gives `purity_final = 1.000000`; `uncoupled_decay` matches analytic exponential rates to `< 1e-6`.
- Physics result: Multi-mode full-$N$ open dynamics suppress Rabi backflow (`0.941–1.646` vs `2.387` for $M=1$ Markovian 3-mode) and reduce spin survival (`tau_e = 5.92–7.53` vs `11.10`), and $M=2$ many-body Lindblad halves Bell concurrence (`0.074–0.090` vs `0.154` for $M=1$). Across 20-seed disorder ensembles (`delta_w = 0.40`, `kappa_ref = 0.35`) and clean matched controls, `torus` vs `random_4reg` remains consistent within `< 5%` / overlapping 95% CIs (`tau_e`: `7.419` vs `7.530` clean, `7.34 ± 0.16` vs `7.57 ± 0.23` disordered; `bell_c_mean`: `0.0901` vs `0.0860`); narrow-band `line` vs `torus` (`kappa_narrow = 0.08, delta_w = 0.40`) also overlaps (`tau_e`: `10.36 ± 0.20` vs `10.56 ± 0.20`; `bright_ipr`: `0.467 ± 0.073` vs `0.486 ± 0.085`). Thermal occupation (`n_th = 0.5`) lowers `bell_c_mean` (`0.090 -> 0.057` on torus).
- Convergence & caveats: Many-body Bell concurrence converges (`m2_nph2 -> m2_nph3`: `0.0735 -> 0.0752`), whereas doubly-excited quench `quench_c_max` is unconverged at `N_ph_max = 3` (`0.184 -> 0.319`). Synthetic dimensionless units; no experimental material validation.
- Metrics & artifacts: `reports/open.json` and `artifacts/open/open_results.json` (plus refreshed G01–G04 reports/artifacts). Status: passed.
