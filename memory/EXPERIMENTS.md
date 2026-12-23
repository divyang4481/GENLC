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

## G05B convergence, solver, statistical, thermodynamic & spectral validation — 2026-12-18
- Branch & base commit: `g05b-validation` (`f5767c6d8513e81b182e1dae006321574e346222`, with tracked DVC artifacts moved from Git to `.gitignore` / `dvc.lock`).
- Runtime: Conda `ml` Python 3.11.14, numpy 2.3.5, scipy 1.17.1, qutip 5.3.0, matplotlib 3.10.8, pandas 2.3.3, psutil 7.2.2, dvc 3.67.1, 16-core CPU (`active_profile: standard`, `seed: 42`).
- Commands: `python scripts/sync_agent_skills.py --check`; `python -m unittest discover -s tests -v`; `python -m dvc repro --force`; `python -m nbconvert --to notebook --execute notebooks/01..06.ipynb`.
- Outcome: `sync_agent_skills.py --check` passed; 34/34 unit tests passed (`47.438s`); all 6 DVC stages (`geometry`, `hybrid`, `coupling`, `manybody`, `open`, `g05b`) reproduced cleanly (`dvc.lock` generated; `g05b` runtime `243.96s`, peak traced `106.42 MB`, RSS `213.49 MB`); all 6 notebooks executed cleanly on a clean kernel.
- Solver validation (T-G05B-03): PASS across all 7 regimes vs `qutip.mesolve` (`worst_trace_error = 1.34e-15`, `worst_hermiticity_error = 5.52e-11`, `min_eigenvalue = -2.89e-10`, `max_density_diff = 2.97e-8`, `max_observable_diff = 2.99e-8`).
- Convergence (T-G05B-02): G04 co-located (`N_ph=2..6, M=1..4, N_t=61..241`) PASS; G04 separated (`d=1`) GS (`-0.15413`) and short-time (`t<=10`, `c_quench_max=0.0`) PASS across `M=2..7`, while long-time (`t<=30`) remains UNRESOLVED (`0.404 -> 0.010 -> 0.074 -> 0.187 -> 0.0 -> 0.098 -> 0.166`); G05 open Fock (`M=2, N_ph=2..6`) PASS for `N_ph >= 5` (`quench_c_max`: `0.18404 -> 0.31907 -> 0.32567 -> 0.32479 -> 0.32495` at `n_th=0`, `0.16488 -> 0.23328 -> 0.26013 -> 0.26470 -> 0.26625` at `n_th=0.5`); G05 open Krylov (`M=1..3`) excitation population remains UNRESOLVED (`0.474 -> 0.376 -> 0.313`).
- Statistics (T-G05B-04): PASS — 10-graph-seed paired `torus` vs `random_4reg` TOST ($\pm 5\%$ margin): disordered `tau_e` `7.434` vs `7.470` (`+0.49%`, $p_{\text{TOST}} = 1.14\times 10^{-5}$, Hedges' $g = 0.215$, `equivalent_no_difference`), many-body `bell_c_mean` `0.0931` vs `0.0911` (`-2.21%`, $p_{\text{TOST}} = 0.0021$, `statistically_different_but_practically_equivalent`). Disorder (`SD=0.383`), finite size ($N=16..36$ span `0.380`), and `square` site role (`SD=1.446`) dominate clean 4-regular graph-seed variance (`SD=0.032`).
- Thermodynamics (T-G05B-05): PASS — Secular eigenbasis GKSL matches $\rho_{\text{Gibbs}}(T)$ to `2.21e-15`, whereas local uniform-$n_{\text{th}}$ Lindblad at $G_e=0.40$ diverges (`0.113`) and local $\sigma_z$ dephasing adds `+0.0759` spurious heat (`first_law_quadrature_residual = 1.44e-5`). Full $S+B$ BLP witness is `0.0`, distinguishing coherent bath exchange from external memory.
- Spectral benchmark (T-G05B-06): PASS — $(\sigma_{\text{bath}}, J(\omega_e), \Delta\omega)$ explain $R^2 = 0.958$ of `tau_e` (`LOGO-CV R^2 = 0.925`) and $R^2 = 0.917$ of `bell_c_mean` (`LOGO-CV R^2 = 0.893`). Matching $\sigma_{\text{bath}}$ halves cross-geometry spread (`tau_e`: `23.5% -> 12.3%`; `bell_c_mean`: `22.3% -> 10.8%`), with remaining 11–12% tied to 1D vs 2D spectral shape.
- Metrics & artifacts: `reports/g05b_validation.json`, `artifacts/g05b/g05b_results.json`, `dvc.lock`, `research/experiments/G05B.md`, `notebooks/03..06`. Status: passed (with two unresolved Krylov long-time/open-mode gates honestly flagged).

## G05C numerical closure — 2026-12-18
- Branch & base commit: `g05c-numerical-closure` (branched from `main` `6a8eb18`).
- Runtime: Python 3.14.2, numpy 2.4.6, scipy 1.17.1, qutip 5.3.0, pandas, matplotlib, psutil, AuthenticAMD CPU (`active_profile: standard`, `seed: 42`). Note: `dvc` CLI not installed in Python 3.14.2 (`dvc.lock` refresh pending conda `ml`).
- Commands: `python scripts/sync_agent_skills.py --check`; `$env:PYTHONPATH='src'; python -m unittest discover -s tests -v`; `$env:PYTHONPATH='src'; python -m genlc.run --params params.yaml --stage g05c`; `$env:PYTHONPATH='C:\workspace\Physics\GENLC\src'; python -m nbconvert --to notebook --execute notebooks/07_g05c_numerical_closure.ipynb`.
- Outcome: `sync_agent_skills.py --check` passed; `37/37` unit tests passed (`63.58s`); `g05c` standard completed in `55.09s` (peak traced `123.05 MB`, RSS `255.54 MB`); `notebooks/07_g05c_numerical_closure.ipynb` executed cleanly (`17s`).
- T-G05C-01 (Baseline): **PASS** — tracked `reports/g05b_validation.json` verified intact (commit `f5767c6`, Python `3.11.14`, runtime `243.96s`).
- T-G05C-02 (Separated `torus`, `d=1`, `t<=30`): **PASS** — discovered exact symmetry-closed block-Krylov subspace $M^*=8$ (`8` decoupled dark modes, residuals `3.30e-16`/`1.50e-16`). At `N_ph_max=4`, `M=8,9,10` lock identically to `c_quench_max=0.026925`, `e_gs=-0.154132`, `p_e_mean=0.339314`. At exact $M^*=8$, `N_ph_max=3->4->5->6` converges (`c_quench_max: 0.000000->0.026925->0.021526->0.022346`, `bnd_occ_max: 0.08569->0.03224->0.00428->0.00108`). Small full-mode `ring` (`N=4,6`) confirms `N_ph_max=3` under-converges while `4..5` converges.
- T-G05C-03 (Sparse solver): **PASS** — single-pass COO phonon Hamiltonian (`350x` faster build at `M=12`), Rabi $\mathbb{Z}_2$ parity (`[H,P]=0`, `[H,N_exc]=9.88`), RWA $N_{\text{exc}}$ sector (`[H,N_exc]=0`, diff `1.26e-13`), matrix-free `LinearOperator` (`matvec err=8.35e-16`), sparse parity vs dense (`e_gs_err=4.16e-17`, `c_max_err=3.15e-14`), QuTiP `sesolve` (`max_density_diff=1.11e-10`, `max_obs_diff=4.10e-11`, `trace_error=2.89e-15`).
- T-G05C-04 (Open convergence): **UNRESOLVED** — QuTiP checks PASS across `local_uniform`, `local_freq_be`, and 576-op `secular_eigenbasis` (`max_density_diff <= 3.82e-10`, `trace_error <= 2.91e-14`; Gibbs trace distance `2.68e-14` vs `0.0989` vs `0.1253`). At `N_ph_max=3, M=1..4`, `quench_c_max` passes (`0.3396->0.3191->0.3174->0.3174`), while `quench_p_e_mean` (`0.4665->0.3718->0.3089->0.2917`, last diff `0.0173`) and `bell_c_mean` (`0.1474->0.0718->0.0776->0.0673`, last diff `0.0104`) remain unresolved.
- T-G05C-06 (Geometry vs spectral): **PASS (null)** — spectral features alone give `LOGO-CV R^2=0.9707` (`tau_e`) and `0.9667` (`backflow_e`); adding topology (`IPR`, clustering, gap) changes `LOGO-CV R^2` by `-0.0016` and `-0.0011`. Paired TOST ($\pm 5\%$, $n=6$): `honeycomb` vs `random_3reg` (`N=16`): `-0.30%`, $p_{\text{TOST}}=6.90\times 10^{-6}$; `kagome` vs `random_4reg` (`N=12`): `-0.64%`, $p_{\text{TOST}}=1.45\times 10^{-6}$.
- Metrics & artifacts: `reports/g05c_closure.json`, `artifacts/g05c/g05c_results.json`, `research/experiments/G05C.md`, `notebooks/07_g05c_numerical_closure.ipynb`. Status: passed (open $M\le 4$ population/Bell drift honestly marked `UNRESOLVED`).

## G06A diamond NV⁻ physical reference model — 2026-12-18
- Branch & base commit: `g06a-material-calibration` (branched from `g05c-numerical-closure` `c2bd577`).
- Runtime: Python 3.14.2, numpy 2.4.6, scipy 1.17.1, qutip 5.3.0, pandas, matplotlib, psutil, AuthenticAMD CPU (`seed: 42`). Note: `ase`, `phonopy`, `pw.x`, and `dvc` not installed in Python 3.14.2.
- Commands: `python scripts/sync_agent_skills.py --check`; `$env:PYTHONPATH='src'; python -m genlc.run --params params.yaml --stage g06a`; `$env:PYTHONPATH='src'; python -m unittest discover -s tests -v`; `$env:PYTHONPATH='C:\workspace\Physics\GENLC\src'; python -m nbconvert --to notebook --execute notebooks/08_g06a_diamond_nv.ipynb`.
- Gates: `G06A_1` **PASS**, `G06A_2` **PASS**, `G06A_3` **PASS**, `G06A_4` **PASS**, `G06A_5` **PASS**, `G06A_6` **NOT_RUN** (external DFT/Phonopy unavailable).
- Key checks: `D_gs = 2.87054 GHz` vs `2.870(1) GHz`; `14N` upper spacing `2.1425 MHz` vs `2.14(2) MHz`; `15N` upper spacing `3.0255 MHz` vs `3.03(3) MHz`; `dD/dT = -74.2 kHz/K` (Acosta 2010); center-of-mass `B_GSLAC = 0.10240 T` vs `0.10241(10) T` (`10 uT` err; first quadrupole-shifted hyperfine avoided crossing at `0.10224 T`, min gap `69.6 kHz`); `13C` axial proxy `124.6 MHz` vs `130 MHz`; Jarmola `T1(300 K) = 5.27 ms` (`Delta = 73(4) meV`, decoupled rate `0.0`).
- Sensing (simulated shot-noise, `C=0.30, N_ph=0.05, t_I=1 us, t_R=0.3 us`): natural `T2*=1.5 us` -> `248.0 nT/sqrt(Hz)`; iso-pure Ramsey `T2*=100 us` -> `20.0 nT/sqrt(Hz)`; `T2=1.8 ms` AC proxy -> `4.66 nT/sqrt(Hz)` vs Balasubramanian 2009 measured `4.0(1.0) nT/sqrt(Hz)`.
- Metrics & artifacts: `reports/g06a_nv_calibration.json`, `artifacts/g06a/g06a_results.json`, `artifacts/g06a/dft_inputs/*`, `research/experiments/G06A.md`, `research/applications.md`, `notebooks/08_g06a_diamond_nv.ipynb` (`16s` clean kernel). Status: passed (DFT/Phonopy honestly `NOT_RUN`).

## G06A-R scientific validation repair — 2026-12-18/19
- Branch & base commit: `g06ar-g05d-g06b-execution` (off `main` `71a7b92`).
- Runtime: Python 3.14.2, numpy 2.4.6, scipy 1.17.1, qutip 5.3.0, PyYAML 6.0.3, CPU (`seed: 42`). Historical reports untouched.
- Commands: `$env:PYTHONPATH='src'; python -m genlc.run --params params.yaml --stage g06ar`.
- Outcome: `33.5s` first run / `51s` rerun (`rss=258.4 MB`). `G06AR_1..5` **PASS**, `G06AR_6` **DATA_UNAVAILABLE** (off-axis digitized ODMR table & ab initio defect $T_1(T)$).
- Baseline repro: fresh G06A matches historical (`d_gs_diff=0.0 Hz`, `t1_diff=0.0 s`); fresh G05C(smoke) `PASS` (`qutip_diff=1.11e-10`); G05B explicitly labeled `HISTORICAL_REPORT_VERIFICATION` (`is_fresh_reproduction=false`).
- Validation repair: 5 `CALIBRATION`, 1 `INTERNAL_CONSISTENCY`, 2 `ANALYTICAL_VERIFICATION`, 2 `INDEPENDENT_VALIDATION` (`2/2` pass strict `1σ`: `13C` axial projection `131.35 ± 1.25 MHz` vs `129 ± 3 MHz`, `z=0.78`; `14N` quadrupole GSLAC shift `-0.16 mT` vs `-0.17 ± 0.03 mT`, `z=0.33`), 2 `DATA_UNAVAILABLE`.
- Non-axial $^{13}\text{C}$ & 2nd-order check: PAS `[120.5, 128.4, 197.8] MHz` rotated `109.47°` (`ortho_err=2.99e-18`, `eig_inv_err=4.21e-8 Hz`, `C3v spread=1.49e-8 Hz`), `14N+2×13C` `dim=36` (`herm_err=0.0`). Off-axis $\theta=90^\circ$ differs from axial proxy by `+93.9 MHz`. Exact `14N` $m_s=0$ splitting `5,007,450.43 Hz` vs analytic `|P|-A_perp^2/D = 5,007,459.93 Hz` (`err=9.50 Hz`).
- Sensing repair: `AC/DC = π/2` (`2.22e-16` err), zero-overhead `tau_opt/T2* = 0.5045`. Simulated DC natural `248.0 nT/√Hz`, DC iso `20.0 nT/√Hz`, AC Hahn-echo iso `7.31 nT/√Hz` vs measured `4.0 ± 1.0 nT/√Hz` (Balasubramanian 2009), XY16 DD (assumed scaling) `2.90 nT/√Hz`.
- Outputs: `reports/g06ar_validation.json`, `data/experimental/{calibration,validation}/*.yaml`, `notebooks/09_independent_validation.ipynb`.

## G05D open-system solver closure — 2026-12-18/19
- Branch & base commit: `g06ar-g05d-g06b-execution` (off `main` `71a7b92`).
- Runtime: Conda `ml` Python 3.11.14, numpy 2.3.5, scipy 1.17.1, qutip 5.3.0, torch `2.5.1+cu121`, NVIDIA RTX 4050 Laptop GPU (`profile: standard`, `seed: 42`).
- Commands: `$env:PYTHONPATH='src'; C:\Users\dpanc\miniconda3\envs\ml\python.exe -m genlc.run --params params.yaml --stage g05d`.
- Outcome: **4/4 gates PASS** (`404.5 s`, `peak_traced=147.8 MB`, `rss=832.1 MB`).
- Solvers (`G05D_1`): Matrix-free RK45 (`max_rho_diff=1.14e-9`), Arnoldi Krylov (`1.46e-9`), RK4 (`7.52e-7`) vs QuTiP `mesolve`; `trace_err <= 8.88e-16`; `9.59x` operator memory reduction at `dim=24`. RTX 4050 CUDA matches CPU to `2.84e-16` (`VRAM=1.13 MB`), measured slower than CPU BLAS (`0.065x` at `dim=24`, `0.228x` at `dim=80`).
- MCWF (`G05D_2`): SEM log-log slope `-0.479` (expected `-0.500`), top-$N$ (`1000` traj) `|err|=0.0020`, `trace_err < 1e-8`.
- Open mode closure (`G05D_3`): `N_ph=3`, `M=1..5` (`dim=16..224`): `quench_p_e_mean = [0.4682, 0.3741, 0.3113, 0.2941, 0.2841]` (last diff `0.00995 <= 0.01`); `bell_c_mean = [0.1506, 0.0752, 0.0811, 0.0707, 0.0714]` (last diff `0.00071`); `quench_c_max` last diff `6.24e-7`. MCWF 120-traj extension: `M=6` (`dim=336`) `p_e=0.2752 ± 0.0052`, `M=7` (`dim=480`) `p_e=0.2742 ± 0.0053`.
- Bath audit (`G05D_4`): `secular_eigenbasis` `||L(rho_G)||_F=5.01e-16`, `drift_t20=2.12e-10`, `first_law_res=2.81e-5` vs `local_uniform` (`6.07e-3`, `0.0800`) and `local_freq_be` (`5.58e-3`, `0.0600`).
- Outputs: `reports/g05d_convergence.json`, `notebooks/10_open_system_closure.ipynb`.

## G06B first-principles bulk diamond (QE v7.6 + Phonopy) — 2026-12-19
- Branch & base commit: `g06ar-g05d-g06b-execution` (off `main` `71a7b92`).
- Runtime: Conda `ml` Python 3.11.14 driving WSL2 Ubuntu 24.04 **Quantum ESPRESSO v7.6** (`/opt/qe_env/bin/pw.x`, conda-forge `qe-7.6-mpi_openmpi`, bypassing Ubuntu 24.04's buggy `6.7` `_FORTIFY_SOURCE` abort) + `python3-phonopy 2.21.2` + `python3-ase 3.22.1`. Pseudopotential: `C.pbe-n-kjpaw_psl.1.0.0.UPF` (PSlibrary 1.0.0, `858,332 B`, `sha256: 8a25fbf64c4fa257c68c01dc9a96e5b23c6a5ac0b09f45f271e1c946a65ed657`).
- Commands: `$env:PYTHONPATH='src'; C:\Users\dpanc\miniconda3\envs\ml\python.exe -m genlc.run --params params.yaml --stage g06b --profile standard`.
- Outcome: `139.5 s` total (`PARTIAL`: 4/5 `PASS`, `G06B_1` `UNRESOLVED`).
- Convergence (`G06B_1`, **UNRESOLVED**): `ecut 30..70 Ry` last diff `2.69 meV/at`; `k 2..8` last diff `4.26 meV/at` (tol `1.0 meV/at`).
- EOS (`G06B_2`, **PASS**): 7-pt Birch-Murnaghan (`RMSE=2.89e-5 eV`): $a_0 = 3.5732\text{ Å}$ vs exp `3.567 Å` (`+0.17%`), $B_0 = 433.7\text{ GPa}$ vs exp `442.0 GPa` (`-1.87%`), $B' = 3.74$.
- Electronic bands (`G06B_3`, **PASS**): 81 k-pts (`Γ→X→W→K→Γ→L`), indirect Kohn-Sham PBE gap `4.135 eV` (min direct `5.588 eV`), honestly contrasted with `5.47 eV` experimental QP gap (`-1.335 eV` systematic PBE underestimate).
- Phonons (`G06B_4`, **PASS**): 16-atom `2×2×2` primitive supercell, 1 sym-inequivalent displacement (`0.01 Å`, `55 Ry`, `3×3×3` k-mesh), `Γ` optical triplet `38.683 THz` = **`1290.3 cm⁻¹`** vs exp `1332.5 cm⁻¹` (`-3.16%`, spread `0.000 THz`), acoustic `Γ` max `4.78e-7 THz`, `ASR res=1.60e-14 eV/Å²`, `min_freq=-2.25e-7 THz` (dynamically stable).
- Material graph (`G06B_5`, **PASS**): `16 atoms`, `48 DOFs`, `32 NN bonds` (`1.547 Å`), `NN mean FC = 17.83 eV/Å²`, `non-NN max FC = 7.21 eV/Å²`, `long-range/NN ratio = 0.404`. NV⁻ defect spin-phonon matrix elements remain explicit placeholders pending G06C.
- Tests & notebooks: `55/55` unit tests PASS (`356.2 s`); `sync_agent_skills.py --check` PASS; notebooks 09–13 executed cleanly.
- Outputs: `reports/g06b_material.json`, `configs/materials/bulk_diamond.yaml`, `configs/first_principles/{qe,phonopy}.yaml`, `notebooks/11..13_*.ipynb`.


## G06B-R bulk diamond numerical convergence closure — 2026-12-19
- Branch & base commit: `g06br-g05dr-g06c-theory` (off `main` `d0f38cf`, containing PR #4 / `5d3dab2`).
- Runtime: WSL2 Ubuntu 24.04 Quantum ESPRESSO v7.6 (`pw.x`, `dos.x`), Phonopy `2.21.2`, ASE `3.22.1`, PSlibrary PAW `C.pbe-n-kjpaw_psl.1.0.0.UPF` (`sha256: 8a25fbf6...`).
- Note on initial run: All 35 QE outputs + 5 Phonopy calculations (including `ph54`) completed on disk (`22m41s`); `g06br.py` hit `NoneType.__format__` because QE suppresses stdout band printing for `n_kpoints >= 100` without `verbosity='high'`. Fixed `qe_runner.py` (`verbosity='high'` for `bands`) and `g06br.py`, re-ran only 9s `dia_prod_bands_high.out`, and assembled via `scripts/assemble_g06br_report.py`. Preserves `reports/g06b_material.json` untouched.
- Outcome: **5/5 PASS**:
  - `G06BR_1` **PASS**: `ecutwfc 40→120 Ry` selected `90 Ry` (last diff `0.116 meV/at`, 2 consec. `<= 1.0`); `ecutrho 6×→12×` last diff `0.007 meV/at`.
  - `G06BR_2` **PASS**: `k 4×4×4→14×14×14` selected `12×12×12` (last diff `0.004 meV/at`, pressure locked at `2.182 GPa`).
  - `G06BR_3` **PASS**: joint ladder last diffs `[0.1127, 0.1167] meV/at` (`production=(90 Ry, 720 Ry, 12×12×12)`).
  - `G06BR_4` **PASS**: `a0 = 3.57300 ± 0.00001 Å` (`+0.17%`), `B0 = 433.99 ± 0.04 GPa` (`-1.81%`), `B' = 3.709 ± 0.005`, `RMSE = 6.61e-6 eV`, PBE indirect KS gap `4.137 eV` (exp QP `5.47 eV`), `dos.x` `PASS (780 pts, EF=13.256 eV)`.
  - `G06BR_5` **PASS**: **54-atom `3×3×3` supercell** (`162 DOFs`, `60 Ry`, `2×2×2`) `Γ` optical `1291.46 cm⁻¹` (`-3.08%` vs `1332.5 cm⁻¹`), raw ASR `4.09e-14 eV/Å²`, sym ASR `4.18e-14 eV/Å²`, dynamically stable; disp. linearity `44.385/44.373/44.394 eV/Å²`. Note `ph16_d005`/`ph16_refined` showed `asr_raw = 7.27e-5 eV/Å²` (`0.0385 THz`) corrected to `~2e-14 eV/Å²` by Phonopy symmetrization.
- Outputs: `reports/g06br_convergence.json`, `artifacts/g06br/g06br_results.json`, `research/experiments/G06BR.md`, `notebooks/14_bulk_convergence.ipynb`.

## G05D-R joint quantum convergence & tolerance audit — 2026-12-19
- Branch & base commit: `g06br-g05dr-g06c-theory` (off `main` `d0f38cf`).
- Runtime: Conda `ml` Python 3.11.14, numpy 2.3.5, scipy 1.17.1, qutip 5.3.0, CPU (`363.0 s`, peak traced `159.6 MB`). First attempt (`9m43s`) failed JSON `allow_nan=False` on `est_dense_liouvillian_mb = inf`; fixed to finite MB and re-ran cleanly. Preserves `reports/g05d_convergence.json` and `reports/g06ar_validation.json` untouched.
- Reclassification: prior G05D `M=5` (`N_ph=2→3` diff `0.02945 > 0.01`, `quench_c_max` diff `0.14887 > 0.01`) was fixed-cutoff only, NOT jointly converged.
- Gates: `G05DR_1` **PASS** (fixed `N_ph=3`, `M=1..5`: `0.00995`); `G05DR_2` **UNRESOLVED** (`M=5` lacks `N_ph=4`; `M=3` `N_ph=4→5` = `0.000335`, `M=4` `N_ph=3→4` = `0.00329`); `G05DR_3` **UNRESOLVED** (`N_ph=4` `M=3→4`: `0.01599 > 0.01`); `G05DR_4` **FAIL** (strict `1e-3` time-grid check: `61→121` = `0.00199`; ODE `rtol=1e-9` diff `7.94e-10`; 4-seed×400-traj MCWF grand err `0.0046`; biased pure-state avg concurrence **`0.1274`** vs unbiased `C(⟨ρ_en⟩)=0.0428` vs exact **`0.0419`**, **`3.04×`** bias); `G05DR_5` **PASS** (secular Gibbs `‖L(ρ_G)‖_F ~ 4–5e-16` vs local `~6–7e-3` across `T ∈ {0.3, 1.0, 2.5}`); `G05DR_6` **PASS_AUDIT_MISMATCH_DOCUMENTED** (`G06AR.md` `1e-10/1e-8 Hz` vs code `1e-6 Hz` vs IEEE-754 float64 floor `5.88e-8 Hz`, proposed `rtol=1e-14`).
- Outputs: `reports/g05dr_joint_convergence.json`, `research/experiments/G05DR.md`, `notebooks/15_quantum_joint_convergence.ipynb`.

## G06C NV⁻ defect supercell & readiness execution — 2026-12-19
- Branch & base commit: `g06br-g05dr-g06c-theory` (off `main` `d0f38cf`).
- Runtime: Conda `ml` driving WSL2 QE v7.6 (`43.1 s`).
- Outcome: **SCOPED_NOT_RUN**:
  - `G06C_1` **PASS**: 64-atom pristine & 63-atom NV⁻ (`62 C + 1 N`) verified at G06B-R `a0 = 3.5730 Å`, exact $C_{3v}$ angle `109.471°`, NN `1.5472 Å`.
  - Live **64-atom pristine Gamma SCF** executed (`E = -1179.3177 Ry = -250.7099 eV/at`, `EF = 14.2114 eV`, `max F = 0.0021 eV/Å`).
  - `G06C_2` **NOT_RUN**: missing `data/pseudopotentials/N.pbe-n-kjpaw_psl.1.0.0.UPF` (validated `nv_63_minus_scf.in` template generated).
  - `G06C_3` **RESOURCE_LIMIT**: 63-atom NV⁻ full/partial Hessian deferred on 4-core/7.8 GiB WSL2.
  - `G06C_4` **NOT_RUN**: `gipaw.x` absent from `/opt/qe_env/bin/`.
  - `G06C_5` **PASS**: local spectral interface schema populated.
  - `G06C_6` **NOT_RUN**: no ab initio `T1/T2` claimed.
- Outputs: `reports/g06c_defect_material.json`, `research/experiments/G06C.md`, `notebooks/16_nv_defect_structure.ipynb`, `notebooks/17_local_vibrational_modes.ipynb`.

## DOC-01 physics/math documentation & visual assets — 2026-12-19
- Deliverables: rewritten `README.md` (17 sections), `CITATION.cff`, `docs/{index,architecture}.md`, `docs/theory/00..06_*.md`, updated `research/HYPOTHESIS.md`, created `research/{THEORETICAL_FRAMEWORK,EVIDENCE_MATRIX}.md`, `research/literature/{REFERENCES.md,REFERENCES.bib,LITERATURE_REVIEW.md}` (33 verified DOIs), 12 editable SVGs (`docs/assets/svg/`), 4 report-backed SVG plots (`docs/assets/plots/`), 2 Mermaid sources (`docs/assets/mermaid/`), `scripts/{generate_research_figures,validate_documentation}.py`.
- Validation: `python scripts/validate_documentation.py` **PASS** (`35` MD files, `16` SVGs, `2` Mermaid files, `33` BibTeX entries).

## G06C-R actual diamond NV⁻ defect physics — 2026-12-19
- Branch & base commit: `g06cr-g05dr2-g07a` (off `main` `0efd123`).
- Runtime: Conda `ml` Python 3.11.14 driving WSL2 Ubuntu 24.04 QE v7.6 (`pw.x`, `dos.x`, `projwfc.x`, `pp.x`; `gipaw.x` absent). Added `N.pbe-n-kjpaw_psl.1.0.0.UPF` (`867,018 B`, `sha256: abe5bd581a36b8873ea610a60244f5609cc3c8f2044ae382b8bff0142616fd2c`, gitignored, matching C PAW/PBE/`has_gipaw=true`).
- Runtime/RAM: `2311.2 s` (`38m31s`), peak Python traced `24.3 MB`, RSS `93.7 MB`.
- Gates: `G06CR_1..4` **PASS**, `G06CR_5` **PASS_PARTIAL_HESSIAN_APPROX** (full 63-atom Hessian `RESOURCE_LIMIT` ~`3.93 h`), `G06CR_6` **METHOD_UNAVAILABLE** (`gipaw.x`/ZFS/`dD/dQ`), `G06CR_7` **PASS**.
- Key numbers: `E(S=0)-E(S=1) = +0.5825 eV`, `E(locinit)-E(uniform) = +0.41 μeV`, BFGS `5` steps (`ΔE_relax = -0.9882 eV`, `max |F| = 0.000311 eV/Å`, exact $C_{3v}$ `0.000000 Å` spread: `V-N +10.00%`, `V-C +7.92%`, `N` back-bond `-4.73%`), `45→60 Ry` defect levels shift `<0.6 meV`, `dos.x` `PASS` (`601 pts`), `projwfc.x` exact $C_{3v}$ Löwdin spin (`N=0.0026 μ_B`, `3×C1=0.5480 μ_B`, spilling `0.004`), `pp.x` spin cube `2.000013 μ_B` (`0.45%` vol frac). Embedded 4-atom partial Hessian (`12+12` SCFs): N `-18.2%`, 3×C `-15.7%` softening; localized modes `654.30 cm⁻¹` (`98%` N, `PR=0.260`), `663.29/663.30`, `711.63`, `925.13/925.13` (`99.1%` N, `PR=0.255`) vs pristine `954.5–1056.6 cm⁻¹`.
- Outputs: `reports/g06cr_defect_results.json`, `research/experiments/G06CR.md`, `notebooks/18..20_*.ipynb`.

## G05D-R2 quantum numerical closure — 2026-12-19
- Runtime: Conda `ml` Python 3.11.14 CPU (`519.9 s`, peak traced `229.9 MB`, RSS `192.8 MB`). Preserves `g05d`, `g05dr`, `g06ar` reports untouched.
- Gates: `G05DR2_1` **PASS** (ODE accumulator `0.413466`, `quad` diff `4.96e-14`; `61→121` failure diagnosed as arithmetic endpoint bias `0.002044` pred vs `0.002025` meas; `N=481` trapz `1.33e-7`, Simpson `1.33e-11`); `G05DR2_2` **UNRESOLVED** (`M=5 N_ph=3→4`: `0.00228`, `N_ph=3 M=5→6`: `0.00341`, **`N_ph=4 M=4→5`: `0.01096 > 0.01`**; `(5,5)`/`(6,4)` `RESOURCE_LIMIT`); `G05DR2_3` **PASS** (`3000`-traj `C(⟨ρ_en⟩)=0.0424` vs `0.0434`, biased `2.88×`; purity `0.4478`, entropy `1.4123`, MI `0.0454`); `G05DR2_4` **PASS** (`p_e` err `0.00015`, SEM `0.00061`, det RK4 `1.90e-10`); `G05DR2_5` **PASS** (`abs<=max(1e-12 Hz, 1e-14*||A||_F)`).
- Outputs: `reports/g05dr2_quantum_closure.json`, `research/experiments/G05DR2.md`, `notebooks/21_quantum_convergence.ipynb`.

## G06B-R2 matched phonon convergence & physical material graph — 2026-12-19
- Runtime: Conda `ml` + WSL2 QE v7.6 + Phonopy 2.21.2 (`110.0 s`, peak traced `4.6 MB`). Preserves `g06b`, `g06br` reports untouched.
- Gates: `G06BR2_1` **UNRESOLVED** (matched `60 Ry` `16` vs `54` atom: `Γ` diff `0.27 cm⁻¹`, **full-BZ RMSE `0.810 THz`**, `max 2.011 THz` — `57×` larger than `60→70 Ry` cutoff shift `0.014 THz`!; `128`-atom `RESOURCE_LIMIT`); `G06BR2_2` **PASS** (`0.005→0.01→0.02 Å` BZ RMSE `0.010/0.006 THz`); `G06BR2_3` **PASS** (`54`-atom `LR/NN=0.228` vs inflated `16`-atom `0.404`; NN-only `||ΔD||_F=0.218`, `3.176 THz` RMSE).
- Outputs: `reports/g06br2_phonon_convergence.json`, `research/experiments/G06BR2.md`, `notebooks/22_phonon_convergence.ipynb`.

## G07A literature audit, frozen splits & material comparison — 2026-12-19
- Runtime: Live CrossRef API + `python -m genlc.run --stage g07a` (`0.19 s`).
- Outcome: `41/41` DOIs resolved (`0` errors); **caught & fixed 2 real mismatches**: `Clark1959` (`10.1098/rspa.1959.0202`, graphite) → `Clark1964` (`10.1098/rspa.1964.0025`, diamond) and `PRB 83, 125204` (InN) → `Jacques2009` (`10.1103/PhysRevLett.102.057403`, NV⁻ GSLAC). `FREEZE_MANIFEST.json` SHA-256 hashes written (`0` leakage, `3` `DATA_UNAVAILABLE`). Added SiC/hBN comparison (`MATERIAL_COMPARISON.md`).
- Outputs: `reports/g07a_data_validation.json`, `research/experiments/G07A.md`, `research/literature/{EXPERIMENTAL_DATASETS,MATERIAL_COMPARISON}.md`, `notebooks/23_experimental_benchmark.ipynb`.

## G05D-R3, G06B-R3, G06D, G06E, G06F, G07B, G08A, G08B & T-GN01 — 2026-12-19
- Branch & base commit: `g06d-physical-coupling-material-design` (off `main` `d6af633919c83fd058c8ed1e43a4db73647e842d`).
- Runtime: Conda `ml` Python 3.11.14 (`numpy 2.3.5`, `scipy 1.17.1`, `qutip 5.3.0`, `torch 2.5.1+cu121`, RTX 4050 6GB, `ase 3.30.0`, `spglib 2.8.0`, `pymatgen 2026.10.24`, `pycce 1.1.1`, `pyzfs 1.3` from `hema-ted/pyzfs@fde8e8eb`) + WSL2 Ubuntu 24.04.4 QE v7.6 (`/opt/qe_env/bin/pw.x`, `gipaw.x` absent).
- **G05D-R3** (`reports/g05dr3_quantum_closure.json`, `405.6 s`, `peak=385.4 MB`): `G05DR3_1` cross-solver `PASS` (`<1e-6`), `G05DR3_2` SHA-256 fingerprint `PASS`, `G05DR3_3` `UNRESOLVED` (`[5,3]→[6,3]`, `[4,4]→[4,5]`, `[5,3]→[5,4]` `CONVERGED` within `|Δ|+1.96·SEM ≤ 0.01`; `[4,4]→[5,4]` `Δp_e=0.01019`, `ub=0.01491`; `[5,5]`/`[6,4]` `RESOURCE_LIMITED`).
- **G06B-R3** (`reports/g06br3_phonon_convergence.json`): `q=24→32` DOS `PASS` (`Δmean=0.00002 THz`, `ΔZPVE=0.00011 meV/at`), ASR `4.18e-14 eV/Å²`, `128`-atom `RESOURCE_LIMITED` (`16` vs `54` BZ RMSE `0.810 THz`).
- **G06D** (`reports/g06d_spin_hamiltonian.json`, `391.1 s`): `spglib`/`pymatgen` verified `R3m (#160)`, `3m`/`C3v`, `6` ops. GPU exact PyZFS (`rhog diff=0.0`, `id err=1.02e-12 MHz`): unrelaxed `45 Ry` `D=3575.68 MHz` (`0.0001°`), relaxed `45 Ry` `2750.64 MHz` (`0.0000°`), relaxed `60 Ry` **`2748.43 MHz`**, `E=-0.177 MHz`, `0.0005°` (**`-4.24%`** vs `2870.0±1.0 MHz`, `45→60 Ry`: `2.22 MHz`). Makov–Payne `0.502 eV`; `gipaw.x` `METHOD_UNAVAILABLE`.
- **G06E** (`reports/g06e_spin_phonon.json`, `763.3 s`): Central FD `±ΔQ` QE+PyZFS: `m3` (`A1`, `711.63 cm⁻¹`) `∂D/∂Q=-940.62`, `∂E/∂Q=1.65 MHz/(Å√amu)` (`E/D=0.0018`, `g_ax=144.77 MHz`, `0.05→0.10` lin **`0.151%`**); `m1` (`E`, `663.29 cm⁻¹`) `∂D/∂Q=4.27`, `∂E/∂Q=578.09` (`E/D=135.53`, `g_tr=92.16 MHz`); `m0` (`654.30 cm⁻¹`) `∂D/∂Q=-80.04`, `∂E/∂Q=21.42` (`E/D=0.268`, `G06E_3` `UNRESOLVED`). `∂A/∂Q` `METHOD_UNAVAILABLE`.
- **G06F** (`reports/g06f_quantum_dynamics.json`, `43–70 s`): `G06F_1` `PASS` (`trace err=2.22e-16`, echo `0.9669` real `14N A_perp` ESEEM), `G06F_2` `PASS` (`CCE-1=5.567 → 2=0.527 → 3=0.505 ms`), `G06F_3` `UNRESOLVED` (`0.3%` `3.54 ms`, `+2T1=2.65 ms` vs `1.8±0.1 ms`, `+47.2%`); `1.1%` `T2=0.492 ms`, `T2*=1.24 μs`; `0.3%` `T2*=5.80 μs`.
- **G07B** (`reports/g07b_independent_validation.json`): Live CrossRef `47/47` resolved (`0` errors); `FREEZE_MANIFEST_G07B.json` (`0` leakage).
- **G08A/B** (`reports/g08a_inverse_design.json`, `reports/g08b_material_screening.json`): 5-layer graph + Pareto (`T1` knee `0.186%` `13C`, `η_AC=15.4` vs nat `39.0 nT/√Hz`, `SCOPED_BASELINE_DESIGN`); `7` hosts `PASS`.
- **T-GN01** (`research/nuclear_track/T_GN01_nuclear_transitions.md`): separate literature-only review (`Peik2003`, `Tiedau2024`, `Elwell2024`, `Zhang2024` verified via CrossRef).

## T-G06DR through T-G09A & T-G05DR4 — 2026-12-19/20
- Branch & base commit: `g06dr-g06g-material-validation` (off `main` `079dac6`, which already contains merged `g06d-physical-coupling-material-design`).
- **T-G06DR** (`reports/g06dr_gipaw_hyperfine.json`, `scripts/assemble_g06dr_report.py`): Isolated `q-e@qe-7.6` + `qe-gipaw@7.6` (`gfortran 16.2`, 5 `FORMAT` commas patched, `/opt/qe_env` untouched). Official `KCl:O2-` `PASS` (`K -0.16%`, `O -1.63%`, `36.0s`). Verified `A = A_gipaw / (2S)` from `hyperfine.f90:82-100`. Diamond NV⁻ (`45 Ry`): PAW $^{14}\text{N}$ `A_iso=-2.305 MHz` (`-8.3%`), 1st-shell $^{13}\text{C}$ `A_iso=126.00 MHz`, `A_dip_zz=+54.24 MHz` (`+10.9%`), `0.00°`/`73.24°`; NC $^{14}\text{N}$ `-2.750 MHz` (`+9.4%`), $^{13}\text{C}$ `100.44 MHz` (`core_relax=-35.44 MHz`). `g_tensor` `DEFERRED_RESOURCE_TIME`.
- **T-G06ER** (`reports/g06er_spin_phonon_tensors.json`, `8m15s`): Exact `C3v` projectors (`3A1+1A2+4E`, completeness `0.0`), SO(3) invariance `5.92e-16`. Diagnosed G06E `m0` `0.113%` `A1–E` leak (`19.45` vs `21.42 MHz`, `90.8%`). Live QE+PyZFS on pure `C3v` `m0`: `±0.05` `dD/dQ=-90.39`, `dE/dQ=0.65` (`|dE/dD|=0.00723`, **`37×` collapse**); `±0.10` `dD/dQ=-87.94`, `dE/dQ=0.27` (`0.00307`, **`87×` collapse**), `2.72%` linearity. 63-at core-embedded Hessian: `0` imag modes (`ASR=1.82e-9 eV/Å²`).
- **T-G06G** (`reports/g06g_advanced_spin_phonon.json`): SymPy `6/6` allowed / `3/3` forbidden; embedded `E` peak `70.0 meV` (vs `73±4 meV`); QuTiP detailed balance `max ||L(ρ_G)||=5.71e-11`, `TD=1.77e-16`; ab initio `T1` deferred (`phono3py`).
- **T-G06FR** (`reports/g06fr_decoherence_budget.json`): Live PyCCE DD `0.001→1.377 ms`, P1/surface/`T1`/B-noise separated, `+47.2%` G06F gap preserved.
- **T-G07C** (`reports/g07c_independent_validation.json`): `28` records frozen (`16` indep., `0` leakage), SHA-256 manifest, separated exp/num/model uncertainties.
- **T-G08C** (`reports/g08c_geometry_vs_isotope.json`): Live PyCCE `6` realizations/arm matched controls — **honest null** (`0/3` spatial-depletion wins `p<0.05`); Sobol `S_T`: P1 `0.635`, `13C` `0.617`, `T` `0.212`, `R_dep` `0.003`.
- **T-G09A** (`reports/g09a_engineering_spec.json`): `GENLC-DIA-NV-ISO-01` proposal + ASE/pymatgen CIF/POSCAR/JSON export.
- **T-G05DR4** (`reports/g05dr4_quantum_closure.json`): `1000`-traj MCWF `[4,4]→[5,4]` `Δp_e=0.01141`, `CI95=0.00340`, `ub=0.01481 > 0.01` (`UNRESOLVED_EXCEEDS_TOL`); `[5,5]`/`[6,4]` `RESOURCE_LIMITED`.
- **CrossRef audit**: `53/53` DOIs resolved (`0` errors; duplicate `Norambuena2018` removed → `52` unique BibTeX entries).
- **AUDIT05–G10A package (2026-12-20, branch `genlc-next-quantum-materials-information`, CPU + WSL2 QE)**. Commands: `python -m genlc.run --params params.yaml --stage <audit05|g08d|g06h|g06fr2|g05dr5|q01|q02|q03|g10a>`. Baseline tests on `main`: 89 OK (448.8 s).
  - **T-AUDIT05** (`reports/audit05_corrections.json`): 12 corrections (C1–C12), 43 report key chains scanned, 1 unresolved (`g07c.py:137` ph54 key).
  - **T-G08D** (`reports/g08d_exact_count_geometry.json`, 384 s; seeds 1e6+k / 2e6+k; revival 4e6/6e6): confirmation ratios H1 1.52, H2 1.62, H3 1.19, E1 1.33; revival-sampled H1 1.05/1.10, H2 1.11/1.17, H3 1.05/1.05. CCE robustness |Δln| ≤ 0.005.
  - **Failed run (superseded)**: first G08D/G06FR2 runs used B along [111] with z=[001] quantization (C12) → `artifacts/g08d/g08d_v1_frame_bug_superseded.json`, `artifacts/g06fr2/g06fr2_v1_frame_bug_superseded.json`.
  - **T-G06DR2** cutoff PASS (Δ60→75 Ry: 14N 0.0046, ¹³C 0.005, dip 0.057 MHz); SCF/HF wall 238/277 s (60 Ry), 390/395 s (75 Ry).
  - **T-G06FR2** (`reports/g06fr2_coherence_prediction.json`, seeds 7e6+k, subset 8e6+k): PI90 [1.97, 4.03] ms, measurement percentile 3 → INCONSISTENT; CCE 2→3 +2.9%, r_bath 48→60 −4.2%.
  - **T-G05DR5** (streaming RK4, substep 10): [4,4] 0.2924765 (75 s), [5,4] 0.2804087 (328 s), [6,4] 0.2781319 (897 s), [5,5] Δ 0.00048; substep 10 vs 20 1.3e-9; MCWF z 0.38; total 2695 s; trace error ≤ 1e-15.
  - **T-Q01** PASS except Q01_3 FAIL (64 kHz); **T-Q02** F 0.99661/0.99589/0.99628 (noise-free/natural/0.3%), T2* NV frame 2.14 / 6.60 µs (20 seeds, 11e6+k); **T-Q03** MC PASS, H1 NOT_SUPPORTED.
  - **T-G10A** (`reports/g10a_diamond_vs_sic.json`, 184 s, seeds 9e6+): D_nat 0.79, D_equal 0.56, S_nat 0.91, S_Si 0.89, S_C 3.30 ms (geomeans); H1 1.62 p 0.003; H2 −30% INCONSISTENT; H3 −23% NOT_SUPPORTED; convergence ≤ 0.9%.
  - New tests: `tests/test_next_quantum_package.py` (15 tests, OK, 2.9 s). Full suite: 104 tests OK (494.3 s); G07A test now restores FREEZE_MANIFEST.json (it was rewritten by the run).
  - **T-G06H** (`--stage g06h`, campaign `artifacts/g06h/qe_work/run_campaign.sh` in WSL2, 4 threads): 5/5 FD pairs (SCF 144–217 s, HF 152–208 s); linearity m0 7e-5, m3 3.1e-3; C3v PASS. **Failed run**: NV g-tensor crashed after 1586 s (`suscept_crystal.f90:337` FORMAT bug) → `scripts/patch_gipaw_suscept_format.sh`; KCl:O2⁻ benchmark then 257.0/4318.8/99436.8 vs ref 241.0/4327.4/98139.9 ppm; NV restart 141 s → Δg 4311/4311/6831 ppm (NOT_PHYSICALLY_VALIDATED).
- 2026-12-21 **AUDIT06–DOC05** (branch `genlc-predictive-physics-quantum-processor`; commands `python -m genlc.run --params params.yaml --stage <id>` and `dvc repro -s <id>`; env `ml` py3.11.14):
  - **T-AUDIT06** (`reports/audit06_corrections.json`): PASS_WITH_CORRECTIONS (5 PASS, 3 CORRECTED_FORWARD, 1 FLAGGED_REQUIRES_RUN). **Failed run**: first audit returned AUDIT_ERROR because the A06-04 g07c edit had an inline comment inside a call (SyntaxError) → fixed. Re-run after Q04 flagged `q04.py` key `natural_1.1pct` vs stored `natural_1p1pct` (fallback picked the same entry; values unchanged) → fixed, audit06/q04/g09b re-run with `dvc repro -f`.
  - **T-G08E** (seeds 12e6+k, robustness 13e6+k, bootstrap 12345; freeze `research/experiments/G08E_PREREG.json`): H2E 1.1434 [1.1233,1.1637] Holm p 4.4e-37; H1E 1.056 [1.043,1.070]; H3E 1.030 [1.015,1.045]; E2E 1.316; robustness worst Δln 0.0146; uniform T2 0.868/3.47 ms. **Interrupted run**: memory guard (≈1.6 GB free) stopped the first standard run (RESOURCE_LIMITED_MEMORY); resumed from fingerprinted checkpoints to n=300; interim numbers seen, no design change. dvc re-run from checkpoints 155 s.
  - **T-G06HR** (WSL2, 4 threads; `artifacts/g06hr/qe_work/campaign_log.tsv`): m2b ±0.05 45 Ry SCF/HF 479/277, 270/221 s; m1 ±0.10 45 Ry 230/246, 271/238 s; m0 +0.05 60 Ry SCF 1358 s (CPU contention). Gate 2 PASS (0.016 MHz/(Å√amu)).
  - **T-G06FR3** (seed base 21e6; checkpoint 1460 records): B1 PI90 [1.847,4.008] ms, pct 4.3 CI [3.21,5.74] → CONSISTENT_MARGINAL; B2 0/0.01/0.1 ppm → INC/INC/CONS; P1 effect −0.06% → G06FR3_4 FAIL. **Failed runs**: smoke IndexError on empty rows after guard trip (fixed with RESOURCE_LIMITED handling, inf→None); G06FR3_4 logic first passed whenever B1 was CONSISTENT (rewritten before the final reading); `_MARGINAL` suffix was overwritten by dict order (fixed).
  - **T-G06I**: T1(300 K) 2.8e7 s vs 5.27 ms (×5.3e9) INCONSISTENT; telegraph MC rel 1.07% PASS. **Failed run**: MC first counted flips per jump (wrong definition) → per ms=−1 visit.
  - **T-Q04** (GRAPE seed 40e6, hold-out 41e6, n=4000; 136 s standalone): hold-out GRAPE 0.99899, CORPSE 0.99804, BB1 0.98278, square 0.97828 (Q04_2 FAIL); RF π/2 0.99968; ¹⁴N P(mI=0) 0.9286 FAIL; post-hoc sync 0.9538 (not confirmatory).
  - **T-Q05** (register seed 50e6): QuTiP 1.2e-9; fidelities 0.9953/0.99992/0.99972; spectator 0.138 FAIL; circuit 0.970 / 0.527 dephased; GPU 1.39–1.41× → CPU. **Failed runs**: SU(2) double-cover sign gave n_rep=1 (fixed); first fidelity frame too restrictive (0.2–0.7) → nuclear-frame conjugation.
  - **T-Q06** (train seed 60e6 n=160, baseline 61e6 n=60): best 0.9435 vs median 0.904 → 1.044 FAIL; Q06_1b 1.70 < 2 FAIL (gate added after smoke, disclosed); hold-out nn 0.94353 PASS; min N1/e 137 PASS.
  - **T-G05DR6**: cached [4,4] 0.29248, [5,4] 0.28041, [6,4] 0.27813, [5,5] 0.27993. **RESOURCE_LIMITED**: first parallel [5,6]/[6,5] projected 7840/8581 s > 7200 s; relaunched sequentially, budget unchanged.
  - **T-G09B** 4/4 PASS; **T-ENG04** see report. New tests `tests/test_audit06_package.py` (21, OK, 3.8 s). Locks for audit06, g06i, g06fr3, g08e, q04, q05, q06, g09b written by `dvc repro -s` (22.7 min + 12.9 min forced re-run).
  - **T-G06HR completed** (2026-12-22): m0 60 Ry 1358/1009, 659/407 s; m3 60 Ry 803/764, 405/2135 s. G06HR_3 PASS (m0 ¹⁴N −2.315→−2.305, m3 ¹³C 90.04→90.00), G06HR_4 PASS (0.13%). `dvc repro -s g06hr` 22 s.
  - **T-G05DR6 completed**: [7,4] 0.27815 (4717 s), [5,6] 0.27966 (**9178 s, over 7200 s budget; projection guard cannot stop a running point; disclosed as G05DR6_0 BUDGET_EXCEEDED_DISCLOSED**), [6,5] 0.27783 (3911 s). Gates 1–4 PASS (bound 0.0033), gate 5 UNRESOLVED. Workers started before the cache move wrote [7,4]/[5,6] into the G05DR5 cache; files copied into `artifacts/g05dr6/cache` and removed from the G05DR5 out (byte-identical, `dvc status g05dr5` clean).
  - **T-ENG04**: first run ENG04_3 FAIL from a check gap (g06hr per-job timeout not recognised; g05dr6 report lacked a guard record) → check and report fixed; final ENG04_3 PARTIAL.

