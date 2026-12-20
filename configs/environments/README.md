# Reproducible Scientific Environments (GENLC)

Each calculation method has an explicit, version-pinned environment record:

| Environment | Purpose | Key Versions | Location / Mode |
|---|---|---|---|
| `conda ml` | Primary Python orchestration, QuTiP, sparse/MCWF, ASE, pymatgen, spglib, SymPy, PyZFS (serial/CUDA), PyCCE (with documented NumPy2/SciPy1.17 shim), DVC | Python `3.11.14`, numpy `2.3.5`, scipy `1.17.1`, qutip `5.3.0`, sympy `1.13.1`, torch `2.5.1+cu121`, dvc `3.67.1`, ase `3.30.0`, pymatgen `2026.10.24`, spglib `2.8.0`, pycce `1.1.1`, pyzfs `1.3` | Windows 11 native (`C:\Users\dpanc\miniconda3\envs\ml`) |
| `wsl2 /opt/qe_env` | First-principles DFT (`pw.x`, `dos.x`, `projwfc.x`, `pp.x`, `ph.x`, `q2r.x`, `matdyn.x`, `epw.x`) | Quantum ESPRESSO `7.6` (`mpi_openmpi`), OpenMPI `5.0.11`, HDF5 `2.3.0`, ELPA `2026.02` | WSL2 Ubuntu 24.04.4 LTS (`4 vCPU`, `7.8 GiB RAM + 16 GiB swap`) |
| `wsl2 ~/qe_gipaw_env` | Isolated source build for hyperfine (`A`) & EPR `g`-tensor (`pw.x`, `gipaw.x`) — leaves `/opt/qe_env` untouched | `QEF/q-e@qe-7.6` (`9f93ddec`) + `dceresoli/qe-gipaw@7.6` (`4ae3c458`), `gfortran 16.2`, OpenBLAS, FFTW3 (serial OpenMP) | WSL2 Ubuntu (`~/qe_gipaw_env` + `~/qe_gipaw_build`) |
| `wsl2 /usr/bin/python3` | Harmonic lattice dynamics | Phonopy `2.21.2`, ASE `3.22.1` | WSL2 Ubuntu 24.04.4 LTS |
| `optimization.yml` | Inverse design & sensitivity manifest (optional extras: `SALib`, `highspy`, `botorch`) | Python `3.11`, `scipy`, `optuna`, `scikit-learn`, `sympy` | Isolated spec (`configs/environments/optimization.yml`) |

## Build & Compatibility Notes
1. **QE-GIPAW `7.6` (`gfortran 16.2`)**: Patched 5 missing commas in legacy Fortran `FORMAT` statements (`core_relax.f90:423`, `gipaw_routines.f90:451,454,459,461`). Build script: `scripts/build_qe_gipaw_wsl.sh`.
2. **PyZFS `1.3` (`hema-ted/pyzfs@fde8e8eb`)**: Do NOT install PyPI's unrelated `pyzfs==0.2.3`. Documented shims in `src/genlc/first_principles/pyzfs_runner.py`.
3. **PyCCE `1.1.1`**: Documented NumPy 2 / SciPy 1.17 shims in `src/genlc/g06f.py`. Legacy pinned env: `pycce.yml`.
4. **Optional HPC profiles**: `configs/hpc/slurm_profiles.yaml` (manual Slurm submission only; no paid cloud provisioning).
