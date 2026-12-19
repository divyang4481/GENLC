# Reproducible Scientific Environments (GENLC)

Each calculation method has an explicit, version-pinned environment record:

| Environment | Purpose | Key Versions | Location / Mode |
|---|---|---|---|
| `conda ml` | Primary Python orchestration, QuTiP, sparse/MCWF, ASE, pymatgen, spglib, PyZFS (serial/CUDA), PyCCE (with documented NumPy2/SciPy1.17 shim) | Python `3.11.14`, numpy `2.3.5`, scipy `1.17.1`, qutip `5.3.0`, torch `2.5.1+cu121`, dvc `3.67.1`, ase `3.30.0`, pymatgen `2026.10.24`, spglib `2.8.0`, pycce `1.1.1`, pyzfs `1.3` | Windows 11 native (`C:\Users\dpanc\miniconda3\envs\ml`) |
| `wsl2 /opt/qe_env` | First-principles DFT (`pw.x`, `dos.x`, `projwfc.x`, `pp.x`, `ph.x`, `q2r.x`, `matdyn.x`, `epw.x`) | Quantum ESPRESSO `7.6` (`mpi_openmpi`), OpenMPI `5.0.11`, HDF5 `2.3.0`, ELPA `2026.02` | WSL2 Ubuntu 24.04.4 LTS (`4 vCPU`, `7.8 GiB RAM + 16 GiB swap`) |
| `wsl2 /usr/bin/python3` | Harmonic lattice dynamics | Phonopy `2.21.2`, ASE `3.22.1` | WSL2 Ubuntu 24.04.4 LTS |
| `QE-GIPAW` | All-electron PAW hyperfine (`A`) & EPR `g`-tensor | **Not installed** (not on conda-forge; requires compiling `dceresoli/qe-gipaw` v7.6 against full QE source + `gfortran`) | `METHOD_UNAVAILABLE` locally (see `research/experiments/G06D.md`) |

## Known Compatibility Shims (Explicitly Logged in Reports)
1. **PyZFS `1.3` (`hema-ted/pyzfs` commit `fde8e8eb`)**: PyPI's `pyzfs==0.2.3` is an unrelated ZFS filesystem library (`libzfs_core`) and must NOT be installed. On Windows/NumPy 2 without `mpi4py`, `src/genlc/first_principles/pyzfs_runner.py` supplies documented shims for `np.float_`, `np.complex_`, `resource`, `pkg_resources`, and single-rank `mpi4py.MPI`.
2. **PyCCE `1.1.1`**: Written for NumPy 1.x / SciPy < 1.15; `src/genlc/g06f.py` supplies documented runtime shims for `scipy.sparse.sputils.isintlike` and `np.unicode_`. See `pycce.yml` for a clean legacy NumPy 1.x isolated environment if needed.
