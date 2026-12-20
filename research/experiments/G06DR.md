# T-G06DR — QE-GIPAW 7.6 Integration & Hyperfine/g-Tensor Calculations

- **Status**: `PARTIAL` (`4/5 PASS`, `g_tensor` `DEFERRED_RESOURCE_TIME`; `reports/g06dr_gipaw_hyperfine.json`)
- **Isolated build**: `QEF/q-e@qe-7.6` (`9f93ddec`) + `dceresoli/qe-gipaw@7.6` (`4ae3c458`) in `~/qe_gipaw_env` (`gfortran 16.2`, OpenBLAS, FFTW3, serial OpenMP), leaving `/opt/qe_env` untouched. Patched 5 missing commas in legacy Fortran `FORMAT` strings (`core_relax.f90:423`, `gipaw_routines.f90:451,454,459,461`).
- **Spin normalization verified from `hyperfine.f90:82-100`**: `spin_den = rho_up - rho_dn` (integral `2S = 2.0`), so $H_{\text{hf}} = \mathbf{S}\cdot \mathbf{A}\cdot \mathbf{I}$ uses $\mathbf{A} = \mathbf{A}_{\text{GIPAW}} / (2S) = \mathbf{A}_{\text{GIPAW}} / 2$.
- **Official `KCl:O2-` benchmark (`PASS`, `36.0 s`)**: K `6.3745` vs `6.3848 MHz` (`-0.16%`), O `-15.0079` vs `-15.2565 MHz` (`-1.63%`).
- **Relaxed 63-atom diamond NV⁻ (`45 Ry`, non-circular vs `Felton2009` / `Doherty2013`)**:
  - **PAW (`E = -1169.22047732 Ry`, `5m48s` wall)**: $^{14}\text{N}$ `A_iso = -2.305 MHz` (**`-8.3%`** vs `-2.51 MHz`, `[-2.281, -2.281, -2.352]`, `0.00°`); 1st-shell $^{13}\text{C}$ `A_iso = 126.00 MHz` (`-15.4%` vs `148.9 MHz`), `[98.39, 99.36, 180.24] MHz`, `A_dip_zz = +54.24 MHz` (**`+10.9%`** vs `+48.9 MHz`), `73.24°` vs `[111]` (`106.76°` C–V).
  - **NC (`E = -723.55714699 Ry`, `5m02s` CPU)**: $^{14}\text{N}$ `A_iso = -2.750 MHz` (**`+9.4%`** vs `-2.51 MHz`); 1st-shell $^{13}\text{C}$ `A_iso = 100.44 MHz` (`core_relax = -35.44 MHz` vs PAW `-0.012 MHz` — sharp PAW/NC difference documented transparently).
- **Electronic `g`-tensor**: `DEFERRED_RESOURCE_TIME` (NC-only in `qe-gipaw 7.6`; linear-response CG deferred to HPC).
