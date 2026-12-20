#!/usr/bin/env bash
set -euo pipefail
export PATH="${HOME}/qe_gipaw_env/bin:${PATH}"
export LD_LIBRARY_PATH="${HOME}/qe_gipaw_env/lib:${LD_LIBRARY_PATH:-}"
PW="${HOME}/qe_gipaw_build/q-e/bin/pw.x"
GIPAW="${HOME}/qe_gipaw_build/qe-gipaw/bin/gipaw.x"
WORK="${HOME}/qe_gipaw_build/bench_h2op"
rm -rf "${WORK}"
cp -r "${HOME}/qe_gipaw_build/qe-gipaw/examples/H2O+" "${WORK}"
mkdir -p "${WORK}/tmp"
mkdir -p /tmp/ceresoli
cd "${WORK}"
sed -i "/lkpoint_dir/d" H2O+_scf.in
sed -i "/spline_ps/d" H2O+_scf.in H2O+_hyperfine.in H2O+_g-tensor.in
sed -i "s|pseudo_dir.*|pseudo_dir = '${HOME}/qe_gipaw_build/qe-gipaw/pseudo'|g" H2O+_scf.in
echo "=== Running pw.x SCF (H2O+) ==="
OMP_NUM_THREADS=4 "${PW}" < H2O+_scf.in > scf.out 2>&1 || { tail -n 30 scf.out; exit 1; }
grep "!    total energy" scf.out | tail -n 1
echo "=== Running gipaw.x hyperfine (H2O+) ==="
OMP_NUM_THREADS=4 "${GIPAW}" < H2O+_hyperfine.in > hf.out 2>&1 || { tail -n 30 hf.out; exit 1; }
echo "=== Running gipaw.x g-tensor (H2O+) ==="
OMP_NUM_THREADS=4 "${GIPAW}" < H2O+_g-tensor.in > g.out 2>&1 || { tail -n 30 g.out; exit 1; }
echo "=== REF H2O+ HYPERFINE (shipped) ==="
grep -E "total energy|O\s+1|H\s+2|H\s+3|Total isotropic" H2O+_scf.out H2O+_hyperfine.out | tail -n 15 || true
echo "=== COMPUTED H2O+ HYPERFINE (QE-GIPAW 7.6) ==="
tail -n 45 hf.out
echo "=== REF H2O+ G-TENSOR (shipped) ==="
grep -A 5 "Delta g total" H2O+_g-tensor.out || true
echo "=== COMPUTED H2O+ G-TENSOR (QE-GIPAW 7.6) ==="
grep -A 5 "Delta g total" g.out || true
