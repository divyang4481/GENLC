#!/usr/bin/env bash
set -euo pipefail
export PATH="${HOME}/qe_gipaw_env/bin:${PATH}"
export LD_LIBRARY_PATH="${HOME}/qe_gipaw_env/lib:${LD_LIBRARY_PATH:-}"
PW="${HOME}/qe_gipaw_build/q-e/bin/pw.x"
GIPAW="${HOME}/qe_gipaw_build/qe-gipaw/bin/gipaw.x"
WORK="${HOME}/qe_gipaw_build/bench_epr76"
rm -rf "${WORK}"
mkdir -p "${WORK}/tmp"
mkdir -p /tmp/ceresoli
cp "${HOME}/qe_gipaw_build/qe-gipaw/tests/EPR/KCl_O2-scf.in" "${WORK}/"
cp "${HOME}/qe_gipaw_build/qe-gipaw/tests/EPR/KCl_O2-hyperfine.in" "${WORK}/"
cp "${HOME}/qe_gipaw_build/qe-gipaw/tests/EPR/KCl_O2-gtensor.in" "${WORK}/"
cd "${WORK}"
sed -i "s|pseudo_dir.*|pseudo_dir = '${HOME}/qe_gipaw_build/qe-gipaw/pseudo'|g" KCl_O2-scf.in
sed -i "s|/tmp/ceresoli/|./tmp/|g" KCl_O2-scf.in KCl_O2-hyperfine.in KCl_O2-gtensor.in
echo "=== Running pw.x SCF (KCl:O2-) ==="
OMP_NUM_THREADS=4 "${PW}" < KCl_O2-scf.in > scf.out 2>&1 || { tail -n 30 scf.out; exit 1; }
grep "!    total energy" scf.out | tail -n 1
echo "=== Running gipaw.x hyperfine (KCl:O2-) ==="
OMP_NUM_THREADS=4 "${GIPAW}" < KCl_O2-hyperfine.in > hf.out 2>&1 || { tail -n 30 hf.out; exit 1; }
echo "=== Running gipaw.x g-tensor (KCl:O2-) ==="
OMP_NUM_THREADS=4 "${GIPAW}" < KCl_O2-gtensor.in > g.out 2>&1 || { tail -n 30 g.out; exit 1; }
echo "=== REF HYPERFINE (qe-gipaw 7.6) ==="
cat "${HOME}/qe_gipaw_build/qe-gipaw/tests/EPR/7.6/KCl_O2-hyperfine.out" 2>/dev/null | tail -n 30 || tail -n 30 "${HOME}/qe_gipaw_build/qe-gipaw/tests/EPR/KCl_O2-hyperfine.out_4cpu"
echo "=== COMPUTED HYPERFINE ==="
tail -n 30 hf.out
echo "=== REF G-TENSOR ==="
grep -A 5 "Delta g total" "${HOME}/qe_gipaw_build/qe-gipaw/tests/EPR/KCl_O2-gtensor.out_4cpu" || true
echo "=== COMPUTED G-TENSOR ==="
grep -A 5 "Delta g total" g.out || true
