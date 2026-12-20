#!/usr/bin/env bash
set -euo pipefail
export PATH="${HOME}/qe_gipaw_env/bin:${PATH}"
export LD_LIBRARY_PATH="${HOME}/qe_gipaw_env/lib:${LD_LIBRARY_PATH:-}"
PW="${HOME}/qe_gipaw_build/q-e/bin/pw.x"
GIPAW="${HOME}/qe_gipaw_build/qe-gipaw/bin/gipaw.x"
WORK="/mnt/c/workspace/Physics/GENLC/artifacts/g06dr/qe_work"
mkdir -p "${WORK}"
cd "${WORK}"

for tag in nv63_paw_45ry nv63_nc_45ry; do
  echo "=== [${tag}] Running pw.x SCF ==="
  OMP_NUM_THREADS=4 "${PW}" < "${tag}_scf.in" > "${tag}_scf.out" 2>&1 || { tail -n 30 "${tag}_scf.out"; exit 1; }
  grep "!    total energy" "${tag}_scf.out" | tail -n 1
  echo "=== [${tag}] Running gipaw.x hyperfine ==="
  OMP_NUM_THREADS=4 "${GIPAW}" < "${tag}_hf.in" > "${tag}_hf.out" 2>&1 || { tail -n 30 "${tag}_hf.out"; exit 1; }
  echo "=== [${tag}] HYPERFINE DONE ==="
  tail -n 18 "${tag}_hf.out" | head -n 10
done
echo "=== ALL NV- HYPERFINE RUNS COMPLETE ==="
