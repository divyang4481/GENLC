#!/usr/bin/env bash
# T-G06DR2: patch the 6th legacy FORMAT missing-comma bug in qe-gipaw 7.6 (suscept_crystal.f90:337),
# rebuild gipaw.x in the isolated ~/qe_gipaw_build tree, and re-run the official KCl:O2- g-tensor benchmark.
set -euo pipefail
export PATH="${HOME}/qe_gipaw_env/bin:${PATH}"
export LD_LIBRARY_PATH="${HOME}/qe_gipaw_env/lib:${LD_LIBRARY_PATH:-}"
cd "${HOME}/qe_gipaw_build/qe-gipaw/src"
python3 - <<'PY'
from pathlib import Path
p = Path("suscept_crystal.f90")
txt = p.read_text()
old = "F10.4''):''"
new = "F10.4,''):''"
if new in txt:
    print("suscept_crystal.f90 already patched")
else:
    assert old in txt, "pattern not found"
    p.write_text(txt.replace(old, new))
    print("Patched suscept_crystal.f90:337")
PY
cd "${HOME}/qe_gipaw_build/qe-gipaw"
make -j4 > build_patch_suscept.log 2>&1
ls -la bin/gipaw.x
cd "${HOME}/qe_gipaw_build/bench_epr76"
OMP_NUM_THREADS=4 "${HOME}/qe_gipaw_build/qe-gipaw/bin/gipaw.x" < KCl_O2-gtensor.in > g_patched.out 2>&1 || true
echo "=== COMPUTED KCl:O2- G-TENSOR ==="
grep -A 4 "Delta_g total" g_patched.out || grep -A 4 -i "delta g total" g_patched.out || tail -n 20 g_patched.out
echo "=== REF KCl:O2- G-TENSOR ==="
grep -A 4 "Delta_g total" "${HOME}/qe_gipaw_build/qe-gipaw/tests/EPR/KCl_O2-gtensor.out_4cpu" || grep -A 4 -i "delta g total" "${HOME}/qe_gipaw_build/qe-gipaw/tests/EPR/KCl_O2-gtensor.out_4cpu" || true
