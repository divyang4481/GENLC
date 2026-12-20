#!/usr/bin/env bash
set -euo pipefail
export PATH="${HOME}/qe_gipaw_env/bin:${PATH}"
export LD_LIBRARY_PATH="${HOME}/qe_gipaw_env/lib:${LD_LIBRARY_PATH:-}"
cd "${HOME}/qe_gipaw_build/qe-gipaw/src"

python3 - <<'PY'
from pathlib import Path
p = Path("core_relax.f90")
txt = p.read_text()
old = "I1''S splitting:'',F12.6"
new = "I1,''S splitting:'',F12.6"
assert old in txt, f"Missing {old}"
p.write_text(txt.replace(old, new))
print("Patched core_relax.f90:423!")
PY

cd "${HOME}/qe_gipaw_build/qe-gipaw"
make -j1 > /dev/null 2>&1
cd "${HOME}/qe_gipaw_build/bench_epr76"
echo "=== RUNNING KCl:O2- HYPERFINE ==="
OMP_NUM_THREADS=4 "${HOME}/qe_gipaw_build/qe-gipaw/bin/gipaw.x" < KCl_O2-hyperfine.in > hf.out 2>&1
echo "=== RUNNING KCl:O2- G-TENSOR ==="
OMP_NUM_THREADS=4 "${HOME}/qe_gipaw_build/qe-gipaw/bin/gipaw.x" < KCl_O2-gtensor.in > g.out 2>&1
echo "=== COMPUTED KCl:O2- HYPERFINE (tail 35) ==="
tail -n 35 hf.out
echo "=== REF KCl:O2- HYPERFINE (tail 25) ==="
tail -n 25 "${HOME}/qe_gipaw_build/qe-gipaw/tests/EPR/KCl_O2-hyperfine.out_4cpu"
echo "=== COMPUTED KCl:O2- G-TENSOR ==="
grep -A 6 "Delta g total" g.out || tail -n 20 g.out
echo "=== REF KCl:O2- G-TENSOR ==="
grep -A 6 "Delta g total" "${HOME}/qe_gipaw_build/qe-gipaw/tests/EPR/KCl_O2-gtensor.out_4cpu" || true
