#!/usr/bin/env bash
set -euo pipefail
export PATH="${HOME}/qe_gipaw_env/bin:${PATH}"
export LD_LIBRARY_PATH="${HOME}/qe_gipaw_env/lib:${LD_LIBRARY_PATH:-}"
cd "${HOME}/qe_gipaw_build/qe-gipaw"
make -j1
ls -lh "${HOME}/qe_gipaw_build/q-e/bin/pw.x" "${HOME}/qe_gipaw_build/qe-gipaw/bin/gipaw.x"
