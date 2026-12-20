#!/usr/bin/env bash
set -euo pipefail

ENV_PREFIX="${HOME}/qe_gipaw_env"
BUILD_ROOT="${HOME}/qe_gipaw_build"
QE_DIR="${BUILD_ROOT}/q-e"
GIPAW_DIR="${BUILD_ROOT}/qe-gipaw"

export PATH="${ENV_PREFIX}/bin:${PATH}"
export LD_LIBRARY_PATH="${ENV_PREFIX}/lib:${LD_LIBRARY_PATH:-}"
export CPATH="${ENV_PREFIX}/include:${CPATH:-}"
export CC="${ENV_PREFIX}/bin/x86_64-conda-linux-gnu-gcc"
export CXX="${ENV_PREFIX}/bin/x86_64-conda-linux-gnu-g++"
export FC="${ENV_PREFIX}/bin/x86_64-conda-linux-gnu-gfortran"
export F77="${FC}"
export F90="${FC}"
export MPIF90="${FC}"

cd "${QE_DIR}"
echo "=== Building libfft serially (avoiding .mod race) ==="
make -C FFTXlib/src clean || true
make -j1 libfft

echo "=== Building pw.x (make -j4 pw) ==="
make -j4 pw

echo "=== Configuring QE-GIPAW 7.6 ==="
cd "${GIPAW_DIR}"
./configure --with-qe-source="${QE_DIR}"

echo "=== Building gipaw.x (make -j4) ==="
make -j4

ls -lh "${QE_DIR}/bin/pw.x" "${GIPAW_DIR}/bin/gipaw.x"
echo "=== BUILD COMPLETE ==="
