#!/usr/bin/env bash
# Reproducible isolated build script for Quantum ESPRESSO 7.6 + QE-GIPAW 7.6 in WSL2.
# Leaves the working conda-forge /opt/qe_env installation completely untouched.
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

echo "=== Configuring QE 7.6 (serial OpenMP, FFTW + OpenBLAS) ==="
cd "${QE_DIR}"
./configure \
  --disable-parallel \
  --enable-openmp \
  --with-internal-blas=no \
  --with-internal-lapack=no \
  --with-internal-fftw=yes \
  BLAS_LIBS="-L${ENV_PREFIX}/lib -Wl,-rpath,${ENV_PREFIX}/lib -lopenblas" \
  LAPACK_LIBS="-L${ENV_PREFIX}/lib -Wl,-rpath,${ENV_PREFIX}/lib -lopenblas" \
  FFLAGS="-O2 -fallow-argument-mismatch" \
  CFLAGS="-O2"

echo "=== Checking make.inc FFT flags ==="
grep -E "^(DFLAGS|FFLAGS|FFT_LIBS|BLAS_LIBS|LAPACK_LIBS)" make.inc || true

echo "=== Building pw.x (make -j4 pw) ==="
make -j4 pw

echo "=== Configuring QE-GIPAW 7.6 ==="
cd "${GIPAW_DIR}"
./configure --with-qe-source="${QE_DIR}"

echo "=== Building gipaw.x (make -j4) ==="
make -j4

ls -lh "${QE_DIR}/bin/pw.x" "${GIPAW_DIR}/bin/gipaw.x"
echo "=== BUILD COMPLETE ==="
