#!/bin/bash
# oneAPI 2026.1 toolchain and thread caps for GRPO on Aurora (torch 2.15.0+xpu,
# libsycl.so.9); sourced by docs/xpu_rdma.md before building and before submitting.
# Never mix it with a oneAPI 2025.x environment: two SYCL runtimes in one process
# segfault in sycl::device::get_backend().
module reset 2>/dev/null || true
module load oneapi/release/2026.1.0 gcc/14.3.0 2>/dev/null || true
if ! icpx --version 2>/dev/null | head -1 | grep -q "2026\.1"; then
    echo "ERROR: env_torch215.sh expected icpx 2026.1, got: $(icpx --version 2>&1 | head -1)"
fi
# The 2026.1 module sets ZE_FLAT_DEVICE_HIERARCHY=COMPOSITE (one device per card);
# the recipes assume FLAT: 12 tiles per node, one per GPU rank.
export ZE_FLAT_DEVICE_HIERARCHY=FLAT
unset ZE_ENABLE_API_TRACING ZE_ENABLE_PCI_ID_DEVICE_ORDER

# The PBS job cgroup caps tasks (processes + threads) at 8192 per node. OMP,
# OpenBLAS and Monarch's tokio pools size themselves to the core count (~440
# threads per process), which a full node of RL procs exceeds (EAGAIN, then
# SIGSEGV or a hang). Capped, a process costs ~13 threads. PBS exports
# OMP_NUM_THREADS=208, so the opt-outs use TITAN_XPU_* names.
export OMP_NUM_THREADS=${TITAN_XPU_OMP_NUM_THREADS:-8}
export MKL_NUM_THREADS=${TITAN_XPU_MKL_NUM_THREADS:-$OMP_NUM_THREADS}
export OPENBLAS_NUM_THREADS=${TITAN_XPU_OPENBLAS_NUM_THREADS:-1}
export TOKIO_WORKER_THREADS=${TITAN_XPU_TOKIO_WORKER_THREADS:-4}
