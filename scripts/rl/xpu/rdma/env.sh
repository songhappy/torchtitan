# Settings and per-node environment for the RDMA transport tests (docs/xpu_rdma_transport.md).
# Sourced by setup.sh, the PBS scripts and python_env.sh. Override any default before sourcing.
RDMA_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
export RDMA_ROOT=${RDMA_ROOT:-$HOME/git}                # where setup.sh clones the repos
export RDMA_CONDA_BASE=${RDMA_CONDA_BASE:-$HOME/miniforge3}
export RDMA_ENV_A=${RDMA_ENV_A:-monarch_t215}           # built from docs/xpu_torch215.md
export RDMA_ENV_B=${RDMA_ENV_B:-monarch_t215_main}      # setup.sh env: a clone of env A + torchtitan main's deps
export RDMA_CACHE=${RDMA_CACHE:-$HOME/.cache/xpu_rdma}  # NIXL Python package, backend nixl_lf, _transport overlay
export RDMA_MODEL=${RDMA_MODEL:-/flare/Aurora_deployment/intel/models/Qwen3-0.6B}
export RDMA_TOOLCHAIN=${RDMA_TOOLCHAIN:-$RDMA_DIR/../env_torch215.sh}  # oneAPI 2026.1 (this branch)
# NIXL: upstream (default; host memory, what GRPO uses) or intel (Intel's Level Zero series; also XPU memory).
export RDMA_NIXL_VARIANT=${RDMA_NIXL_VARIANT:-upstream}
export RDMA_NIXL=$RDMA_ROOT/nixl-$RDMA_NIXL_VARIANT RDMA_NIXL_SITE=$RDMA_CACHE/nixl_site_$RDMA_NIXL_VARIANT
export RDMA_TT=$RDMA_ROOT/tt_up6163 RDMA_T3=$RDMA_ROOT/pytorch-t3
L=$(ls -d /opt/cray/libfabric/*/ 2>/dev/null | sort -V | tail -1); export RDMA_LIBFABRIC=${RDMA_LIBFABRIC:-${L%/}}

rdma_activate() {  # toolchain, env B, Cray libfabric, oneCCL over cxi, NIXL + nixl_lf + the _transport overlay
    # shellcheck disable=SC1090
    source "$RDMA_TOOLCHAIN" >/dev/null 2>&1
    eval "$("$RDMA_CONDA_BASE/bin/conda" shell.bash hook)" && conda activate "$RDMA_ENV_B"
    local lf=$RDMA_LIBFABRIC s=$RDMA_NIXL_SITE
    export LD_LIBRARY_PATH=$lf/lib64:$(cat "$s/libdirs.txt" 2>/dev/null)$LD_LIBRARY_PATH:$RDMA_CONDA_BASE/envs/nixl_build/lib
    export FI_PROVIDER_PATH=$lf/lib64/libfabric FI_PROVIDER=cxi GLOO_SOCKET_IFNAME=hsn0
    export CCL_OFI_LIBRARY_PATH=$lf/lib64/libfabric.so.1 CCL_ATL_TRANSPORT=ofi CCL_ATL_OFI_PROVIDER=cxi
    export FI_CXI_DEFAULT_CQ_SIZE=131072 FI_CXI_OVFLOW_BUF_SIZE=8388608 FI_CXI_CQ_FILL_PERCENT=20
    export CCL_ALLREDUCE_SCALEOUT=direct CCL_BCAST=double_tree CCL_SYCL_BROADCAST_SCALEOUT_THRESHOLD=0
    export SYCL_UR_USE_LEVEL_ZERO_V2=1
    unset CCL_OP_SYNC CCL_WORKER_AFFINITY HOSTNAME
    # Level Zero memory registration with cxi needs these (cxi rejects it otherwise); harmless for host memory.
    export EnableImplicitScaling=0 NEOReadDebugKeys=1
    # PBS's TMPDIR makes Monarch's unix socket paths too long (meta-pytorch/monarch#5415).
    export TMPDIR=/tmp
    # Expandable segments invalidate the USM pointers oneCCL registers; torch reads the CUDA name first.
    export PYTORCH_ALLOC_CONF=expandable_segments:False PYTORCH_CUDA_ALLOC_CONF=expandable_segments:False
    export HF_DATASETS_OFFLINE=1 HF_HUB_OFFLINE=1 WANDB_MODE=disabled
    export HYPERACTOR_HOST_SPAWN_READY_TIMEOUT=300s HYPERACTOR_MESH_PROC_SPAWN_MAX_IDLE=300s
    export NIXL_PLUGIN_DIR=$RDMA_NIXL/build-xpu/src/plugins/libfabric T5_TRANSPORT_OVERLAY=$RDMA_T3/torch/distributed
    export PYTHONPATH=$RDMA_CACHE/overlay:$s:$RDMA_CACHE/nixl_lf_site:$RDMA_DIR${PYTHONPATH:+:$PYTHONPATH}
}
