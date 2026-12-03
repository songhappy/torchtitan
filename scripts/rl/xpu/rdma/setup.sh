#!/bin/bash
# Login node, after env A exists (docs/xpu_torch215.md "Environment setup"). Idempotent; each step skips what exists.
#   bash setup.sh clone   repos at the validated commits (~15 min)
#   bash setup.sh env     env B = clone of env A + torchtitan main's deps + vLLM B + Monarch B (~40 min)
#   bash setup.sh nixl    NIXL with its LIBFABRIC plugin + backend nixl_lf + the _transport overlay (~10 min)
#   RDMA_NIXL_VARIANT=intel bash setup.sh clone nixl   Intel's NIXL instead (needed only for XPU memory)
#   bash setup.sh         all three
set -eu
source "$(dirname "$(readlink -f "$0")")/env.sh"
STEP=${1:-all}

clone() {  # <dir> <url> <commit> [branch]
    local dir=$RDMA_ROOT/$1 url=$2 commit=$3 branch=${4:-}
    [ -d "$dir" ] && { echo "keep $1 ($(git -C "$dir" rev-parse --short HEAD))"; return; }
    git clone -q ${branch:+-b "$branch"} "$url" "$dir"
    git -C "$dir" -c advice.detachedHead=false checkout -q "$commit"
    echo "cloned $1 at $commit"
}

step_clone() {
    mkdir -p "$RDMA_ROOT"
    # torchtitan main 5b5553f47 + pytorch/torchtitan#6163 at 86dfb4ff7 (rollouts over torch.distributed._transport).
    # #6163's newer heads hardcode backend "nixl" (UCX, no cxi): keep 86dfb4ff7.
    if [ ! -d "$RDMA_TT" ]; then
        git clone -q https://github.com/pytorch/torchtitan.git "$RDMA_TT"
        git -C "$RDMA_TT" fetch -q origin "pull/6163/head"
        git -C "$RDMA_TT" checkout -q -b rdma-6163 86dfb4ff7
        git -C "$RDMA_TT" -c user.name=rdma -c user.email=rdma@localhost merge -q --no-edit 5b5553f47 -m "merge main"
        echo "tt_up6163: #6163 86dfb4ff7 + main 5b5553f47"
    fi
    mkdir -p "$RDMA_TT/assets/hf" && ln -sfn "$RDMA_MODEL" "$RDMA_TT/assets/hf/Qwen3-0.6B"
    # vLLM at torchtitan main's pin + XPU FLEX_ATTENTION (vllm-project/vllm#69044) + per-region recompile_limit.
    if [ ! -d "$RDMA_ROOT/vllm-ttmain" ]; then
        clone vllm-ttmain https://github.com/vllm-project/vllm.git 9f03b510c
        git -C "$RDMA_ROOT/vllm-ttmain" apply "$RDMA_DIR/vllm_9f03b510c_xpu_flex.diff"
    fi
    # Monarch main + meta-pytorch/monarch#5414 (PBSJob workdir).
    clone monarch-pbs-workdir https://github.com/songhappy/monarch.git f44d8a15d pbs-workdir
    # torch.distributed._transport from PyTorch main + #204313 + #207192; only that package (sparse, blobless).
    if [ ! -d "$RDMA_T3" ]; then
        git clone -q --filter=blob:none --no-checkout -b nixl-transport-xpu-stream-l0 \
            https://github.com/songhappy/pytorch.git "$RDMA_T3"
        git -C "$RDMA_T3" sparse-checkout set torch/distributed/_transport
        git -C "$RDMA_T3" -c advice.detachedHead=false checkout -q 7941d70da6d
        echo "pytorch-t3: 7941d70da6d (torch/distributed/_transport only)"
    fi
    # NIXL. upstream: ai-dynamo 5c30b06c + one line for HPE Cray libfabric 2.3.1 (reports 2.3, has no device.rocr).
    # intel: ai-dynamo ca2946d0 + Intel's Level Zero series (xe 1.14/1.15) + a cxi write fix (XPU memory).
    if [ "$RDMA_NIXL_VARIANT" = intel ]; then
        clone nixl-intel https://github.com/songhappy/nixl.git 3b572a10 cxi-write-no-remote-cq-data
    elif [ ! -d "$RDMA_NIXL" ]; then
        clone nixl-upstream https://github.com/ai-dynamo/nixl.git 5c30b06c
        git -C "$RDMA_NIXL" apply "$RDMA_DIR/nixl_5c30b06c_cray_libfabric_2.3.1.diff"
    fi
}

step_env() {
    source "$RDMA_TOOLCHAIN" >/dev/null 2>&1 || true
    eval "$("$RDMA_CONDA_BASE/bin/conda" shell.bash hook)"
    [ -d "$RDMA_CONDA_BASE/envs/$RDMA_ENV_B" ] || conda create -y -q --clone "$RDMA_ENV_A" -n "$RDMA_ENV_B"
    conda activate "$RDMA_ENV_B"
    # torchtitan main's requirements.txt pins (5b5553f47) that env A does not meet.
    pip install -q "datasets==5.2.0" "expecttest==0.3.0" "math-verify==0.9.0" \
        "torch_remat @ git+https://github.com/meta-pytorch/remat.git@6c05e8d8d6895a60dcc02674af0774b28155b5af"
    pip install -q --no-deps \
        "attn-gym @ git+https://github.com/meta-pytorch/attention-gym.git@755691f3fe5da772a6e4023ea08bbb4db8173b49"
    # vLLM B, editable (the clone still points at env A's vLLM tree).
    pip uninstall -y -q vllm || true
    (cd "$RDMA_ROOT/vllm-ttmain" && VLLM_TARGET_DEVICE=xpu VLLM_REQUIRE_RUST_FRONTEND=1 \
        pip install -q -e . --no-deps --no-build-isolation)
    conda deactivate && conda activate "$RDMA_ENV_B"   # oneccl's activation hooks (docs/xpu_torch215.md step 2)
    # Monarch B: the commands of docs/xpu_torch215.md step 5, on the pbs-workdir checkout.
    local gcc=/opt/aurora/26.181.0/spack/unified/1.1.1/install/linux-x86_64/gcc-13.4.0-22p27zg/bin
    local llvm=/opt/aurora/26.181.0/spack/unified/1.1.1/install/linux-x86_64/llvm-develop-git.87717bf-7gy6r7k
    (cd "$RDMA_ROOT/monarch-pbs-workdir" && CARGO_BUILD_JOBS=16 RUSTC_BOOTSTRAP=1 USE_TENSOR_ENGINE=0 \
        PROTOC="$(python -c 'import torch, os; print(os.path.dirname(torch.__file__))')/bin/protoc" \
        CC=$gcc/gcc CXX=$gcc/g++ CXXFLAGS="-D_GLIBCXX_USE_CXX11_ABI=1" CARGO_TARGET_X86_64_UNKNOWN_LINUX_GNU_LINKER=$gcc/gcc \
        LIBCLANG_PATH=$llvm/lib BINDGEN_EXTRA_CLANG_ARGS="-I$llvm/lib/clang/23/include" \
        pip install -q -e . --no-deps --no-build-isolation)
    python - <<'PYEOF'
import importlib.metadata as m
for p in ("torch", "vllm", "torchmonarch", "datasets", "attn_gym", "torch_remat"):
    print(f"{p:14s} {m.version(p)}")
PYEOF
}

step_nixl() {
    local n=$RDMA_NIXL e=$RDMA_CONDA_BASE/envs/nixl_build l=$RDMA_LIBFABRIC s=$RDMA_NIXL_SITE
    [ -e "$l/lib64/libfabric.so.1" ] || { echo "ERROR: no Cray libfabric at $l"; exit 1; }
    # Build tools in their own env (a recent Abseil), so the run envs do not change.
    [ -d "$e" ] || "$RDMA_CONDA_BASE/bin/conda" create -y -q -n nixl_build -c conda-forge --override-channels \
        python=3.12 meson ninja pkg-config "libabseil>=20240116" taskflow ucx gflags gtest pybind11
    source "$RDMA_TOOLCHAIN" >/dev/null 2>&1 || true
    local la="-L$l/lib64 -Wl,-rpath,$l/lib64 -L$e/lib -Wl,-rpath,$e/lib"
    (cd "$n" && rm -rf build-xpu && export PATH=$e/bin:$PATH CC=gcc CXX=g++ CPPFLAGS="-I$e/include" \
        PKG_CONFIG_PATH=$e/lib/pkgconfig:$e/share/pkgconfig:$l/lib64/pkgconfig &&
        # GCC, not icpx (icpx -Werror trips on struct/class mismatches); -Dwerror=false for Abseil deprecations.
        meson setup build-xpu -Dwerror=false -Denable_plugins=LIBFABRIC -Dlibfabric_path="$l" -Dbuild_examples=false \
            -Dwith_trace=false -Ducx_path="$e" -Dcpp_link_args="$la" -Dc_link_args="$la" && ninja -C build-xpu)
    rm -rf "$s"; mkdir -p "$s/nixl"
    cp "$n"/src/api/python/{_api.py,__init__.py,logging.py} "$s/nixl/"
    cp "$n"/build-xpu/src/bindings/python/_{bindings,utils}.cpython-312-x86_64-linux-gnu.so "$s/nixl/"
    # Like the wheel's meta-package: expose the bindings' symbols as nixl.<name> (PyTorch's NIXL adapter checks them).
    printf '\nfrom . import _bindings as _nixl_bindings\n\nfor _name in dir(_nixl_bindings):\n    if not _name.startswith("__"):\n        globals().setdefault(_name, getattr(_nixl_bindings, _name))\n' >> "$s/nixl/__init__.py"
    find "$n/build-xpu" -name "*.so" -not -path "*/bindings/*" -printf "%h\n" | sort -u | tr "\n" ":" > "$s/libdirs.txt"
    # Backend "nixl_lf" through the torch.distributed.transports entry point.
    local b=$RDMA_CACHE/nixl_lf_site; rm -rf "$b"; mkdir -p "$b/nixl_lf_backend-0.0.1.dist-info"
    cp "$RDMA_DIR/nixl_lf.py" "$b/"
    printf 'Metadata-Version: 2.1\nName: nixl_lf_backend\nVersion: 0.0.1\n' > "$b/nixl_lf_backend-0.0.1.dist-info/METADATA"
    printf '[torch.distributed.transports]\nnixl_lf = nixl_lf:factory\n' > "$b/nixl_lf_backend-0.0.1.dist-info/entry_points.txt"
    mkdir -p "$RDMA_CACHE/overlay" && cp "$RDMA_DIR/transport_overlay.py" "$RDMA_CACHE/overlay/sitecustomize.py"
    echo "NIXL built in $n/build-xpu; add-ons in $RDMA_CACHE"
}

case $STEP in
    clone) step_clone ;; env) step_env ;; nixl) step_nixl ;;
    all) step_clone; step_env; step_nixl ;;
    *) echo "usage: setup.sh [clone|env|nixl|all]" >&2; exit 2 ;;
esac
