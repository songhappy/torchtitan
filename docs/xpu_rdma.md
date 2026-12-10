# GRPO on Intel XPU with RDMA transport (Aurora, torch 2.15)

End-to-end GRPO with upstream torchtitan main (Monarch, vLLM, FSDP2) on Aurora (Intel GPU Max 1550, 12 tiles per
node), torch 2.15.0 and oneCCL 2022. The trainer's weights and the rollouts move by one-sided RDMA reads over HPE
Slingshot: PyTorch's `torch.distributed._transport` with NIXL's LIBFABRIC plugin on `cxi`, CPU memory to CPU memory.
This branch is upstream main `bcbaa6ef6` plus this guide and `scripts/rl/xpu/`; no torchtitan code changes. Gaps vs
CUDA: [xpu_rl_roadmap.md](xpu_rl_roadmap.md).

## Quick start

With the environment built ([Environment setup](#environment-setup)) and the shell set up ([Running](#running)), from
this checkout:

```bash
python -m torchtitan.rl.actors.monarch.launcher.submit --module aurora_rdma_recipes \
    --config rl_grpo_qwen3_0_6b_flex_pbs_rdma_1n   # 1 node, 10 steps
tail -f outputs/rl/pbs/<job>.OU
```

Expect ten `Train | Step: N` lines, then delete the job ([A healthy run](#a-healthy-run)).

## Environment setup

One conda env, `rl_xpu`. Build on a UAN, not a compute node. Needs miniforge3 in `$HOME/miniforge3`. Every repo is
upstream:

| Repo | Commit | Notes |
|---|---|---|
| pytorch/torchtitan | main `bcbaa6ef6` | this branch: + this guide and `scripts/rl/xpu/` |
| vllm&#8209;project/vllm | `v0.34.0` | + [vllm#69044](https://github.com/vllm-project/vllm/pull/69044) (3 lines, open): XPU accepts `FLEX_ATTENTION`, which torchtitan main requires off CUDA |
| meta&#8209;pytorch/monarch | main `a807d10b0` | built from source |
| pytorch/pytorch | main `d731297dcc1` | only `torch/distributed/_transport`, copied over torch 2.15.0 |
| ai&#8209;dynamo/nixl | main `8f1e6d8f` | LIBFABRIC plugin only |

`scripts/rl/xpu/` adds what upstream does not have for Aurora:

| File | What |
|---|---|
| `env_torch215.sh` | oneAPI 2026.1 and gcc modules, `ZE_FLAT_DEVICE_HIERARCHY=FLAT`, thread caps |
| `sitecustomize.py` | loaded in every process (`PYTHONPATH`): the `nixl` transport uses NIXL's LIBFABRIC plugin (upstream's default is UCX); torch main's `torch.distributed.functional_collectives`, which torchtitan main imports, maps to torch 2.15's `_functional_collectives` |
| `aurora_rdma_recipes.py` | the PBS recipes (12 tiles per node) |
| `vllm_69044_on_v0.34.0.diff` | vllm#69044 on v0.34.0 |

### Changes from the TorchStore guide (`xpu_torch215.md`, branch `rl-xpu-aurora-torch215`)

| Layer | TorchStore guide | This guide |
|---|---|---|
| torchtitan | 10-27 main + XPU RL commits, `run_grpo.sh` + `job_launcher.py` | **upstream main `bcbaa6ef6`**, upstream's `PBSLauncher` |
| Weights | TorchStore `xpu-all` (fork), XCCL | **`ModelStateDictTransport`**, NIXL RDMA |
| Rollouts | Monarch messages | **`RDMAMicrobatch`**, NIXL RDMA |
| vLLM | main `083060d04` | **`v0.34.0` + vllm#69044** |
| vllm&#8209;xpu&#8209;kernels | 0.1.15.4 from source (~3 h) | **0.1.17 wheel** |
| Monarch | main `a0c586486` | main `a807d10b0` |
| New | -- | PyTorch main's `_transport`, NIXL from source |
| Unchanged | torch 2.15.0 / torchvision 0.29.2, triton-xpu 3.9.0, oneAPI 2026.1, oneCCL 2022.1.2 | |
| Validation | smoke, basic regression, generator scaling, larger models | 1 and 8 nodes (the other sets have no RDMA recipes yet) |

```bash
git clone -b rl-xpu-aurora-torch215_rdma https://github.com/songhappy/torchtitan.git $HOME/git/torchtitan_rdma
export TORCHTITAN_DIR=$HOME/git/torchtitan_rdma R=$HOME/git/rl_xpu
mkdir -p $R $TORCHTITAN_DIR/assets/hf
ln -sfn /flare/Aurora_deployment/intel/models/Qwen3-0.6B $TORCHTITAN_DIR/assets/hf/   # the recipes read assets/hf/<name>
```

### 1. Conda env and toolchain

```bash
source $TORCHTITAN_DIR/scripts/rl/xpu/env_torch215.sh   # oneAPI 2026.1, gcc, ZE_FLAT_DEVICE_HIERARCHY=FLAT
eval "$($HOME/miniforge3/bin/conda shell.bash hook)"
conda create -y -n rl_xpu python=3.12 && conda activate rl_xpu
conda install -y -c conda-forge rust=1.97.1   # for Monarch
```

Do not source a oneAPI 2025.x environment in the same shell (two SYCL runtimes segfault).

### 2. torch 2.15.0, Triton and vLLM's other requirements (~10 min)

vLLM 0.34's `requirements/xpu.txt` pins torch 2.15.0, triton 3.9.0+xpu and vllm-xpu-kernels 0.1.17:

```bash
cd $R && git clone -b v0.34.0 https://github.com/vllm-project/vllm.git
git -C vllm apply $TORCHTITAN_DIR/scripts/rl/xpu/vllm_69044_on_v0.34.0.diff
pip install -r $R/vllm/requirements/xpu.txt
conda deactivate && conda activate rl_xpu   # required, see below
```

The re-activation is required: the `oneccl` wheel's activation hooks put the env's `lib/` first on
`LD_LIBRARY_PATH`; without it `import torch` fails (`undefined symbol: urGraphGetIdExp`).

### 3. vLLM

```bash
(cd $R/vllm && VLLM_TARGET_DEVICE=xpu VLLM_REQUIRE_RUST_FRONTEND=1 pip install -e . --no-deps --no-build-isolation)
```

### 4. TorchTitan deps

```bash
pip install -r $TORCHTITAN_DIR/.ci/docker/requirements.txt -r $TORCHTITAN_DIR/.ci/docker/requirements-rl.txt
pip install --no-deps "git+https://github.com/meta-pytorch/torchstore.git@main" \
    "git+https://github.com/thinking-machines-lab/batch_invariant_ops.git@main"   # imported by torchtitan
```

TorchStore is installed because torchtitan imports it; weights do not go through it. Step 5 replaces the
`torchmonarch` wheel with the source build.

### 5. Monarch (~20-30 min)

```bash
cd $R && git clone https://github.com/meta-pytorch/monarch.git && cd monarch && git checkout a807d10b0
GCC=/opt/aurora/26.181.0/spack/unified/1.1.1/install/linux-x86_64/gcc-13.4.0-22p27zg/bin
LLVM=/opt/aurora/26.181.0/spack/unified/1.1.1/install/linux-x86_64/llvm-develop-git.87717bf-7gy6r7k
pip install "setuptools-rust>=1.9.0"
CARGO_BUILD_JOBS=16 RUSTC_BOOTSTRAP=1 USE_TENSOR_ENGINE=0 \
PROTOC=$(python -c "import torch, os; print(os.path.dirname(torch.__file__))")/bin/protoc \
CC=$GCC/gcc CXX=$GCC/g++ CXXFLAGS="-D_GLIBCXX_USE_CXX11_ABI=1" CARGO_TARGET_X86_64_UNKNOWN_LINUX_GNU_LINKER=$GCC/gcc \
LIBCLANG_PATH=$LLVM/lib BINDGEN_EXTRA_CLANG_ARGS="-I$LLVM/lib/clang/23/include" \
    pip install -e . --no-deps --no-build-isolation
pip install pyzmq pyarrow requests numpy pyre-extensions "typing-extensions>=4.12" cloudpickle lark tabulate \
    opentelemetry-api clusterscope "flask>=2.0" xxhash py-spy aiohttp pytest
```

The variables select GNU gcc 13.4 and libclang from Aurora's spack and torch's `protoc`. Rebuild Monarch after any
torch change.

### 6. PyTorch main's `_transport`

torch 2.15.0's `_transport` connects to one peer only:

```bash
cd $R && git clone --filter=blob:none --sparse https://github.com/pytorch/pytorch.git
git -C pytorch sparse-checkout set torch/distributed/_transport && git -C pytorch checkout d731297dcc1
T=$(python -c "import torch, os; print(os.path.dirname(torch.__file__))")/distributed/_transport
rm -rf $T && cp -r $R/pytorch/torch/distributed/_transport $T
```

### 7. NIXL with its LIBFABRIC plugin (~10 min)

Built with gcc against Cray libfabric; the PyPI wheel's LIBFABRIC plugin links CUDA.

```bash
cd $R && git clone https://github.com/ai-dynamo/nixl.git && git -C nixl checkout 8f1e6d8f
LF=$(ls -d /opt/cray/libfabric/*/ | sort -V | tail -1); LF=${LF%/}
$HOME/miniforge3/bin/conda create -y -n nixl_build -c conda-forge --override-channels \
    python=3.12 meson ninja pkg-config "libabseil>=20240116" taskflow ucx gflags gtest pybind11
B=$HOME/miniforge3/envs/nixl_build
LA="-L$LF/lib64 -Wl,-rpath,$LF/lib64 -L$B/lib -Wl,-rpath,$B/lib"
pip install "meson-python>=0.19" pybind11 patchelf pyyaml
cd $R/nixl && PATH=$B/bin:$PATH CC=gcc CXX=g++ CPPFLAGS=-I$B/include \
    PKG_CONFIG_PATH=$B/lib/pkgconfig:$B/share/pkgconfig:$LF/lib64/pkgconfig \
    $CONDA_PREFIX/bin/python -m pip install --no-build-isolation --no-deps -Cbuild-dir=build \
    -Csetup-args=-Denable_plugins=LIBFABRIC -Csetup-args=-Dlibfabric_path=$LF -Csetup-args=-Dwerror=false \
    -Csetup-args=-Dbuild_examples=false -Csetup-args=-Dwith_trace=false -Csetup-args=-Ducx_path=$B \
    "-Csetup-args=-Dcpp_link_args=$LA" "-Csetup-args=-Dc_link_args=$LA" .
pip install --no-deps --no-build-isolation ./build/src/bindings/python/nixl-meta   # `nixl`, what PyTorch imports
```

Keep `nixl_build`: NIXL links its Abseil. gcc, not icpx (icpx `-Werror` trips on NIXL's struct/class mismatches).

### Reference versions (`pip list` of the validated env)

| Component | Version | Commit | Install |
|---|---|---|---|
| torchtitan | source tree | this branch (main `bcbaa6ef6`) | -- |
| Monarch&nbsp;(`torchmonarch`) | 0.9.0.dev0 | `a807d10b0` | editable Rust build (step 5) |
| vLLM | 0.34.1.dev0+g62d4bc3c7.xpu | `v0.34.0` + vllm#69044 | editable (step 3) |
| vllm&#8209;xpu&#8209;kernels | 0.1.17 | -- | wheel (step 2) |
| NIXL | 1.6.0 | `8f1e6d8f` | from source (step 7) |
| torch&nbsp;/&nbsp;torchvision | 2.15.0+xpu / 0.29.2+xpu | -- | wheels (step 2); `_transport` from PyTorch `d731297dcc1` (step 6) |
| triton-xpu / oneccl / intel-sycl-rt / oneAPI | 3.9.0 / 2022.1.2 / 2026.1.2 / 2026.1 | -- | with torch; oneAPI module |

Others: python 3.12, transformers 5.22.2, datasets 5.2.0, huggingface_hub 2.6.0, spmd_types 0.3.1, renderers 0.3.0,
torchstore 0.0.0.dev0 (imported only).

### Check the env

```bash
python -c "import torch, vllm, monarch, nixl, torch.distributed._transport.nixl; print(torch.__version__, vllm.__version__)"
```

Expect `2.15.0+xpu 0.34...` (`torch.xpu.is_available()` is False on a UAN). Runs are offline: cache the dataset once:

```bash
python -c "import datasets; datasets.load_dataset('kalomaze/alphabetic-arxiv-authors-it1', split='train')"
```

Then run [Validation](#validation) 1: it proves vLLM's kernels, Monarch across procs and the RDMA path.

## Running

In every shell that submits (`qsub -V` carries it to the nodes):

```bash
export TORCHTITAN_DIR=$HOME/git/torchtitan_rdma R=$HOME/git/rl_xpu
source $TORCHTITAN_DIR/scripts/rl/xpu/env_torch215.sh
eval "$($HOME/miniforge3/bin/conda shell.bash hook)" && conda activate rl_xpu
LF=$(ls -d /opt/cray/libfabric/*/ | sort -V | tail -1); LF=${LF%/}
export LD_LIBRARY_PATH=$LF/lib64:$LD_LIBRARY_PATH FI_PROVIDER_PATH=$LF/lib64/libfabric FI_PROVIDER=cxi
export CCL_OFI_LIBRARY_PATH=$LF/lib64/libfabric.so.1 CCL_ATL_TRANSPORT=ofi CCL_ATL_OFI_PROVIDER=cxi GLOO_SOCKET_IFNAME=hsn0
export FI_CXI_DEFAULT_CQ_SIZE=131072 FI_CXI_OVFLOW_BUF_SIZE=8388608 FI_CXI_CQ_FILL_PERCENT=20
export CCL_ALLREDUCE_SCALEOUT=direct CCL_BCAST=double_tree CCL_SYCL_BROADCAST_SCALEOUT_THRESHOLD=0
export SYCL_UR_USE_LEVEL_ZERO_V2=1 EnableImplicitScaling=0 NEOReadDebugKeys=1
export PYTORCH_ALLOC_CONF=expandable_segments:False PYTORCH_CUDA_ALLOC_CONF=expandable_segments:False
export HF_DATASETS_OFFLINE=1 HF_HUB_OFFLINE=1 WANDB_MODE=disabled
export HYPERACTOR_HOST_SPAWN_READY_TIMEOUT=300s HYPERACTOR_MESH_PROC_SPAWN_MAX_IDLE=300s
export ZE_AFFINITY_MASK=$(seq -s, 0 11) ZE_ENABLE_PCI_ID_DEVICE_ORDER=1
unset CCL_OP_SYNC CCL_WORKER_AFFINITY HOSTNAME
# PBS resets LD_LIBRARY_PATH and TMPDIR on the nodes: every node runs python through this wrapper.
printf '#!/bin/bash\nexport LD_LIBRARY_PATH=%s TMPDIR=/tmp\nulimit -c 0\nexec %s "$@"\n' "$LD_LIBRARY_PATH" "$(command -v python)" \
    > $R/python_exe.sh && chmod +x $R/python_exe.sh
cd $TORCHTITAN_DIR && export TORCHTITAN_PYTHON_EXE=$R/python_exe.sh PBS_ACCOUNT=<project> \
    PYTHONPATH=$TORCHTITAN_DIR/scripts/rl/xpu:$TORCHTITAN_DIR
```

Then submit (`--dry-run` prints the layout without submitting):

```bash
python -m torchtitan.rl.actors.monarch.launcher.submit --module aurora_rdma_recipes \
    --config rl_grpo_qwen3_0_6b_flex_pbs_rdma_1n   # or _8n
```

| Recipe | Layout | Queue |
|---|---|---|
| `rl_grpo_qwen3_0_6b_flex_pbs_rdma_1n` | 1 node: trainer FSDP 6 + 6 generators | `debug`, 30 min |
| `rl_grpo_qwen3_0_6b_flex_pbs_rdma_8n` | 4 trainer nodes (HSDP 4 x 12) + 4 generator nodes (48 generators) | `debug-scaling`, 45 min |

Qwen3-0.6B (flex attention), 64 samples per step, 10 steps, load-only checkpoint, no validation. Queues (per user):
`debug` and `debug-scaling` 1 running + 1 queued.

## A healthy run

The log is `outputs/rl/pbs/<job>.OU`. Delete the job once `Train | Step: 10` is logged: teardown can hang and hold the
nodes.

- every step logs `Train | Step: N`; errors after step 10 (`generator is closed; cannot call generate`,
  `CancelledError`) are teardown, not failures;
- loss within +-0.006, `rollout_reward/_mean` between 0.1 and 0.45;
- the trainer's `blocking_generator_pull_model_state_dict` ratio ~0: generators fetch weights while the trainer steps;
- the transfers run over RDMA, counted in the log:

```bash
grep -c "Backend LIBFABRIC was instantiated" outputs/rl/pbs/<job>.OU   # 1 node: 19, 8 nodes: 145 (1 batcher, 2 per trainer rank, 1 per generator)
grep -c "Backend UCX" outputs/rl/pbs/<job>.OU                          # 0
```

## Validation

Two runs, in order, on the env you built. Throughput is the median `tokens_per_second_full_step` of steps 3-10; single
steps swing 600-8000 (generation-bound).

### 1. One node (~15 min)

| Run | Recipe | Steps | Trainer mesh | Generator mesh | Expect |
|---|---|---|---|---|---|
| 1&nbsp;node | `rl_grpo_qwen3_0_6b_flex_pbs_rdma_1n` | 10 | 1 x 6 (tiles 0-5) | 6 x 1 (tiles 6-11) | 2100-2500 tokens/s; weight fetch per generator ~0.10 s |

### 2. Eight nodes (~20 min)

| Run | Recipe | Steps | Trainer mesh | Generator mesh | Expect |
|---|---|---|---|---|---|
| 8&nbsp;nodes | `rl_grpo_qwen3_0_6b_flex_pbs_rdma_8n` | 10 | 4 x 12 (nodes 1-4) | 48 x 1 (nodes 5-8) | ~2600 tokens/s; weight fetch per generator ~0.14 s (1.5 GB, ~11 GB/s) |

### What to report

Per run: job id, steps reached, median tokens/s, the two `grep -c` counts, pass / fail, and the log of any failure;
any build step that failed or needed a change; `pip list` of the env.

## XPU settings and why

| Setting | Why |
|---|---|
| `sitecustomize.py` on `PYTHONPATH` | upstream asks for the `nixl` transport, whose default plugin is UCX; Slingshot needs LIBFABRIC |
| `FI_PROVIDER=cxi` | libfabric uses only Slingshot's `cxi`, never tcp |
| `expandable_segments:False` | torchtitan RL turns expandable segments on; they invalidate the USM pointers oneCCL registers, and the trainer's first barrier segfaults |
| `EnableImplicitScaling=0 NEOReadDebugKeys=1` | cxi rejects Level Zero memory registration otherwise |
| `CCL_OP_SYNC` unset | makes large cross-node `all_reduce` a silent no-op ([oneCCL#223](https://github.com/uxlfoundation/oneCCL/issues/223)) |
| `CCL_WORKER_AFFINITY` unset | oneCCL 2022 aborts communicator init on an explicit list |
| `CCL_SYCL_BROADCAST_SCALEOUT_THRESHOLD=0` | oneCCL's SYCL scale-out broadcast sends nothing from tiles 1+ ([oneCCL#222](https://github.com/uxlfoundation/oneCCL/issues/222)) |
| `SYCL_UR_USE_LEVEL_ZERO_V2=1` | the v1 Level Zero adapter aborts about once per 100-150 steps |
| `ZE_FLAT_DEVICE_HIERARCHY=FLAT` (`env_torch215.sh`) | one device per tile; the oneAPI 2026.1 module sets COMPOSITE |
| thread caps (`env_torch215.sh`) | PBS allows 8192 tasks per node |
| `TMPDIR=/tmp` (wrapper) | PBS's `TMPDIR` makes Monarch's unix socket paths too long ([monarch#5415](https://github.com/meta-pytorch/monarch/issues/5415)) |
| `--cpu-bind=none` (recipes) | PALS otherwise pins each Monarch worker and every proc it forks to one core |
| `ulimit -c 0` (wrapper) | teardown aborts would write ~10 GB cores |

## Known issues

| Symptom | Fix |
|---|---|
| `No module named 'torch.distributed.functional_collectives'` | `scripts/rl/xpu` missing from `PYTHONPATH` |
| `NIXL plugin 'UCX' is unavailable` | same: `sitecustomize.py` not loaded |
| generator: `Invalid attention backend for xpu` | vllm#69044 not applied (step 2) |
| trainer `Killed(sig=11)` after "Synchronizing and adjusting timeout" | `expandable_segments:False` missing |
| `libsycl.so.9: undefined symbol: urGraphGetIdExp` | build: re-activate the env after step 2; job log: the nodes lost `LD_LIBRARY_PATH`, set `TORCHTITAN_PYTHON_EXE` |
| "path must fit within SUN_LEN" | the nodes lost `TMPDIR`: set `TORCHTITAN_PYTHON_EXE` |
| "transport is already connected" | stock torch 2.15.0 `_transport`: redo step 6 |
| vLLM "not enough free memory" at startup | usually a stale memory report; resubmit |
| `bit_wise/logprob_diff/max` 0.5-7.2 (1 node, 12-10) | open; loss and reward normal |

## XPU memory to XPU memory (not upstream)

Upstream reads CPU -> CPU only. Weights XPU -> XPU (measured 2026-12-03: same tokens/s as CPU -> CPU at 0.6B; one XPU
tile reads at ~21 GB/s, CPU memory stripes over all 8 NICs at ~127 GB/s) need two pieces that are not upstream:

| Piece | Where |
|---|---|
| NIXL's LIBFABRIC plugin with Level Zero (`FI_HMEM_ZE`) | [songhappy/nixl](https://github.com/songhappy/nixl/tree/cxi-write-no-remote-cq-data) `cxi-write-no-remote-cq-data` `3b572a10`: Intel's series (intel-staging/nixl, not merged into ai-dynamo/nixl) + a cxi write fix; build as step 7 |
| torchtitan staging and prefetching weights in accelerator memory | not in main ([torchtitan#6070](https://github.com/pytorch/torchtitan/issues/6070)) |

GRPO uses one-sided reads only, for weights and rollouts; no RDMA writes.
