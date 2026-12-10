# XPU RL roadmap: GRPO on Intel XPU vs upstream CUDA

The gaps between upstream torchtitan RL (async GRPO: Monarch, TorchStore, vLLM, FSDP2) on CUDA and on Intel XPU, and
their status. Build, run and validate: [xpu_rdma.md](xpu_rdma.md) (weights and rollouts over RDMA, upstream main;
the TorchStore guide as sent on Nov 16: branch `rl-xpu-aurora-torch215`). Updated 2026-12-10.

| Phase | Goal |
|---|---|
| **0** | monarch hyperactor support on XPU; torchstore xccl backend support |
| **1** | Qwen3-0.6B GRPO end to end, 1-16 nodes |
| **2** | enable bigger models, more parallelism and advanced trainer/vllm features (trainer and generator) |
| **3** | RDMA weight transport; RDMA rollout transport. 3A CXI (Aurora), 3B BMG, 3C Crescent Island |
| **4** | Demonstrate numerical parity and competitive performance for RL using bigger models |


IDs are `<phase>-<repo><n>` (S stack, M Monarch, TS TorchStore, T torchtitan, V vLLM). Status: `done`,
`workaround`, `review` (done, PR open or local), `FAILS`, `todo`; dates 2026.

**State:** Qwen3-0.6B GRPO runs on Aurora up to 16 nodes x 12 tiles; Monarch's XPU support is upstream; TorchStore and
torchtitan's XPU and PBS PRs are merged (#5402, #5403); larger models run with workarounds; one-sided transfer works on Aurora (3A).

## Phase 0 -- each component on XPU

| # | Item | XPU now | Status | Upstream |
|---|---|---|---|---|
| 0&#8209;S1 | PyTorch with XPU | torch 2.15.0, triton-xpu 3.9.0 | done 11-09 | -- |
| 0&#8209;S2 | oneAPI / oneCCL | oneAPI 2026.1, oneCCL 2022.1.2 | done 11-09 | -- |
| 0&#8209;S3 | RMSNorm backward, large batches | fixed | done 09-14 | torch-xpu-ops #4790 (merged) |
| 0&#8209;S4 | oneCCL bugs: broadcast scale-out, worker affinity, concurrent communicator creation | workarounds (1-T27, 1-T6, 2-V1) | workaround | oneCCL #222-#225 (open) |
| 0&#8209;S5 | Segfault at exit after an XCCL group | harmless for GRPO | FAILS 11-04 | to file |
| 0&#8209;S6 | Same torch / vLLM as upstream main | vLLM main drops config torchtitan passes; we stay on vLLM `083060d04` | todo | torchtitan generator |
| 0&#8209;M1 | Monarch build without the tensor engine | builds | done 10-05 | -- |
| 0&#8209;M2 | Monarch actors on XPU devices | works | done 11-03 | #4307 (merged) |
| 0&#8209;M3 | Monarch on PBS clusters (`PBSJob`) | works | done 10-29 | #5067 (merged) |
| 0&#8209;TS1 | TorchStore on XPU, on upstream main | works | done 11-03 | -- |
| 0&#8209;TS3 | Host name from `TORCHSTORE_HOSTNAME` (#226) | not adopted | todo | -- (upstream has it) |
| 0&#8209;TS4 | XCCL transport (CUDA uses RDMA), SharedMemory XPU-safe, handshake port race | works | review 11-03 | #171 (open), #221 (draft) |
| 0&#8209;TS5 | Gloo, MonarchRPC transports | work, slower than XCCL | done | -- |
| 0&#8209;V1 | vLLM + `vllm-xpu-kernels` on XPU | works | done 10-05 | -- |
| 0&#8209;V2 | Generation correctness, TP 1 / 2 / 4 | correct; TP > 1 dumps core at exit | review 10-26 | -- |

## Phase 1 -- Qwen3-0.6B GRPO end to end

| # | Item | XPU now | Status | Upstream |
|---|---|---|---|---|
| 1&#8209;M1 | Rollouts through controller, router, actors (96 generators) | works | done | -- |
| 1&#8209;M2 | Monarch messages on the fast network (`HYPERACTOR_TCP_INTERFACE`; upstream binds the hostname, ~1 Gb) | 6.6x on 38 MiB | review 11-09 | Monarch PR (local) |
| 1&#8209;M3 | `PBSJob(workdir=...)`: the job's working directory | works | review 11-20 | Monarch #5414 (open) |
| 1&#8209;M4 | Proc spawn fails on a long `TMPDIR` (socket path); torchtitan README sets `TMPDIR=/tmp` | fixed upstream | done 11-25 | Monarch #5415 / #5416; drop the README note on the next Monarch pin |
| 1&#8209;TS1 | Default client (storage volumes) | works | done | -- |
| 1&#8209;TS2 | Routing client; each rank reads one replica on XCCL | works | review | PR draft |
| 1&#8209;TS3 | Fetch each replicated region once | works | review 11-03 | #201 (open) |
| 1&#8209;TS4 | oneCCL caps a process at 128 communicators (one per pair) | larger one-copy layouts fail; phase 3 removes it | FAILS | -- |
| 1&#8209;T24 | RFC: torchtitan RL on XPU | posted | review 10-15 | #5401 |
| 1&#8209;T1 | GRPO, full + LoRA, flex attention, HF weights, FSDP2 (one node, one copy per node, one copy across nodes) | works, 200 steps | done 10-16 | -- |
| 1&#8209;T25 | Aurora launcher: PALS, CXI / oneCCL env, thread caps, node-local compile cache | works | done 10-14 | -- (site script) |
| 1&#8209;T27 | oneCCL 2022 settings (`CCL_OP_SYNC`, `CCL_WORKER_AFFINITY` unset) | works | workaround 10-06 | oneCCL #223 |
| 1&#8209;T28 | Device visibility of spawned processes (`ZE_AFFINITY_MASK`, from a device table) | works | done 11-22 | #5402 (merged) |
| 1&#8209;T4 | `PBSLauncher` in upstream's scheduler launchers (#5572) | merged | done 11-21 | #5403 (merged) |
| 1&#8209;T6 | oneCCL #222 / #225 workarounds, on for XPU | not in the RL code | workaround 10-15 | #5404 closed 11-18 |
| 1&#8209;T7 | Allocator safe for transfers (no `expandable_segments` on XPU) | launch setting: `PYTORCH_ALLOC_CONF` + `PYTORCH_CUDA_ALLOC_CONF` | workaround 11-18 | -- (launcher) |
| 1&#8209;T11 | FSDP2, one copy over 96 tiles | works on torch 2.15 | workaround 10-29 | -- |
| 1&#8209;T14 | Scale: 1-16 nodes, 1-12 tiles per node | works, except 1-TS4 and 2-T2 | done 10-16 | -- |
| 1&#8209;T15 | Save checkpoint | off (load only) | todo | -- |
| 1&#8209;T16 | Prompt data state in checkpoints (#5114) | not on our base | todo | adopt on rebase |
| 1&#8209;T17 | Keep up with upstream main | rebased 10-28; main moved since | workaround | rebase onto main now that #5402 / #5403 landed |
| 1&#8209;T18 | `torch.accelerator` for device / stream / memory (#5450) | not on our base | todo | adopt on rebase |
| 1&#8209;T19 | Weights staged in pinned CPU memory (#4945, #5107) | not on our base | todo | adopt on rebase |
| 1&#8209;V1 | vLLM in the RL loop: eager (recipe `cuda_graph.mode="NONE"`), vLLM's own XPU worker and attention off CUDA | works, 96 generators; main 1n 5/5 | done 11-22 | #5402 (merged) |
| 1&#8209;V2 | vLLM accepts `FLEX_ATTENTION` as an explicit XPU backend (torchtitan asks for it) | local patch | review 11-30 | vLLM #69044 (needs `ready` label) |

## Phase 2 -- bigger models, more parallelism, advanced trainer and vLLM features

Phase-1 defaults: trainer FSDP2, one copy per node; generators one TP-1 engine per tile.

| # | Item | XPU now | Status | Upstream |
|---|---|---|---|---|
| 2&#8209;T1 | Trainer tensor parallel | TP 2 and TP 8 work; TP x FSDP across nodes not yet | review 10-26 | -- |
| 2&#8209;T2 | HSDP, 2 copies across nodes | hangs (FSDP2 on oneCCL) | FAILS 10-29 | to file |
| 2&#8209;T3 | Pipeline parallel (#3980) | not tried | todo | -- |
| 2&#8209;T4 | Context parallel (#5424) | not tried | todo | -- |
| 2&#8209;T6 | Newer architectures: GDN, KDA, MXFP8 / NVFP4 | need NVIDIA-only kernels | todo | XPU kernels |
| 2&#8209;T7 | Tasks: DAPO-Math, Search-R1, Verifiers, Terminal-Bench | not tried | todo | -- |
| 2&#8209;T9 | GraphTrainer (whole step as one FX graph; CUDA-only CI) | not tried | todo | torchtitan experiment |
| 2&#8209;V1 | Generator TP 2 / 4 / 8, also across nodes | works with a oneCCL setting | workaround 10-16 | oneCCL #222 |
| 2&#8209;V2 | FSDP generator (#4838) | not on our base | todo | adopt on rebase |
| 2&#8209;V3 | CUDA / XPU graphs in vLLM | eager only | todo | -- |
| 2&#8209;V4 | Multi-turn KV hold, sticky routing (#5217-#5220) | not on our base | todo | adopt on rebase |
| 2&#8209;V5 | Expert / data parallel engines for MoE, across nodes | works with 2-V6 | workaround 10-29 | -- |
| 2&#8209;V6 | Weight load holds two copies; vLLM's memory sizing misses it | works at 0.7 of a tile | workaround 10-29 | vLLM |
| 2&#8209;T5a | Qwen3-14B, upstream layout (2 nodes) | works; in the guide | done 11-09 | -- |
| 2&#8209;T5b | Qwen3-1.7B, 16 nodes | works; in the guide | done 11-09 | -- |
| 2&#8209;T5e | Qwen3-14B, 16 nodes | works | done 11-09 | -- |
| 2&#8209;T5f | gpt-oss-20b, 16 nodes | tokenizer vocab not cached on compute nodes | todo | -- |
| 2&#8209;T5g | Upstream MoE layouts (30B-A3B, gpt-oss-20b) | oneCCL errors; out of memory | todo | -- |

## Phase 3 -- RDMA on three Intel platforms: CXI (Aurora), BMG and Crescent Island

One plan for all platforms (hardware: [Platform support](#platform-support)). Weights (decided 11-10): TorchStore's
TorchDistributed transport (#232) over PyTorch's `torch.distributed._transport`, NIXL as the engine, our
torch-libfabric as the reference. Rollouts (decided 11-20): over `_transport` too (3-T1), one fabric stack; Monarch RDMA (3-M1) becomes a separate Monarch RFC. Upstream
order: 3A-S4 -> 3-S2 -> 3-TS1 -> 3-TS6; 3-M1 starts as a Monarch RFC.

### 3.0 Shared by all platforms

| # | Repo | Item | XPU now | Status | Upstream |
|---|---|---|---|---|---|
| 3&#8209;S1 | PyTorch | One `_transport` endpoint per process | works with #202534 | workaround 11-06 | #202534 (open) |
| 3&#8209;S2 | PyTorch | NIXL adapter accepts accelerator tensors | works | done 12-02 | #204313 (merged) |
| 3&#8209;S3 | PyTorch | Stream-ordered transport ops for XPU, same as CUDA (Level Zero has no host callback: two events per transfer) | stream tests 4/4 on 2 tiles; `torch.accelerator` APIs; hang fixed | review 12-03 | #207192 (open) |
| 3&#8209;M1 | Monarch | Monarch RDMA (`RDMABuffer`) on XPU, in three PRs (3-M1a/b/c); then upstream rollouts and TorchStore's MonarchRDMA run unchanged | proof of concept works: GRPO 10/10 at 2n x 4 to 16n x 12 with upstream's rollout RDMA path (wait median 1.5-2.3 ms), parity normal | review 11-13 | Monarch RFC (local POC) |
| 3&#8209;M1a | Monarch | Build RDMA without CUDA / ROCm: `rdmaxcel-sys` (ibverbs + CUDA) behind a default-on `ibverbs` feature (upstream TODO, `setup.py`) | builds on XPU with the TCP backend; its tests 19/20 (the 1 is an upstream test bug) | review 11-11 | Monarch PR (local) |
| 3&#8209;M1b | Monarch | XPU memory in `local_memory.rs` (Level Zero pointer query, device <-> host copy); `RDMABuffer` works over the TCP backend | XPU tile -> tile over TCP pass (Rust); Python `RDMABuffer` on XPU tensors works over libfabric (2 actors, 64 MiB, 17.5 GB/s on 1 node) | review 11-13 | Monarch PR (local) |
| 3&#8209;M1c | Monarch | libfabric `RdmaBackend` (`fi_mr_reg` with `FI_HMEM_ZE`, `fi_read` / `fi_write`, completion thread); ported from torch-libfabric; CI on libfabric's `tcp` provider | works over `cxi`, 2 nodes, data checked: reads 23.1 GB/s host, 20.9 XPU (raw `fi_read` 21.2); writes 20.2 host, 9.0 XPU | review 11-13 | Monarch PR (local) |
| 3&#8209;TS1 | TorchStore | Stream sync before DMA on any accelerator | current with main; tests 24 passed | review 11-10 | #304 (open) |
| 3&#8209;TS2 | TorchStore | Choose NIXL's libfabric plugin | a named backend (`nixl_lf` entry point) via the existing backend setting | workaround 11-10 | -- (no TorchStore change) |
| 3&#8209;TS3 | TorchStore | One NIXL agent per process | works with #272 | workaround 11-06 | #272 (closed, not merged) |
| 3&#8209;TS4 | TorchStore | Its own NIXL and TorchComms transports | TorchComms is CUDA + InfiniBand | todo | -- |
| 3&#8209;TS5 | TorchStore | Direct RDMA, MonarchRDMA transport | need 3-M1 | todo | -- |
| 3&#8209;TS6 | TorchStore | Registration cache for the TorchDistributed transport (every request registers every tensor) | not started | todo | TorchStore PR (#232 follow-up) |
| 3&#8209;T1 | torchtitan | Rollout microbatches read one-sided (weights too, no TorchStore) | works on upstream main: GRPO 10/10, 1n 2478 / 8n 2630 tokens/s (12-09; needs vLLM #69044) | upstream 12-07 | #6163 (merged) |
| 3&#8209;V1 | vLLM | vLLM's own weight-transfer engines | CUDA only; not needed | todo | -- |

### 3A. CXI (Aurora)

Requires `EnableImplicitScaling=0 NEOReadDebugKeys=1`, else cxi rejects Level Zero memory.

| # | Repo | Item | XPU now | Status | Upstream |
|---|---|---|---|---|---|
| 3A&#8209;S1 | stack | One-sided XPU -> XPU read over cxi | 21 GB/s (XCCL 12) | done 11-05 | -- |
| 3A&#8209;S2 | stack | torch-libfabric `_transport` backend (reference) | works, 21 GB/s per NIC | workaround 11-05 | -- (local) |
| 3A&#8209;S3 | NIXL | Level Zero over libfabric `cxi` | Intel's series, from source; known issue: writes ~1.5x slower than torch-libfabric at 552 KB (GRPO's size), faster above 1 MiB | workaround 11-06 | Intel series (unmerged) |
| 3A&#8209;S4 | NIXL | cxi writes fail (`FI_REMOTE_CQ_DATA`) | 1-line fix, local | review 11-06 | Intel series |
| 3A&#8209;M1 | Monarch | Monarch RDMA over `cxi`: the 3-M1c libfabric backend on Aurora, target 21 GB/s per NIC | after 3-M1c | todo | Monarch PR |
| 3A&#8209;TS1 | TorchStore | GRPO weights over `_transport` vs XCCL | 2n x 4 pull: torch-libfabric 0.29 s, NIXL 0.32 s, XCCL 0.95 s; 16n x 12 one copy runs (XCCL cannot); Qwen3-14B 2n / 16n 4-6x faster than XCCL | workaround 11-09 | after 3.0 |

### 3B. BMG (Intel Arc Battlemage)

| # | Repo | Item | XPU now | Status | Upstream |
|---|---|---|---|---|---|
| 3B&#8209;S1 | all | Phases 0-1 on BMG | not run | todo | -- |
| 3B&#8209;S2 | stack | Pick the NIC (ibverbs, Level Zero IPC, or Ethernet), then its GPU-direct path | not decided | todo | -- |
| 3B&#8209;S3 | stack | One-sided XPU -> XPU read with that NIC | not run | todo | -- |
| 3B&#8209;S4 | NIXL | Level Zero memory on that NIC's plugin | to check | todo | NIXL |
| 3B&#8209;M1 | Monarch | Monarch's ibverbs backend with Level Zero memory (if BMG has ibverbs NICs) | after 3-M1b | todo | Monarch PR |
| 3B&#8209;T1 | torchtitan | GRPO on BMG: launcher for its scheduler | not started | todo | -- |

### 3C. Crescent Island (Intel Data Center GPU, Xe3P)

| # | Repo | Item | XPU now | Status | Upstream |
|---|---|---|---|---|---|
| 3C&#8209;S1 | stack | torch, oneAPI, `vllm-xpu-kernels` (CRI targets), oneCCL on Xe3P | not run | todo | -- |
| 3C&#8209;S2 | stack | Device layout and launcher tile counts | specs to confirm | todo | -- |
| 3C&#8209;S3 | stack | Scale-out NIC and its RDMA path | specs to confirm | todo | -- |
| 3C&#8209;M1 | Monarch | Actors on Crescent Island | not run | todo | -- |
| 3C&#8209;TS1 | TorchStore | XCCL, then RDMA transports | not run | todo | -- |
| 3C&#8209;T1 | torchtitan | GRPO 0.6B smoke and basic regression | not started | todo | -- |
| 3C&#8209;V1 | vLLM | Generator on Xe3P (an inference part) | not run | todo | vLLM / vllm-xpu-kernels |

## Phase 4 -- numerical parity and competitive performance (bigger models)

| # | Item | XPU now | Status | Upstream |
|---|---|---|---|---|
| 4&#8209;T1 | Logprob parity, trainer vs generator, on the larger models | mean small; max > 10 (4-T1a, 4-T1b); cause unknown | todo | -- |
| 4&#8209;T1a | Qwen3-1.7B, upstream layout (1 node) | trains; logprob-parity max 13.3 | todo | -- |
| 4&#8209;T1b | Qwen3-30B-A3B, 16 nodes | trains; logprob-parity max 24.4 | todo | -- |
| 4&#8209;T2 | Bitwise parity (batch-invariant kernels) | not tried | todo | -- |
| 4&#8209;T3 | Training throughput: 8-node full ~30% slower than on torch 2.12 | not investigated | todo | -- |
| 4&#8209;T4 | Training and generation throughput vs CUDA, same models and layouts | not measured | todo | -- |

## Platform support

| Platform | GPU | Network | Status |
|---|---|---|---|
| Aurora | Max 1550 (PVC, Xe-HPC), 12 tiles per node | 8 Slingshot NICs, libfabric `cxi`; no ibverbs | phases 0-2 done; 3A in progress |
| BMG | Arc Battlemage (Xe2), 1 tile per card | not decided | not started |
| Crescent&nbsp;Island | Xe3P, inference-focused, LPDDR5X | to confirm | not started |
