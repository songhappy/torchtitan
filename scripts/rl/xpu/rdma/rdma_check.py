# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Smallest end-to-end RDMA check over torch.distributed._transport: one owner, one reader (two processes, one per
node, or both on one node). The owner registers a buffer; the reader connects, reads it one-sided, checks every byte
and prints GB/s. Same calls as torchtitan's ModelStateDictTransport / TransportRDMAMicrobatch.

    mpiexec -n 2 -ppn 1 python rdma_check.py --backend nixl_lf --rendezvous <empty shared dir> [--device xpu] [--mib 64]

Rank from PALS_RANKID / PMI_RANK / OMPI_COMM_WORLD_RANK / SLURM_PROCID. Metadata goes through files in --rendezvous
(a directory both nodes can read); the data goes over the transport only.
"""

import argparse
import asyncio
import os
import pickle
import socket
import time

import torch
from torch.distributed._transport import new_transport, wait_all


def _rank() -> int:
    for name in ("PALS_RANKID", "PMI_RANK", "OMPI_COMM_WORLD_RANK", "SLURM_PROCID"):
        if name in os.environ:
            return int(os.environ[name])
    raise SystemExit("no rank variable: run under mpiexec / srun with 2 ranks")


def _wait_for(path: str, timeout_s: float = 300.0) -> None:
    deadline = time.monotonic() + timeout_s
    while not os.path.exists(path):
        if time.monotonic() > deadline:
            raise TimeoutError(f"{path} did not appear in {timeout_s} s")
        time.sleep(0.1)


def _pattern(nbytes: int, device: str) -> torch.Tensor:
    g = torch.Generator().manual_seed(1234)
    return torch.randint(0, 256, (nbytes,), dtype=torch.uint8, generator=g).to(device)


def owner(args: argparse.Namespace, nbytes: int) -> None:
    transport = new_transport(args.backend)
    source = _pattern(nbytes, args.device)
    memory = transport.register_memory(source)
    meta = {
        "url": transport.bind(),
        "remote": memory.to_remote_buffer(),
        "host": socket.gethostname(),
    }
    tmp = os.path.join(args.rendezvous, "owner.pkl.tmp")
    with open(tmp, "wb") as f:
        pickle.dump(meta, f)
    os.rename(
        tmp, os.path.join(args.rendezvous, "owner.pkl")
    )  # atomic: the reader never sees half a file
    print(
        f"owner on {meta['host']}: registered {nbytes} B on {args.device}", flush=True
    )
    _wait_for(
        os.path.join(args.rendezvous, "reader.done")
    )  # keep the memory registered until the reader is done
    transport.unregister_memory(memory)
    transport.close()


async def _read(transport, local, remote, nbytes: int, timeout_s: float) -> None:
    await wait_all(
        [transport.read(local.to_mutable_view(0, nbytes), remote, async_op=True)],
        timeout=timeout_s,
    )


def reader(args: argparse.Namespace, nbytes: int) -> None:
    _wait_for(os.path.join(args.rendezvous, "owner.pkl"))
    with open(os.path.join(args.rendezvous, "owner.pkl"), "rb") as f:
        meta = pickle.load(f)
    transport = new_transport(args.backend)
    transport.connect(meta["url"])
    target = torch.zeros(nbytes, dtype=torch.uint8, device=args.device)
    local = transport.register_memory(target)
    try:
        asyncio.run(
            _read(transport, local, meta["remote"], nbytes, 60.0)
        )  # first read: connection setup
        times = []
        for _ in range(args.iters):
            start = time.perf_counter()
            asyncio.run(_read(transport, local, meta["remote"], nbytes, 60.0))
            times.append(time.perf_counter() - start)
        expected = _pattern(nbytes, "cpu")
        ok = torch.equal(target.cpu(), expected)
        times.sort()
        median = times[len(times) // 2]
        where = (
            "same node"
            if meta["host"] == socket.gethostname()
            else f"{meta['host']} -> {socket.gethostname()}"
        )
        print(
            f"{'PASS' if ok else 'FAIL'}: {args.backend} {args.device} {nbytes / 2**20:.0f} MiB read, {where}; "
            f"median {median * 1e3:.2f} ms = {nbytes / median / 1e9:.1f} GB/s over {args.iters} reads",
            flush=True,
        )
        if not ok:
            raise SystemExit(1)
    finally:
        transport.unregister_memory(local)
        transport.close()
        open(os.path.join(args.rendezvous, "reader.done"), "w").close()


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument(
        "--backend",
        default="nixl_lf",
        help="a torch.distributed._transport backend name",
    )
    p.add_argument(
        "--rendezvous", required=True, help="empty directory both ranks can read"
    )
    p.add_argument("--device", default="cpu", help="cpu (what GRPO uses) or xpu / cuda")
    p.add_argument("--mib", type=int, default=64)
    p.add_argument("--iters", type=int, default=10)
    args = p.parse_args()
    if args.device != "cpu":
        args.device = f"{args.device}:0"
    nbytes = args.mib * 2**20
    (owner if _rank() == 0 else reader)(args, nbytes)


if __name__ == "__main__":
    main()
