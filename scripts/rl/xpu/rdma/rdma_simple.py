# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Simplest RDMA test: two NIXL agents in one process (libfabric plugin, Slingshot cxi). Agent A registers a
buffer, agent B reads it one-sided through the NIC, then every byte is checked. torch's own
torch.distributed._transport, nothing from torchtitan.

    python rdma_simple.py [MiB]        # on a compute node, after: source env.sh (rdma_simple.pbs does both)
"""

import sys
import time

import torch
from torch.distributed._transport import new_transport

nbytes = int(sys.argv[1] if len(sys.argv) > 1 else 64) * 2**20
owner = new_transport("nixl", plugin="LIBFABRIC")
reader = new_transport("nixl", plugin="LIBFABRIC")
owner_url = owner.bind()
reader.bind()
reader.connect(owner_url)

source = torch.randint(0, 256, (nbytes,), dtype=torch.uint8)
target = torch.zeros(nbytes, dtype=torch.uint8)
remote = owner.register_memory(source).to_remote_buffer()
local = reader.register_memory(target)

reader.read(local.to_mutable_view(0, nbytes), remote)  # warm-up: connection setup
start = time.perf_counter()
reader.read(local.to_mutable_view(0, nbytes), remote)
seconds = time.perf_counter() - start

ok = torch.equal(source, target)
print(
    f"{'PASS' if ok else 'FAIL'}: read {nbytes / 2**20:.0f} MiB in {seconds * 1e3:.2f} ms = {nbytes / seconds / 1e9:.1f} GB/s"
)
reader.close()
owner.close()
sys.exit(0 if ok else 1)
