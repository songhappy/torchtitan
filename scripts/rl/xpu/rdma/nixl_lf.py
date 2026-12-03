# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""`torch.distributed._transport` backend "nixl_lf": PyTorch's NIXL adapter with NIXL's LIBFABRIC plugin (Slingshot
`cxi`). torchtitan passes no backend options, and plain "nixl" means NIXL's UCX plugin, which has no `cxi`; setup.sh
registers this factory through the `torch.distributed.transports` entry point."""
from torch.distributed._transport.nixl import NIXLTransport


def factory(**kwargs):
    kwargs.setdefault("plugin", "LIBFABRIC")
    return NIXLTransport(**kwargs)
