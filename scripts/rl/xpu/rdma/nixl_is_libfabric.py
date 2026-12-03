# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""pytest plugin (-p nixl_is_libfabric): make backend "nixl" mean NIXL with plugin="LIBFABRIC" in this process, so
torchtitan's real-NIXL tests (hard-coded "nixl" = UCX) run on a cluster whose NIXL build has only LIBFABRIC.

It also drops `enable_prog_thread`: #6163's reader passes `enable_prog_thread=False` for "nixl", but PyTorch main
removed that argument (pytorch#205197, the progress thread is always on), so the call raises TypeError there.
"""

from torch.distributed._transport import register_transport
from torch.distributed._transport.nixl import NIXLTransport


def _factory(**kwargs):
    kwargs.pop("enable_prog_thread", None)
    kwargs.setdefault("plugin", "LIBFABRIC")
    return NIXLTransport(**kwargs)


register_transport("nixl", _factory, replace=True)
