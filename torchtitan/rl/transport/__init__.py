# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""RL data movement between actors: the trainer's model state dict to the
generators, and trainer microbatches over RDMA."""

from torch.distributed._transport import register_transport


def _nixl_libfabric(**kwargs):
    """NIXL over its LIBFABRIC plugin (HPE Slingshot `cxi`); "nixl" is NIXL's UCX plugin."""
    from torch.distributed._transport.nixl import NIXLTransport

    return NIXLTransport(plugin="LIBFABRIC", **kwargs)


register_transport("nixl_libfabric", _nixl_libfabric, replace=True)
