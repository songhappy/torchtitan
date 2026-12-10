# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Aurora site settings for upstream torchtitan main on torch 2.15.0 (vLLM 0.34 XPU pins torch 2.15), in every
process (PYTHONPATH).

1. torch.distributed._transport's "nixl" backend over NIXL's LIBFABRIC plugin (HPE Slingshot cxi) instead of UCX.
   Upstream torchtitan asks for "nixl" for both weights and rollouts.
2. torch.distributed.functional_collectives (public on torch main, imported by the RL generator through Flash-Next
   since torchtitan #6203) -> torch 2.15's _functional_collectives. all_gather_single / reduce_scatter_single
   (torch main names, Flash-Next PLE only) raise if called.
"""
import sys
from typing import Any

try:  # pythons without torch / torch.distributed._transport (helpers on the nodes): skip
    import torch.distributed._transport  # noqa: F401
except ModuleNotFoundError:
    pass
else:
    import torch.distributed._functional_collectives as _fc
    from torch.distributed._transport import register_transport

    def _missing(name):
        def fn(*args, **kwargs):
            raise NotImplementedError(
                f"{name} needs torch main (torch.distributed.functional_collectives)"
            )

        return fn

    for _name in ("all_gather_single", "reduce_scatter_single"):
        if not hasattr(_fc, _name):
            setattr(_fc, _name, _missing(_name))
    sys.modules.setdefault("torch.distributed.functional_collectives", _fc)

    def _nixl_libfabric(**kw: Any):
        # Import NIXL only in the procs that create a transport, not in every python at startup.
        from torch.distributed._transport.nixl import NIXLTransport

        kw.setdefault("plugin", "LIBFABRIC")
        return NIXLTransport(**kw)

    register_transport("nixl", _nixl_libfabric, replace=True)
