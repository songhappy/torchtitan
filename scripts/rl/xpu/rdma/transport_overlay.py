# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""sitecustomize: load torch.distributed._transport from a PyTorch main checkout instead of the installed torch 2.15.0,
which predates multi-peer connect (pytorch#202536/#202670) and XPU support in the NIXL adapter (pytorch#204313). Only
`torch.distributed._transport` and its submodules are redirected; the rest of torch is the installed one. env.sh
copies this file as `sitecustomize.py` into a directory first on PYTHONPATH and sets T5_TRANSPORT_OVERLAY to the
checkout's `torch/distributed` directory.
"""

import importlib.machinery
import os
import sys

_ROOT = os.environ.get(
    "T5_TRANSPORT_OVERLAY", os.path.expanduser("~/git/pytorch-t3/torch/distributed")
)
_PKG = "torch.distributed._transport"


class _TransportOverlay:
    @staticmethod
    def find_spec(name, path=None, target=None):
        if name != _PKG and not name.startswith(_PKG + "."):
            return None
        # PathFinder looks up the last component of `name` in the given directories.
        parts = name.split(".")[2:]  # "_transport", "_transport.nixl", ...
        return importlib.machinery.PathFinder.find_spec(
            name, [os.path.join(_ROOT, *parts[:-1])]
        )


sys.meta_path.insert(0, _TransportOverlay())
