#!/bin/bash
# python_exe for torchtitan's PBSLauncher: the RDMA environment on every node, then Python.
source "$(dirname "$(readlink -f "$0")")/env.sh"
rdma_activate
ulimit -c 0  # RL teardown aborts would dump ~10 GB of core per process
exec python "$@"
