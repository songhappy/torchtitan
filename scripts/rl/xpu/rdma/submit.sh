#!/bin/bash
# GRPO over RDMA through torchtitan's PBSLauncher (it writes and qsubs the job itself):
#   bash submit.sh rl_grpo_rdma_1n | rl_grpo_rdma_8n  [--dry-run]
# Logs: $RDMA_TT/outputs/rl/pbs/<job>.OU; structured logs: $RDMA_TT/outputs/rl/structured_logs/.
set -e
source "$(dirname "$(readlink -f "$0")")/env.sh"
CONFIG=${1:?usage: submit.sh rl_grpo_rdma_1n|rl_grpo_rdma_8n [--dry-run]}; shift
rdma_activate
export ZE_AFFINITY_MASK=$(seq -s, 0 11) ZE_ENABLE_PCI_ID_DEVICE_ORDER=1 PYTHONPATH=$RDMA_DIR:$RDMA_TT:$PYTHONPATH
cd "$RDMA_TT"
python -m torchtitan.rl.actors.monarch.launcher.submit --module rdma_recipes --config "$CONFIG" "$@"
