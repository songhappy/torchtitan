# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Upstream rl_grpo_qwen3_0_6b_flex on Aurora with PBSLauncher (12 XPUs per node), weights and rollouts over
torch.distributed._transport (NIXL, LIBFABRIC via sitecustomize.py), 10 steps. PBS project: $PBS_ACCOUNT;
$TORCHTITAN_PYTHON_EXE: the python every node runs. One node: trainer FSDP 6 + 6 generators; more: full nodes each."""
import os

from torchtitan.rl.actors.monarch.launcher.base import MonarchControllerWithLauncher
from torchtitan.rl.actors.monarch.launcher.pbs import PBSLauncher
from torchtitan.rl.generator.vllm.engine import VLLMEngine
from torchtitan_recipes.rl.alphabet_sort import rl_grpo_qwen3_0_6b_flex

GPUS_PER_NODE = 12


def _pbs_rdma(*, trainer_nodes: int, generator_nodes: int, queue: str, walltime: str):
    config = rl_grpo_qwen3_0_6b_flex()
    if generator_nodes == 0:  # share one node
        trainer_ranks, num_generators = GPUS_PER_NODE // 2, GPUS_PER_NODE // 2
    else:
        trainer_ranks, num_generators = (
            trainer_nodes * GPUS_PER_NODE,
            generator_nodes * GPUS_PER_NODE,
        )
    p = config.trainer.parallelism
    p.tensor_parallel_degree = 1
    p.data_parallel_replicate_degree = trainer_nodes
    p.data_parallel_shard_degree = trainer_ranks // trainer_nodes
    config.generator.parallelism.tensor_parallel_degree = 1
    config.num_generators = num_generators
    engine = config.generator.engine
    assert isinstance(engine, VLLMEngine.Config)
    engine.cuda_graph.mode = "NONE"  # vLLM runs eager on XPU
    config.async_loop.num_training_steps = 10
    config.async_loop.validation.steps = 0
    checkpointer = config.trainer.checkpointer
    assert checkpointer is not None
    checkpointer.load_only = True
    launcher = PBSLauncher.Config(gpus_per_node=GPUS_PER_NODE)
    launcher.pbs_args += [
        f"-A {os.environ['PBS_ACCOUNT']}",
        f"-q {queue}",
        f"-l walltime={walltime}",
        "-l place=scatter",
        "-l filesystems=flare:home",
    ]
    launcher.mpiexec_args = ["--cpu-bind=none"]
    launcher.python_exe = os.environ.get("TORCHTITAN_PYTHON_EXE")
    return MonarchControllerWithLauncher.Config.from_controller_config(
        config, launcher=launcher
    )


def rl_grpo_qwen3_0_6b_flex_pbs_rdma_1n():
    return _pbs_rdma(
        trainer_nodes=1, generator_nodes=0, queue="debug", walltime="00:30:00"
    )


def rl_grpo_qwen3_0_6b_flex_pbs_rdma_8n():
    return _pbs_rdma(
        trainer_nodes=4, generator_nodes=4, queue="debug-scaling", walltime="00:45:00"
    )
