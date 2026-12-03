# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""GRPO with weights and rollouts over torch.distributed._transport (NIXL LIBFABRIC = backend "nixl_lf"), no
TorchStore: torchtitan main + #6163 on PBSLauncher. Qwen3-0.6B flex, 64 samples/step, 10 steps (submit.sh).

1 node = trainer 1 x 6 + 6 generators; 8 nodes = trainer 4 x 12 (4 nodes) + 48 generators (4 nodes).
PBS project: RDMA_ACCOUNT (default Intel-Aurora).
"""

import os

from torchtitan.rl.actors.monarch.launcher.pbs import PBSLauncher
from torchtitan.rl.transport.model_state_dict import ModelStateDictTransport
from torchtitan_recipes.rl.alphabet_sort import rl_grpo_qwen3_0_6b_flex_slurm


def _rdma(rep: int, shard: int, generators: int, queue: str, walltime: str):
    config = rl_grpo_qwen3_0_6b_flex_slurm()
    p = config.trainer.parallelism
    p.data_parallel_replicate_degree, p.data_parallel_shard_degree = rep, shard
    p.tensor_parallel_degree = 1
    config.generator.parallelism.tensor_parallel_degree = 1
    config.num_generators = generators
    config.launcher = PBSLauncher.Config(gpus_per_node=12)
    config.launcher.pbs_args += [
        f"-q {queue}",
        f"-A {os.environ.get('RDMA_ACCOUNT', 'Intel-Aurora')}",
        f"-l walltime={walltime}",
        "-l place=scatter",
        "-l filesystems=flare:home",
    ]
    config.launcher.mpiexec_args = ["--cpu-bind=none"]
    config.launcher.python_exe = os.path.join(
        os.path.dirname(__file__), "python_env.sh"
    )
    config.generator.engine.cuda_graph.mode = "NONE"  # XPU runs vLLM eager
    config.model_state_dict_transport = ModelStateDictTransport.Config(
        backend="nixl_lf"
    )
    config.async_loop.batcher.rdma_min_tensor_bytes = 1024
    config.async_loop.batcher.rdma_backend = "nixl_lf"
    config.async_loop.num_training_steps = 10
    config.async_loop.validation.steps = 0
    config.trainer.checkpointer.load_only = True
    return config


def rl_grpo_rdma_1n():
    return _rdma(1, 6, 6, os.environ.get("RDMA_QUEUE", "debug"), "00:30:00")


def rl_grpo_rdma_8n():
    return _rdma(4, 12, 48, os.environ.get("RDMA_QUEUE", "debug-scaling"), "00:45:00")
