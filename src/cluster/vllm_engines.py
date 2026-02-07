"""
vLLM inference engine creation and management.

This module wraps vLLM's LLM engine as Ray actors for distributed text generation
during PPO rollouts. vLLM provides significantly faster generation than HuggingFace
generate() through PagedAttention, continuous batching, and CUDA graph optimization.

Key features:
  - Tensor-parallel inference across multiple GPUs per engine
  - Sleep mode for hybrid engine GPU memory sharing
  - Weight synchronization from DeepSpeed training to vLLM inference
  - Prefix caching for repeated prompt prefixes
"""

import logging
from typing import List, Optional

import ray

logger = logging.getLogger(__name__)


@ray.remote
class LLMRayActor:
    """Ray actor wrapping a vLLM AsyncLLMEngine for batch text generation.

    Each instance manages one vLLM engine that can be distributed across
    multiple GPUs via tensor parallelism. After each PPO training step,
    weights are synchronized from the DeepSpeed training copy to this
    inference engine via NCCL broadcast.

    Args:
        pretrain: HuggingFace model name or path to load.
        tensor_parallel_size: Number of GPUs for this engine.
        seed: Random seed for reproducibility.
        max_model_len: Maximum sequence length (prompt + generation).
        gpu_memory_utilization: Fraction of GPU memory for KV cache.
        enable_prefix_caching: Cache common prompt prefixes.
        enforce_eager: Disable CUDA graphs for debugging.
        enable_sleep: Allow GPU memory release during training phases.
    """

    def __init__(
        self,
        pretrain: str,
        tensor_parallel_size: int = 1,
        seed: int = 42,
        max_model_len: int = 2048,
        gpu_memory_utilization: float = 0.95,
        enable_prefix_caching: bool = False,
        enforce_eager: bool = False,
        enable_sleep: bool = False,
    ):
        from vllm import AsyncEngineArgs, AsyncLLMEngine

        engine_args = AsyncEngineArgs(
            model=pretrain,
            tensor_parallel_size=tensor_parallel_size,
            seed=seed,
            max_model_len=max_model_len,
            gpu_memory_utilization=gpu_memory_utilization,
            enable_prefix_caching=enable_prefix_caching,
            enforce_eager=enforce_eager,
        )
        self.engine = AsyncLLMEngine.from_engine_args(engine_args)
        self.enable_sleep = enable_sleep
        self.tokenizer = None

    async def generate(
        self,
        prompts: List[str],
        temperature: float = 1.0,
        top_p: float = 1.0,
        max_tokens: int = 1024,
    ) -> List[dict]:
        """Generate completions for a batch of prompts.

        Args:
            prompts: Input text prompts.
            temperature: Sampling temperature.
            top_p: Nucleus sampling threshold.
            max_tokens: Maximum new tokens to generate.

        Returns:
            List of dicts with 'text' and optional 'log_probs' fields.
        """
        from vllm import SamplingParams

        sampling_params = SamplingParams(
            temperature=temperature,
            top_p=top_p,
            max_tokens=max_tokens,
        )

        results = []
        for i, prompt in enumerate(prompts):
            request_id = f"req-{i}"
            generator = self.engine.generate(prompt, sampling_params, request_id)
            final_output = None
            async for output in generator:
                final_output = output
            if final_output and final_output.outputs:
                results.append({
                    "text": final_output.outputs[0].text,
                })
            else:
                results.append({"text": ""})
        return results

    def wake_up(self) -> None:
        """Restore GPU memory allocation after sleep."""
        if self.enable_sleep:
            self.engine.wake_up()

    def sleep(self) -> None:
        """Release GPU memory for training phases."""
        if self.enable_sleep:
            self.engine.sleep()

    def init_process_group(
        self,
        master_address: str,
        master_port: int,
        rank_offset: int,
        world_size: int,
        group_name: str,
        backend: str = "nccl",
    ) -> None:
        """Initialize NCCL process group for weight synchronization.

        Args:
            master_address: NCCL master node address.
            master_port: NCCL master port.
            rank_offset: Rank offset for this engine's workers.
            world_size: Total world size across training + inference.
            group_name: Name for the distributed group.
            backend: Communication backend (default: nccl).
        """
        from openrlhf.trainer.ray.vllm_worker_wrap import WorkerWrap

        workers = self.engine.engine.model_executor.workers
        for i, worker in enumerate(workers):
            worker.init_process_group(
                master_address, master_port,
                rank_offset + i, world_size,
                group_name, backend,
            )

    def update_weight(self, name: str, dtype, shape) -> None:
        """Update a single model parameter via NCCL broadcast.

        Args:
            name: Parameter name in the model state dict.
            dtype: Parameter data type.
            shape: Parameter tensor shape.
        """
        workers = self.engine.engine.model_executor.workers
        for worker in workers:
            worker.update_weight(name, dtype, shape)


def create_vllm_engines(
    num_engines: int,
    tensor_parallel_size: int,
    pretrain: str,
    seed: int = 42,
    max_model_len: int = 2048,
    gpu_memory_utilization: float = 0.95,
    enable_prefix_caching: bool = False,
    enforce_eager: bool = False,
    enable_sleep: bool = False,
    placement_group=None,
) -> List[ray.actor.ActorHandle]:
    """Create multiple vLLM Ray actors for parallel text generation.

    Each engine is a Ray actor wrapping a vLLM AsyncLLMEngine. For hybrid
    engine mode, engines share GPUs with training models via placement groups
    and use sleep/wake scheduling to manage memory.

    Args:
        num_engines: Number of vLLM engine instances to create.
        tensor_parallel_size: GPUs per engine for tensor parallelism.
        pretrain: HuggingFace model name or path.
        seed: Random seed.
        max_model_len: Maximum sequence length.
        gpu_memory_utilization: GPU memory fraction for KV cache.
        enable_prefix_caching: Enable prefix caching optimization.
        enforce_eager: Disable CUDA graphs.
        enable_sleep: Enable sleep mode for memory sharing.
        placement_group: Optional Ray placement group for colocation.

    Returns:
        List of Ray actor handles for vLLM engines.
    """
    engines = []
    for i in range(num_engines):
        num_gpus = tensor_parallel_size
        scheduling_strategy = None

        if placement_group is not None:
            from ray.util.scheduling_strategies import PlacementGroupSchedulingStrategy

            scheduling_strategy = PlacementGroupSchedulingStrategy(
                placement_group=placement_group,
                placement_group_bundle_index=i * tensor_parallel_size,
            )
            num_gpus = 0.2  # Fractional GPU for colocation

        engine = LLMRayActor.options(
            num_gpus=num_gpus,
            scheduling_strategy=scheduling_strategy,
        ).remote(
            pretrain=pretrain,
            tensor_parallel_size=tensor_parallel_size,
            seed=seed,
            max_model_len=max_model_len,
            gpu_memory_utilization=gpu_memory_utilization,
            enable_prefix_caching=enable_prefix_caching,
            enforce_eager=enforce_eager,
            enable_sleep=enable_sleep,
        )
        engines.append(engine)

    logger.info(
        "Created %d vLLM engines (TP=%d, sleep=%s)",
        num_engines, tensor_parallel_size, enable_sleep,
    )
    return engines
