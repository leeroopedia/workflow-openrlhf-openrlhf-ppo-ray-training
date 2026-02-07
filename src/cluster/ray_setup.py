"""
Ray cluster initialization and GPU placement group management.

This module handles:
  - Starting the Ray runtime with appropriate environment variables
  - Creating placement groups that control how models are distributed across GPUs
  - Supporting colocation modes where multiple models share the same GPUs

Placement groups are fundamental to OpenRLHF's resource management. They define
which GPUs each model group (Actor, Critic, Reference, Reward) can use, and
enable memory-efficient colocation patterns like the hybrid engine mode.
"""

import logging
from dataclasses import dataclass
from typing import Optional

import ray
from ray.util.placement_group import PlacementGroup, placement_group

logger = logging.getLogger(__name__)


@dataclass
class PlacementConfig:
    """Configuration for Ray placement groups."""

    actor_num_nodes: int = 1
    actor_num_gpus_per_node: int = 8
    ref_num_nodes: int = 1
    ref_num_gpus_per_node: int = 8
    critic_num_nodes: int = 1
    critic_num_gpus_per_node: int = 8
    reward_num_nodes: int = 1
    reward_num_gpus_per_node: int = 8
    colocate_actor_ref: bool = False
    colocate_critic_reward: bool = False
    colocate_all_models: bool = False


def initialize_ray_cluster(address: Optional[str] = None) -> None:
    """Initialize the Ray cluster runtime.

    Args:
        address: Ray cluster address. If None, starts a local cluster.
            Set via RAY_ADDRESS environment variable for multi-node setups.
    """
    if not ray.is_initialized():
        env_vars = {
            "TOKENIZERS_PARALLELISM": "true",
            "NCCL_DEBUG": "WARN",
        }
        ray.init(
            address=address,
            runtime_env={"env_vars": env_vars},
        )
        logger.info("Ray cluster initialized")
    else:
        logger.info("Ray cluster already initialized")


def create_placement_groups(
    config: PlacementConfig,
) -> tuple[Optional[PlacementGroup], Optional[PlacementGroup]]:
    """Create placement groups for model colocation.

    When colocation is enabled, models share GPUs via placement groups.
    This enables the hybrid engine mode where all four models (Actor, Critic,
    Reference, Reward) plus vLLM engines share the same GPU set, using
    sleep/wake scheduling to manage memory.

    Args:
        config: Placement configuration specifying GPU allocation and
            colocation preferences.

    Returns:
        Tuple of (actor_ref_pg, critic_reward_pg). Either may be None
        if colocation is not enabled for that pair.

    Raises:
        AssertionError: If colocated models have mismatched node/GPU counts.
    """
    actor_ref_pg = None
    critic_reward_pg = None

    if config.colocate_actor_ref or config.colocate_all_models:
        assert (
            config.actor_num_nodes == config.ref_num_nodes
            and config.actor_num_gpus_per_node == config.ref_num_gpus_per_node
        ), (
            "Actor and Reference must have the same num_nodes and "
            "num_gpus_per_node when colocated."
        )

        num_gpus = config.actor_num_nodes * config.actor_num_gpus_per_node
        bundles = [{"GPU": 1, "CPU": 1} for _ in range(num_gpus)]
        actor_ref_pg = placement_group(bundles, strategy="PACK")
        ray.get(actor_ref_pg.ready())
        logger.info(
            "Created actor-reference placement group with %d GPUs", num_gpus
        )

    if config.colocate_critic_reward and not config.colocate_all_models:
        assert (
            config.critic_num_nodes == config.reward_num_nodes
            and config.critic_num_gpus_per_node == config.reward_num_gpus_per_node
        ), (
            "Critic and Reward must have the same num_nodes and "
            "num_gpus_per_node when colocated."
        )

        num_gpus = config.critic_num_nodes * config.critic_num_gpus_per_node
        bundles = [{"GPU": 1, "CPU": 1} for _ in range(num_gpus)]
        critic_reward_pg = placement_group(bundles, strategy="PACK")
        ray.get(critic_reward_pg.ready())
        logger.info(
            "Created critic-reward placement group with %d GPUs", num_gpus
        )

    return actor_ref_pg, critic_reward_pg
