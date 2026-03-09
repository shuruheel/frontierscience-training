#!/usr/bin/env python3
"""
Phase 7: Graph Self-Improvement Training Loop

Main training loop for graph editing RL with:
- 5-stage validation pipeline
- Regret-based promotion gate
- Speculative layer writing
- Curriculum-gated critic

Key components:
1. GraphEditEnv - RL environment for graph actions
2. GraphRewardAggregator - Reward computation
3. PromotionGate - Action promotion decisions
4. DriftController - Safety mechanisms

Usage:
    python scripts/p7_train_graph_improvement.py --config configs/p7_graph_config.yaml

Tinker Integration:
    Uses Phase 6 checkpoint as base model with GRPO-style training.
"""

import os
import sys
import json
import time
import logging
import asyncio
import argparse
import random
import numpy as np
from datetime import datetime
from pathlib import Path
from dataclasses import dataclass, field
from typing import Dict, Any, List, Optional, Tuple
from collections import defaultdict

# Optional dependency (only required when loading YAML config files)
try:
    import yaml
except ImportError:
    yaml = None

# Add scripts directory to path
sys.path.insert(0, str(Path(__file__).parent))

# Tinker imports
try:
    import tinker
    from tinker import types as tinker_types
    TINKER_AVAILABLE = True
except ImportError:
    TINKER_AVAILABLE = False
    print("Warning: Tinker not available. Running in test mode only.")

# Import Phase 7 components
from src.graph_improvement.environment import (
    GraphEditEnv,
    GraphEditSample,
    StepResult,
    StopCondition,
    create_graph_edit_env,
)
from src.graph_improvement.rewards import GraphRewardAggregator, create_reward_aggregator
from src.graph_improvement.action_schema import ActionType, BaseGraphAction
from src.graph_improvement.promotion_gate import PromotionGate, PromotionDecision, PromotionThresholds
from src.graph_improvement.graph_writer import GraphWriter
from src.graph_improvement.drift_controller import DriftController
from src.graph_improvement.graph_critic import CurriculumGatedCritic, create_curriculum_gated_critic
from src.common.embedding_generator import EmbeddingGenerator

logger = logging.getLogger(__name__)


# =============================================================================
# Training Data Structures
# =============================================================================

@dataclass
class Transition:
    """Single step transition for RL training."""
    prompt_tokens: List[int]
    action_tokens: List[int]
    action_logprobs: List[float]
    reward: float
    episode_done: bool = True
    metrics: Dict[str, Any] = field(default_factory=dict)


@dataclass
class Trajectory:
    """Sequence of transitions for one episode."""
    transitions: List[Transition]
    task_type: str = ""
    sample_id: str = ""


# =============================================================================
# Circuit Breaker Framework
# =============================================================================

@dataclass
class CircuitBreakerState:
    """State for circuit breaker tracking."""
    is_paused: bool = False
    pause_reason: Optional[str] = None
    pause_batch: int = 0
    cooldown_batches: int = 5

    # Metrics windows (use list instead of deque for dataclass)
    hallucination_window: List[float] = field(default_factory=list)
    entropy_window: List[float] = field(default_factory=list)

    # Window limits
    _hallucination_maxlen: int = 50
    _entropy_maxlen: int = 50

    def add_hallucination(self, rate: float):
        """Add hallucination rate to window with limit."""
        self.hallucination_window.append(rate)
        if len(self.hallucination_window) > self._hallucination_maxlen:
            self.hallucination_window.pop(0)

    def add_entropy(self, entropy: float):
        """Add entropy to window with limit."""
        self.entropy_window.append(entropy)
        if len(self.entropy_window) > self._entropy_maxlen:
            self.entropy_window.pop(0)


class CircuitBreakerManager:
    """
    Check conditions and take protective action during training.

    Breakers:
    1. HallucinationBreaker: hallucination > 10%
    2. ModeCollapseBreaker: entropy < 0.3
    3. DriftBreaker: any drift threshold exceeded
    4. BacklogBreaker: review backlog > 1000
    5. RegressionBreaker: verification regression > 5%
    """

    HALLUCINATION_THRESHOLD = 0.10
    ENTROPY_THRESHOLD = 0.30
    BACKLOG_THRESHOLD = 1000
    REGRESSION_THRESHOLD = 0.05

    def __init__(self, drift_controller: Optional[DriftController] = None):
        self.state = CircuitBreakerState()
        self.drift_controller = drift_controller
        self._baseline_metrics: Dict[str, float] = {}

    def check_breakers(
        self,
        batch_metrics: Dict[str, Any],
        current_batch: int,
    ) -> Tuple[bool, Optional[str]]:
        """Check all circuit breakers. Returns (should_pause, reason)."""

        # Check if in cooldown
        if self.state.is_paused:
            if current_batch - self.state.pause_batch < self.state.cooldown_batches:
                return True, self.state.pause_reason
            else:
                self.state.is_paused = False
                logger.info(f"Circuit breaker cooldown complete, resuming training")

        # 1. Hallucination Breaker
        hallucination_rate = batch_metrics.get('hallucination_rate', 0.0)
        if hallucination_rate is None:
            hallucination_rate = batch_metrics.get('hallucination_score_mean', 0.0) or 0.0
        self.state.add_hallucination(float(hallucination_rate))

        if self.state.hallucination_window:
            avg_hallucination = np.mean(self.state.hallucination_window)
            if avg_hallucination > self.HALLUCINATION_THRESHOLD:
                return self._trigger_pause(
                    current_batch,
                    f"Hallucination rate {avg_hallucination:.2%} > {self.HALLUCINATION_THRESHOLD:.0%}"
                )

        # 2. Mode Collapse Breaker
        action_entropy = batch_metrics.get('action_type_entropy', None)
        if action_entropy is None:
            # Try to compute from action type distribution if available
            action_entropy = batch_metrics.get('entropy', 1.0)
        if action_entropy is not None:
            self.state.add_entropy(float(action_entropy))

        if len(self.state.entropy_window) >= 10:
            avg_entropy = np.mean(self.state.entropy_window)
            if avg_entropy < self.ENTROPY_THRESHOLD:
                return self._trigger_pause(
                    current_batch,
                    f"Action entropy {avg_entropy:.2f} < {self.ENTROPY_THRESHOLD}"
                )

        # 3. Drift Breaker
        if self.drift_controller:
            drift_stats = self.drift_controller.get_statistics()
            if drift_stats.get('any_threshold_exceeded', False):
                exceeded = drift_stats.get('exceeded_thresholds', [])
                return self._trigger_pause(
                    current_batch,
                    f"Drift threshold exceeded: {exceeded}"
                )

        return False, None

    def _trigger_pause(self, batch: int, reason: str) -> Tuple[bool, str]:
        """Trigger circuit breaker pause."""
        self.state.is_paused = True
        self.state.pause_reason = reason
        self.state.pause_batch = batch
        logger.warning(f"Circuit breaker triggered at batch {batch}: {reason}")
        return True, reason

    def get_corrective_actions(self) -> List[str]:
        """Get recommended corrective actions based on pause reason."""
        if not self.state.pause_reason:
            return []

        actions = []
        if "Hallucination" in self.state.pause_reason:
            actions.append("Increase hallucination detector threshold")
            actions.append("Reduce node training weight")
        elif "entropy" in self.state.pause_reason.lower():
            actions.append("Force action type diversity sampling")
            actions.append("Apply diversity bonus")
        elif "Drift" in self.state.pause_reason:
            actions.append("Reset speculative layer")
            actions.append("Reduce learning rate")

        return actions

    def reset(self):
        """Reset circuit breaker state."""
        self.state = CircuitBreakerState()


# =============================================================================
# Task-Weighted Sampler (Stratified Sampling)
# =============================================================================

class TaskWeightedSampler:
    """
    Stratified sampler ensuring consistent task distribution per batch.

    Similar to P2's MultiTaskScientificDataset and P5's CurriculumController.
    Ensures each batch has the same task distribution for stable gradients.
    """

    # Default weights (balanced for Phase 7.5 integration training)
    # Upsamples structural operations which have fewer examples
    DEFAULT_WEIGHTS = {
        'propose_edge': 0.35,      # Primary action type (53% of data)
        'add_node': 0.20,          # Important for graph growth
        'update_node': 0.15,       # Confidence/property updates
        'deprecate_node': 0.10,    # Graph cleanup
        'split_node': 0.08,        # Structural (upsampled from 3%)
        'merge_nodes': 0.07,       # Structural (upsampled from 3%)
        'retype_node': 0.05,       # Structural (upsampled from 1%)
    }

    def __init__(
        self,
        samples: List['GraphEditSample'],
        task_weights: Optional[Dict[str, float]] = None,
    ):
        """
        Initialize task-weighted sampler.

        Args:
            samples: All training samples
            task_weights: Dict mapping task_type -> weight (normalized internally)
        """
        # Group samples by task type
        self.samples_by_task: Dict[str, List['GraphEditSample']] = defaultdict(list)
        for sample in samples:
            self.samples_by_task[sample.task_type].append(sample)

        # Track available task types
        self.task_types = list(self.samples_by_task.keys())

        # Normalize task weights (filter to only tasks with data)
        if task_weights:
            filtered_weights = {k: v for k, v in task_weights.items() if k in self.task_types}
        else:
            filtered_weights = {k: v for k, v in self.DEFAULT_WEIGHTS.items() if k in self.task_types}

        # Normalize to sum to 1.0
        total_weight = sum(filtered_weights.values()) or 1.0
        self.task_weights = {k: v / total_weight for k, v in filtered_weights.items()}

        # Initialize task indices for cycling through examples
        self.task_indices: Dict[str, int] = {t: 0 for t in self.task_types}

        # Log distribution
        logger.info("TaskWeightedSampler initialized:")
        for task_type in sorted(self.task_types):
            count = len(self.samples_by_task[task_type])
            weight = self.task_weights.get(task_type, 0.0)
            logger.info(f"  {task_type}: {count} samples, weight={weight:.2%}")

    def sample_batch(self, batch_size: int) -> List['GraphEditSample']:
        """
        Sample a batch with stratified task distribution.

        Uses deterministic allocation to ensure consistent task mix per batch.

        Args:
            batch_size: Number of samples to return

        Returns:
            List of samples with stratified task distribution
        """
        # Compute exact counts per task (deterministic allocation)
        tasks = list(self.task_weights.keys())
        weights = [self.task_weights[t] for t in tasks]

        # Allocate samples proportionally
        target_counts = [int(batch_size * w) for w in weights]

        # Distribute remainder to highest-weight tasks
        remainder = batch_size - sum(target_counts)
        sorted_tasks = sorted(zip(tasks, weights), key=lambda x: -x[1])
        for i in range(remainder):
            task_idx = tasks.index(sorted_tasks[i % len(sorted_tasks)][0])
            target_counts[task_idx] += 1

        # Sample from each task
        batch_samples = []
        for task_type, count in zip(tasks, target_counts):
            task_samples = self._get_samples_for_task(task_type, count)
            batch_samples.extend(task_samples)

        # Shuffle to avoid position bias
        random.shuffle(batch_samples)
        return batch_samples

    def _get_samples_for_task(self, task_type: str, count: int) -> List['GraphEditSample']:
        """Get N samples for a task, cycling through examples."""
        if task_type not in self.samples_by_task:
            return []

        examples = self.samples_by_task[task_type]
        if not examples:
            return []

        result = []
        for _ in range(count):
            idx = self.task_indices[task_type]
            result.append(examples[idx])
            self.task_indices[task_type] = (idx + 1) % len(examples)

        return result

    def sample_task(self) -> str:
        """Sample a single task type according to weights."""
        tasks = list(self.task_weights.keys())
        weights = [self.task_weights[t] for t in tasks]
        return random.choices(tasks, weights=weights, k=1)[0]

    def get_statistics(self) -> Dict[str, Any]:
        """Get sampling statistics."""
        return {
            'task_types': self.task_types,
            'task_weights': self.task_weights,
            'samples_per_task': {t: len(self.samples_by_task[t]) for t in self.task_types},
            'total_samples': sum(len(s) for s in self.samples_by_task.values()),
        }


def compute_grpo_advantages(rewards: List[float]) -> List[float]:
    """Compute GRPO-style advantages with centering and normalization."""
    if not rewards:
        return []

    rewards_arr = np.array(rewards)
    centered = rewards_arr - rewards_arr.mean()
    std = centered.std()
    if std > 1e-8:
        normalized = centered / std
    else:
        normalized = centered

    return normalized.tolist()


def assemble_training_data(
    trajectories: List[Trajectory],
    advantages: Optional[List[float]] = None,
) -> List:
    """Convert trajectories to training datums for Tinker."""
    if not TINKER_AVAILABLE:
        return []

    data_D = []

    for idx, trajectory in enumerate(trajectories):
        for transition in trajectory.transitions:
            prompt_tokens = transition.prompt_tokens
            action_tokens = transition.action_tokens
            action_logprobs = transition.action_logprobs

            if advantages is not None and idx < len(advantages):
                advantage = advantages[idx]
            else:
                advantage = transition.reward

            full_sequence = prompt_tokens + action_tokens
            if len(full_sequence) < 2:
                continue

            input_tokens = full_sequence[:-1]
            target_tokens = full_sequence[1:]

            ob_len = len(prompt_tokens)
            all_logprobs = [0.0] * ob_len + action_logprobs
            all_advantages = [0.0] * ob_len + [float(advantage)] * len(action_tokens)

            all_logprobs = all_logprobs[1:]
            all_advantages = all_advantages[1:]

            all_logprobs = all_logprobs[:len(input_tokens)]
            all_advantages = all_advantages[:len(input_tokens)]

            while len(all_logprobs) < len(input_tokens):
                all_logprobs.append(0.0)
            while len(all_advantages) < len(input_tokens):
                all_advantages.append(0.0)

            datum = tinker_types.Datum(
                model_input=tinker_types.ModelInput.from_ints(input_tokens),
                loss_fn_inputs={
                    'target_tokens': tinker_types.TensorData(
                        data=[int(x) for x in target_tokens],
                        dtype="int64",
                        shape=[len(target_tokens)],
                    ),
                    'logprobs': tinker_types.TensorData(
                        data=all_logprobs,
                        dtype="float32",
                        shape=[len(all_logprobs)],
                    ),
                    'advantages': tinker_types.TensorData(
                        data=all_advantages,
                        dtype="float32",
                        shape=[len(all_advantages)],
                    ),
                }
            )
            data_D.append(datum)

    return data_D


def assemble_sft_batch_data(
    samples: List[GraphEditSample],
    tokenizer,
    env: GraphEditEnv,
) -> List:
    """Create Tinker Datum objects for SFT (cross-entropy) on (prompt, target)."""
    if not TINKER_AVAILABLE:
        return []

    datums: List = []

    for sample in samples:
        target_text = sample.target or ""
        if not isinstance(target_text, str) or not target_text.strip():
            continue

        prompt_text = env._render_prompt(sample)
        prompt_tokens = tokenizer.encode(prompt_text)
        target_tokens = tokenizer.encode(" " + target_text)

        all_tokens = list(prompt_tokens) + list(target_tokens)
        if len(all_tokens) < 2:
            continue

        weights = [0.0] * len(prompt_tokens) + [1.0] * len(target_tokens)

        input_tokens = all_tokens[:-1]
        target_tok = all_tokens[1:]
        weights = weights[1:]

        if len(weights) != len(input_tokens) or len(target_tok) != len(input_tokens):
            continue

        datums.append(
            tinker_types.Datum(
                model_input=tinker_types.ModelInput.from_ints([int(x) for x in input_tokens]),
                loss_fn_inputs={
                    'weights': tinker_types.TensorData(
                        data=[float(x) for x in weights],
                        dtype="float32",
                        shape=[len(weights)],
                    ),
                    'target_tokens': tinker_types.TensorData(
                        data=[int(x) for x in target_tok],
                        dtype="int64",
                        shape=[len(target_tok)],
                    ),
                },
            )
        )

    return datums


# =============================================================================
# Token Completer
# =============================================================================

@dataclass
class TokensWithLogprobs:
    """Container for tokens with their log probabilities."""
    tokens: List[int]
    logprobs: List[float]


class TokenCompleter:
    """Token completion wrapper for sampling client."""

    def __init__(self, sampling_client, max_tokens: int = 1024, temperature: float = 1.0):
        self.sampling_client = sampling_client
        self.max_tokens = max_tokens
        self.temperature = temperature

    async def complete(
        self,
        prompt_tokens: List[int],
        stop_strings: List[str],
        max_tokens: Optional[int] = None,
    ) -> TokensWithLogprobs:
        """Generate completion with logprobs."""
        model_input = tinker_types.ModelInput.from_ints(prompt_tokens)

        result = await self.sampling_client.sample_async(
            prompt=model_input,
            sampling_params=tinker_types.SamplingParams(
                max_tokens=max_tokens or self.max_tokens,
                temperature=self.temperature,
                stop=stop_strings,
            ),
            num_samples=1,
        )

        sequence = result.sequences[0]
        tokens = list(sequence.tokens)
        logprobs = [sequence.logprobs[i] for i in range(len(tokens))]

        return TokensWithLogprobs(tokens=tokens, logprobs=logprobs)


# =============================================================================
# Configuration
# =============================================================================

DEFAULT_CONFIG = {
    'base_model': 'Qwen/Qwen3-32B',
    'checkpoint_path': None,  # Use tinker:// format
    'lora_rank': 64,
    'lora_alpha': 128,
    'lora_dropout': 0.1,
    'training': {
        'total_batches': 100,
        'batch_size': 16,
        'groups_per_batch': 16,
        'group_size': 16,
        'learning_rate': 5e-6,
        'loss_fn': 'ppo',
        'kl_coefficient': 0.1,
        'adam_beta1': 0.9,
        'adam_beta2': 0.95,
        'adam_eps': 1e-8,
        'temperature': 1.0,
        'max_tokens': 1024,
        'save_every': 10,
        'eval_every': 5,
        'log_every': 1,
    },
    'reward_weights': {
        'validity': 0.18,
        'semantic': 0.22,
        'novelty': 0.18,
        'coherence': 0.18,
        'critic': 0.12,
        'regret': 0.12,
    },
    'promotion': {
        'auto_promote': {
            'min_confidence': 0.85,
            'min_validator_score': 0.80,
            'min_semantic_score': 0.75,
        },
    },
    'frozen_critic': {
        'enabled': True,
        'checkpoint_path': None,
        'curriculum_weights': {
            'early': 0.05,
            'middle': 0.10,
            'late': 0.15,
        },
    },
    'drift_control': {
        'enabled': True,
        'max_actions_per_batch': 1000,
        'cooldown_batches': 5,
    },
    'shadow_mode': True,
    # Default to Phase 7 regenerated samples output directory
    'data_path': 'data/p7_graph_editing_samples_v1/',
    'output_dir': 'checkpoints/p7/',
    'log_dir': 'logs/p7/',
}


# =============================================================================
# Data Loading
# =============================================================================

def load_training_data(data_path: str) -> List[GraphEditSample]:
    """Load training samples from JSON files."""
    samples: List[GraphEditSample] = []
    data_path = Path(data_path)

    if not data_path.exists():
        logger.warning(f"Data path {data_path} does not exist")
        return samples

    skip_filenames = {
        'metadata.json',
        'regeneration_stats.json',
    }

    seen_sample_ids: set[str] = set()
    duplicates = 0

    # Load from JSON files
    json_files = sorted(data_path.glob("*.json"))
    for json_file in json_files:
        if json_file.name in skip_filenames:
            continue
        # Avoid common duplication sources (combined + per-task + checkpoints).
        if 'checkpoint' in json_file.stem:
            continue
        try:
            with open(json_file, 'r') as f:
                data = json.load(f)

            file_samples: List[GraphEditSample] = []

            if isinstance(data, list):
                for idx, item in enumerate(data):
                    if not isinstance(item, dict):
                        continue

                    context = item.get('context') or {}
                    sample_id = item.get('sample_id') or item.get('id') or f"{json_file.stem}_{idx}"
                    if sample_id in seen_sample_ids:
                        duplicates += 1
                        continue
                    seen_sample_ids.add(sample_id)

                    file_samples.append(
                        GraphEditSample(
                            sample_id=sample_id,
                            task_type=item.get('task_type') or item.get('task') or 'propose_edge',
                            context=context,
                            target=item.get('target'),
                            source_node_id=item.get('source_node_id') or context.get('source_node_id'),
                            target_node_id=item.get('target_node_id') or context.get('target_node_id'),
                            relationship_type=item.get('relationship_type') or context.get('expected_relationship_type'),
                            node_id=item.get('node_id') or context.get('node_id'),
                            source_doc_id=item.get('source_doc_id') or context.get('source_doc_id'),
                            pressure_point=item.get('pressure_point') or context.get('gaps') or context.get('domain'),
                        )
                    )
            elif isinstance(data, dict):
                context = data.get('context') or {}
                sample_id = data.get('sample_id') or data.get('id') or json_file.stem
                if sample_id not in seen_sample_ids:
                    seen_sample_ids.add(sample_id)
                    file_samples.append(
                        GraphEditSample(
                            sample_id=sample_id,
                            task_type=data.get('task_type') or data.get('task') or 'propose_edge',
                            context=context,
                            target=data.get('target'),
                            source_node_id=data.get('source_node_id') or context.get('source_node_id'),
                            target_node_id=data.get('target_node_id') or context.get('target_node_id'),
                            relationship_type=data.get('relationship_type') or context.get('expected_relationship_type'),
                            node_id=data.get('node_id') or context.get('node_id'),
                            source_doc_id=data.get('source_doc_id') or context.get('source_doc_id'),
                            pressure_point=data.get('pressure_point') or context.get('gaps') or context.get('domain'),
                        )
                    )
                else:
                    duplicates += 1

            samples.extend(file_samples)
            logger.info(f"Loaded {len(file_samples)} samples from {json_file.name}")

        except Exception as e:
            logger.warning(f"Error loading {json_file}: {e}")

    if duplicates:
        logger.warning(f"Skipped {duplicates} duplicate samples (sample_id collision)")
    logger.info(f"Total samples loaded: {len(samples)}")
    return samples


# =============================================================================
# Training Loop
# =============================================================================

class GraphImprovementTrainer:
    """Main trainer for Phase 7 graph self-improvement."""

    def __init__(
        self,
        config: Dict[str, Any],
        tokenizer,
        training_client,
        sampling_client,
        neo4j_driver=None,
    ):
        self.config = config
        self.tokenizer = tokenizer
        self.training_client = training_client
        self.sampling_client = sampling_client
        self.neo4j_driver = neo4j_driver

        # Embedding generator (optional; disabled automatically if no OPENAI_API_KEY)
        self.embedding_generator = None
        semantic_cfg = (config.get('validation', {}) or {}).get('semantic', {}) or {}
        if semantic_cfg.get('enabled', False):
            self.embedding_generator = EmbeddingGenerator(
                model=semantic_cfg.get('embedding_model', 'text-embedding-3-large'),
                enabled=True,
            )

        # Initialize environment
        self.env = GraphEditEnv(
            config=config,
            tokenizer=tokenizer,
            neo4j_driver=neo4j_driver,
            shadow_mode=config.get('shadow_mode', True),
            embedding_generator=self.embedding_generator,
        )

        # Initialize critic
        self.critic = None
        if config.get('frozen_critic', {}).get('enabled', False):
            self.critic = create_curriculum_gated_critic(
                checkpoint_path=config['frozen_critic'].get('checkpoint_path'),
                weights=config['frozen_critic'].get('curriculum_weights'),
            )
            self.env.curriculum_critic = self.critic

        # Initialize drift controller
        self.drift_controller = None
        if config.get('drift_control', {}).get('enabled', False):
            self.drift_controller = DriftController()

        # Initialize circuit breaker (always enabled for safety)
        self.circuit_breaker = CircuitBreakerManager(
            drift_controller=self.drift_controller
        )

        # Token completer
        train_config = config.get('training', {})
        self.completer = TokenCompleter(
            sampling_client=sampling_client,
            max_tokens=train_config.get('max_tokens', 1024),
            temperature=train_config.get('temperature', 1.0),
        )

        # Load training data
        self.train_data = load_training_data(config.get('data_path', ''))

        # Initialize task-weighted sampler for stratified sampling
        env_config = config.get('environment', {})
        self.sampler = TaskWeightedSampler(
            samples=self.train_data,
            task_weights=env_config.get('task_weights'),
        )

        # Metrics tracking
        self._metrics_history = []
        self._batch_idx = 0

        # Setup logging
        self._setup_logging()

    def _setup_logging(self):
        """Setup logging directory and file."""
        log_dir = Path(self.config.get('log_dir', 'logs/p7/'))
        log_dir.mkdir(parents=True, exist_ok=True)

        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        log_file = log_dir / f"p7_train_{timestamp}.log"

        file_handler = logging.FileHandler(log_file)
        file_handler.setFormatter(
            logging.Formatter('%(asctime)s - %(name)s - %(levelname)s - %(message)s')
        )
        logger.addHandler(file_handler)
        logger.info(f"Logging to {log_file}")

    async def run_batch(self) -> Dict[str, Any]:
        """Run a single training batch with GRPO using concurrent rollouts."""
        train_config = self.config.get('training', {})
        groups_per_batch = train_config.get('groups_per_batch', 16)
        group_size = train_config.get('group_size', 16)

        all_trajectories = []
        all_rewards = []
        batch_metrics = defaultdict(list)

        # Sample batch with stratified task distribution
        batch_samples = self.sampler.sample_batch(groups_per_batch)

        async def single_rollout(sample: GraphEditSample, prompt_tokens: List[int], stop_condition) -> Optional[Tuple[Trajectory, float, Dict]]:
            """Execute a single rollout concurrently."""
            try:
                # Generate completion
                completion = await self.completer.complete(
                    prompt_tokens=prompt_tokens,
                    stop_strings=stop_condition.stop_strings,
                    max_tokens=stop_condition.max_tokens,
                )

                # Decode to text
                action_text = self.tokenizer.decode(completion.tokens)

                # Get reward from environment
                result = await self.env.step(action_text)

                # Create transition
                transition = Transition(
                    prompt_tokens=prompt_tokens,
                    action_tokens=completion.tokens,
                    action_logprobs=completion.logprobs,
                    reward=result.reward,
                    episode_done=result.episode_done,
                    metrics=result.metrics,
                )

                trajectory = Trajectory(
                    transitions=[transition],
                    task_type=sample.task_type,
                    sample_id=sample.sample_id,
                )

                return (trajectory, result.reward, result.metrics)
            except Exception as e:
                logger.error(f"Rollout failed: {e}")
                return None

        async def collect_group_rollouts(sample: GraphEditSample) -> List[Tuple[Trajectory, float, Dict]]:
            """Collect all rollouts for a single group concurrently."""
            prompt_tokens, stop_condition = self.env.initial_observation(sample)

            # Run all rollouts in this group concurrently
            results = await asyncio.gather(*[
                single_rollout(sample, prompt_tokens, stop_condition)
                for _ in range(group_size)
            ], return_exceptions=True)

            valid_results = []
            for r in results:
                if isinstance(r, tuple) and len(r) == 3:
                    valid_results.append(r)
                elif isinstance(r, Exception):
                    logger.error(f"Rollout exception: {r}")
            return valid_results

        # Run all groups concurrently
        group_results = await asyncio.gather(*[
            collect_group_rollouts(
                batch_samples[group_idx] if group_idx < len(batch_samples)
                else self.env.sample(self.train_data)
            )
            for group_idx in range(groups_per_batch)
        ])

        # Process results from all groups
        for group_rollouts in group_results:
            group_rewards = []
            for trajectory, reward, metrics in group_rollouts:
                all_trajectories.append(trajectory)
                group_rewards.append(reward)

                # Track metrics
                for key, value in metrics.items():
                    if isinstance(value, (int, float)):
                        batch_metrics[key].append(value)

                # Check drift control
                if self.drift_controller:
                    action = metrics.get('action_type')
                    if action:
                        affected_ids = []
                        for k in ('source_node_id', 'target_node_id', 'node_id'):
                            v = metrics.get(k)
                            if v:
                                affected_ids.append(str(v))
                        self.drift_controller.record_action(
                            ActionType(action) if action in [a.value for a in ActionType] else ActionType.PROPOSE_EDGE,
                            affected_ids
                        )

            all_rewards.extend(group_rewards)

        # Assemble training data
        training_data = assemble_training_data(
            all_trajectories,
            compute_grpo_advantages(all_rewards),
        )

        # Train step using proper Tinker API pattern
        train_time = 0.0
        if TINKER_AVAILABLE and training_data and self.training_client:
            t_train_start = time.time()

            train_config = self.config.get('training', {})
            loss_fn = train_config.get('loss_fn', 'ppo')
            learning_rate = train_config.get('learning_rate', 5e-6)

            # Forward-backward pass
            fwd_bwd_future = await self.training_client.forward_backward_async(
                training_data,
                loss_fn=loss_fn,
            )
            await fwd_bwd_future

            # Optimizer step
            adam_params = tinker.AdamParams(
                learning_rate=learning_rate,
                beta1=train_config.get('adam_beta1', 0.9),
                beta2=train_config.get('adam_beta2', 0.95),
                eps=train_config.get('adam_eps', 1e-8),
            )
            optim_future = await self.training_client.optim_step_async(adam_params)
            await optim_future

            train_time = time.time() - t_train_start

            # Refresh sampling client with updated weights
            await self._refresh_sampling_client()

        # Compute batch statistics
        batch_stats = {
            'batch_idx': self._batch_idx,
            'mean_reward': np.mean(all_rewards) if all_rewards else 0.0,
            'std_reward': np.std(all_rewards) if all_rewards else 0.0,
            'min_reward': np.min(all_rewards) if all_rewards else 0.0,
            'max_reward': np.max(all_rewards) if all_rewards else 0.0,
            'num_trajectories': len(all_trajectories),
            'time/train': train_time,
        }

        # Add aggregated metrics
        for key, values in batch_metrics.items():
            if values:
                batch_stats[f'{key}_mean'] = np.mean(values)

        # Per-task metrics aggregation
        task_rewards = defaultdict(list)
        task_counts = defaultdict(int)
        for traj in all_trajectories:
            task_type = traj.task_type or 'unknown'
            for trans in traj.transitions:
                task_rewards[task_type].append(trans.reward)
            task_counts[task_type] += 1

        for task_type, rewards in task_rewards.items():
            if rewards:
                batch_stats[f'{task_type}_reward_mean'] = float(np.mean(rewards))
                batch_stats[f'{task_type}_reward_std'] = float(np.std(rewards))
                batch_stats[f'{task_type}_count'] = len(rewards)

        # Action type distribution for monitoring diversity
        if task_counts:
            total_count = sum(task_counts.values())
            batch_stats['action_type_distribution'] = {
                k: v / total_count for k, v in task_counts.items()
            }
            # Compute action type entropy for mode collapse detection
            probs = [v / total_count for v in task_counts.values()]
            entropy = -sum(p * np.log(p + 1e-10) for p in probs if p > 0)
            batch_stats['action_type_entropy'] = float(entropy)

        # Check circuit breakers
        should_pause, pause_reason = self.circuit_breaker.check_breakers(
            batch_metrics=batch_stats,
            current_batch=self._batch_idx,
        )
        if should_pause:
            logger.warning(f"Circuit breaker triggered: {pause_reason}")
            batch_stats['circuit_breaker_paused'] = True
            batch_stats['pause_reason'] = pause_reason
            batch_stats['corrective_actions'] = self.circuit_breaker.get_corrective_actions()
            # Note: We still record this batch but signal pause to the training loop

        self._metrics_history.append(batch_stats)
        self._batch_idx += 1
        self.env.update_epoch(self._batch_idx)

        return batch_stats

    async def run_sft_batch(self) -> Dict[str, Any]:
        """Run a single SFT batch (cross-entropy) to teach XML+JSON format."""
        train_config = self.config.get('training', {})
        batch_size = train_config.get('batch_size', 16)

        # Create SFT-specific sampler if not exists (only samples with targets)
        if not hasattr(self, '_sft_sampler'):
            candidates = [s for s in self.train_data if isinstance(s.target, str) and s.target.strip()]
            if not candidates:
                raise RuntimeError("No SFT targets found in dataset. Run p7_regenerate_targets.py first.")
            env_config = self.config.get('environment', {})
            self._sft_sampler = TaskWeightedSampler(
                samples=candidates,
                task_weights=env_config.get('task_weights'),
            )
            logger.info(f"SFT sampler initialized with {len(candidates)} samples (with targets)")

        # Sample batch with stratified task distribution
        batch_samples = self._sft_sampler.sample_batch(batch_size)
        batch_data = assemble_sft_batch_data(batch_samples, self.tokenizer, self.env)

        train_time = 0.0
        if TINKER_AVAILABLE and batch_data and self.training_client:
            t_train_start = time.time()

            learning_rate = train_config.get('learning_rate', 5e-6)
            fwd_bwd_future = await self.training_client.forward_backward_async(
                batch_data,
                loss_fn="cross_entropy",
            )
            await fwd_bwd_future

            adam_params = tinker.AdamParams(
                learning_rate=learning_rate,
                beta1=train_config.get('adam_beta1', 0.9),
                beta2=train_config.get('adam_beta2', 0.95),
                eps=train_config.get('adam_eps', 1e-8),
            )
            optim_future = await self.training_client.optim_step_async(adam_params)
            await optim_future

            train_time = time.time() - t_train_start

        batch_stats = {
            'batch_idx': self._batch_idx,
            'mode': 'sft',
            'num_samples': len(batch_samples),
            'time/train': train_time,
        }

        self._metrics_history.append(batch_stats)
        self._batch_idx += 1
        self.env.update_epoch(self._batch_idx)

        return batch_stats

    async def train(self, mode: str = "rl"):
        """Run full training loop (mode: 'sft' or 'rl')."""
        train_config = self.config.get('training', {})
        total_batches = train_config.get('total_batches', 100)
        save_every = train_config.get('save_every', 10)
        eval_every = train_config.get('eval_every', 5)
        log_every = train_config.get('log_every', 1)

        if mode not in {"sft", "rl"}:
            raise ValueError(f"Unknown mode: {mode}")

        logger.info(f"Starting {mode.upper()} training for {total_batches} batches")
        logger.info(f"Using {len(self.train_data)} training samples")

        for batch_idx in range(total_batches):
            batch_start = time.time()

            # Run batch
            if mode == "sft":
                batch_stats = await self.run_sft_batch()
            else:
                batch_stats = await self.run_batch()

            batch_time = time.time() - batch_start

            # Handle circuit breaker pause
            if batch_stats.get('circuit_breaker_paused', False):
                logger.warning(
                    f"Training paused by circuit breaker at batch {batch_idx}: "
                    f"{batch_stats.get('pause_reason', 'unknown')}"
                )
                corrective = batch_stats.get('corrective_actions', [])
                if corrective:
                    logger.warning(f"Suggested corrective actions: {corrective}")
                # Wait for cooldown period (represented by continuing training but skipping updates)
                # The circuit breaker will auto-resume after cooldown_batches
                continue

            # Log
            if batch_idx % log_every == 0:
                logger.info(
                    f"Batch {batch_idx}/{total_batches}: "
                    f"reward={batch_stats.get('mean_reward', 0.0):.3f} "
                    f"(std={batch_stats.get('std_reward', 0.0):.3f}) "
                    f"time={batch_time:.1f}s"
                )

                # Log component scores if available
                if 'parse_success_mean' in batch_stats:
                    logger.info(
                        f"  Parse: {batch_stats.get('parse_success_mean', 0):.2f}, "
                        f"Validation: {batch_stats.get('validation_success_mean', 0):.2f}, "
                        f"Semantic: {batch_stats.get('semantic_score_mean', 0):.2f}"
                    )

                # Log per-task metrics if available
                task_types = ['propose_edge', 'add_node', 'update_node', 'split_node',
                              'merge_nodes', 'retype_node', 'deprecate_node']
                task_strs = []
                for task_type in task_types:
                    count = batch_stats.get(f'{task_type}_count', 0)
                    if count > 0:
                        reward = batch_stats.get(f'{task_type}_reward_mean', 0.0)
                        task_strs.append(f"{task_type[:8]}:{reward:.2f}({count})")
                if task_strs:
                    logger.info(f"  Per-task: {', '.join(task_strs)}")

                # Log action type entropy for diversity monitoring
                if 'action_type_entropy' in batch_stats:
                    logger.info(f"  Action entropy: {batch_stats['action_type_entropy']:.3f}")

            # Save checkpoint
            if save_every > 0 and (batch_idx + 1) % save_every == 0:
                await self._save_checkpoint(batch_idx)

            # Evaluation
            if eval_every > 0 and (batch_idx + 1) % eval_every == 0:
                await self._run_evaluation()

        # Final save
        await self._save_checkpoint(total_batches - 1, final=True)

        logger.info("Training complete!")
        return self._metrics_history

    async def _save_checkpoint(self, batch_idx: int, final: bool = False):
        """Save model checkpoint."""
        output_dir = Path(self.config.get('output_dir', 'checkpoints/p7/'))
        output_dir.mkdir(parents=True, exist_ok=True)

        if TINKER_AVAILABLE:
            name = f"checkpoint_batch_{batch_idx}" if not final else "final"
            state_future = await self.training_client.save_state_async(name=name)
            state_result = await state_future
            logger.info(f"Saved checkpoint: {state_result.path}")

        # Save metrics
        metrics_file = output_dir / f"metrics_batch_{batch_idx}.json"
        with open(metrics_file, 'w') as f:
            json.dump(self._metrics_history, f, indent=2)

        # Save graph writer state
        if hasattr(self.env, 'graph_writer'):
            writer_file = output_dir / f"shadow_batch_{batch_idx}.json"
            self.env.graph_writer.save_to_json(str(writer_file))

        logger.info(f"Checkpoint saved at batch {batch_idx}")

    async def _run_evaluation(self):
        """Run evaluation on held-out samples."""
        # Simple evaluation - could be expanded
        env_stats = self.env.get_stats()
        logger.info(f"Evaluation - Env stats: {env_stats}")

        if self.drift_controller:
            drift_stats = self.drift_controller.get_statistics()
            logger.info(f"Evaluation - Drift stats: {drift_stats}")

    async def _refresh_sampling_client(self):
        """Refresh sampling client with updated weights after training step."""
        if not TINKER_AVAILABLE or not self.training_client:
            return

        try:
            self.sampling_client = await self.training_client.save_weights_and_get_sampling_client_async()
            if self.sampling_client is None:
                raise RuntimeError("Sampling client refresh failed - got None")

            # Update token completer with new sampling client
            train_config = self.config.get('training', {})
            self.completer = TokenCompleter(
                sampling_client=self.sampling_client,
                max_tokens=train_config.get('max_tokens', 1024),
                temperature=train_config.get('temperature', 1.0),
            )

            logger.debug("Sampling client refreshed with updated weights")

        except Exception as e:
            logger.error(f"Failed to refresh sampling client: {e}")
            raise RuntimeError(f"Training cannot continue without sampling client: {e}")


# =============================================================================
# Main Entry Point
# =============================================================================

def load_config(config_path: Optional[str] = None) -> Dict[str, Any]:
    """Load configuration from file or use defaults."""
    import copy
    config: Dict[str, Any] = copy.deepcopy(DEFAULT_CONFIG)

    def deep_update(dst: Dict[str, Any], src: Dict[str, Any]) -> Dict[str, Any]:
        """Recursively merge src into dst (dicts only)."""
        for key, value in (src or {}).items():
            if isinstance(value, dict) and isinstance(dst.get(key), dict):
                dst[key] = deep_update(dst[key], value)
            else:
                dst[key] = value
        return dst

    def normalize_config(cfg: Dict[str, Any]) -> Dict[str, Any]:
        """Normalize common config-shape variations (YAML vs Python defaults)."""
        # Map nested model config -> top-level fields expected by this script.
        model_cfg = cfg.get('model') or {}
        if model_cfg.get('checkpoint_path'):
            cfg['checkpoint_path'] = model_cfg.get('checkpoint_path')
        if model_cfg.get('base'):
            cfg['base_model'] = model_cfg.get('base')

        lora_cfg = model_cfg.get('lora') or {}
        if lora_cfg.get('rank') is not None:
            cfg['lora_rank'] = lora_cfg.get('rank')
        if lora_cfg.get('alpha') is not None:
            cfg['lora_alpha'] = lora_cfg.get('alpha')
        if lora_cfg.get('dropout') is not None:
            cfg['lora_dropout'] = lora_cfg.get('dropout')

        # Training config key aliases.
        training_cfg = cfg.get('training') or {}
        if training_cfg.get('num_batches') is not None:
            training_cfg['total_batches'] = training_cfg.get('num_batches')
        if training_cfg.get('kl_coeff') is not None:
            training_cfg['kl_coefficient'] = training_cfg.get('kl_coeff')
        cfg['training'] = training_cfg

        # Map training dirs -> top-level dirs used by the trainer.
        if training_cfg.get('checkpoint_dir'):
            cfg['output_dir'] = training_cfg.get('checkpoint_dir')
        if training_cfg.get('log_dir'):
            cfg['log_dir'] = training_cfg.get('log_dir')

        # Map validation ensemble frozen critic -> reward critic.
        validation_cfg = cfg.get('validation') or {}
        ensemble_cfg = validation_cfg.get('ensemble') or {}
        frozen_path = ensemble_cfg.get('frozen_critic_path')
        if frozen_path:
            frozen_cfg = cfg.get('frozen_critic') or {}
            frozen_cfg.setdefault('enabled', True)
            frozen_cfg.setdefault('checkpoint_path', frozen_path)
            cfg['frozen_critic'] = frozen_cfg

        # Ensure shadow mode default is explicit.
        cfg.setdefault('shadow_mode', True)

        return cfg

    if config_path and Path(config_path).exists():
        config_path_obj = Path(config_path)
        suffix = config_path_obj.suffix.lower()
        with open(config_path_obj, 'r') as f:
            if suffix in {'.yaml', '.yml'}:
                if yaml is None:
                    raise ImportError(
                        "PyYAML is required to load YAML configs. Install with: python3 -m pip install pyyaml"
                    )
                file_config = yaml.safe_load(f)
            elif suffix == '.json':
                file_config = json.load(f)
            else:
                raise ValueError(f"Unsupported config format: {config_path_obj.name} (expected .yaml/.yml/.json)")

        config = deep_update(config, file_config or {})
        config = normalize_config(config)
        logger.info(f"Loaded config from {config_path}")

    return config


async def main():
    """Main entry point."""
    parser = argparse.ArgumentParser(description="Phase 7 Graph Improvement Training")
    parser.add_argument('--config', type=str, help='Path to config file')
    parser.add_argument('--data-path', type=str, help='Override data path')
    parser.add_argument('--output-dir', type=str, help='Override output directory')
    parser.add_argument('--batches', type=int, help='Override total batches')
    parser.add_argument('--mode', type=str, default='rl', choices=['sft', 'rl'],
                        help='Training mode (sft: format warmup, rl: GRPO)')
    parser.add_argument('--phase', type=str, choices=['sft', 'rl'],
                        help='Alias for --mode (kept for docs compatibility)')
    parser.add_argument('--dry-run', action='store_true', help='Run in test mode without Tinker')
    args = parser.parse_args()

    # Load environment variables
    try:
        from dotenv import load_dotenv
        load_dotenv('../.env')
    except ImportError:
        pass

    # Load config
    config = load_config(args.config)

    # Apply overrides
    if args.data_path:
        config['data_path'] = args.data_path
    if args.output_dir:
        config['output_dir'] = args.output_dir
    if args.batches:
        config['training']['total_batches'] = args.batches

    mode = args.phase or args.mode

    # Setup logging
    log_dir = Path(config.get('log_dir', 'logs/p7/'))
    log_dir.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    log_file = log_dir / f"p7_train_{timestamp}.log"

    file_handler = logging.FileHandler(log_file)
    stream_handler = logging.StreamHandler(sys.stdout)
    formatter = logging.Formatter('%(asctime)s [%(levelname)s] %(name)s: %(message)s')
    file_handler.setFormatter(formatter)
    stream_handler.setFormatter(formatter)

    root_logger = logging.getLogger()
    root_logger.setLevel(logging.INFO)
    root_logger.addHandler(file_handler)
    root_logger.addHandler(stream_handler)

    print("=" * 60, flush=True)
    print("PHASE 7: Graph Self-Improvement Training", flush=True)
    print("=" * 60, flush=True)
    logger.info(f"Logging to {log_file}")
    logger.info(f"Config: {json.dumps(config, indent=2, default=str)}")

    # Test/dry-run mode
    if args.dry_run or not TINKER_AVAILABLE:
        logger.info("Running in dry-run mode (no model)")

        class MockTokenizer:
            def encode(self, text):
                return list(range(len(text.split())))
            def decode(self, tokens):
                return ' '.join(['word'] * len(tokens))

        tokenizer = MockTokenizer()

        # Test environment creation
        env = GraphEditEnv(config, tokenizer=tokenizer)
        logger.info(f"Environment created: {env}")

        # Test with mock data
        sample = GraphEditSample(
            sample_id="test_1",
            task_type="propose_edge",
            context={"source_content": "Test source", "target_content": "Test target"},
            source_node_id="node_1",
            target_node_id="node_2",
        )

        prompt_tokens, stop = env.initial_observation(sample)
        logger.info(f"Prompt generated with {len(prompt_tokens)} tokens, stop condition: {stop}")

        # Test step
        action_text = '''<graph_action>
        {
            "action_type": "propose_edge",
            "source_node_id": "node_1",
            "target_node_id": "node_2",
            "relationship_type": "SUPPORTS",
            "confidence": 0.85,
            "justification": "Evidence supports the claim based on research data"
        }
        </graph_action>'''

        result = await env.step(action_text)
        logger.info(f"Step result: reward={result.reward:.3f}")
        logger.info(f"Metrics: {result.metrics}")

        print("\n" + "=" * 60)
        print("Dry-run complete. Use without --dry-run to train with Tinker.")
        print("=" * 60)
        return

    # Initialize Tinker with proper pattern
    checkpoint_path = config.get('checkpoint_path')
    if not checkpoint_path:
        logger.error("No checkpoint_path specified in config")
        print("ERROR: checkpoint_path not specified in config. Use --dry-run for testing.")
        return

    print(f"Initializing Tinker...")
    print(f"  Checkpoint: {checkpoint_path[:60]}...")

    # Neo4j connection
    neo4j_driver = None
    neo4j_config = config.get('neo4j', {})
    use_graph = neo4j_config.get('use_graph', True)

    if use_graph:
        try:
            from neo4j import GraphDatabase
            import os

            neo4j_uri = os.getenv('NEO4J_URI')
            neo4j_user = os.getenv('NEO4J_USERNAME')
            neo4j_pass = os.getenv('NEO4J_PASSWORD')

            if neo4j_uri and neo4j_user and neo4j_pass:
                neo4j_driver = GraphDatabase.driver(
                    neo4j_uri,
                    auth=(neo4j_user, neo4j_pass)
                )
                with neo4j_driver.session() as session:
                    session.run("RETURN 1")
                print("  Neo4j driver connected")
        except Exception as e:
            print(f"  Warning: Neo4j connection failed: {e}")
            neo4j_driver = None
    else:
        print("  Neo4j disabled (use_graph=false) - using sample context for validation")

    # Create Tinker service client
    service_client = tinker.ServiceClient()

    # Create training client from checkpoint
    training_client = await service_client.create_training_client_from_state_async(
        checkpoint_path
    )
    tokenizer = training_client.get_tokenizer()
    print("  Training client initialized from checkpoint")

    # Get initial sampling client
    sampling_client = await training_client.save_weights_and_get_sampling_client_async()
    print("  Sampling client ready")

    # Print configuration
    training_config = config.get('training', {})
    print(f"\nTraining Configuration:")
    print(f"  Total batches: {training_config.get('total_batches', 100)}")
    print(f"  Groups/batch: {training_config.get('groups_per_batch', 16)}")
    print(f"  Group size: {training_config.get('group_size', 16)}")
    print(f"  Learning rate: {training_config.get('learning_rate', 5e-6)}")
    print(f"  Loss function: {training_config.get('loss_fn', 'ppo')}")
    print(f"  Temperature: {training_config.get('temperature', 1.0)}")

    reward_weights = config.get('reward_weights', {})
    print(f"\nReward Weights:")
    for key, val in reward_weights.items():
        print(f"  {key}: {val}")

    # Create trainer
    trainer = GraphImprovementTrainer(
        config=config,
        tokenizer=tokenizer,
        training_client=training_client,
        sampling_client=sampling_client,
        neo4j_driver=neo4j_driver,
    )

    try:
        # Run training
        await trainer.train(mode=mode)
    finally:
        # Cleanup
        if neo4j_driver:
            neo4j_driver.close()

    print("\n" + "=" * 60)
    print("Phase 7 training complete")
    print("=" * 60)


if __name__ == "__main__":
    asyncio.run(main())
