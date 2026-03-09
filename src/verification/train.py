#!/usr/bin/env python3
"""
Phase 6: Scientific Discovery Training with Verification Critic

Main training loop for discovery-focused RL with:
- Discovery-specific rubric axes (not verification-centric)
- Curriculum-gated verifier critic
- Lower acceptance threshold for provisional proposals
- Interference monitoring between modes

Key changes from Phase 5:
1. Discovery mode uses p6_discovery_rubric instead of p5_rubric_components
2. Verifier critic weight is curriculum-gated (0.05 -> 0.10 -> 0.15)
3. "Acceptance" terminology instead of "pass" for discovery
4. 15:15 balanced curriculum (not 20:10)

Usage:
    python scripts/p6_train_discovery.py --config configs/p6_discovery_config.yaml

Tinker Integration:
    Uses Phase 5 checkpoint as base model with GRPO-style training.
"""

import os
import sys
import json
import yaml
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

# Import Phase 6 components
from src.verification.discovery_env import DiscoveryEnvP6, create_discovery_env_p6, DISCOVERY_TASKS_P6
from src.verification.discovery_rubric import DiscoveryRubricAggregator
from src.verification.verifier_critic import (
    CurriculumGatedCritic,
    InterferenceMonitor,
    create_curriculum_gated_critic,
)

# Import Phase 5 components (for verification mode)
from src.verification.verification_env import VerificationEnv
from src.verification.rubric_components import RubricAggregator as P5RubricAggregator
from src.verification.process_rewards import ProcessRewardExtractor
from src.verification.calibration_rewards import CalibrationAdjuster
from src.verification.curriculum_controller import (
    CurriculumController,
    CurriculumDataLoader,
    TrainingMode,
    create_curriculum_controller,
)
from src.verification.metrics_tracker import Phase5MetricsTracker, create_metrics_tracker

# Import shared components
from src.common.embedding_generator import EmbeddingGenerator
from src.common.speculative_writer import SpeculativeLayerWriter
from src.common.failure_guards import FailureGuardPipeline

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

    def __init__(self, sampling_client, max_tokens: int = 2048, temperature: float = 1.0):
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
    'base_model': None,
    'lora_rank': 64,
    'lora_alpha': 128,
    'lora_dropout': 0.1,
    'training': {
        'total_batches': 150,
        'batch_size': 16,
        'groups_per_batch': 16,
        'group_size': 16,
        'learning_rate': 3e-6,
        'loss_fn': 'ppo',
        'kl_coefficient': 0.1,
        'adam_beta1': 0.9,
        'adam_beta2': 0.95,
        'adam_eps': 1e-8,
        'temperature': 1.0,
        'max_tokens': 2048,
        'task_max_tokens': {
            'rival_hypothesis_generation': 3072,
            'experiment_design': 2560,
        },
        'save_every': 10,
        'eval_every': 5,
        'log_every': 1,
    },
    'curriculum': {
        'num_cycles': 5,
        'discovery': {
            'batches_per_cycle': 15,
            'acceptance_threshold': 0.50,
            'reward_weights': {
                'rubric': 0.40,
                'novelty': 0.30,
                'process': 0.15,
                'critic': 0.15,
            },
        },
        'verification': {
            'batches_per_cycle': 15,
            'pass_threshold': 0.75,
        },
        'adaptive_sampling': True,
        'max_mode_gap': 0.20,
    },
    'rubric': {
        'acceptance_threshold': 0.50,
    },
    'process_rewards': {
        'enabled': True,
        'max_total': 0.25,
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
    'interference_monitoring': {
        'enabled': True,
        'window_size': 10,
    },
    'embedding': {
        'enabled': True,
        'model': 'text-embedding-3-large',
        'dimension': 3072,
    },
    'diversity': {
        'enabled': True,
        'similarity_threshold': 0.80,
        'window_size': 100,
        'penalty_weight': 0.15,
    },
    'shadow_mode': True,
    'failure_guards': {
        'enabled': True,
    },
    'neo4j': {
        'use_graph': True,
    },
    'checkpoints': {
        'dir': 'checkpoints/p6',
        'resume_from': None,
    },
    'logging': {
        'dir': 'logs/p6',
        'level': 'INFO',
    },
    'data': {
        'discovery_path': 'data/discovery_samples_v1',
        'verification_path': 'data/verification_samples_v5_split/train',
    },
}


def load_config(config_path: Optional[str]) -> Dict[str, Any]:
    """Load configuration from YAML file."""
    config = DEFAULT_CONFIG.copy()

    if config_path and os.path.exists(config_path):
        with open(config_path, 'r') as f:
            user_config = yaml.safe_load(f)
            _deep_merge(config, user_config)

    return config


def _deep_merge(base: dict, override: dict):
    """Deep merge override into base."""
    for key, value in override.items():
        if key in base and isinstance(base[key], dict) and isinstance(value, dict):
            _deep_merge(base[key], value)
        else:
            base[key] = value


# =============================================================================
# Phase 6 Trainer
# =============================================================================

class Phase6Trainer:
    """Phase 6 discovery-focused trainer.

    Key differences from Phase 5:
    - Uses DiscoveryEnvP6 with discovery-specific rubric
    - Curriculum-gated verifier critic
    - Interference monitoring between modes
    - "Acceptance" terminology for discovery
    """

    def __init__(
        self,
        config: Dict[str, Any],
        tokenizer,
        training_client=None,
        sampling_client=None,
        neo4j_driver=None,
    ):
        self.config = config
        self.tokenizer = tokenizer
        self.training_client = training_client
        self.sampling_client = sampling_client
        self.driver = neo4j_driver

        training_config = config.get('training', {})
        if sampling_client and TINKER_AVAILABLE:
            self.token_completer = TokenCompleter(
                sampling_client,
                max_tokens=training_config.get('max_tokens', 2048),
                temperature=training_config.get('temperature', 1.0),
            )
        else:
            self.token_completer = None

        self._setup_logging()
        self._init_components()
        self._load_data()
        self._init_curriculum()

        self.current_batch = 0
        self.total_reward = 0.0
        self.total_samples = 0

    def _setup_logging(self):
        """Setup logging directory."""
        log_config = self.config.get('logging', {})
        log_dir = Path(log_config.get('dir', 'logs/p6'))
        log_dir.mkdir(parents=True, exist_ok=True)
        self.log_dir = log_dir

    def _init_components(self):
        """Initialize Phase 6 components."""
        # Discovery rubric aggregator (Phase 6 specific)
        rubric_config = self.config.get('rubric', {})
        self.discovery_rubric = DiscoveryRubricAggregator(
            acceptance_threshold=rubric_config.get('acceptance_threshold', 0.50)
        )

        # Curriculum-gated critic (Phase 6 specific)
        self.curriculum_critic = create_curriculum_gated_critic(self.config)

        # Interference monitor (Phase 6 specific)
        interference_config = self.config.get('interference_monitoring', {})
        if interference_config.get('enabled', True):
            self.interference_monitor = InterferenceMonitor(
                window_size=interference_config.get('window_size', 10)
            )
        else:
            self.interference_monitor = None

        # Process reward extractor (reused from P5)
        process_config = self.config.get('process_rewards', {})
        self.process_extractor = ProcessRewardExtractor(
            max_total=process_config.get('max_total', 0.25),
        )

        # Calibration adjuster (for verification mode)
        self.calibration_adjuster = CalibrationAdjuster()

        # Embedding generator
        embedding_config = self.config.get('embedding', {})
        self.embedding_generator = None
        if embedding_config.get('enabled', True):
            self.embedding_generator = EmbeddingGenerator(
                model=embedding_config.get('model', 'text-embedding-3-large'),
                enabled=True,
            )

        # Speculative writer
        self.speculative_writer = None
        if self.driver and self.config.get('shadow_mode', True):
            self.speculative_writer = SpeculativeLayerWriter(
                driver=self.driver,
                shadow_mode=True,
            )

        # Failure guards
        self.failure_guards = None
        if self.config.get('failure_guards', {}).get('enabled', True):
            self.failure_guards = FailureGuardPipeline.default(driver=self.driver)

        # Metrics tracker
        self.metrics_tracker = create_metrics_tracker(self.config)

        # Verification environment (for verification mode)
        verification_config = self.config.get('curriculum', {}).get('verification', {})
        p5_rubric = P5RubricAggregator()
        self.verification_env = VerificationEnv(
            neo4j_driver=self.driver,
            rubric_generator=None,  # Use default
            process_extractor=self.process_extractor,
            calibration_adjuster=self.calibration_adjuster,
            pass_threshold=verification_config.get('pass_threshold', 0.75),
        )

        logger.info("Phase 6 components initialized")

    def _load_data(self):
        """Load training data."""
        data_config = self.config.get('data', {})

        discovery_path = data_config.get('discovery_path', 'data/discovery_samples_v1')
        self.discovery_samples = self._load_samples(discovery_path)
        logger.info(f"Loaded {len(self.discovery_samples)} discovery samples")

        verification_path = data_config.get('verification_path', 'data/verification_samples_v5_split/train')
        self.verification_samples = self._load_samples(verification_path)
        logger.info(f"Loaded {len(self.verification_samples)} verification samples")

    def _load_samples(self, path: str) -> List[Dict[str, Any]]:
        """Load samples from directory or file."""
        samples = []
        path = Path(path)

        if not path.exists():
            logger.warning(f"Data path does not exist: {path}")
            return samples

        if path.is_file():
            with open(path, 'r') as f:
                samples = json.load(f)
        elif path.is_dir():
            for file in path.glob('*.json'):
                with open(file, 'r') as f:
                    data = json.load(f)
                    if isinstance(data, list):
                        samples.extend(data)
                    else:
                        samples.append(data)

        return samples

    def _init_curriculum(self):
        """Initialize curriculum controller."""
        curriculum_config = self.config.get('curriculum', {})
        self.curriculum = create_curriculum_controller(curriculum_config)

        self.data_loader = CurriculumDataLoader(
            discovery_samples=self.discovery_samples,
            verification_samples=self.verification_samples,
            controller=self.curriculum,
            shuffle=True,
        )

        logger.info(
            f"Curriculum initialized: {self.curriculum.total_batches} batches, "
            f"{self.curriculum.num_cycles} cycles"
        )

    async def train(self):
        """Run Phase 6 training loop."""
        training_config = self.config.get('training', {})
        total_batches = training_config.get('total_batches', 150)
        save_every = training_config.get('save_every', 10)
        eval_every = training_config.get('eval_every', 5)
        log_every = training_config.get('log_every', 1)
        groups_per_batch = training_config.get('groups_per_batch', 16)
        group_size = training_config.get('group_size', 16)
        total_rollouts = groups_per_batch * group_size

        logger.info(f"Starting Phase 6 training for {total_batches} batches")
        logger.info(f"  Groups/batch: {groups_per_batch}, Group size: {group_size}")

        try:
            for batch_idx in range(total_batches):
                self.current_batch = batch_idx
                mode = self.curriculum.current_mode

                batch_metrics = await self._run_grpo_batch(mode, batch_idx)

                # Update curriculum
                self._update_curriculum(batch_metrics)

                # Update interference monitor
                if self.interference_monitor:
                    self.interference_monitor.update(
                        batch_metrics['mean_reward'],
                        mode.value
                    )

                # Logging
                if batch_idx % log_every == 0:
                    self._log_batch(batch_idx, batch_metrics)

                # Evaluation
                if batch_idx % eval_every == 0:
                    self._run_evaluation(batch_idx)

                # Save checkpoint
                if batch_idx % save_every == 0 and batch_idx > 0:
                    await self._save_checkpoint(batch_idx)

        except KeyboardInterrupt:
            logger.info("Training interrupted by user")
        except Exception as e:
            logger.exception(f"Training failed: {e}")
            raise
        finally:
            await self._save_checkpoint(self.current_batch)
            self._save_metrics()

        logger.info("Phase 6 training complete")

    async def _run_grpo_batch(self, mode: TrainingMode, batch_idx: int) -> Dict[str, Any]:
        """Run a GRPO-style training batch."""
        t_batch_start = time.time()
        training_config = self.config.get('training', {})
        groups_per_batch = training_config.get('groups_per_batch', 16)
        group_size = training_config.get('group_size', 16)
        total_rollouts = groups_per_batch * group_size
        learning_rate = training_config.get('learning_rate', 3e-6)
        loss_fn = training_config.get('loss_fn', 'ppo')

        batch_samples = self.data_loader.get_batch(total_rollouts, mode)
        grouped_samples = [
            batch_samples[i * group_size:(i + 1) * group_size]
            for i in range(groups_per_batch)
        ]

        logger.debug(f"  Collecting {groups_per_batch} groups x {group_size} rollouts...")
        t_collect_start = time.time()

        async def collect_group_rollouts(group_samples):
            async def single_rollout(sample_tuple):
                sample, task_type, _ = sample_tuple
                try:
                    if mode == TrainingMode.DISCOVERY:
                        return await self._discovery_rollout(sample, task_type, batch_idx)
                    else:
                        return await self._verification_rollout(sample, task_type)
                except Exception as e:
                    logger.error(f"Rollout failed: {e}")
                    return None

            results = await asyncio.gather(*[
                single_rollout(s) for s in group_samples
            ], return_exceptions=True)

            valid = []
            for r in results:
                if isinstance(r, Trajectory):
                    valid.append(r)
                elif isinstance(r, Exception):
                    logger.error(f"Rollout exception: {r}")
            return valid

        group_results = await asyncio.gather(*[
            collect_group_rollouts(group) for group in grouped_samples
        ])

        collect_time = time.time() - t_collect_start

        # Process results
        all_trajectories = []
        all_rewards = []
        all_advantages = []
        all_rubric_scores = []
        all_process_scores = []
        task_rewards = defaultdict(list)
        valid_count = 0
        accepted_count = 0
        total_count = 0

        for group_trajectories in group_results:
            group_rewards = []
            for traj in group_trajectories:
                total_count += 1
                reward = sum(t.reward for t in traj.transitions)
                group_rewards.append(reward)
                all_rewards.append(reward)
                all_trajectories.append(traj)

                if reward > 0:
                    valid_count += 1

                # Check acceptance (for discovery) or pass (for verification)
                for t in traj.transitions:
                    if t.metrics.get('accepted', 0) or t.metrics.get('passed', 0):
                        accepted_count += 1

                task_rewards[traj.task_type].append(reward)

                for t in traj.transitions:
                    if 'rubric_score' in t.metrics:
                        all_rubric_scores.append(t.metrics['rubric_score'])
                    if 'process_reward' in t.metrics:
                        all_process_scores.append(t.metrics['process_reward'])

                    metrics_with_reward = t.metrics.copy()
                    metrics_with_reward['reward'] = t.reward
                    self.metrics_tracker.update(metrics_with_reward, mode.value, traj.task_type)

            group_advantages = compute_grpo_advantages(group_rewards)
            all_advantages.extend(group_advantages)

        # Assemble training datums
        data_D = assemble_training_data(all_trajectories, all_advantages)

        # Training step
        train_time = 0.0
        if data_D and self.training_client and TINKER_AVAILABLE:
            logger.debug(f"  Training with {len(data_D)} datums...")
            t_train_start = time.time()

            fwd_bwd_future = await self.training_client.forward_backward_async(
                data_D,
                loss_fn=loss_fn,
            )
            await fwd_bwd_future

            adam_params = tinker.AdamParams(
                learning_rate=learning_rate,
                beta1=training_config.get('adam_beta1', 0.9),
                beta2=training_config.get('adam_beta2', 0.95),
                eps=training_config.get('adam_eps', 1e-8),
            )
            optim_future = await self.training_client.optim_step_async(adam_params)
            await optim_future

            train_time = time.time() - t_train_start

            await self._refresh_sampling_client()

        # Metrics
        mean_reward = float(np.mean(all_rewards)) if all_rewards else 0.0

        # Use "acceptance_rate" for discovery, "pass_rate" for verification
        if mode == TrainingMode.DISCOVERY:
            threshold = self.config.get('curriculum', {}).get('discovery', {}).get('acceptance_threshold', 0.50)
            rate_key = 'acceptance_rate'
        else:
            threshold = self.config.get('curriculum', {}).get('verification', {}).get('pass_threshold', 0.75)
            rate_key = 'pass_rate'

        rate = accepted_count / total_count if total_count > 0 else 0.0

        self.total_samples += total_count
        self.total_reward += sum(all_rewards)

        mean_rubric = float(np.mean(all_rubric_scores)) if all_rubric_scores else 0.0
        mean_process = float(np.mean(all_process_scores)) if all_process_scores else 0.0

        metrics = {
            'mode': mode.value,
            'batch_size': total_count,
            'mean_reward': mean_reward,
            rate_key: rate,
            'mean_rubric': mean_rubric,
            'mean_process': mean_process,
            'valid_count': valid_count,
            'accepted_count': accepted_count,
            'num_datums': len(data_D) if data_D else 0,
            'time/collect': collect_time,
            'time/train': train_time,
            'time/total': time.time() - t_batch_start,
        }

        # Critic info for discovery mode
        if mode == TrainingMode.DISCOVERY:
            metrics['critic_stage'] = self.curriculum_critic.get_stage(batch_idx)
            metrics['critic_weight'] = self.curriculum_critic.get_weight(batch_idx)

        for task_type, rewards in task_rewards.items():
            if rewards:
                metrics[f'reward/{task_type}/mean'] = float(np.mean(rewards))
                metrics[f'reward/{task_type}/count'] = len(rewards)

        return metrics

    async def _discovery_rollout(
        self,
        sample: Dict[str, Any],
        task_type: str,
        batch_idx: int,
    ) -> Trajectory:
        """Run a discovery rollout with Phase 6 environment."""
        env = create_discovery_env_p6(
            task_data=sample,
            tokenizer=self.tokenizer,
            task_type=task_type,
            neo4j_driver=self.driver,
            config=self.config,
            current_batch=batch_idx,
        )

        observation, stop_condition = await env.initial_observation()
        prompt_tokens = list(observation.token_ids) if hasattr(observation, 'token_ids') else []

        if self.token_completer:
            completion = await self.token_completer.complete(
                prompt_tokens=prompt_tokens,
                stop_strings=stop_condition.stop_strings,
                max_tokens=stop_condition.max_tokens,
            )
            action_tokens = completion.tokens
            action_logprobs = completion.logprobs
        else:
            target = sample.get('target', '')
            action_tokens = self.tokenizer.encode(target) if target else []
            action_logprobs = [0.0] * len(action_tokens)

        result = await env.step(action_tokens)

        transition = Transition(
            prompt_tokens=prompt_tokens,
            action_tokens=action_tokens,
            action_logprobs=action_logprobs,
            reward=result.reward,
            episode_done=True,
            metrics=result.metrics,
        )

        return Trajectory(
            transitions=[transition],
            task_type=task_type,
            sample_id=sample.get('id', ''),
        )

    async def _verification_rollout(
        self,
        sample: Dict[str, Any],
        task_type: str,
    ) -> Trajectory:
        """Run a verification rollout (same as P5)."""
        from src.verification.prompt_builder import build_prompt

        prompt_text = build_prompt(sample, task_type)
        prompt_tokens = self.tokenizer.encode(prompt_text)

        max_tokens = self.config.get('training', {}).get('max_tokens', 2048)

        if self.token_completer:
            completion = await self.token_completer.complete(
                prompt_tokens=prompt_tokens,
                stop_strings=[],
                max_tokens=max_tokens,
            )
            action_tokens = completion.tokens
            action_logprobs = completion.logprobs
            response_text = self.tokenizer.decode(action_tokens)
        else:
            response_text = sample.get('target', '')
            action_tokens = self.tokenizer.encode(response_text) if response_text else []
            action_logprobs = [0.0] * len(action_tokens)

        result = self.verification_env.step(sample, response_text, task_type)

        transition = Transition(
            prompt_tokens=prompt_tokens,
            action_tokens=action_tokens,
            action_logprobs=action_logprobs,
            reward=result.reward,
            episode_done=True,
            metrics=result.metrics,
        )

        return Trajectory(
            transitions=[transition],
            task_type=task_type,
            sample_id=sample.get('id', ''),
        )

    def _update_curriculum(self, batch_metrics: Dict[str, Any]):
        """Update curriculum with batch results."""
        self.curriculum.step(
            reward=batch_metrics['mean_reward'],
            passed=batch_metrics.get('acceptance_rate', batch_metrics.get('pass_rate', 0)) >= 0.25,
            task_type='batch',
            rubric_score=batch_metrics.get('mean_rubric', 0),
            process_score=batch_metrics.get('mean_process', 0),
        )

    def _log_batch(self, batch_idx: int, metrics: Dict[str, Any]):
        """Log batch metrics."""
        mode = metrics['mode']
        rate_key = 'acceptance_rate' if mode == 'discovery' else 'pass_rate'
        rate = metrics.get(rate_key, 0)

        log_msg = (
            f"Batch {batch_idx}: mode={mode} | "
            f"reward={metrics['mean_reward']:.3f} | "
            f"{rate_key}={rate:.1%} | "
            f"rubric={metrics['mean_rubric']:.3f}"
        )

        if mode == 'discovery':
            log_msg += f" | critic_stage={metrics.get('critic_stage', 'N/A')}"

        logger.info(log_msg)

    def _run_evaluation(self, batch_idx: int):
        """Run periodic evaluation."""
        self.curriculum.log_summary()
        self.metrics_tracker.log_summary()

        is_balanced, msg = self.curriculum.check_mode_balance()
        if not is_balanced:
            logger.warning(f"[Eval] Mode imbalance: {msg}")

        # Check interference
        if self.interference_monitor:
            interference = self.interference_monitor.check_interference()
            if interference['interference_detected']:
                logger.warning(
                    f"[Eval] Interference detected: discovery_dip={interference['discovery_dip']:.3f} | "
                    f"Recommendation: {interference['recommendation']}"
                )

    async def _save_checkpoint(self, batch_idx: int):
        """Save training checkpoint."""
        checkpoint_dir = Path(self.config.get('checkpoints', {}).get('dir', 'checkpoints/p6'))
        checkpoint_dir.mkdir(parents=True, exist_ok=True)

        if self.training_client and TINKER_AVAILABLE:
            checkpoint_name = f"p6_rl_step{batch_idx}"
            try:
                state_future = await self.training_client.save_state_async(name=checkpoint_name)
                state_result = await state_future
                logger.info(f"Tinker checkpoint: {checkpoint_name} saved at {state_result.path}")
            except Exception as e:
                logger.error(f"Failed to save Tinker checkpoint: {e}")

        checkpoint = {
            'batch_idx': batch_idx,
            'total_samples': self.total_samples,
            'total_reward': self.total_reward,
            'curriculum': self.curriculum.get_summary(),
            'metrics': self.metrics_tracker.get_summary(),
            'critic': self.curriculum_critic.get_summary() if self.curriculum_critic else {},
            'interference': self.interference_monitor.get_summary() if self.interference_monitor else {},
            'config': self.config,
        }

        checkpoint_path = checkpoint_dir / f'checkpoint_batch{batch_idx}.json'
        with open(checkpoint_path, 'w') as f:
            json.dump(checkpoint, f, indent=2, default=str)

        logger.info(f"Local checkpoint saved: {checkpoint_path}")

    async def _refresh_sampling_client(self):
        """Refresh sampling client after training step."""
        if self.training_client and TINKER_AVAILABLE:
            try:
                self.sampling_client = await self.training_client.save_weights_and_get_sampling_client_async()
                if self.sampling_client is None:
                    raise RuntimeError("Sampling client refresh failed - got None")

                training_config = self.config.get('training', {})
                self.token_completer = TokenCompleter(
                    self.sampling_client,
                    max_tokens=training_config.get('max_tokens', 2048),
                    temperature=training_config.get('temperature', 1.0),
                )
            except Exception as e:
                logger.error(f"Failed to refresh sampling client: {e}")
                raise RuntimeError(f"Training cannot continue without sampling client: {e}")

    def _save_metrics(self):
        """Save final metrics."""
        log_dir = Path(self.config.get('logging', {}).get('dir', 'logs/p6'))
        metrics_path = log_dir / 'final_metrics.json'

        metrics = {
            'total_samples': self.total_samples,
            'total_reward': self.total_reward,
            'mean_reward': self.total_reward / self.total_samples if self.total_samples > 0 else 0,
            'curriculum': self.curriculum.get_summary(),
            'detailed_metrics': self.metrics_tracker.get_summary(),
            'critic': self.curriculum_critic.get_summary() if self.curriculum_critic else {},
            'interference': self.interference_monitor.get_summary() if self.interference_monitor else {},
        }

        with open(metrics_path, 'w') as f:
            json.dump(metrics, f, indent=2, default=str)

        logger.info(f"Final metrics saved: {metrics_path}")


# =============================================================================
# Main
# =============================================================================

async def main():
    """Main entry point."""
    parser = argparse.ArgumentParser(description='Phase 6: Scientific Discovery Training')
    parser.add_argument('--config', type=str, default='configs/p6_discovery_config.yaml',
                        help='Path to config file')
    parser.add_argument('--dry-run', action='store_true',
                        help='Run without model (for testing)')
    args = parser.parse_args()

    config = load_config(args.config)

    from dotenv import load_dotenv
    load_dotenv('../.env')

    # Setup logging
    log_config = config.get('logging', {})
    log_dir = Path(log_config.get('dir', 'logs/p6'))
    log_dir.mkdir(parents=True, exist_ok=True)
    log_level = getattr(logging, log_config.get('level', 'INFO'))
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    log_file = log_dir / f'p6_train_{timestamp}.log'

    file_handler = logging.FileHandler(log_file)
    stream_handler = logging.StreamHandler(sys.stdout)
    formatter = logging.Formatter('%(asctime)s [%(levelname)s] %(name)s: %(message)s')
    file_handler.setFormatter(formatter)
    stream_handler.setFormatter(formatter)

    root_logger = logging.getLogger()
    root_logger.setLevel(log_level)
    root_logger.addHandler(file_handler)
    root_logger.addHandler(stream_handler)

    print("=" * 60, flush=True)
    print("PHASE 6: Scientific Discovery Training", flush=True)
    print("=" * 60, flush=True)
    logger.info(f"Logging to {log_file}")

    base_model = config.get('base_model')
    if not base_model and not args.dry_run:
        print("ERROR: base_model not specified in config. Use --dry-run for testing.")
        return

    training_client = None
    sampling_client = None
    tokenizer = None
    neo4j_driver = None

    if args.dry_run:
        print("Running in dry-run mode (no model)")

        class MockTokenizer:
            def encode(self, text):
                return list(range(len(text.split())))
            def decode(self, tokens):
                return ' '.join(['word'] * len(tokens))

        tokenizer = MockTokenizer()
    else:
        if not TINKER_AVAILABLE:
            print("ERROR: Tinker not available. Install tinker or use --dry-run.")
            return

        print(f"Initializing Tinker...")
        print(f"  Base model: {base_model[:60]}...")

        service_client = tinker.ServiceClient()

        training_client = await service_client.create_training_client_from_state_async(
            base_model
        )
        tokenizer = training_client.get_tokenizer()
        print("  Training client initialized from checkpoint")

        sampling_client = await training_client.save_weights_and_get_sampling_client_async()
        print("  Sampling client ready")

    # Neo4j
    neo4j_config = config.get('neo4j', {})
    if neo4j_config.get('use_graph', True) and not args.dry_run:
        try:
            from neo4j import GraphDatabase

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

    # Print configuration
    training_config = config.get('training', {})
    print(f"\nTraining Configuration:")
    print(f"  Total batches: {training_config.get('total_batches', 150)}")
    print(f"  Groups/batch: {training_config.get('groups_per_batch', 16)}")
    print(f"  Group size: {training_config.get('group_size', 16)}")
    print(f"  Learning rate: {training_config.get('learning_rate', 3e-6)}")

    curriculum_config = config.get('curriculum', {})
    print(f"\nCurriculum Configuration:")
    print(f"  Cycles: {curriculum_config.get('num_cycles', 5)}")
    print(f"  Discovery batches/cycle: {curriculum_config.get('discovery', {}).get('batches_per_cycle', 15)}")
    print(f"  Verification batches/cycle: {curriculum_config.get('verification', {}).get('batches_per_cycle', 15)}")

    discovery_config = curriculum_config.get('discovery', {})
    print(f"\nPhase 6 Discovery Configuration:")
    print(f"  Acceptance threshold: {discovery_config.get('acceptance_threshold', 0.50)}")
    print(f"  Reward weights: {discovery_config.get('reward_weights', {})}")

    critic_config = config.get('frozen_critic', {})
    print(f"\nCurriculum-Gated Critic:")
    print(f"  Enabled: {critic_config.get('enabled', True)}")
    print(f"  Weights: {critic_config.get('curriculum_weights', {})}")

    trainer = Phase6Trainer(
        config=config,
        tokenizer=tokenizer,
        training_client=training_client,
        sampling_client=sampling_client,
        neo4j_driver=neo4j_driver,
    )

    try:
        await trainer.train()
    finally:
        if neo4j_driver:
            neo4j_driver.close()

    print("\n" + "=" * 60)
    print("Phase 6 training complete")
    print("=" * 60)


if __name__ == '__main__':
    asyncio.run(main())
