"""
Phase 4: Discovery Agent Training Loop

Training pipeline for the Scientific Discovery Agent:
- Phase 4.0: SFT with discovery tasks
- Phase 4.1: RL with discovery rewards + shadow mode
- Phase 4.2: Shadow assimilation evaluation

Usage:
    # SFT Training
    python p4_train_discovery.py --mode sft --config configs/p4_discovery_config.yaml

    # RL Training
    python p4_train_discovery.py --mode rl --config configs/p4_discovery_config.yaml

    # Evaluation only
    python p4_train_discovery.py --mode eval --checkpoint checkpoints/p4_sft_best
"""

import os
import sys
import json
import yaml
import asyncio
import argparse
import logging
import time
import random
import numpy as np
from pathlib import Path
from datetime import datetime
from dataclasses import dataclass, field, asdict
from typing import List, Dict, Any, Optional
from collections import defaultdict

# Import Tinker
try:
    import tinker
    from tinker import types as tinker_types
    TINKER_AVAILABLE = True
except ImportError:
    TINKER_AVAILABLE = False
    raise ImportError(
        "Tinker is required for Phase 4 training. "
        "Please ensure the tinker package is installed and available."
    )

from neo4j import GraphDatabase
from dotenv import load_dotenv

# Local imports
from src.discovery.environment import DiscoveryEnv, PARSERS
from src.common.embedding_generator import EmbeddingGenerator
from src.discovery.rewards import DiscoveryRewardAggregator, DiscoveryContext
from src.common.speculative_writer import (
    SpeculativeLayerWriter,
    DiscoveryContextBuilder,
    FrozenCriticValidator,
)
from src.common.failure_guards import FailureGuardPipeline
from merge_shadow_batches import merge_shadow_batches


# ==============================================================================
# Configuration
# ==============================================================================

@dataclass
class Phase4Config:
    """Configuration for Phase 4 training."""
    # Model
    base_model: str = "checkpoints/phase3_best"
    lora_rank: int = 64
    lora_alpha: int = 128

    # Data
    data_dir: str = "data/discovery_samples_v1"
    output_dir: str = "checkpoints/p4"

    # SFT settings (aligned with P1 best practices)
    sft_epochs: int = 1  # Reduced from 3 to prevent over-optimization
    sft_batch_size: int = 16  # Match P1
    sft_learning_rate: float = 1e-4  # Match P1 (was 5e-5)
    sft_warmup_steps: int = 100
    sft_gradient_accumulation: int = 2  # Match P1
    sft_lora_dropout: float = 0.1  # Match P1
    sft_target_loss: float = 0.8  # Target loss for healthy RL exploration

    # Early stopping for SFT
    sft_early_stopping_enabled: bool = True
    sft_early_stopping_patience: int = 2
    sft_early_stopping_min_delta: float = 0.01

    # RL settings (replicating Phase 3 exactly)
    # GRPO-style grouping
    group_size: int = 16
    groups_per_batch: int = 16

    # Training settings
    num_batches: int = 100
    learning_rate: float = 5e-6
    loss_fn: str = "ppo"

    # Adam optimizer
    adam_beta1: float = 0.9
    adam_beta2: float = 0.95
    adam_eps: float = 1e-8

    # Temperature and KL
    temperature: float = 1.0
    kl_penalty_coef: float = 0.1

    # Generation
    max_tokens: int = 2048

    # Checkpointing (Phase 3: save_every=10, eval_every=5)
    save_every: int = 10
    eval_every: int = 5

    # Task weights for SFT (includes legacy tasks)
    sft_task_weights: Dict[str, float] = field(default_factory=lambda: {
        'hypothesis_proposal': 0.25,
        'mechanism_proposal': 0.20,
        'experiment_design': 0.10,
        'open_question_elaboration': 0.10,
        'rival_hypothesis_generation': 0.05,
        'claim_evidence': 0.15,
        'argument_evaluation': 0.10,
        'warrant_assessment': 0.05,
    })

    # Task weights for RL (discovery tasks only - DiscoveryEnv doesn't support legacy tasks)
    rl_task_weights: Dict[str, float] = field(default_factory=lambda: {
        'hypothesis_proposal': 0.35,
        'mechanism_proposal': 0.30,
        'experiment_design': 0.15,
        'open_question_elaboration': 0.12,
        'rival_hypothesis_generation': 0.08,
    })

    # Reward weights (base weights, can be overridden per-task)
    reward_weights: Dict[str, float] = field(default_factory=lambda: {
        'structure': 0.15,
        'coherence': 0.20,
        'grounding': 0.25,
        'novelty': 0.18,
        'informativeness': 0.22,
    })

    # Task-specific novelty weights (override base novelty weight per task)
    # Higher for tasks where novelty is more important
    task_novelty_weights: Dict[str, float] = field(default_factory=lambda: {
        'rival_hypothesis_generation': 0.25,  # High - alternatives need novelty
        'open_question_elaboration': 0.22,    # High - explore new angles
        'hypothesis_proposal': 0.18,          # Moderate
        'mechanism_proposal': 0.18,           # Moderate
        'experiment_design': 0.12,            # Low - want grounded experiments
    })

    # Task-specific max_tokens (override default for longer outputs)
    task_max_tokens: Dict[str, int] = field(default_factory=lambda: {
        'rival_hypothesis_generation': 3072,  # Complex multi-hypothesis structures
        'experiment_design': 2560,            # Detailed protocols
    })

    # Safety
    shadow_mode: bool = True
    max_proposals_per_step: int = 100
    novelty_threshold: float = 0.85

    # Embedding generation (for novelty and diversity)
    embedding_enabled: bool = True
    embedding_model: str = "text-embedding-3-small"
    embedding_max_tokens: int = 8000

    # Output diversity settings
    diversity_similarity_threshold: float = 0.80
    diversity_window_size: int = 100
    diversity_penalty_weight: float = 0.15

    # Logging
    log_dir: str = "logs/p4"
    log_level: str = "INFO"
    run_id: str = ""  # Set at runtime for shadow graph directory (e.g., p4_rl_20251212_152700)
    use_frozen_critic: bool = False
    frozen_critic_checkpoint: str = ""
    frozen_critic_weight: float = 0.3
    failure_guard_thresholds: Dict[str, float] = field(default_factory=dict)
    extra_config: Dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_yaml(cls, path: str) -> 'Phase4Config':
        """Load config from YAML file."""
        with open(path) as f:
            data = yaml.safe_load(f) or {}

        # Handle nested frozen critic config
        fc = data.get('frozen_critic', {})
        if isinstance(fc, dict):
            data['use_frozen_critic'] = fc.get('enabled', False)
            data['frozen_critic_checkpoint'] = fc.get('checkpoint_path', "")
            data['frozen_critic_weight'] = fc.get('weight', 0.3)

        # Failure guard thresholds
        if isinstance(data.get('failure_guards'), dict):
            data['failure_guard_thresholds'] = data['failure_guards']

        # Handle nested sft_early_stopping config
        es = data.get('sft_early_stopping', {})
        if isinstance(es, dict):
            data['sft_early_stopping_enabled'] = es.get('enabled', True)
            data['sft_early_stopping_patience'] = es.get('patience', 2)
            data['sft_early_stopping_min_delta'] = es.get('min_delta', 0.01)

        # Handle nested embedding_generation config
        emb = data.get('embedding_generation', {})
        if isinstance(emb, dict):
            data['embedding_enabled'] = emb.get('enabled', True)
            data['embedding_model'] = emb.get('model', "text-embedding-3-small")
            data['embedding_max_tokens'] = emb.get('max_tokens', 8000)

        # Handle nested diversity config
        div = data.get('diversity', {})
        if isinstance(div, dict):
            data['diversity_similarity_threshold'] = div.get('similarity_threshold', 0.80)
            data['diversity_window_size'] = div.get('window_size', 100)
            data['diversity_penalty_weight'] = div.get('penalty_weight', 0.15)

        # Filter to known fields; stash extras
        field_names = set(cls.__dataclass_fields__.keys())
        filtered = {k: v for k, v in data.items() if k in field_names}
        cfg = cls(**filtered)
        cfg.extra_config = {k: v for k, v in data.items() if k not in field_names}
        return cfg


# ==============================================================================
# RL Data Structures (following P2 patterns)
# ==============================================================================

@dataclass
class TokensWithLogprobs:
    """Tokens with their log probabilities."""
    tokens: List[int]
    logprobs: List[float]


@dataclass
class DiscoveryTransition:
    """Single step transition for discovery RL."""
    prompt_tokens: List[int]
    action_tokens: List[int]
    action_logprobs: List[float]
    reward: float
    episode_done: bool = True
    metrics: Dict[str, Any] = field(default_factory=dict)
    proposal: Any = None  # The parsed proposal


@dataclass
class DiscoveryTrajectory:
    """Sequence of transitions for one episode."""
    transitions: List[DiscoveryTransition]
    task_type: str = ""
    sample_id: str = ""


class TinkerTokenCompleter:
    """Wrapper around Tinker sampling client for generation."""

    def __init__(
        self,
        sampling_client,
        max_tokens: int = 2048,
        temperature: float = 1.0,
    ):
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

        # Extract tokens and logprobs
        sequence = result.sequences[0]
        tokens = list(sequence.tokens)
        logprobs = [sequence.logprobs[i] for i in range(len(tokens))]

        return TokensWithLogprobs(tokens=tokens, logprobs=logprobs)


# ==============================================================================
# Data Loading
# ==============================================================================

def load_discovery_samples(
    data_dir: Path,
    task_weights: Dict[str, float],
    max_samples_per_task: int = 2000,
) -> List[Dict[str, Any]]:
    """Load discovery task samples from JSON files."""
    samples = []

    for task_type in task_weights.keys():
        task_file = data_dir / f"{task_type}.json"
        if not task_file.exists():
            logging.warning(f"Task file not found: {task_file}")
            continue

        with open(task_file) as f:
            task_samples = json.load(f)

        # Limit samples
        task_samples = task_samples[:max_samples_per_task]

        for sample in task_samples:
            sample['task_type'] = task_type
            samples.append(sample)

        logging.debug(f"Loaded {len(task_samples)} samples for {task_type}")

    logging.debug(f"Total samples: {len(samples)}")
    return samples


def create_batches(
    samples: List[Dict],
    batch_size: int,
    task_weights: Dict[str, float],
) -> List[List[Dict]]:
    """Create training batches with task weighting."""
    # Group by task
    by_task = defaultdict(list)
    for sample in samples:
        by_task[sample['task_type']].append(sample)

    # Compute samples per task based on weights
    total_weight = sum(task_weights.values())
    samples_per_task = {
        task: int(len(samples) * (weight / total_weight))
        for task, weight in task_weights.items()
    }

    # Build balanced sample list
    balanced_samples = []
    for task, count in samples_per_task.items():
        task_samples = by_task.get(task, [])
        if task_samples:
            # Cycle through samples if needed
            while len(task_samples) < count:
                task_samples = task_samples + task_samples
            balanced_samples.extend(task_samples[:count])

    # Shuffle
    import random
    random.shuffle(balanced_samples)

    # Create batches
    batches = []
    for i in range(0, len(balanced_samples), batch_size):
        batch = balanced_samples[i:i + batch_size]
        if len(batch) == batch_size:  # Only full batches
            batches.append(batch)

    return batches


def create_stratified_rl_batch(
    samples_by_task: Dict[str, List[Dict]],
    task_weights: Dict[str, float],
    total_rollouts: int,
    task_indices: Dict[str, int],
) -> Tuple[List[Dict], Dict[str, int]]:
    """
    Create a single RL batch with guaranteed task distribution.

    Unlike sequential sampling, this ensures each batch has the exact
    task distribution specified by task_weights, reducing per-batch
    variance in novelty/grounding/diversity metrics.

    Args:
        samples_by_task: Dict mapping task_type -> list of samples
        task_weights: Task weights from config (e.g., rl_task_weights)
        total_rollouts: Total samples needed for this batch
        task_indices: Current index into each task's sample list (for cycling)

    Returns:
        Tuple of (batch_samples, updated_task_indices)
    """
    # Compute quotas from weights
    total_weight = sum(task_weights.values())
    task_quotas = {
        task: int(total_rollouts * (weight / total_weight))
        for task, weight in task_weights.items()
    }

    # Adjust for rounding to hit exact total
    shortfall = total_rollouts - sum(task_quotas.values())
    if shortfall > 0:
        # Add to largest task
        largest_task = max(task_quotas, key=task_quotas.get)
        task_quotas[largest_task] += shortfall

    batch = []
    for task_type, quota in task_quotas.items():
        task_samples = samples_by_task.get(task_type, [])
        if not task_samples:
            logging.warning(f"No samples for task {task_type}, skipping")
            continue

        idx = task_indices.get(task_type, 0)
        for _ in range(quota):
            batch.append(task_samples[idx % len(task_samples)])
            idx += 1
        task_indices[task_type] = idx

    random.shuffle(batch)
    return batch, task_indices


# ==============================================================================
# Helper Functions
# ==============================================================================

def _tensor_to_list(tensor) -> List[float]:
    """
    Convert TensorData (or list-like) to a plain Python list.

    Follows the 3-tier fallback from p1_train_sft.py to avoid
    TensorData len()/index issues.
    """
    if isinstance(tensor, list):
        return tensor

    for attr in ("tolist", "to_list", "to_ints"):
        fn = getattr(tensor, attr, None)
        if callable(fn):
            try:
                return fn()
            except Exception:
                continue

    try:
        return list(tensor)
    except Exception as exc:
        raise TypeError(f"Unsupported tensor type for conversion: {type(tensor)}") from exc


async def submit_training_step(
    training_client,
    batch_data: List,
    learning_rate: float,
) -> tuple:
    """
    Submit training operations without waiting (for pipelining).

    Returns:
        (fwd_bwd_future, optim_future): Futures for forward_backward and optim_step
    """
    # Submit forward_backward
    fwd_bwd_future = await training_client.forward_backward_async(
        batch_data,
        "cross_entropy"
    )

    # Submit optimizer immediately (overlapped pattern)
    adam_params = tinker.AdamParams(
        learning_rate=learning_rate,
        beta1=0.9,
        beta2=0.95,
        eps=1e-8,
    )
    optim_future = await training_client.optim_step_async(adam_params)

    return fwd_bwd_future, optim_future


async def submit_training_step_robust(
    training_client,
    batch_data: List,
    learning_rate: float,
    max_retries: int = 3
) -> tuple:
    """
    Submit training operations with retry logic for transient failures.

    Args:
        training_client: Tinker training client
        batch_data: Batch of training examples
        learning_rate: Learning rate
        max_retries: Maximum number of retry attempts

    Returns:
        (fwd_bwd_future, optim_future): Futures for forward_backward and optim_step
    """
    for attempt in range(max_retries):
        try:
            return await submit_training_step(
                training_client, batch_data, learning_rate
            )
        except Exception as e:
            logging.warning(f"Training step attempt {attempt + 1}/{max_retries} failed: {e}")
            if attempt == max_retries - 1:
                logging.error(f"All {max_retries} attempts failed. Raising exception.")
                raise
            # Exponential backoff: wait 5s, 10s, 15s...
            wait_time = 5 * (attempt + 1)
            logging.info(f"Retrying in {wait_time}s...")
            await asyncio.sleep(wait_time)


def prepare_batch(
    batch: List[Dict],
    tokenizer,
    renderer,
) -> tuple:
    """
    Prepare batch data (list of Datum objects) and track task types.

    Returns:
        (batch_data, batch_task_types)
    """
    from src.discovery.environment import SYSTEM_PROMPT

    batch_data = []
    batch_task_types = []

    for sample in batch:
        task_type = sample['task_type']

        try:
            if task_type in DiscoveryEnv.DISCOVERY_TASKS:
                # Discovery tasks: build prompt and create Datum manually
                env = DiscoveryEnv(
                    task_data=sample,
                    tokenizer=tokenizer,
                    task_type=task_type,
                )
                prompt = SYSTEM_PROMPT + "\n\n" + env._build_prompt()
                target = sample.get('target', '')

                if not target:
                    continue

                # Create Datum (same pattern as ScientificRenderer._create_datum)
                prompt_tokens = tokenizer.encode(prompt, add_special_tokens=False)
                target_tokens = tokenizer.encode(" " + target, add_special_tokens=False)

                all_tokens = prompt_tokens + target_tokens
                weights = [0.0] * len(prompt_tokens) + [1.0] * len(target_tokens)

                input_tokens = all_tokens[:-1]
                target_tok = all_tokens[1:]
                weights = weights[1:]

                datum = tinker_types.Datum(
                    model_input=tinker_types.ModelInput.from_ints(input_tokens),
                    loss_fn_inputs={
                        'weights': tinker_types.TensorData(
                            data=weights,
                            dtype="float32",
                            shape=[len(weights)],
                        ),
                        'target_tokens': tinker_types.TensorData(
                            data=[int(x) for x in target_tok],
                            dtype="int64",
                            shape=[len(target_tok)],
                        ),
                    }
                )
                batch_data.append(datum)
                batch_task_types.append(task_type)
            else:
                # Legacy tasks: use ScientificRenderer (returns Datum directly)
                datum = renderer.render(task_type, sample)
                batch_data.append(datum)
                batch_task_types.append(task_type)

        except Exception as e:
            logging.warning(f"Failed to render {task_type}: {e}")
            continue

    return batch_data, batch_task_types


async def wait_and_compute_metrics(
    fwd_bwd_future,
    optim_future,
    batch_data: List,
    task_types: List[str],
    task_losses: Dict,
) -> Dict[str, Any]:
    """
    Wait for training futures and compute metrics.

    Args:
        fwd_bwd_future: Future from forward_backward_async
        optim_future: Future from optim_step_async
        batch_data: Batch of training examples
        task_types: Task type for each example
        task_losses: Dict to accumulate task-specific losses

    Returns:
        metrics dict with loss and per-sample count
    """
    # Wait for forward_backward
    fwd_bwd_result = await fwd_bwd_future

    # Wait for optimizer
    await optim_future

    # Compute loss from loss_fn_outputs
    all_logprobs = []
    all_weights = []

    for datum, output, task_type in zip(batch_data, fwd_bwd_result.loss_fn_outputs, task_types):
        logprobs = output.get('logprobs', [])
        weights = datum.loss_fn_inputs.get('weights')

        logprobs_list = _tensor_to_list(logprobs)
        weights_list = _tensor_to_list(weights.data if hasattr(weights, 'data') else weights)

        all_logprobs.extend(logprobs_list)
        all_weights.extend(weights_list)

        # Per-task loss
        task_logprobs = np.array(logprobs_list)
        task_weights = np.array(weights_list)
        task_weight_sum = task_weights.sum()
        if task_weight_sum > 0:
            sample_loss = float(-np.dot(task_logprobs, task_weights) / task_weight_sum)
            task_losses[task_type].append(sample_loss)

    # Weighted negative log likelihood (overall)
    all_logprobs = np.array(all_logprobs)
    all_weights = np.array(all_weights)
    total_weight = all_weights.sum()
    if total_weight > 0:
        loss = float(-np.dot(all_logprobs, all_weights) / total_weight)
    else:
        loss = 0.0

    return {
        'loss': loss,
        'num_samples': len(batch_data),
    }


# ==============================================================================
# Training Loop - SFT
# ==============================================================================

async def train_sft(
    config: Phase4Config,
    training_client,
    tokenizer,
    samples: List[Dict],
):
    """Run SFT training on discovery tasks.

    Uses true pipelining from p1_train_sft.py:
    - Submit next batch BEFORE waiting for current batch
    - Overlapped forward_backward + optim_step
    - Retry logic with exponential backoff
    """
    from src.common.scientific_renderer import ScientificRenderer

    print("\nStarting SFT training (P1-aligned settings)...", flush=True)

    # Initialize renderer for legacy tasks
    renderer = ScientificRenderer(tokenizer)

    batches = create_batches(samples, config.sft_batch_size, config.sft_task_weights)
    total_batches = len(batches) * config.sft_epochs

    print(f"  Total batches: {len(batches)} x {config.sft_epochs} epochs = {total_batches}", flush=True)
    print(f"  Batch size: {config.sft_batch_size}", flush=True)
    print(f"  Learning rate: {config.sft_learning_rate}", flush=True)
    print(f"  Warmup steps: {config.sft_warmup_steps}", flush=True)
    print(f"  Gradient accumulation: {config.sft_gradient_accumulation}", flush=True)
    print(f"  Target loss: {config.sft_target_loss}", flush=True)
    print(f"  Early stopping: {config.sft_early_stopping_enabled} (patience={config.sft_early_stopping_patience})", flush=True)
    print(f"  Pipelining: ENABLED", flush=True)
    print(flush=True)

    metrics_history = []
    global_step = 0

    for epoch in range(config.sft_epochs):
        epoch_loss = 0.0
        epoch_samples = 0
        task_losses = defaultdict(list)

        print(f"\nEpoch {epoch+1}/{config.sft_epochs}", flush=True)

        # ============================================================
        # PIPELINED TRAINING LOOP (from p1_train_sft.py)
        # Submit next batch BEFORE waiting for current batch
        # ============================================================

        if not batches:
            continue

        # Prepare first batch
        first_batch = batches[0]
        current_batch_data, current_task_types = prepare_batch(first_batch, tokenizer, renderer)

        if not current_batch_data:
            continue

        # Submit first batch (with retry logic)
        current_fwd_bwd, current_optim = await submit_training_step_robust(
            training_client,
            current_batch_data,
            config.sft_learning_rate,
        )

        # Pipeline remaining batches
        for batch_idx in range(1, len(batches)):
            # Prepare next batch
            next_batch = batches[batch_idx]
            next_batch_data, next_task_types = prepare_batch(next_batch, tokenizer, renderer)

            if not next_batch_data:
                continue

            # Submit next batch BEFORE waiting for current (true pipelining!)
            next_fwd_bwd, next_optim = await submit_training_step_robust(
                training_client,
                next_batch_data,
                config.sft_learning_rate,
            )

            # Now wait for current batch and compute metrics
            metrics = await wait_and_compute_metrics(
                current_fwd_bwd,
                current_optim,
                current_batch_data,
                current_task_types,
                task_losses,
            )

            epoch_loss += metrics['loss'] * metrics['num_samples']
            epoch_samples += metrics['num_samples']
            global_step += 1

            # Log progress every 10 batches
            if global_step % 10 == 0:
                avg_loss = epoch_loss / epoch_samples if epoch_samples > 0 else 0
                print(f"  Step {global_step}/{total_batches}, Loss: {avg_loss:.4f}", flush=True)

            # Advance pipeline
            current_fwd_bwd = next_fwd_bwd
            current_optim = next_optim
            current_batch_data = next_batch_data
            current_task_types = next_task_types

        # Wait for final batch
        metrics = await wait_and_compute_metrics(
            current_fwd_bwd,
            current_optim,
            current_batch_data,
            current_task_types,
            task_losses,
        )
        epoch_loss += metrics['loss'] * metrics['num_samples']
        epoch_samples += metrics['num_samples']
        global_step += 1

        # Epoch complete
        avg_loss = epoch_loss / epoch_samples if epoch_samples > 0 else 0

        # Compute per-task metrics
        task_avg_losses = {}
        for task_type, losses in task_losses.items():
            if losses:
                task_avg_losses[task_type] = float(np.mean(losses))

        metrics_history.append({
            'epoch': epoch + 1,
            'avg_loss': avg_loss,
            'samples': epoch_samples,
            'task_losses': task_avg_losses,
        })

        print(f"\n✓ Epoch {epoch+1} complete. Avg loss: {avg_loss:.4f}, Samples: {epoch_samples}", flush=True)
        print("  Task-level losses:", flush=True)
        for task_type in sorted(task_avg_losses.keys()):
            task_loss = task_avg_losses[task_type]
            task_count = len(task_losses[task_type])
            print(f"    {task_type}: {task_loss:.4f} ({task_count} samples)", flush=True)

        # Save checkpoint
        if TINKER_AVAILABLE:
            checkpoint_name = f"p4_sft_epoch{epoch+1}"
            # Double await required for save_state_async
            state_future = await training_client.save_state_async(name=checkpoint_name)
            state_result = await state_future
            logging.info(f"Saved checkpoint: {checkpoint_name} at {state_result.path}")

    return metrics_history


async def _run_sft_step(
    training_client,
    tokenizer,
    inputs: List[str],
    targets: List[str],
    learning_rate: float,
) -> float:
    """Run single SFT training step."""
    total_loss = 0.0

    for input_text, target_text in zip(inputs, targets):
        # Tokenize
        input_tokens = tokenizer.encode(input_text)
        target_tokens = tokenizer.encode(target_text)

        # Full sequence
        full_tokens = input_tokens + target_tokens
        prompt_len = len(input_tokens)

        # Create weights (0 for prompt, 1 for target)
        weights = [0.0] * prompt_len + [1.0] * len(target_tokens)
        weights = weights[1:]  # Shift for next-token prediction

        # Run training step
        result = await training_client.train_step_async(
            prompt_tokens=input_tokens,
            target_tokens=target_tokens,
            loss_type="cross_entropy",
            loss_fn_inputs={
                'weights': tinker_types.TensorData(
                    data=weights,
                    dtype="float32",
                    shape=[len(weights)]
                ),
            },
            learning_rate=learning_rate,
        )

        total_loss += result.loss

    return total_loss / len(inputs) if inputs else 0.0


# ==============================================================================
# Training Loop - RL
# ==============================================================================

async def train_rl(
    config: Phase4Config,
    training_client,
    tokenizer,
    samples: List[Dict],
    driver,
):
    """
    Run RL training with discovery rewards.

    Replicates Phase 3 training loop exactly:
    - GRPO-style grouping: groups_per_batch × group_size rollouts per batch
    - Per-group advantage computation (center + normalize within group)
    - Sequential forward_backward then optim_step (not overlapped)
    - Refresh sampling client after each batch
    """
    # Startup logs at INFO (important for tracking runs)
    logging.info("Starting RL training (Phase 3 pattern)...")
    logging.info(f"  Groups/batch: {config.groups_per_batch}, Group size: {config.group_size}, Batches: {config.num_batches}")
    logging.info(f"  LR: {config.learning_rate}, Embedding: {config.embedding_enabled}, Diversity threshold: {config.diversity_similarity_threshold}")
    logging.info(f"  Shadow graphs: {config.log_dir}/shadow_graphs/{config.run_id}/")

    # Initialize embedding generator (for novelty and diversity)
    embedding_generator = None
    if config.embedding_enabled:
        embedding_generator = EmbeddingGenerator(
            model=config.embedding_model,
            max_tokens=config.embedding_max_tokens,
            enabled=True,
        )
        if embedding_generator.enabled:
            logging.info(f"  Embedding: {config.embedding_model} ✓")
        else:
            logging.info("  Embedding: disabled (no OPENAI_API_KEY)")
            embedding_generator = None

    # Initialize components
    context_builder = DiscoveryContextBuilder(driver)
    speculative_writer = SpeculativeLayerWriter(
        driver=driver,
        model_checkpoint=config.base_model,
        shadow_mode=config.shadow_mode,
        diversity_window=config.diversity_window_size,
        diversity_threshold=config.diversity_similarity_threshold,
    )
    # Build task-specific weight overrides
    # Maps task_type -> {component_name: weight} for task-specific novelty
    task_weight_overrides = _build_task_weight_overrides(config.task_novelty_weights)

    reward_aggregator = DiscoveryRewardAggregator(
        weight_overrides=_normalize_reward_weights(config.reward_weights),
        task_weight_overrides=task_weight_overrides,
    )
    failure_guards = FailureGuardPipeline.default(driver)

    # Apply guard thresholds from config if provided
    fg_thresholds = config.failure_guard_thresholds or {}
    oh_guard = failure_guards.get_guard('over_hedging')
    if oh_guard and 'hedge_rate_threshold' in fg_thresholds:
        oh_guard.HEDGE_THRESHOLD = fg_thresholds['hedge_rate_threshold']
    mc_guard = failure_guards.get_guard('mode_collapse')
    if mc_guard and 'type_entropy_threshold' in fg_thresholds:
        mc_guard.TYPE_ENTROPY_THRESHOLD = fg_thresholds['type_entropy_threshold']

    # Frozen critic (if checkpoint exists)
    frozen_critic = None
    if config.use_frozen_critic and config.frozen_critic_checkpoint:
        try:
            frozen_critic = await FrozenCriticValidator.from_checkpoint(
                checkpoint_path=config.frozen_critic_checkpoint
            )
            logging.info(f"  Frozen critic: loaded ✓")
        except Exception as e:
            logging.debug(f"Failed to load frozen critic: {e}")

    metrics_history = []

    # Get sampling client for generation with logprobs
    logging.debug("Getting sampling client...")
    sampling_client = await training_client.save_weights_and_get_sampling_client_async()
    logging.info("  Sampling client ready, starting training loop...")

    # Create token completer for sampling with logprobs
    completer = TinkerTokenCompleter(
        sampling_client=sampling_client,
        max_tokens=config.max_tokens,
        temperature=config.temperature,
    )

    # Prepare stratified sampling (guarantees task distribution per batch)
    samples_by_task = defaultdict(list)
    for sample in samples:
        samples_by_task[sample['task_type']].append(sample)

    total_rollouts = config.groups_per_batch * config.group_size  # 256
    task_indices = {t: 0 for t in config.rl_task_weights}

    # Log task distribution
    logging.info(f"  Stratified sampling enabled: {len(samples_by_task)} tasks")
    for task, task_samples in samples_by_task.items():
        weight = config.rl_task_weights.get(task, 0)
        quota = int(total_rollouts * weight / sum(config.rl_task_weights.values()))
        logging.info(f"    {task}: {len(task_samples)} samples, ~{quota}/batch")

    # Phase 3 pattern: iterate through exactly num_batches
    for batch_idx in range(config.num_batches):
        t_batch_start = time.time()
        logging.info(f"Batch {batch_idx + 1}/{config.num_batches} starting...")

        # Use stratified sampling to guarantee task distribution per batch
        batch_samples, task_indices = create_stratified_rl_batch(
            samples_by_task,
            config.rl_task_weights,
            total_rollouts,
            task_indices,
        )

        # Group samples for GRPO
        grouped_samples = [
            batch_samples[i * config.group_size:(i + 1) * config.group_size]
            for i in range(config.groups_per_batch)
        ]

        # Collect rollouts (Phase 3 pattern: groups in parallel, each group runs its rollouts in parallel)
        logging.debug(f"  Collecting {config.groups_per_batch} groups x {config.group_size} rollouts...")
        t_collect_start = time.time()

        # Helper function to collect rollouts for a single group
        async def collect_group_rollouts(group_samples: List[Dict]) -> List[DiscoveryTrajectory]:
            """Collect rollouts for one group, running them in parallel."""
            async def single_rollout(sample: Dict) -> DiscoveryTrajectory:
                """Generate single rollout (observation + completion)."""
                task_type = sample['task_type']

                # Get task-specific max_tokens (or use default)
                task_max_tokens = config.task_max_tokens.get(task_type, config.max_tokens)

                # Create environment with embedding generator
                env = DiscoveryEnv(
                    task_data=sample,
                    tokenizer=tokenizer,
                    task_type=task_type,
                    neo4j_driver=None,
                    discovery_context_builder=context_builder,
                    discovery_reward_aggregator=reward_aggregator,
                    speculative_writer=speculative_writer,
                    frozen_critic=frozen_critic,
                    embedding_generator=embedding_generator,  # NEW: Pass embedding generator
                    max_tokens=task_max_tokens,  # Task-specific max_tokens
                    shadow_mode=config.shadow_mode,
                    failure_guards=failure_guards,
                    critic_weight=config.frozen_critic_weight,
                )

                # Get observation
                obs, stop_cond = await env.initial_observation()
                prompt_tokens = list(obs.token_ids) if hasattr(obs, 'token_ids') else []

                # Generate with logprobs
                completion = await completer.complete(
                    prompt_tokens=prompt_tokens,
                    stop_strings=stop_cond.stop_strings,
                    max_tokens=stop_cond.max_tokens,
                )

                action_tokens = completion.tokens
                action_logprobs = completion.logprobs

                # Step environment
                step_result = await env.step(action_tokens)

                # Check failure guards
                guard_result = failure_guards.check(
                    env.proposal,
                    response_text=env.response_text,
                )

                if guard_result.should_reject:
                    reward = 0.0
                    logging.debug(
                        f"Guard rejected: reasons={guard_result.rejection_reasons}"
                    )
                else:
                    reward = step_result.reward

                    # Track graph context metrics for eval reporting
                    # (context is stored in step_result.metrics if available)
                    if 'discovery_context' in step_result.metrics:
                        speculative_writer.track_context_metrics(step_result.metrics['discovery_context'])
                    else:
                        speculative_writer.track_context_metrics(None)

                    # Apply diversity penalty if embedding available
                    proposal_embedding = None
                    if embedding_generator and env.response_text:
                        proposal_embedding = await embedding_generator.generate(
                            env.response_text[:8000]
                        )
                        if proposal_embedding:
                            diversity_result = speculative_writer.check_diversity(
                                proposal_embedding=proposal_embedding,
                                proposal_text=env.response_text,
                            )
                            # Track diversity check result
                            speculative_writer.track_diversity_check(diversity_result['is_diverse'])

                            if not diversity_result['is_diverse']:
                                # Apply diversity penalty
                                diversity_penalty = diversity_result['penalty'] * config.diversity_penalty_weight
                                reward = max(0.0, reward - diversity_penalty)
                                logging.debug(
                                    f"Diversity penalty: {diversity_penalty:.3f} "
                                    f"(similarity={diversity_result['max_similarity']:.3f})"
                                )

                    if env.proposal and env.proposal.is_valid:
                        failure_guards.track_proposal(env.proposal, task_type)
                        await env.commit_speculative_write()

                        # Update diversity window with this proposal
                        speculative_writer.update_diversity_window(
                            proposal_embedding=proposal_embedding,
                            proposal_text=env.response_text or "",
                        )

                # Build transition
                transition = DiscoveryTransition(
                    prompt_tokens=prompt_tokens,
                    action_tokens=action_tokens,
                    action_logprobs=action_logprobs,
                    reward=reward,
                    episode_done=True,
                    metrics=step_result.metrics,
                    proposal=env.proposal,
                )

                return DiscoveryTrajectory(
                    transitions=[transition],
                    task_type=task_type,
                    sample_id=sample.get('id', ''),
                )

            # Run rollouts in parallel within this group
            trajectories = await asyncio.gather(*[
                single_rollout(s) for s in group_samples
            ], return_exceptions=True)

            # Filter out exceptions and log them
            valid_trajectories = []
            exception_count = 0
            for t in trajectories:
                if isinstance(t, DiscoveryTrajectory):
                    valid_trajectories.append(t)
                elif isinstance(t, Exception):
                    exception_count += 1
                    if exception_count <= 3:  # Log first 3 exceptions per group
                        logging.error(f"Rollout exception: {type(t).__name__}: {t}")

            if exception_count > 0:
                logging.warning(f"Group had {exception_count}/{len(trajectories)} failed rollouts")

            return valid_trajectories

        # Run groups in parallel (each group runs its rollouts in parallel internally)
        group_results = await asyncio.gather(*[
            collect_group_rollouts(group_samples) for group_samples in grouped_samples
        ])

        collect_time = time.time() - t_collect_start
        logging.debug(f"  Collected in {collect_time:.1f}s")

        # Flatten all trajectories and compute rewards per group
        all_trajectories = []
        all_rewards = []
        all_critic_scores = []
        task_rewards = defaultdict(list)  # Per-task reward tracking
        valid_count = 0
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
                # Track per-task rewards
                task_rewards[traj.task_type].append(reward)
                # Collect critic_score if present
                for t in traj.transitions:
                    if t.metrics and 'critic_score' in t.metrics:
                        all_critic_scores.append(t.metrics['critic_score'])

        # Compute GRPO-style advantages per group
        all_advantages = []
        traj_idx = 0
        for group_trajectories in group_results:
            group_size = len(group_trajectories)
            if group_size == 0:
                continue

            group_rewards = all_rewards[traj_idx:traj_idx + group_size]
            group_advantages = compute_grpo_advantages(group_rewards)
            all_advantages.extend(group_advantages)
            traj_idx += group_size

        # Assemble training datums with GRPO advantages
        logging.debug(f"  Training...")
        t_train_start = time.time()

        data_D = assemble_discovery_training_data(
            trajectories=all_trajectories,
            advantages=all_advantages if all_advantages else None,
        )

        if data_D:
            # Phase 3 pattern: Sequential forward_backward then optim_step
            fwd_bwd_future = await training_client.forward_backward_async(
                data_D,
                loss_fn=config.loss_fn,  # 'ppo'
            )
            fwd_bwd_result = await fwd_bwd_future  # Wait for forward_backward

            # Now run optimizer step
            adam_params = tinker.AdamParams(
                learning_rate=config.learning_rate,
                beta1=config.adam_beta1,
                beta2=config.adam_beta2,
                eps=config.adam_eps,
            )
            optim_future = await training_client.optim_step_async(adam_params)
            await optim_future  # Wait for optimizer

        train_time = time.time() - t_train_start

        # Compute metrics
        metrics = {
            'reward/mean': float(np.mean(all_rewards)) if all_rewards else 0.0,
            'reward/std': float(np.std(all_rewards)) if all_rewards else 0.0,
            'reward/min': float(np.min(all_rewards)) if all_rewards else 0.0,
            'reward/max': float(np.max(all_rewards)) if all_rewards else 0.0,
            'valid_count': valid_count,
            'total_count': total_count,
            'valid_rate': valid_count / total_count if total_count > 0 else 0.0,
            'num_datums': len(data_D) if data_D else 0,
            'time/collect_rollouts': collect_time,
            'time/train': train_time,
            'time/batch_total': time.time() - t_batch_start,
        }

        # Add per-task reward metrics
        for task_type, rewards in task_rewards.items():
            if rewards:
                metrics[f'reward/{task_type}/mean'] = float(np.mean(rewards))
                metrics[f'reward/{task_type}/std'] = float(np.std(rewards))
                metrics[f'reward/{task_type}/count'] = len(rewards)

        # Add critic score metrics if available
        if all_critic_scores:
            metrics['critic_score/mean'] = float(np.mean(all_critic_scores))
            metrics['critic_score/std'] = float(np.std(all_critic_scores))
            metrics['critic_score/count'] = len(all_critic_scores)

        # Log metrics
        # Log batch completion with key metrics
        logging.info(f"  Batch {batch_idx + 1} done: reward={metrics['reward/mean']:.3f}, "
                    f"valid={metrics['valid_rate']:.0%}, time={metrics['time/batch_total']:.0f}s")

        # Log per-task metrics
        task_keys = [k for k in metrics.keys() if k.startswith('reward/') and k.endswith('/mean') and k != 'reward/mean']
        if task_keys:
            task_strs = []
            for k in sorted(task_keys):
                task_name = k.replace('reward/', '').replace('/mean', '')
                # Abbreviate task names for compact display
                abbrev = task_name[:12]
                task_mean = metrics[k]
                task_count = metrics.get(f'reward/{task_name}/count', 0)
                task_strs.append(f"{abbrev}={task_mean:.3f}({task_count})")
            logging.info(f"    Tasks: {', '.join(task_strs)}")

        # Update sampling client after each batch (Phase 3 pattern)
        try:
            sampling_client = await training_client.save_weights_and_get_sampling_client_async()
            if sampling_client is None:
                logging.error("save_weights_and_get_sampling_client_async returned None!")
                raise RuntimeError("Sampling client refresh failed - got None")
            completer.sampling_client = sampling_client
            logging.debug(f"Batch {batch_idx + 1}: Sampling client refreshed successfully")
        except Exception as e:
            logging.error(f"Failed to refresh sampling client: {e}")
            raise RuntimeError(f"Training cannot continue without sampling client: {e}")

        # Evaluation (Phase 3: eval_every=5)
        if (batch_idx + 1) % config.eval_every == 0:
            eval_metrics = await _run_evaluation(
                speculative_writer=speculative_writer,
                failure_guards=failure_guards,
                step=batch_idx + 1,
            )
            metrics_history.append({
                'batch': batch_idx + 1,
                **metrics,
                **eval_metrics,
            })
            # Log eval metrics at INFO for visibility
            logging.info(f"Eval batch {batch_idx + 1}: proposals={eval_metrics.get('shadow_proposals', 0)}, "
                        f"novelty={eval_metrics.get('avg_novelty', 0):.3f}, grounding={eval_metrics.get('avg_grounding', 0):.3f}, "
                        f"collapse={eval_metrics.get('collapse_risk', 0):.3f}")
            logging.info(f"  Graph: context={eval_metrics.get('graph/context_rate', 0):.1%}, "
                        f"oq={eval_metrics.get('graph/addresses_oq_rate', 0):.1%}, "
                        f"anomaly={eval_metrics.get('graph/addresses_anomaly_rate', 0):.1%}, "
                        f"emb_sim={eval_metrics.get('graph/embedding_sim_active', 0):.1%}")
            logging.info(f"  Diversity: penalty_rate={eval_metrics.get('diversity/penalty_rate', 0):.1%}, "
                        f"tracked={eval_metrics.get('diversity/tracked', 0)}")

            # Save shadow graph to JSON for post-training review
            # Use run_id subdirectory to avoid overwriting previous runs
            shadow_dir = Path(config.log_dir) / "shadow_graphs" / config.run_id
            shadow_dir.mkdir(parents=True, exist_ok=True)
            shadow_file = speculative_writer.save_shadow_to_json(
                output_path=str(shadow_dir / f"shadow_batch_{batch_idx + 1}.json"),
                include_stats=True,
                min_score_threshold=0.0,  # Keep all proposals for review
            )
            logging.debug(f"Saved shadow graph to {shadow_file}")

            # Clear shadow graph for next eval period
            speculative_writer.clear_shadow()

        # Save checkpoint at configured interval (Phase 3: save_every=10)
        if (batch_idx + 1) % config.save_every == 0:
            checkpoint_name = f"p4_rl_step{batch_idx + 1}"
            # Double await required for save_state_async
            state_future = await training_client.save_state_async(name=checkpoint_name)
            state_result = await state_future
            logging.info(f"Checkpoint: {checkpoint_name} saved at {state_result.path}")

    # Final checkpoint
    checkpoint_name = "p4_rl_final"
    state_future = await training_client.save_state_async(name=checkpoint_name)
    state_result = await state_future
    logging.info(f"Final checkpoint: {checkpoint_name} saved at {state_result.path}")

    # Merge all batch shadow files into final shadow graph
    # Note: We use merge_shadow_batches because batch files are cleared after each eval
    # period, so the in-memory shadow graph is empty at this point
    shadow_dir = Path(config.log_dir) / "shadow_graphs" / config.run_id
    shadow_dir.mkdir(parents=True, exist_ok=True)
    final_shadow_path = str(shadow_dir / "shadow_final.json")
    merged = merge_shadow_batches(str(shadow_dir), final_shadow_path)
    if merged:
        eval_data = merged.get('evaluation', {})
        logging.info(f"Final shadow: {len(merged.get('nodes', {}))} proposals, "
                    f"novelty={eval_data.get('avg_novelty', 'N/A')}, grounding={eval_data.get('avg_grounding', 'N/A')}")
    else:
        logging.debug("No shadow batch files found to merge")

    return metrics_history


def compute_grpo_advantages(rewards: List[float]) -> List[float]:
    """
    Compute GRPO-style advantages with centering and normalization.

    This follows the Phase 3 pattern for better variance reduction:
    1. Center rewards by subtracting the mean
    2. Normalize by standard deviation (if > 1e-8)

    Args:
        rewards: List of rewards from trajectories

    Returns:
        List of normalized advantages
    """
    if not rewards:
        return []

    rewards_arr = np.array(rewards)

    # Center within batch (GRPO pattern)
    centered = rewards_arr - rewards_arr.mean()

    # Normalize by std (prevent division by zero)
    std = centered.std()
    if std > 1e-8:
        normalized = centered / std
    else:
        normalized = centered

    return normalized.tolist()


def assemble_discovery_training_data(
    trajectories: List[DiscoveryTrajectory],
    advantages: Optional[List[float]] = None,
) -> List[tinker_types.Datum]:
    """
    Convert discovery trajectories to training datums.

    Following P2 cookbook pattern:
    - input_tokens = full_sequence[:-1]
    - target_tokens = full_sequence[1:]
    - logprobs padded with 0 for prompt tokens
    - Mask 0 for prompt, 1 for action tokens

    Uses GRPO-style advantages (pre-computed, centered, normalized) when provided.

    Args:
        trajectories: List of discovery trajectories
        advantages: Pre-computed GRPO-style advantages (if None, uses raw rewards)

    Returns:
        List of training datums
    """
    data_D = []

    for idx, trajectory in enumerate(trajectories):
        for transition in trajectory.transitions:
            prompt_tokens = transition.prompt_tokens
            action_tokens = transition.action_tokens
            action_logprobs = transition.action_logprobs

            # Use GRPO advantage if provided, otherwise use raw reward
            if advantages is not None and idx < len(advantages):
                advantage = advantages[idx]
            else:
                advantage = transition.reward

            # Build full sequence: prompt + action
            full_sequence = prompt_tokens + action_tokens

            # Skip if sequence too short
            if len(full_sequence) < 2:
                continue

            # Following cookbook: input is all but last, target is all but first
            input_tokens = full_sequence[:-1]
            target_tokens = full_sequence[1:]

            # Pad logprobs: 0 for prompt, actual logprobs for action
            ob_len = len(prompt_tokens)
            all_logprobs = [0.0] * ob_len + action_logprobs

            # Pad advantages: 0 for prompt, advantage for action
            all_advantages = [0.0] * ob_len + [float(advantage)] * len(action_tokens)

            # CRITICAL: Shift by [1:] to align with target tokens!
            all_logprobs = all_logprobs[1:]
            all_advantages = all_advantages[1:]

            # Trim to match input_tokens length
            all_logprobs = all_logprobs[:len(input_tokens)]
            all_advantages = all_advantages[:len(input_tokens)]

            # Pad if needed
            while len(all_logprobs) < len(input_tokens):
                all_logprobs.append(0.0)
            while len(all_advantages) < len(input_tokens):
                all_advantages.append(0.0)

            # Build datum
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


def _normalize_reward_weights(reward_weights: Dict[str, float]) -> Dict[str, float]:
    """Map config keys to component names."""
    if not reward_weights:
        return {}

    mapping = {
        'structure': 'structure',
        'coherence': 'coherence',
        'grounding': 'grounding',
        'novelty': 'novelty_constrained',
        'novelty_constrained': 'novelty_constrained',
        'informativeness': 'informativeness',
        'calibration': 'calibration',
        'rival_diversity': 'rival_diversity',
    }
    normalized = {}
    for key, value in reward_weights.items():
        comp = mapping.get(key, key)
        normalized[comp] = value
    return normalized


def _build_task_weight_overrides(
    task_novelty_weights: Dict[str, float]
) -> Dict[str, Dict[str, float]]:
    """
    Build task-specific weight overrides from task_novelty_weights config.

    Converts: {task_type: novelty_weight}
    To: {task_type: {'novelty_constrained': novelty_weight}}

    This allows different novelty weights per task while keeping other
    component weights the same.
    """
    if not task_novelty_weights:
        return {}

    result = {}
    for task_type, novelty_weight in task_novelty_weights.items():
        # 'novelty_constrained' is the internal component name for novelty
        result[task_type] = {'novelty_constrained': novelty_weight}

    return result


async def _run_evaluation(
    speculative_writer: SpeculativeLayerWriter,
    failure_guards: FailureGuardPipeline,
    step: int,
) -> Dict[str, Any]:
    """Run evaluation on shadow graph with detailed metrics.

    Returns metrics for:
    - Shadow proposal stats (count, avg novelty, avg grounding)
    - Collapse risk from failure guards
    - Graph-based novelty metrics (addresses_oq, addresses_anomaly, embedding_sim)
    - Grounding metrics (has_contradictions, has_evidence)
    - Diversity metrics (penalty rate, tracked count)
    """
    shadow_eval = speculative_writer.evaluate_shadow()
    guard_metrics = failure_guards.get_metrics()
    diversity_stats = speculative_writer.get_diversity_stats()
    graph_metrics = speculative_writer.get_graph_metrics()

    # Base metrics
    result = {
        'shadow_proposals': shadow_eval.get('total_proposals', 0),
        'avg_novelty': shadow_eval.get('avg_novelty', 0.0),
        'avg_grounding': shadow_eval.get('avg_grounding', 0.0),
        'collapse_risk': guard_metrics.get('collapse_risk', 0.0),
    }

    # Graph-constrained novelty metrics
    result['graph/context_rate'] = graph_metrics.get('context_rate', 0.0)
    result['graph/addresses_oq_rate'] = graph_metrics.get('addresses_oq_rate', 0.0)
    result['graph/addresses_anomaly_rate'] = graph_metrics.get('addresses_anomaly_rate', 0.0)
    result['graph/embedding_sim_active'] = graph_metrics.get('embedding_sim_active_rate', 0.0)
    result['graph/bridges_subgraphs'] = graph_metrics.get('bridges_subgraphs_rate', 0.0)

    # Grounding metrics
    result['grounding/has_contradictions'] = graph_metrics.get('has_contradictions_rate', 0.0)
    result['grounding/has_evidence'] = graph_metrics.get('has_evidence_rate', 0.0)

    # Diversity metrics
    result['diversity/penalty_rate'] = graph_metrics.get('diversity_penalty_rate', 0.0)
    result['diversity/tracked'] = diversity_stats.get('tracked_embeddings', 0)

    # Embedding similarity stats (if available)
    if 'embedding_sim_mean' in graph_metrics:
        result['graph/embedding_sim_mean'] = graph_metrics['embedding_sim_mean']
        result['graph/embedding_sim_max'] = graph_metrics.get('embedding_sim_max', 0.0)

    return result


# ==============================================================================
# Main
# ==============================================================================

async def main():
    parser = argparse.ArgumentParser(description='Phase 4 Discovery Training')
    parser.add_argument('--mode', type=str, default='sft',
                        choices=['sft', 'rl', 'eval'],
                        help='Training mode')
    parser.add_argument('--config', type=str,
                        default='configs/p4_discovery_config.yaml',
                        help='Config file path')
    parser.add_argument('--checkpoint', type=str, default=None,
                        help='Checkpoint to load/evaluate')

    args = parser.parse_args()

    # Load environment
    env_path = Path(__file__).parent.parent.parent / '.env'
    load_dotenv(env_path)

    # Load config
    config_path = Path(__file__).parent.parent / args.config
    if config_path.exists():
        config = Phase4Config.from_yaml(str(config_path))
    else:
        config = Phase4Config()
        logging.warning(f"Config not found at {config_path}, using defaults")

    # Setup logging with file handler and immediate flush
    log_dir = Path(config.log_dir)
    log_dir.mkdir(parents=True, exist_ok=True)
    run_timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    run_name = f"p4_{args.mode}_{run_timestamp}"
    log_file = log_dir / f"{run_name}.log"
    config.run_id = run_name  # Used for shadow graph directory

    # Configure logging with both file and stream handlers
    logging.basicConfig(
        level=getattr(logging, config.log_level),
        format='%(asctime)s - %(levelname)s - %(message)s',
        handlers=[
            logging.FileHandler(log_file),
            logging.StreamHandler(),
        ]
    )

    # Suppress noisy Neo4j warnings about missing relationship types
    logging.getLogger('neo4j').setLevel(logging.ERROR)

    print("=" * 70, flush=True)
    print(f"PHASE 4: SCIENTIFIC DISCOVERY TRAINING ({args.mode.upper()})", flush=True)
    print("=" * 70, flush=True)
    print(f"Log file: {log_file}", flush=True)

    # Connect to Neo4j with connection pool settings for long-running training
    uri = os.getenv('NEO4J_URI')
    username = os.getenv('NEO4J_USERNAME')
    password = os.getenv('NEO4J_PASSWORD')

    driver = None
    if uri and username and password:
        # Connection pool settings to avoid stale connections during long training runs
        # See: https://neo4j.com/docs/api/python-driver/current/api.html
        driver = GraphDatabase.driver(
            uri,
            auth=(username, password),
            max_connection_lifetime=30 * 60,   # 30 min - refresh connections before they go stale
            max_connection_pool_size=10,       # Limit pool size (default: 100)
            connection_acquisition_timeout=60, # 60s to acquire connection (default: 60)
            connection_timeout=30,             # 30s to establish connection (default: 30)
            keep_alive=True,                   # TCP keep-alive (default: True)
            liveness_check_timeout=60,         # Test idle connections before reuse
        )
        print(f"  ✓ Connected to Neo4j at {uri} (pool: 10, lifetime: 30min, liveness: 60s)", flush=True)
    else:
        print("  ⚠ Neo4j credentials not found, running without graph context", flush=True)

    # Initialize Tinker training client (following p1/p3 patterns)
    print("  Creating Tinker service client...", flush=True)
    service_client = tinker.ServiceClient()

    # Load from Phase 3 checkpoint using create_training_client_from_state_async
    print(f"  Loading from checkpoint: {config.base_model[:60]}...", flush=True)
    training_client = await service_client.create_training_client_from_state_async(
        config.base_model
    )
    tokenizer = training_client.get_tokenizer()
    print("  ✓ Training client initialized from checkpoint", flush=True)

    try:
        # Load data with mode-appropriate task weights
        data_dir = Path(__file__).parent.parent / config.data_dir
        task_weights = config.sft_task_weights if args.mode == 'sft' else config.rl_task_weights
        samples = load_discovery_samples(data_dir, task_weights)
        logging.info(f"Loaded {len(samples)} samples ({', '.join(task_weights.keys())})")

        if args.mode == 'sft':
            metrics = await train_sft(config, training_client, tokenizer, samples)
            logging.info(f"SFT training complete. Final metrics: {metrics[-1]}")

        elif args.mode == 'rl':
            metrics = await train_rl(
                config, training_client, tokenizer, samples, driver
            )
            logging.info(f"RL training complete. Final metrics: {metrics[-1]}")

        elif args.mode == 'eval':
            logging.info("Evaluation mode not yet implemented")

    finally:
        if driver:
            driver.close()


if __name__ == '__main__':
    asyncio.run(main())
