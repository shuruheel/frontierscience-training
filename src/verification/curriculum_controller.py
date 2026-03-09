#!/usr/bin/env python3
"""
Phase 5: Curriculum Controller

Alternates between Discovery and Verification modes during training.

Default curriculum: 20 discovery → 10 verification → repeat (5 cycles = 150 batches)

Discovery Mode:
- Focus on novel hypotheses, mechanisms, experiments
- Reward formula: R = rubric * 0.6 + novelty * 0.2 + process * 0.1 + critic * 0.1
- Pass threshold: 70%

Verification Mode:
- Focus on consistency, sufficiency, calibration
- Reward formula: R = rubric * 0.7 + calibration * 0.2 + process * 0.1
- Pass threshold: 75%

The controller tracks metrics per mode and adjusts sampling based on performance.
"""

import logging
import random
from dataclasses import dataclass, field
from typing import Dict, Any, List, Optional, Tuple
from enum import Enum

logger = logging.getLogger(__name__)


# =============================================================================
# Training Modes
# =============================================================================

class TrainingMode(Enum):
    """Training mode enumeration."""
    DISCOVERY = "discovery"
    VERIFICATION = "verification"


# =============================================================================
# Mode Configuration
# =============================================================================

@dataclass
class ModeConfig:
    """Configuration for a training mode.

    Attributes:
        mode: Training mode
        batches_per_cycle: Batches in this mode per cycle
        pass_threshold: Score threshold for passing
        reward_weights: Component weights for reward computation
        task_weights: Relative weights for task sampling
    """
    mode: TrainingMode
    batches_per_cycle: int
    pass_threshold: float
    reward_weights: Dict[str, float]
    task_weights: Dict[str, float] = field(default_factory=dict)


# Default configurations
DISCOVERY_CONFIG = ModeConfig(
    mode=TrainingMode.DISCOVERY,
    batches_per_cycle=20,
    pass_threshold=0.70,
    reward_weights={
        'rubric': 0.60,
        'novelty': 0.20,
        'process': 0.10,
        'critic': 0.10,
    },
    task_weights={
        'hypothesis_proposal': 0.25,
        'mechanism_proposal': 0.20,
        'experiment_design': 0.15,
        'open_question_elaboration': 0.20,
        'rival_hypothesis_generation': 0.20,
    },
)

VERIFICATION_CONFIG = ModeConfig(
    mode=TrainingMode.VERIFICATION,
    batches_per_cycle=10,
    pass_threshold=0.75,
    reward_weights={
        'rubric': 0.70,
        'calibration': 0.20,
        'process': 0.10,
    },
    task_weights={
        'consistency_check': 0.25,
        'evidence_sufficiency': 0.25,
        'contradiction_audit': 0.20,
        'rubric_completion': 0.15,
        'confidence_calibration': 0.15,
    },
)


# =============================================================================
# Performance Tracker
# =============================================================================

@dataclass
class ModeMetrics:
    """Metrics for a training mode.

    Attributes:
        mode: Training mode
        total_samples: Total samples processed
        passed_samples: Samples meeting threshold
        total_reward: Cumulative reward
        rubric_scores: Per-axis rubric score history
        process_scores: Process reward history
        calibration_scores: Calibration score history (verification)
        novelty_scores: Novelty score history (discovery)
    """
    mode: TrainingMode
    total_samples: int = 0
    passed_samples: int = 0
    total_reward: float = 0.0
    rubric_scores: List[float] = field(default_factory=list)
    process_scores: List[float] = field(default_factory=list)
    calibration_scores: List[float] = field(default_factory=list)
    novelty_scores: List[float] = field(default_factory=list)
    task_counts: Dict[str, int] = field(default_factory=dict)

    @property
    def pass_rate(self) -> float:
        """Compute pass rate."""
        if self.total_samples == 0:
            return 0.0
        return self.passed_samples / self.total_samples

    @property
    def mean_reward(self) -> float:
        """Compute mean reward."""
        if self.total_samples == 0:
            return 0.0
        return self.total_reward / self.total_samples

    @property
    def mean_rubric_score(self) -> float:
        """Compute mean rubric score."""
        if not self.rubric_scores:
            return 0.0
        return sum(self.rubric_scores) / len(self.rubric_scores)

    @property
    def mean_process_score(self) -> float:
        """Compute mean process score."""
        if not self.process_scores:
            return 0.0
        return sum(self.process_scores) / len(self.process_scores)

    def update(
        self,
        reward: float,
        passed: bool,
        task_type: str,
        rubric_score: float = 0.0,
        process_score: float = 0.0,
        calibration_score: float = 0.0,
        novelty_score: float = 0.0,
    ):
        """Update metrics with new sample result."""
        self.total_samples += 1
        self.total_reward += reward
        if passed:
            self.passed_samples += 1

        self.task_counts[task_type] = self.task_counts.get(task_type, 0) + 1

        if rubric_score > 0:
            self.rubric_scores.append(rubric_score)
        if process_score > 0:
            self.process_scores.append(process_score)
        if calibration_score > 0:
            self.calibration_scores.append(calibration_score)
        if novelty_score > 0:
            self.novelty_scores.append(novelty_score)

    def to_dict(self) -> Dict[str, Any]:
        """Convert metrics to dictionary."""
        return {
            'mode': self.mode.value,
            'total_samples': self.total_samples,
            'passed_samples': self.passed_samples,
            'pass_rate': self.pass_rate,
            'mean_reward': self.mean_reward,
            'mean_rubric_score': self.mean_rubric_score,
            'mean_process_score': self.mean_process_score,
            'task_counts': self.task_counts,
        }


# =============================================================================
# Curriculum Controller
# =============================================================================

class CurriculumController:
    """Controls alternation between Discovery and Verification modes.

    Default curriculum: 20 discovery → 10 verification → repeat (5 cycles)

    Features:
    - Automatic mode switching based on batch count
    - Per-mode metrics tracking
    - Adaptive task sampling based on performance
    - Gap detection between modes
    """

    def __init__(
        self,
        discovery_config: Optional[ModeConfig] = None,
        verification_config: Optional[ModeConfig] = None,
        num_cycles: int = 5,
        adaptive_sampling: bool = True,
        max_mode_gap: float = 0.15,
    ):
        """Initialize curriculum controller.

        Args:
            discovery_config: Configuration for discovery mode
            verification_config: Configuration for verification mode
            num_cycles: Number of discovery→verification cycles
            adaptive_sampling: Whether to adjust sampling based on performance
            max_mode_gap: Maximum acceptable gap between mode pass rates
        """
        self.discovery_config = discovery_config or DISCOVERY_CONFIG
        self.verification_config = verification_config or VERIFICATION_CONFIG
        self.num_cycles = num_cycles
        self.adaptive_sampling = adaptive_sampling
        self.max_mode_gap = max_mode_gap

        # Compute total batches
        self.batches_per_cycle = (
            self.discovery_config.batches_per_cycle +
            self.verification_config.batches_per_cycle
        )
        self.total_batches = num_cycles * self.batches_per_cycle

        # Initialize metrics
        self.discovery_metrics = ModeMetrics(mode=TrainingMode.DISCOVERY)
        self.verification_metrics = ModeMetrics(mode=TrainingMode.VERIFICATION)

        # Tracking
        self._current_batch = 0
        self._current_cycle = 0
        self._mode_history: List[TrainingMode] = []

    def get_mode(self, batch_idx: Optional[int] = None) -> TrainingMode:
        """Get training mode for a batch index.

        Args:
            batch_idx: Batch index (uses internal counter if None)

        Returns:
            TrainingMode for this batch
        """
        if batch_idx is None:
            batch_idx = self._current_batch

        position_in_cycle = batch_idx % self.batches_per_cycle

        if position_in_cycle < self.discovery_config.batches_per_cycle:
            return TrainingMode.DISCOVERY
        return TrainingMode.VERIFICATION

    def get_config(self, mode: Optional[TrainingMode] = None) -> ModeConfig:
        """Get configuration for a mode.

        Args:
            mode: Training mode (uses current mode if None)

        Returns:
            ModeConfig for the mode
        """
        if mode is None:
            mode = self.get_mode()

        if mode == TrainingMode.DISCOVERY:
            return self.discovery_config
        return self.verification_config

    def get_metrics(self, mode: Optional[TrainingMode] = None) -> ModeMetrics:
        """Get metrics for a mode.

        Args:
            mode: Training mode (uses current mode if None)

        Returns:
            ModeMetrics for the mode
        """
        if mode is None:
            mode = self.get_mode()

        if mode == TrainingMode.DISCOVERY:
            return self.discovery_metrics
        return self.verification_metrics

    def sample_task(self, mode: Optional[TrainingMode] = None) -> str:
        """Sample a task type based on mode configuration.

        Args:
            mode: Training mode (uses current mode if None)

        Returns:
            Task type string
        """
        config = self.get_config(mode)
        task_weights = config.task_weights

        if self.adaptive_sampling:
            # Adjust weights based on performance
            task_weights = self._adjust_task_weights(task_weights, mode)

        # Sample task
        tasks = list(task_weights.keys())
        weights = list(task_weights.values())

        return random.choices(tasks, weights=weights, k=1)[0]

    def sample_batch_tasks(
        self,
        batch_size: int,
        mode: Optional[TrainingMode] = None
    ) -> List[str]:
        """Sample tasks for a full batch with stratified distribution.

        Guarantees that each batch has a consistent task distribution
        matching the configured weights, rather than random sampling
        which can have high variance.

        Args:
            batch_size: Number of samples in the batch
            mode: Training mode (uses current mode if None)

        Returns:
            List of task types with length = batch_size
        """
        config = self.get_config(mode)
        task_weights = config.task_weights

        if self.adaptive_sampling:
            task_weights = self._adjust_task_weights(task_weights, mode)

        # Compute exact counts per task (deterministic allocation)
        tasks = list(task_weights.keys())
        weights = list(task_weights.values())

        # Normalize weights
        total_weight = sum(weights)
        normalized = [w / total_weight for w in weights]

        # Allocate tasks using largest remainder method for fair rounding
        exact_counts = [n * batch_size for n in normalized]
        floor_counts = [int(c) for c in exact_counts]
        remainders = [(exact_counts[i] - floor_counts[i], i) for i in range(len(tasks))]

        # Distribute remaining slots to tasks with largest remainders
        allocated = sum(floor_counts)
        remaining = batch_size - allocated
        remainders.sort(reverse=True)  # Sort by remainder descending

        final_counts = floor_counts.copy()
        for i in range(remaining):
            final_counts[remainders[i][1]] += 1

        # Build task list
        batch_tasks = []
        for task, count in zip(tasks, final_counts):
            batch_tasks.extend([task] * count)

        # Shuffle to avoid ordering bias
        random.shuffle(batch_tasks)

        return batch_tasks

    def _adjust_task_weights(
        self,
        base_weights: Dict[str, float],
        mode: Optional[TrainingMode] = None
    ) -> Dict[str, float]:
        """Adjust task weights based on performance.

        Tasks with lower pass rates get higher weights to increase
        exposure and learning.
        """
        metrics = self.get_metrics(mode)

        if metrics.total_samples < 50:
            # Not enough data to adjust
            return base_weights

        # Compute per-task pass rates
        adjusted = base_weights.copy()

        for task, base_weight in base_weights.items():
            task_count = metrics.task_counts.get(task, 0)
            if task_count < 10:
                # Not enough samples, boost slightly
                adjusted[task] = base_weight * 1.2
            else:
                # Adjust based on overall mode performance
                # (we don't track per-task pass rates, so use mode rate)
                pass_rate = metrics.pass_rate
                if pass_rate < 0.6:
                    # Struggling - boost harder tasks
                    adjusted[task] = base_weight * 1.3
                elif pass_rate > 0.85:
                    # Doing well - reduce easy tasks
                    adjusted[task] = base_weight * 0.8

        # Normalize
        total = sum(adjusted.values())
        return {k: v / total for k, v in adjusted.items()}

    def step(
        self,
        reward: float,
        passed: bool,
        task_type: str,
        rubric_score: float = 0.0,
        process_score: float = 0.0,
        calibration_score: float = 0.0,
        novelty_score: float = 0.0,
    ):
        """Record step result and advance batch counter.

        Args:
            reward: Step reward
            passed: Whether sample passed threshold
            task_type: Task type processed
            rubric_score: Rubric component score
            process_score: Process component score
            calibration_score: Calibration component score
            novelty_score: Novelty component score
        """
        mode = self.get_mode()
        metrics = self.get_metrics(mode)

        metrics.update(
            reward=reward,
            passed=passed,
            task_type=task_type,
            rubric_score=rubric_score,
            process_score=process_score,
            calibration_score=calibration_score,
            novelty_score=novelty_score,
        )

        self._mode_history.append(mode)
        self._current_batch += 1

        # Update cycle counter
        self._current_cycle = self._current_batch // self.batches_per_cycle

    def advance_batch(self):
        """Advance to next batch without recording metrics."""
        self._current_batch += 1
        self._current_cycle = self._current_batch // self.batches_per_cycle

    @property
    def current_mode(self) -> TrainingMode:
        """Get current training mode."""
        return self.get_mode()

    @property
    def current_batch(self) -> int:
        """Get current batch index."""
        return self._current_batch

    @property
    def current_cycle(self) -> int:
        """Get current cycle index."""
        return self._current_cycle

    @property
    def is_complete(self) -> bool:
        """Check if curriculum is complete."""
        return self._current_batch >= self.total_batches

    @property
    def progress(self) -> float:
        """Get curriculum progress (0.0-1.0)."""
        if self.total_batches == 0:
            return 1.0
        return min(1.0, self._current_batch / self.total_batches)

    def get_mode_gap(self) -> float:
        """Get performance gap between modes.

        Returns:
            Absolute difference in pass rates
        """
        discovery_rate = self.discovery_metrics.pass_rate
        verification_rate = self.verification_metrics.pass_rate
        return abs(discovery_rate - verification_rate)

    def check_mode_balance(self) -> Tuple[bool, str]:
        """Check if mode performance is balanced.

        Returns:
            Tuple of (is_balanced, message)
        """
        gap = self.get_mode_gap()

        if gap > self.max_mode_gap:
            weaker_mode = (
                TrainingMode.DISCOVERY
                if self.discovery_metrics.pass_rate < self.verification_metrics.pass_rate
                else TrainingMode.VERIFICATION
            )
            return False, f"Mode gap {gap:.2%} exceeds threshold. {weaker_mode.value} underperforming."

        return True, "Mode performance balanced."

    def get_summary(self) -> Dict[str, Any]:
        """Get curriculum summary.

        Returns:
            Dictionary with curriculum state and metrics
        """
        return {
            'progress': self.progress,
            'current_batch': self._current_batch,
            'total_batches': self.total_batches,
            'current_cycle': self._current_cycle,
            'num_cycles': self.num_cycles,
            'current_mode': self.current_mode.value,
            'mode_gap': self.get_mode_gap(),
            'discovery': self.discovery_metrics.to_dict(),
            'verification': self.verification_metrics.to_dict(),
        }

    def log_summary(self):
        """Log curriculum summary."""
        summary = self.get_summary()
        logger.info(
            f"[Curriculum] Progress: {summary['progress']:.1%} | "
            f"Batch {summary['current_batch']}/{summary['total_batches']} | "
            f"Cycle {summary['current_cycle']+1}/{summary['num_cycles']} | "
            f"Mode: {summary['current_mode']}"
        )
        logger.info(
            f"[Discovery] Pass: {self.discovery_metrics.pass_rate:.1%} | "
            f"Reward: {self.discovery_metrics.mean_reward:.3f} | "
            f"Samples: {self.discovery_metrics.total_samples}"
        )
        logger.info(
            f"[Verification] Pass: {self.verification_metrics.pass_rate:.1%} | "
            f"Reward: {self.verification_metrics.mean_reward:.3f} | "
            f"Samples: {self.verification_metrics.total_samples}"
        )

        is_balanced, msg = self.check_mode_balance()
        if not is_balanced:
            logger.warning(f"[Curriculum] {msg}")


# =============================================================================
# Data Loader Interface
# =============================================================================

class CurriculumDataLoader:
    """Data loader that respects curriculum mode.

    Wraps discovery and verification data sources and
    yields samples based on current curriculum mode.
    """

    def __init__(
        self,
        discovery_samples: List[Dict[str, Any]],
        verification_samples: List[Dict[str, Any]],
        controller: CurriculumController,
        shuffle: bool = True,
    ):
        """Initialize curriculum data loader.

        Args:
            discovery_samples: Samples for discovery mode
            verification_samples: Samples for verification mode
            controller: CurriculumController instance
            shuffle: Whether to shuffle samples within mode
        """
        self.discovery_samples = discovery_samples.copy()
        self.verification_samples = verification_samples.copy()
        self.controller = controller
        self.shuffle = shuffle

        # Indices for iteration
        self._discovery_idx = 0
        self._verification_idx = 0

        if shuffle:
            random.shuffle(self.discovery_samples)
            random.shuffle(self.verification_samples)

    def __iter__(self):
        """Iterate over samples respecting curriculum mode."""
        return self

    def __next__(self) -> Tuple[Dict[str, Any], str, TrainingMode]:
        """Get next sample.

        Returns:
            Tuple of (sample, task_type, mode)

        Raises:
            StopIteration when curriculum is complete
        """
        if self.controller.is_complete:
            raise StopIteration

        mode = self.controller.current_mode
        task_type = self.controller.sample_task(mode)

        if mode == TrainingMode.DISCOVERY:
            sample = self._get_discovery_sample(task_type)
        else:
            sample = self._get_verification_sample(task_type)

        return sample, task_type, mode

    def _get_discovery_sample(self, task_type: str) -> Dict[str, Any]:
        """Get discovery sample, filtering by task type if possible."""
        # Try to find matching task type
        for _ in range(len(self.discovery_samples)):
            sample = self.discovery_samples[self._discovery_idx]
            self._discovery_idx = (self._discovery_idx + 1) % len(self.discovery_samples)

            sample_task = sample.get('task_type', '')
            if not sample_task or sample_task == task_type:
                return sample

        # Fallback: return any sample
        return self.discovery_samples[self._discovery_idx]

    def _get_verification_sample(self, task_type: str) -> Dict[str, Any]:
        """Get verification sample, filtering by task type if possible."""
        for _ in range(len(self.verification_samples)):
            sample = self.verification_samples[self._verification_idx]
            self._verification_idx = (self._verification_idx + 1) % len(self.verification_samples)

            sample_task = sample.get('task_type', '')
            if not sample_task or sample_task == task_type:
                return sample

        return self.verification_samples[self._verification_idx]

    def reset(self):
        """Reset loader state."""
        self._discovery_idx = 0
        self._verification_idx = 0

        if self.shuffle:
            random.shuffle(self.discovery_samples)
            random.shuffle(self.verification_samples)

    def get_batch(
        self,
        batch_size: int,
        mode: Optional[TrainingMode] = None
    ) -> List[Tuple[Dict[str, Any], str, TrainingMode]]:
        """Get a batch of samples with stratified task distribution.

        Uses the controller's sample_batch_tasks() to ensure consistent
        task distribution across batches, reducing gradient variance.

        Args:
            batch_size: Number of samples in the batch
            mode: Training mode (uses controller's current mode if None)

        Returns:
            List of (sample, task_type, mode) tuples
        """
        if mode is None:
            mode = self.controller.current_mode

        # Get stratified task list for this batch
        task_types = self.controller.sample_batch_tasks(batch_size, mode)

        batch = []
        for task_type in task_types:
            if mode == TrainingMode.DISCOVERY:
                sample = self._get_discovery_sample(task_type)
            else:
                sample = self._get_verification_sample(task_type)

            batch.append((sample, task_type, mode))

        return batch


# =============================================================================
# Factory Functions
# =============================================================================

def create_curriculum_controller(
    config: Optional[Dict[str, Any]] = None
) -> CurriculumController:
    """Create CurriculumController from config dictionary.

    Args:
        config: Configuration dictionary

    Returns:
        Configured CurriculumController
    """
    config = config or {}

    # Discovery config
    discovery_cfg = config.get('discovery', {})
    discovery_config = ModeConfig(
        mode=TrainingMode.DISCOVERY,
        batches_per_cycle=discovery_cfg.get('batches_per_cycle', 20),
        pass_threshold=discovery_cfg.get('pass_threshold', 0.70),
        reward_weights=discovery_cfg.get('reward_weights', DISCOVERY_CONFIG.reward_weights),
        task_weights=discovery_cfg.get('task_weights', DISCOVERY_CONFIG.task_weights),
    )

    # Verification config
    verification_cfg = config.get('verification', {})
    verification_config = ModeConfig(
        mode=TrainingMode.VERIFICATION,
        batches_per_cycle=verification_cfg.get('batches_per_cycle', 10),
        pass_threshold=verification_cfg.get('pass_threshold', 0.75),
        reward_weights=verification_cfg.get('reward_weights', VERIFICATION_CONFIG.reward_weights),
        task_weights=verification_cfg.get('task_weights', VERIFICATION_CONFIG.task_weights),
    )

    return CurriculumController(
        discovery_config=discovery_config,
        verification_config=verification_config,
        num_cycles=config.get('num_cycles', 5),
        adaptive_sampling=config.get('adaptive_sampling', True),
        max_mode_gap=config.get('max_mode_gap', 0.15),
    )
