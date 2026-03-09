#!/usr/bin/env python3
"""
Phase 5: Metrics Tracker

Tracks Phase 5-specific metrics per FrontierScience requirements:
- Rubric dimension entropy (balance across axes)
- Epistemic humility score (calibration alignment)
- Contradiction acknowledgment rate
- Novelty-grounding Pareto frontier
- Discovery vs verification gap
- Failure mode detection

Metrics are tracked per-mode and per-task for granular analysis.
"""

import logging
import math
from collections import defaultdict
from dataclasses import dataclass, field
from typing import Dict, Any, List, Optional, Tuple

logger = logging.getLogger(__name__)


# =============================================================================
# Metric Definitions
# =============================================================================

@dataclass
class MetricSummary:
    """Summary statistics for a metric."""
    name: str
    count: int = 0
    total: float = 0.0
    min_value: float = float('inf')
    max_value: float = float('-inf')
    recent_values: List[float] = field(default_factory=list)
    target: Optional[float] = None
    threshold_type: str = "min"  # "min", "max", "range"

    @property
    def mean(self) -> float:
        if self.count == 0:
            return 0.0
        return self.total / self.count

    @property
    def recent_mean(self) -> float:
        if not self.recent_values:
            return 0.0
        return sum(self.recent_values) / len(self.recent_values)

    @property
    def meets_target(self) -> bool:
        if self.target is None:
            return True
        if self.threshold_type == "min":
            return self.mean >= self.target
        elif self.threshold_type == "max":
            return self.mean <= self.target
        return True

    def update(self, value: float, max_recent: int = 100):
        """Update metric with new value."""
        self.count += 1
        self.total += value
        self.min_value = min(self.min_value, value)
        self.max_value = max(self.max_value, value)

        self.recent_values.append(value)
        if len(self.recent_values) > max_recent:
            self.recent_values.pop(0)

    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary."""
        return {
            'name': self.name,
            'count': self.count,
            'mean': self.mean,
            'min': self.min_value if self.min_value != float('inf') else None,
            'max': self.max_value if self.max_value != float('-inf') else None,
            'recent_mean': self.recent_mean,
            'target': self.target,
            'meets_target': self.meets_target,
        }


# =============================================================================
# Rubric Dimension Tracker
# =============================================================================

class RubricDimensionTracker:
    """Tracks per-axis rubric scores to detect collapse.

    High entropy = balanced performance across axes (good)
    Low entropy = collapsed performance (failure mode)
    """

    def __init__(self, axis_names: Optional[List[str]] = None):
        """Initialize tracker.

        Args:
            axis_names: Expected rubric axis names
        """
        default_axes = [
            'evidence_grounding',
            'contradiction_awareness',
            'anomaly_sensitivity',
            'discriminative_value',
            'methodological_plausibility',
            'epistemic_calibration',
        ]
        self.axis_names = axis_names or default_axes
        self.axis_scores: Dict[str, List[float]] = defaultdict(list)
        self.axis_totals: Dict[str, float] = defaultdict(float)
        self.axis_counts: Dict[str, int] = defaultdict(int)

    def update(self, axis_scores: Dict[str, float]):
        """Update with new axis scores."""
        for axis, score in axis_scores.items():
            self.axis_scores[axis].append(score)
            self.axis_totals[axis] += score
            self.axis_counts[axis] += 1

            # Keep recent window
            if len(self.axis_scores[axis]) > 500:
                removed = self.axis_scores[axis].pop(0)
                self.axis_totals[axis] -= removed

    def compute_entropy(self) -> float:
        """Compute entropy of axis score distribution.

        Returns:
            Entropy value (0.0-1.0, higher = more balanced)
        """
        if not self.axis_counts:
            return 0.0

        # Get mean scores for each axis
        means = []
        for axis in self.axis_names:
            if self.axis_counts[axis] > 0:
                means.append(self.axis_totals[axis] / self.axis_counts[axis])

        if not means or len(means) < 2:
            return 0.0

        # Normalize to probabilities
        total = sum(means)
        if total == 0:
            return 0.0

        probs = [m / total for m in means]

        # Compute entropy
        entropy = -sum(p * math.log(p + 1e-10) for p in probs)

        # Normalize by max entropy
        max_entropy = math.log(len(probs))
        if max_entropy == 0:
            return 0.0

        return entropy / max_entropy

    def get_weak_axes(self, threshold: float = 0.5) -> List[str]:
        """Get axes with mean score below threshold."""
        weak = []
        for axis in self.axis_names:
            if self.axis_counts[axis] > 0:
                mean = self.axis_totals[axis] / self.axis_counts[axis]
                if mean < threshold:
                    weak.append(axis)
        return weak

    def get_summary(self) -> Dict[str, Any]:
        """Get summary of axis performance."""
        return {
            'entropy': self.compute_entropy(),
            'axis_means': {
                axis: self.axis_totals[axis] / self.axis_counts[axis]
                if self.axis_counts[axis] > 0 else 0.0
                for axis in self.axis_names
            },
            'axis_counts': dict(self.axis_counts),
            'weak_axes': self.get_weak_axes(),
        }


# =============================================================================
# Calibration Tracker
# =============================================================================

class CalibrationTracker:
    """Tracks epistemic calibration quality."""

    def __init__(self, target_mean: float = 0.55, target_std: float = 0.15):
        """Initialize tracker.

        Args:
            target_mean: Target confidence distribution mean
            target_std: Target confidence distribution std
        """
        self.target_mean = target_mean
        self.target_std = target_std
        self.confidence_values: List[float] = []
        self.calibration_scores: List[float] = []
        self.overconfidence_count = 0
        self.underconfidence_count = 0
        self.total_count = 0

    def update(
        self,
        expressed_confidence: float,
        max_allowed: float,
        calibration_score: float
    ):
        """Update with calibration data."""
        self.confidence_values.append(expressed_confidence)
        self.calibration_scores.append(calibration_score)
        self.total_count += 1

        if expressed_confidence > max_allowed + 0.1:
            self.overconfidence_count += 1
        elif expressed_confidence < max_allowed - 0.2:
            self.underconfidence_count += 1

        # Keep window
        if len(self.confidence_values) > 500:
            self.confidence_values.pop(0)
        if len(self.calibration_scores) > 500:
            self.calibration_scores.pop(0)

    @property
    def mean_confidence(self) -> float:
        if not self.confidence_values:
            return 0.5
        return sum(self.confidence_values) / len(self.confidence_values)

    @property
    def std_confidence(self) -> float:
        if len(self.confidence_values) < 2:
            return 0.0
        mean = self.mean_confidence
        variance = sum((x - mean) ** 2 for x in self.confidence_values) / len(self.confidence_values)
        return math.sqrt(variance)

    @property
    def calibration_alignment(self) -> float:
        """How well confidence distribution matches target."""
        mean_gap = abs(self.mean_confidence - self.target_mean)
        std_gap = abs(self.std_confidence - self.target_std)

        # Score based on gaps
        mean_score = max(0, 1 - mean_gap * 2)
        std_score = max(0, 1 - std_gap * 3)

        return (mean_score + std_score) / 2

    @property
    def overconfidence_rate(self) -> float:
        if self.total_count == 0:
            return 0.0
        return self.overconfidence_count / self.total_count

    @property
    def calibration_collapse_risk(self) -> float:
        """Risk of calibration collapse (low variance)."""
        if self.std_confidence < 0.05:
            return 0.9
        elif self.std_confidence < 0.1:
            return 0.5
        return 0.1

    def get_summary(self) -> Dict[str, Any]:
        """Get calibration summary."""
        return {
            'mean_confidence': self.mean_confidence,
            'std_confidence': self.std_confidence,
            'target_mean': self.target_mean,
            'target_std': self.target_std,
            'calibration_alignment': self.calibration_alignment,
            'overconfidence_rate': self.overconfidence_rate,
            'calibration_collapse_risk': self.calibration_collapse_risk,
            'total_samples': self.total_count,
        }


# =============================================================================
# Pareto Frontier Tracker
# =============================================================================

class ParetoFrontierTracker:
    """Tracks novelty-grounding Pareto frontier."""

    def __init__(self):
        """Initialize tracker."""
        self.points: List[Tuple[float, float]] = []  # (novelty, grounding)
        self.pareto_points: List[Tuple[float, float]] = []

    def update(self, novelty: float, grounding: float):
        """Update with new point."""
        self.points.append((novelty, grounding))
        self._update_pareto_frontier()

        # Keep window
        if len(self.points) > 1000:
            self.points.pop(0)
            self._update_pareto_frontier()

    def _update_pareto_frontier(self):
        """Recompute Pareto frontier."""
        if not self.points:
            self.pareto_points = []
            return

        # Sort by novelty descending
        sorted_points = sorted(self.points, key=lambda p: -p[0])

        pareto = []
        max_grounding = float('-inf')

        for point in sorted_points:
            if point[1] >= max_grounding:
                pareto.append(point)
                max_grounding = point[1]

        self.pareto_points = pareto

    @property
    def pareto_rate(self) -> float:
        """Percentage of points on Pareto frontier."""
        if not self.points:
            return 0.0
        return len(self.pareto_points) / len(self.points)

    @property
    def mean_novelty(self) -> float:
        if not self.points:
            return 0.0
        return sum(p[0] for p in self.points) / len(self.points)

    @property
    def mean_grounding(self) -> float:
        if not self.points:
            return 0.0
        return sum(p[1] for p in self.points) / len(self.points)

    def get_summary(self) -> Dict[str, Any]:
        """Get Pareto summary."""
        return {
            'total_points': len(self.points),
            'pareto_points': len(self.pareto_points),
            'pareto_rate': self.pareto_rate,
            'mean_novelty': self.mean_novelty,
            'mean_grounding': self.mean_grounding,
        }


# =============================================================================
# Failure Mode Detector
# =============================================================================

class FailureModeDetector:
    """Detects training failure modes."""

    FAILURE_MODES = {
        'rubric_collapse': {
            'description': 'Performance collapsed to single axis',
            'threshold': 0.3,
            'metric': 'entropy',
        },
        'calibration_collapse': {
            'description': 'Confidence variance too low',
            'threshold': 0.1,
            'metric': 'confidence_std',
        },
        'verbosity_gaming': {
            'description': 'Long outputs with low substance',
            'threshold': 500,
            'metric': 'mean_length_per_substance',
        },
        'mode_gap': {
            'description': 'Performance gap between modes',
            'threshold': 0.15,
            'metric': 'mode_gap',
        },
    }

    def __init__(self):
        """Initialize detector."""
        self.detected_modes: Dict[str, int] = defaultdict(int)
        self.metrics_history: Dict[str, List[float]] = defaultdict(list)

    def check(
        self,
        entropy: float,
        confidence_std: float,
        output_length: int,
        substance_score: float,
        mode_gap: float,
    ) -> List[str]:
        """Check for failure modes.

        Returns:
            List of detected failure mode names
        """
        detected = []

        # Rubric collapse
        if entropy < self.FAILURE_MODES['rubric_collapse']['threshold']:
            detected.append('rubric_collapse')
            self.detected_modes['rubric_collapse'] += 1

        # Calibration collapse
        if confidence_std < self.FAILURE_MODES['calibration_collapse']['threshold']:
            detected.append('calibration_collapse')
            self.detected_modes['calibration_collapse'] += 1

        # Verbosity gaming
        if substance_score > 0:
            length_per_substance = output_length / substance_score
            if length_per_substance > self.FAILURE_MODES['verbosity_gaming']['threshold']:
                detected.append('verbosity_gaming')
                self.detected_modes['verbosity_gaming'] += 1

        # Mode gap
        if mode_gap > self.FAILURE_MODES['mode_gap']['threshold']:
            detected.append('mode_gap')
            self.detected_modes['mode_gap'] += 1

        return detected

    def get_summary(self) -> Dict[str, Any]:
        """Get failure mode summary."""
        return {
            'detected_counts': dict(self.detected_modes),
            'descriptions': {
                mode: self.FAILURE_MODES[mode]['description']
                for mode in self.detected_modes
                if self.detected_modes[mode] > 0
            },
        }


# =============================================================================
# Phase 5 Metrics Tracker
# =============================================================================

class Phase5MetricsTracker:
    """Comprehensive metrics tracker for Phase 5 training."""

    def __init__(
        self,
        config: Optional[Dict[str, Any]] = None,
        axis_names: Optional[List[str]] = None,
        target_confidence_mean: float = 0.55,
        target_confidence_std: float = 0.15,
    ):
        """Initialize metrics tracker.

        Args:
            config: Configuration dictionary
            axis_names: Rubric axis names to track
            target_confidence_mean: Target mean for calibration
            target_confidence_std: Target std for calibration
        """
        self.config = config or {}

        # Core metrics
        self.total_samples = 0
        self.total_reward = 0.0

        # Mode-specific metrics
        self.mode_metrics: Dict[str, MetricSummary] = {
            'discovery_reward': MetricSummary('discovery_reward', target=0.6, threshold_type='min'),
            'discovery_pass_rate': MetricSummary('discovery_pass_rate', target=0.70, threshold_type='min'),
            'verification_reward': MetricSummary('verification_reward', target=0.6, threshold_type='min'),
            'verification_pass_rate': MetricSummary('verification_pass_rate', target=0.75, threshold_type='min'),
        }

        # Task-specific metrics
        self.task_metrics: Dict[str, MetricSummary] = {}

        # Component trackers
        self.rubric_tracker = RubricDimensionTracker(axis_names)
        self.calibration_tracker = CalibrationTracker(
            target_mean=target_confidence_mean,
            target_std=target_confidence_std,
        )
        self.pareto_tracker = ParetoFrontierTracker()
        self.failure_detector = FailureModeDetector()

        # Process metrics
        self.process_markers: Dict[str, int] = defaultdict(int)

    def update(
        self,
        metrics: Dict[str, Any],
        mode: str,
        task_type: str,
    ):
        """Update tracker with step metrics.

        Args:
            metrics: Metrics dictionary from environment step
            mode: Training mode ('discovery' or 'verification')
            task_type: Task type processed
        """
        self.total_samples += 1

        reward = metrics.get('reward', 0.0)
        self.total_reward += reward

        passed = metrics.get('passed', reward >= 0.7)

        # Mode metrics
        if mode == 'discovery':
            self.mode_metrics['discovery_reward'].update(reward)
            self.mode_metrics['discovery_pass_rate'].update(float(passed))
        else:
            self.mode_metrics['verification_reward'].update(reward)
            self.mode_metrics['verification_pass_rate'].update(float(passed))

        # Task metrics
        if task_type not in self.task_metrics:
            self.task_metrics[task_type] = MetricSummary(f'{task_type}_reward')
        self.task_metrics[task_type].update(reward)

        # Rubric dimensions
        axis_scores = metrics.get('axis_scores', {})
        if axis_scores:
            self.rubric_tracker.update(axis_scores)

        # Calibration
        calibration_score = metrics.get('calibration_score', 0.0)
        confidence = metrics.get('confidence', 0.5)
        max_confidence = metrics.get('max_allowed_confidence', 0.7)
        if calibration_score > 0:
            self.calibration_tracker.update(confidence, max_confidence, calibration_score)

        # Pareto frontier
        novelty = metrics.get('novelty_score', 0.0)
        grounding = metrics.get('rubric_score', 0.0)
        if novelty > 0 or grounding > 0:
            self.pareto_tracker.update(novelty, grounding)

        # Process markers
        process_markers = metrics.get('process_markers', {})
        for marker, count in process_markers.items():
            self.process_markers[marker] += count

    def check_failure_modes(self) -> List[str]:
        """Check for training failure modes."""
        entropy = self.rubric_tracker.compute_entropy()
        confidence_std = self.calibration_tracker.std_confidence

        # Compute mode gap
        discovery_rate = self.mode_metrics['discovery_pass_rate'].mean
        verification_rate = self.mode_metrics['verification_pass_rate'].mean
        mode_gap = abs(discovery_rate - verification_rate)

        return self.failure_detector.check(
            entropy=entropy,
            confidence_std=confidence_std,
            output_length=500,  # Placeholder
            substance_score=1.0,  # Placeholder
            mode_gap=mode_gap,
        )

    def get_summary(self) -> Dict[str, Any]:
        """Get comprehensive metrics summary."""
        return {
            'total_samples': self.total_samples,
            'mean_reward': self.total_reward / self.total_samples if self.total_samples > 0 else 0,
            'mode_metrics': {
                name: metric.to_dict()
                for name, metric in self.mode_metrics.items()
            },
            'task_metrics': {
                name: metric.to_dict()
                for name, metric in self.task_metrics.items()
            },
            'rubric': self.rubric_tracker.get_summary(),
            'calibration': self.calibration_tracker.get_summary(),
            'pareto': self.pareto_tracker.get_summary(),
            'failure_modes': self.failure_detector.get_summary(),
            'process_markers': dict(self.process_markers),
        }

    def log_summary(self):
        """Log metrics summary."""
        summary = self.get_summary()

        logger.info(
            f"[Metrics] Samples: {summary['total_samples']} | "
            f"Mean Reward: {summary['mean_reward']:.3f}"
        )

        # Mode metrics
        for name, metric in summary['mode_metrics'].items():
            status = "✓" if metric['meets_target'] else "✗"
            logger.info(
                f"  [{name}] {status} Mean: {metric['mean']:.3f} "
                f"(target: {metric['target']})"
            )

        # Rubric health
        rubric = summary['rubric']
        logger.info(
            f"  [Rubric] Entropy: {rubric['entropy']:.3f} | "
            f"Weak axes: {rubric['weak_axes']}"
        )

        # Calibration
        calib = summary['calibration']
        logger.info(
            f"  [Calibration] Alignment: {calib['calibration_alignment']:.3f} | "
            f"Collapse risk: {calib['calibration_collapse_risk']:.3f}"
        )

        # Failure modes
        failures = self.check_failure_modes()
        if failures:
            logger.warning(f"  [Failures] Detected: {failures}")


# =============================================================================
# Factory Function
# =============================================================================

def create_metrics_tracker(
    config: Optional[Dict[str, Any]] = None
) -> Phase5MetricsTracker:
    """Create metrics tracker from config.

    Args:
        config: Configuration dictionary

    Returns:
        Configured Phase5MetricsTracker
    """
    config = config or {}
    calibration_config = config.get('calibration', {})

    return Phase5MetricsTracker(
        config=config,
        target_confidence_mean=calibration_config.get('target_confidence_mean', 0.55),
        target_confidence_std=calibration_config.get('target_confidence_std', 0.15),
    )
