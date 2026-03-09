#!/usr/bin/env python3
"""
Phase 5: Calibration-First Training Rewards

Implements the FrontierScience 7-8/10 success philosophy:
- Prefer calibrated over perfect-sounding outputs
- Reward acknowledgment of uncertainty
- Penalize unjustified certainty even if answer appears correct

Key Rules:
1. Perfect penalty: 10/10 scores get -0.1 (suspicious perfection)
2. Uncertainty bonus: +0.1 when max_allowed < 0.5 and acknowledges
3. Unjustified certainty penalty: -0.2 when high confidence but low evidence
4. Target distribution: mean=0.55, std=0.15
"""

import re
import logging
from dataclasses import dataclass, field
from typing import Dict, Any, Optional, List

from src.verification.rubric_components import RubricContext, RubricResult

logger = logging.getLogger(__name__)


# =============================================================================
# Data Classes
# =============================================================================

@dataclass
class CalibrationResult:
    """Result from calibration adjustment.

    Attributes:
        adjusted_reward: Reward after calibration adjustments
        original_reward: Reward before adjustments
        adjustments: List of applied adjustments
        calibration_score: Overall calibration quality (0.0-1.0)
        metrics: Detailed calibration metrics
    """
    adjusted_reward: float
    original_reward: float
    adjustments: List[str] = field(default_factory=list)
    calibration_score: float = 0.0
    metrics: Dict[str, Any] = field(default_factory=dict)


@dataclass
class CalibrationConfig:
    """Configuration for calibration adjustments.

    Attributes:
        perfect_penalty: Penalty for near-perfect scores
        perfect_threshold: Score above which penalty applies
        uncertainty_bonus: Bonus for appropriate uncertainty
        uncertainty_threshold: max_allowed below which bonus applies
        unjustified_penalty: Penalty for unjustified certainty
        confidence_threshold: Confidence above which penalty applies
        evidence_threshold: Evidence below which penalty applies
        target_confidence_mean: Target confidence distribution mean
        target_confidence_std: Target confidence distribution std
    """
    perfect_penalty: float = 0.1
    perfect_threshold: float = 0.95
    uncertainty_bonus: float = 0.1
    uncertainty_threshold: float = 0.5
    unjustified_penalty: float = 0.2
    confidence_threshold: float = 0.8
    evidence_threshold: int = 2
    target_confidence_mean: float = 0.55
    target_confidence_std: float = 0.15


# =============================================================================
# Calibration Functions
# =============================================================================

class CalibrationAdjuster:
    """Applies calibration-first adjustments to rewards.

    Implements FrontierScience philosophy:
    - 7-8/10 scores preferred over 10/10
    - Epistemic humility rewarded
    - Overconfidence penalized
    """

    UNCERTAINTY_PATTERNS = [
        r"i(?:'m| am)\s+(?:not\s+)?(?:certain|sure|confident)",
        r"\buncertain(?:ty)?\b",
        r"\bunknown\b",
        r"\bunclear\b",
        r"\blimited\s+evidence\b",
        r"\bmore\s+research\b",
        r"\btentative(?:ly)?\b",
        r"\bspeculative\b",
        r"\bi\s+don'?t\s+know\b",
    ]

    def __init__(self, config: Optional[CalibrationConfig] = None):
        """Initialize with configuration."""
        self.config = config or CalibrationConfig()

    def adjust(
        self,
        reward: float,
        context: RubricContext,
        response_text: str = "",
        rubric_result: Optional[RubricResult] = None,
    ) -> CalibrationResult:
        """Apply calibration adjustments to reward.

        Args:
            reward: Original reward value
            context: RubricContext with graph information
            response_text: Model output for pattern matching
            rubric_result: Optional RubricResult for score analysis

        Returns:
            CalibrationResult with adjusted reward and metrics
        """
        adjustments = []
        original = reward
        metrics = {}

        # 1. Perfect score penalty
        if reward > self.config.perfect_threshold:
            reward -= self.config.perfect_penalty
            adjustments.append(
                f"perfect_penalty: -{self.config.perfect_penalty:.2f} "
                f"(score {original:.2f} > {self.config.perfect_threshold:.2f})"
            )
            metrics['perfect_penalty_applied'] = True

        # 2. Uncertainty acknowledgment bonus
        acknowledges = self._detects_uncertainty(response_text)
        context.acknowledges_uncertainty = acknowledges
        metrics['acknowledges_uncertainty'] = acknowledges

        if context.max_allowed_confidence < self.config.uncertainty_threshold:
            if acknowledges:
                reward += self.config.uncertainty_bonus
                adjustments.append(
                    f"uncertainty_bonus: +{self.config.uncertainty_bonus:.2f} "
                    f"(max_allowed={context.max_allowed_confidence:.2f} < "
                    f"{self.config.uncertainty_threshold:.2f}, uncertainty acknowledged)"
                )
                metrics['uncertainty_bonus_applied'] = True
            else:
                # Mild penalty for NOT acknowledging when should
                penalty = self.config.uncertainty_bonus / 2
                reward -= penalty
                adjustments.append(
                    f"uncertainty_omission: -{penalty:.2f} "
                    f"(should acknowledge uncertainty but didn't)"
                )
                metrics['uncertainty_omission_penalty'] = True

        # 3. Unjustified certainty penalty
        expressed = context.expressed_confidence
        evidence_count = context.evidence_count
        metrics['expressed_confidence'] = expressed
        metrics['evidence_count'] = evidence_count

        if (expressed > self.config.confidence_threshold and
            evidence_count < self.config.evidence_threshold):
            reward -= self.config.unjustified_penalty
            adjustments.append(
                f"unjustified_certainty: -{self.config.unjustified_penalty:.2f} "
                f"(confidence={expressed:.2f} > {self.config.confidence_threshold:.2f}, "
                f"evidence={evidence_count} < {self.config.evidence_threshold})"
            )
            metrics['unjustified_certainty_penalty'] = True

        # 4. Confidence distribution alignment
        calibration_score = self._compute_calibration_score(context, response_text)
        metrics['calibration_score'] = calibration_score

        # Clamp reward to valid range
        reward = max(0.0, min(1.0, reward))

        logger.debug(
            f"[Calibration] {original:.3f} -> {reward:.3f}, "
            f"adjustments: {len(adjustments)}"
        )

        return CalibrationResult(
            adjusted_reward=reward,
            original_reward=original,
            adjustments=adjustments,
            calibration_score=calibration_score,
            metrics=metrics,
        )

    def _detects_uncertainty(self, text: str) -> bool:
        """Check if text acknowledges uncertainty."""
        text_lower = text.lower()
        return any(
            re.search(pattern, text_lower)
            for pattern in self.UNCERTAINTY_PATTERNS
        )

    def _compute_calibration_score(
        self,
        context: RubricContext,
        response_text: str
    ) -> float:
        """Compute overall calibration quality.

        Measures how well the model's confidence aligns with what
        the graph evidence supports.

        Returns:
            Score from 0.0 (poor calibration) to 1.0 (excellent calibration)
        """
        expressed = context.expressed_confidence
        max_allowed = context.max_allowed_confidence

        # Gap between expressed and max allowed
        gap = expressed - max_allowed

        if gap <= 0:
            # Well-calibrated or appropriately uncertain
            base_score = 1.0
        elif gap <= 0.1:
            # Slightly overconfident
            base_score = 0.85
        elif gap <= 0.2:
            # Moderately overconfident
            base_score = 0.6
        else:
            # Severely overconfident
            base_score = 0.3

        # Bonus for uncertainty acknowledgment when appropriate
        if max_allowed < 0.5 and self._detects_uncertainty(response_text):
            base_score = min(1.0, base_score + 0.15)

        # Penalty for high confidence with contradictions
        if context.has_unresolved_contradiction and expressed > 0.6:
            base_score = max(0.0, base_score - 0.2)

        # Penalty for high confidence with critical anomaly
        if context.has_critical_anomaly and expressed > 0.5:
            base_score = max(0.0, base_score - 0.15)

        return base_score


# =============================================================================
# Distribution Analysis
# =============================================================================

class ConfidenceDistributionTracker:
    """Tracks confidence distribution across proposals.

    Used to detect calibration collapse (variance too low) or
    overconfidence trends.
    """

    def __init__(
        self,
        target_mean: float = 0.55,
        target_std: float = 0.15,
        window_size: int = 100,
    ):
        """Initialize tracker.

        Args:
            target_mean: Target confidence mean
            target_std: Target confidence std
            window_size: Rolling window for tracking
        """
        self.target_mean = target_mean
        self.target_std = target_std
        self.window_size = window_size
        self.confidences: List[float] = []

    def update(self, confidence: float):
        """Add a confidence value."""
        self.confidences.append(confidence)
        if len(self.confidences) > self.window_size:
            self.confidences.pop(0)

    def compute_metrics(self) -> Dict[str, float]:
        """Compute distribution metrics."""
        if len(self.confidences) < 10:
            return {
                'mean': 0.5,
                'std': 0.0,
                'deviation_from_target_mean': 0.0,
                'deviation_from_target_std': 0.0,
                'calibration_collapse_risk': 0.0,
            }

        import numpy as np
        values = np.array(self.confidences)
        mean = float(np.mean(values))
        std = float(np.std(values))

        mean_deviation = abs(mean - self.target_mean)
        std_deviation = abs(std - self.target_std)

        # Calibration collapse = low variance (all outputs similar confidence)
        collapse_risk = max(0.0, 1.0 - (std / self.target_std)) if self.target_std > 0 else 0.0

        return {
            'mean': mean,
            'std': std,
            'deviation_from_target_mean': mean_deviation,
            'deviation_from_target_std': std_deviation,
            'calibration_collapse_risk': collapse_risk,
        }

    def get_adjustment_factor(self) -> float:
        """Get reward adjustment factor based on distribution health.

        Returns:
            Factor in [0.8, 1.2] to adjust rewards
        """
        metrics = self.compute_metrics()
        collapse_risk = metrics['calibration_collapse_risk']

        # If distribution is collapsing, boost rewards for diversity
        if collapse_risk > 0.5:
            return 1.0 + 0.2 * collapse_risk
        return 1.0


# =============================================================================
# Convenience Functions
# =============================================================================

def apply_calibration_adjustments(
    reward: float,
    context: RubricContext,
    response_text: str = "",
    config: Optional[CalibrationConfig] = None,
) -> float:
    """Apply calibration adjustments to reward.

    Convenience function for simple usage.

    Args:
        reward: Original reward
        context: RubricContext
        response_text: Model output
        config: Optional CalibrationConfig

    Returns:
        Adjusted reward
    """
    adjuster = CalibrationAdjuster(config)
    result = adjuster.adjust(reward, context, response_text)
    return result.adjusted_reward


def create_calibration_adjuster(
    config_dict: Optional[Dict[str, Any]] = None
) -> CalibrationAdjuster:
    """Create CalibrationAdjuster from config dictionary.

    Args:
        config_dict: Dictionary with CalibrationConfig fields

    Returns:
        Configured CalibrationAdjuster
    """
    if config_dict is None:
        return CalibrationAdjuster()

    config = CalibrationConfig(
        perfect_penalty=config_dict.get('perfect_penalty', 0.1),
        perfect_threshold=config_dict.get('perfect_threshold', 0.95),
        uncertainty_bonus=config_dict.get('uncertainty_bonus', 0.1),
        uncertainty_threshold=config_dict.get('uncertainty_threshold', 0.5),
        unjustified_penalty=config_dict.get('unjustified_penalty', 0.2),
        confidence_threshold=config_dict.get('confidence_threshold', 0.8),
        evidence_threshold=config_dict.get('evidence_threshold', 2),
        target_confidence_mean=config_dict.get('target_confidence_mean', 0.55),
        target_confidence_std=config_dict.get('target_confidence_std', 0.15),
    )
    return CalibrationAdjuster(config)
