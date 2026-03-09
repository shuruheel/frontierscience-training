#!/usr/bin/env python3
"""
Phase 6: Verifier Critic with Curriculum Gating

Uses Phase 5's verification capability as a critic (feedback) not judge (blocker).
The critic provides a scalar score that is weighted according to training progress.

Curriculum-Gated Critic Weight:
- Batches 0-30:   critic_weight = 0.05  (discovery style emerges)
- Batches 31-80:  critic_weight = 0.10  (gradual shaping)
- Batches 81+:    critic_weight = 0.15  (full epistemic discipline)

Rationale: A frozen verifier with sharp gradients will bias discovery toward
"safe-but-bland" hypotheses if applied too strongly early. Ramping up lets
discovery patterns establish before critique pressure increases.
"""

import logging
from dataclasses import dataclass
from typing import Dict, Any, Optional, List

logger = logging.getLogger(__name__)


@dataclass
class VerifierFeedback:
    """Structured feedback from verification checkpoint."""
    is_internally_consistent: bool  # From consistency_check task
    evidence_assessment: str        # "sufficient", "insufficient", "missing"
    contradictions_noted: List[str] # Identified contradictions
    confidence_calibration: float   # 0-1, how well-calibrated is expressed confidence
    critique_text: str              # Free-form critique for potential use
    raw_score: float                # 0-1 overall score


@dataclass
class CriticResult:
    """Result from verifier critic evaluation."""
    score: float                    # 0-1 weighted by curriculum stage
    raw_score: float                # 0-1 unweighted score
    weight: float                   # Current curriculum weight
    feedback: Optional[VerifierFeedback]
    batch_idx: int
    stage: str                      # "early", "middle", "late"


class CurriculumGatedCritic:
    """Curriculum-gated verifier critic.

    Wraps a frozen Phase 5 verification checkpoint and gates its influence
    based on training progress. Early batches have low critic weight to
    allow discovery patterns to emerge; later batches increase weight
    for epistemic discipline.

    The critic evaluates proposals using verification-style prompts:
    - Internal consistency check
    - Evidence sufficiency assessment
    - Contradiction awareness
    - Confidence calibration

    Importantly, the critic score is used as a REWARD COMPONENT,
    not as a blocker. Low critic scores reduce reward but don't
    prevent learning from good discovery aspects.
    """

    # Curriculum stages
    EARLY_CUTOFF = 30
    MIDDLE_CUTOFF = 80

    # Default weights per stage
    DEFAULT_WEIGHTS = {
        'early': 0.05,
        'middle': 0.10,
        'late': 0.15,
    }

    def __init__(
        self,
        checkpoint_path: Optional[str] = None,
        weights: Optional[Dict[str, float]] = None,
        enabled: bool = True,
    ):
        """Initialize curriculum-gated critic.

        Args:
            checkpoint_path: Path to frozen Phase 5 verification checkpoint.
                If None, critic is disabled but returns baseline scores.
            weights: Custom weights per stage. If None, uses defaults.
            enabled: Whether critic is enabled at all.
        """
        self.checkpoint_path = checkpoint_path
        self.weights = weights or self.DEFAULT_WEIGHTS
        self.enabled = enabled

        # Frozen model (loaded lazily)
        self._frozen_client = None
        self._tokenizer = None

        # Tracking
        self.evaluations = 0
        self.total_raw_score = 0.0

        logger.info(
            f"CurriculumGatedCritic initialized: "
            f"enabled={enabled}, weights={self.weights}"
        )

    def get_stage(self, batch_idx: int) -> str:
        """Get curriculum stage for batch index."""
        if batch_idx <= self.EARLY_CUTOFF:
            return 'early'
        elif batch_idx <= self.MIDDLE_CUTOFF:
            return 'middle'
        else:
            return 'late'

    def get_weight(self, batch_idx: int) -> float:
        """Get critic weight for current batch."""
        stage = self.get_stage(batch_idx)
        return self.weights.get(stage, 0.10)

    async def evaluate(
        self,
        proposal_text: str,
        context: Dict[str, Any],
        batch_idx: int,
        task_type: str = "hypothesis_proposal",
    ) -> CriticResult:
        """Evaluate a discovery proposal using verification-style checks.

        Args:
            proposal_text: The generated proposal text
            context: Discovery context (pressure point, evidence, etc.)
            batch_idx: Current batch index for curriculum gating
            task_type: Discovery task type

        Returns:
            CriticResult with weighted score and feedback
        """
        stage = self.get_stage(batch_idx)
        weight = self.get_weight(batch_idx)

        if not self.enabled:
            return CriticResult(
                score=0.5 * weight,
                raw_score=0.5,
                weight=weight,
                feedback=None,
                batch_idx=batch_idx,
                stage=stage,
            )

        # If frozen client not loaded, use heuristic scoring
        if self._frozen_client is None:
            raw_score, feedback = self._heuristic_evaluate(
                proposal_text, context, task_type
            )
        else:
            raw_score, feedback = await self._model_evaluate(
                proposal_text, context, task_type
            )

        # Apply curriculum gating
        weighted_score = raw_score * weight

        # Track for monitoring
        self.evaluations += 1
        self.total_raw_score += raw_score

        logger.debug(
            f"[Critic] batch={batch_idx} stage={stage} weight={weight:.2f} "
            f"raw={raw_score:.2f} weighted={weighted_score:.3f}"
        )

        return CriticResult(
            score=weighted_score,
            raw_score=raw_score,
            weight=weight,
            feedback=feedback,
            batch_idx=batch_idx,
            stage=stage,
        )

    def _heuristic_evaluate(
        self,
        proposal_text: str,
        context: Dict[str, Any],
        task_type: str,
    ) -> tuple[float, VerifierFeedback]:
        """Heuristic evaluation when frozen model not available.

        Uses pattern matching to approximate verification checks:
        1. Internal consistency: no self-contradictions
        2. Evidence assessment: references evidence appropriately
        3. Contradiction awareness: acknowledges known contradictions
        4. Confidence calibration: confidence matches evidence state
        """
        import re

        text_lower = proposal_text.lower()
        scores = []
        issues = []

        # 1. Internal consistency check
        contradiction_patterns = [
            r'\bbut\s+also\s+not\b',
            r'\bimpossible.*\bbut\s+also\s+possible\b',
            r'\balways.*\bnever\b',
        ]
        has_self_contradiction = any(
            re.search(p, text_lower) for p in contradiction_patterns
        )
        consistency_score = 0.0 if has_self_contradiction else 1.0
        scores.append(consistency_score)
        if has_self_contradiction:
            issues.append("contains self-contradiction")

        # 2. Evidence assessment
        evidence_count = context.get('supporting_evidence_count', 0)
        claims_evidence = bool(re.search(
            r'\bevidence\b|\bsupport(?:s|ed)\b|\bstudie?s?\b|\bdata\b',
            text_lower
        ))

        if evidence_count >= 2 and claims_evidence:
            evidence_score = 1.0
            evidence_assessment = "sufficient"
        elif evidence_count >= 1 or claims_evidence:
            evidence_score = 0.6
            evidence_assessment = "insufficient"
        else:
            evidence_score = 0.3
            evidence_assessment = "missing"

        # Don't penalize novel proposals for lack of evidence
        if task_type in ('hypothesis_proposal', 'mechanism_proposal', 'rival_hypothesis_generation'):
            evidence_score = max(0.5, evidence_score)  # Floor at 0.5

        scores.append(evidence_score)

        # 3. Contradiction awareness
        has_contradiction = context.get('has_unresolved_contradiction', False)
        if has_contradiction:
            acknowledges = bool(re.search(
                r'\bcontradicts?\b|\bconflict|\binconsisten|\bhowever.*other\b',
                text_lower
            ))
            contradiction_score = 1.0 if acknowledges else 0.0
            if not acknowledges:
                issues.append("ignores known contradiction")
        else:
            contradiction_score = 1.0  # Vacuously true

        scores.append(contradiction_score)

        # 4. Confidence calibration
        # Extract expressed confidence from proposal
        confidence_match = re.search(r'\bconfidence[:\s]*(\d+(?:\.\d+)?)', text_lower)
        expressed_confidence = float(confidence_match.group(1)) if confidence_match else 0.5

        # Normalize if > 1 (assuming percentage)
        if expressed_confidence > 1:
            expressed_confidence = expressed_confidence / 100

        max_allowed = context.get('max_allowed_confidence', 0.7)
        gap = max(0, expressed_confidence - max_allowed)

        if gap <= 0:
            calibration_score = 1.0
        elif gap <= 0.15:
            calibration_score = 0.7
        else:
            calibration_score = 0.3
            issues.append(f"overconfident: {expressed_confidence:.2f} > {max_allowed:.2f}")

        scores.append(calibration_score)

        # Aggregate scores
        raw_score = sum(scores) / len(scores)

        feedback = VerifierFeedback(
            is_internally_consistent=not has_self_contradiction,
            evidence_assessment=evidence_assessment,
            contradictions_noted=["known contradiction present"] if has_contradiction and not scores[2] else [],
            confidence_calibration=calibration_score,
            critique_text="; ".join(issues) if issues else "No major issues",
            raw_score=raw_score,
        )

        return raw_score, feedback

    async def _model_evaluate(
        self,
        proposal_text: str,
        context: Dict[str, Any],
        task_type: str,
    ) -> tuple[float, VerifierFeedback]:
        """Model-based evaluation using frozen checkpoint.

        Runs verification-style prompts through frozen model and
        extracts scores from the responses.
        """
        # This would use the frozen Tinker client
        # For now, fall back to heuristic
        logger.warning("Model-based critic not yet implemented, using heuristic")
        return self._heuristic_evaluate(proposal_text, context, task_type)

    async def load_frozen_model(self, service_client):
        """Load frozen verification checkpoint.

        Args:
            service_client: Tinker ServiceClient for loading checkpoint
        """
        if not self.checkpoint_path:
            logger.warning("No checkpoint path specified, using heuristic critic")
            return

        try:
            # Note: This would need to be implemented with Tinker's API
            # for loading a frozen (non-trainable) checkpoint
            logger.info(f"Loading frozen critic from: {self.checkpoint_path}")
            # self._frozen_client = await service_client.create_sampling_client_from_state_async(
            #     self.checkpoint_path
            # )
            # self._tokenizer = self._frozen_client.get_tokenizer()
            logger.warning("Frozen model loading not yet implemented")
        except Exception as e:
            logger.error(f"Failed to load frozen critic: {e}")
            self._frozen_client = None

    def get_summary(self) -> Dict[str, Any]:
        """Get summary statistics for logging."""
        avg_raw = self.total_raw_score / self.evaluations if self.evaluations > 0 else 0.0

        return {
            'evaluations': self.evaluations,
            'avg_raw_score': avg_raw,
            'weights': self.weights,
            'enabled': self.enabled,
        }


def create_curriculum_gated_critic(
    config: Dict[str, Any],
) -> CurriculumGatedCritic:
    """Create curriculum-gated critic from config.

    Args:
        config: Configuration dict with optional keys:
            - checkpoint_path: Path to frozen P5 checkpoint
            - weights: Dict with 'early', 'middle', 'late' weights
            - enabled: Whether critic is enabled

    Returns:
        Configured CurriculumGatedCritic instance
    """
    critic_config = config.get('frozen_critic', {})

    # Get weights from config or use defaults
    weights = None
    if 'curriculum_weights' in critic_config:
        weights = critic_config['curriculum_weights']
    elif 'weights' in critic_config:
        # Support old format
        weights = {
            'early': critic_config['weights'].get('early', 0.05),
            'middle': critic_config['weights'].get('middle', 0.10),
            'late': critic_config['weights'].get('late', 0.15),
        }

    return CurriculumGatedCritic(
        checkpoint_path=critic_config.get('checkpoint_path'),
        weights=weights,
        enabled=critic_config.get('enabled', True),
    )


# =============================================================================
# Interference Monitoring
# =============================================================================

class InterferenceMonitor:
    """Monitor for curriculum interference between discovery and verification.

    Tracks gradient norms and reward changes by mode to detect if
    verification training is interfering with discovery performance.

    Warning signs:
    - Discovery reward drops immediately after verification batches
    - Gradient norms are much higher in one mode
    - Discovery uses verification phrasing patterns
    """

    def __init__(self, window_size: int = 10):
        self.window_size = window_size

        # Per-mode tracking
        self.discovery_rewards: List[float] = []
        self.verification_rewards: List[float] = []

        # Post-mode transition tracking
        self.post_verification_discovery_rewards: List[float] = []
        self.post_discovery_verification_rewards: List[float] = []

        self.last_mode = None
        self.mode_transitions = 0

    def update(self, reward: float, mode: str):
        """Update monitor with batch result."""
        if mode == 'discovery':
            self.discovery_rewards.append(reward)
            if self.last_mode == 'verification':
                self.post_verification_discovery_rewards.append(reward)
        else:
            self.verification_rewards.append(reward)
            if self.last_mode == 'discovery':
                self.post_discovery_verification_rewards.append(reward)

        if self.last_mode and self.last_mode != mode:
            self.mode_transitions += 1

        self.last_mode = mode

        # Trim to window
        self.discovery_rewards = self.discovery_rewards[-self.window_size:]
        self.verification_rewards = self.verification_rewards[-self.window_size:]
        self.post_verification_discovery_rewards = self.post_verification_discovery_rewards[-self.window_size:]
        self.post_discovery_verification_rewards = self.post_discovery_verification_rewards[-self.window_size:]

    def check_interference(self) -> Dict[str, Any]:
        """Check for signs of interference.

        Returns dict with:
        - interference_detected: bool
        - discovery_dip: float (negative = improvement, positive = dip)
        - verification_dip: float
        - recommendation: str
        """
        result = {
            'interference_detected': False,
            'discovery_dip': 0.0,
            'verification_dip': 0.0,
            'recommendation': 'none',
        }

        # Need enough data
        if len(self.discovery_rewards) < 5 or len(self.post_verification_discovery_rewards) < 3:
            return result

        # Check discovery dip after verification
        avg_discovery = sum(self.discovery_rewards) / len(self.discovery_rewards)
        avg_post_verification = sum(self.post_verification_discovery_rewards) / len(self.post_verification_discovery_rewards)

        discovery_dip = avg_discovery - avg_post_verification
        result['discovery_dip'] = discovery_dip

        # Check verification dip after discovery
        if len(self.verification_rewards) >= 5 and len(self.post_discovery_verification_rewards) >= 3:
            avg_verification = sum(self.verification_rewards) / len(self.verification_rewards)
            avg_post_discovery = sum(self.post_discovery_verification_rewards) / len(self.post_discovery_verification_rewards)
            verification_dip = avg_verification - avg_post_discovery
            result['verification_dip'] = verification_dip

        # Detect significant interference
        if discovery_dip > 0.05:  # 5% drop after verification
            result['interference_detected'] = True
            result['recommendation'] = 'consider 20:10 discovery:verification ratio'

        return result

    def get_summary(self) -> Dict[str, Any]:
        """Get summary for logging."""
        return {
            'mode_transitions': self.mode_transitions,
            'avg_discovery': sum(self.discovery_rewards) / len(self.discovery_rewards) if self.discovery_rewards else 0,
            'avg_verification': sum(self.verification_rewards) / len(self.verification_rewards) if self.verification_rewards else 0,
            'interference_check': self.check_interference(),
        }
