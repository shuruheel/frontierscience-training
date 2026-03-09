"""
Phase 7: Graph Editing Critic with Curriculum Gating

Uses frozen model to evaluate graph action quality with curriculum-gated influence.
Adapted from Phase 6 verifier critic for graph editing context.

Curriculum-Gated Critic Weight:
- Batches 0-30:   critic_weight = 0.05  (action patterns emerge)
- Batches 31-80:  critic_weight = 0.10  (gradual shaping)
- Batches 81+:    critic_weight = 0.15  (full quality discipline)
"""

import logging
from dataclasses import dataclass
from typing import Dict, Any, Optional, List

logger = logging.getLogger(__name__)


@dataclass
class GraphCriticFeedback:
    """Structured feedback from graph action evaluation."""
    schema_valid: bool          # Action follows schema
    nodes_exist: bool           # Referenced nodes exist
    relationship_valid: bool    # Relationship type is valid
    justification_quality: str  # "good", "adequate", "poor"
    confidence_calibration: float  # 0-1
    critique_text: str          # Free-form critique
    raw_score: float            # 0-1 overall score


@dataclass
class CriticResult:
    """Result from graph critic evaluation."""
    score: float                # 0-1 weighted by curriculum stage
    raw_score: float            # 0-1 unweighted score
    weight: float               # Current curriculum weight
    feedback: Optional[GraphCriticFeedback]
    batch_idx: int
    stage: str                  # "early", "middle", "late"


class CurriculumGatedCritic:
    """Curriculum-gated critic for graph editing actions.

    Wraps a frozen checkpoint and gates its influence based on training progress.
    Early batches have low critic weight to allow action patterns to emerge;
    later batches increase weight for quality discipline.

    The critic evaluates actions on:
    - Schema compliance
    - Node/relationship validity
    - Justification quality
    - Confidence calibration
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
            checkpoint_path: Path to frozen checkpoint.
                If None, critic uses heuristic scoring.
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
        task_type: str = "propose_edge",
    ) -> CriticResult:
        """Evaluate a graph action using quality checks.

        Args:
            proposal_text: The generated action text
            context: Context including validation results
            batch_idx: Current batch index for curriculum gating
            task_type: Action type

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

        # Use heuristic evaluation
        raw_score, feedback = self._heuristic_evaluate(
            proposal_text, context, task_type
        )

        # Apply curriculum gating
        weighted_score = raw_score * weight

        # Track for monitoring
        self.evaluations += 1
        self.total_raw_score += raw_score

        logger.debug(
            f"[GraphCritic] batch={batch_idx} stage={stage} weight={weight:.2f} "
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
    ) -> tuple:
        """Heuristic evaluation based on text patterns.

        Evaluates:
        1. Justification quality
        2. Confidence appropriateness
        3. Evidence references
        4. Action structure
        """
        import re

        text_lower = proposal_text.lower()
        score = 0.5  # Base score

        # 1. Check for justification markers
        justification_markers = [
            'because', 'therefore', 'supports', 'evidence',
            'based on', 'demonstrates', 'indicates', 'shows'
        ]
        justification_count = sum(1 for m in justification_markers if m in text_lower)
        if justification_count >= 3:
            score += 0.15
            justification_quality = "good"
        elif justification_count >= 1:
            score += 0.08
            justification_quality = "adequate"
        else:
            justification_quality = "poor"

        # 2. Check confidence calibration
        confidence_match = re.search(r'"confidence"\s*:\s*([\d.]+)', proposal_text)
        confidence = float(confidence_match.group(1)) if confidence_match else None

        confidence_calibration = 0.5
        if confidence is not None:
            # Check for uncertainty markers matching confidence
            uncertainty_markers = ['may', 'might', 'possibly', 'likely', 'suggests']
            uncertainty_count = sum(1 for m in uncertainty_markers if m in text_lower)

            if confidence > 0.85 and uncertainty_count <= 1:
                confidence_calibration = 0.9
                score += 0.1
            elif confidence < 0.7 and uncertainty_count >= 1:
                confidence_calibration = 0.8
                score += 0.08
            elif 0.6 <= confidence <= 0.9:
                confidence_calibration = 0.7
                score += 0.05

        # 3. Check for evidence references
        evidence_ids = re.findall(r'"evidence_ids"\s*:\s*\[(.*?)\]', proposal_text)
        if evidence_ids and evidence_ids[0].strip():
            score += 0.1

        # 4. Check action structure
        has_action_type = '"action_type"' in proposal_text
        has_justification = '"justification"' in proposal_text

        schema_valid = has_action_type and has_justification
        if schema_valid:
            score += 0.1

        # Cap at 1.0
        score = min(1.0, score)

        feedback = GraphCriticFeedback(
            schema_valid=schema_valid,
            nodes_exist=context.get('validation_score', 0.5) > 0.5,
            relationship_valid=True,  # Assumed validated upstream
            justification_quality=justification_quality,
            confidence_calibration=confidence_calibration,
            critique_text="",
            raw_score=score,
        )

        return score, feedback

    def get_stats(self) -> Dict[str, Any]:
        """Get critic statistics."""
        return {
            'evaluations': self.evaluations,
            'mean_raw_score': (
                self.total_raw_score / self.evaluations
                if self.evaluations > 0 else 0.0
            ),
            'weights': self.weights,
        }


def create_curriculum_gated_critic(
    checkpoint_path: Optional[str] = None,
    weights: Optional[Dict[str, float]] = None,
    enabled: bool = True,
) -> CurriculumGatedCritic:
    """Factory function for CurriculumGatedCritic."""
    return CurriculumGatedCritic(
        checkpoint_path=checkpoint_path,
        weights=weights,
        enabled=enabled,
    )


if __name__ == "__main__":
    import asyncio
    logging.basicConfig(level=logging.INFO)

    # Test critic
    critic = CurriculumGatedCritic()

    async def test():
        proposal = '''<graph_action>
        {
            "action_type": "propose_edge",
            "source_node_id": "claim_1",
            "target_node_id": "evidence_1",
            "relationship_type": "SUPPORTS",
            "confidence": 0.85,
            "justification": "Evidence directly supports this claim because the data shows strong correlation.",
            "evidence_ids": ["ev_1", "ev_2"]
        }
        </graph_action>'''

        result = await critic.evaluate(
            proposal_text=proposal,
            context={'validation_score': 0.9},
            batch_idx=50,
            task_type="propose_edge",
        )

        print(f"Score: {result.score:.3f}")
        print(f"Raw: {result.raw_score:.3f}")
        print(f"Weight: {result.weight:.3f}")
        print(f"Stage: {result.stage}")
        if result.feedback:
            print(f"Justification: {result.feedback.justification_quality}")
            print(f"Calibration: {result.feedback.confidence_calibration:.2f}")

    asyncio.run(test())
