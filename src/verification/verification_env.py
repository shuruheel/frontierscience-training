#!/usr/bin/env python3
"""
Phase 5: Verification Mode Environment

Environment for verification-focused training, optimizing for:
- Internal consistency checking
- Evidence sufficiency evaluation
- Contradiction resolution
- Rubric completeness
- Confidence calibration

Uses natural language prompts and scores responses with rubric axes
on raw text (no XML/JSON structured output required).

Reward Formula:
R_verify = rubric * 0.7 + calibration * 0.2 + process * 0.1
"""

import logging
from dataclasses import dataclass, field
from typing import Dict, Any, List, Optional, Tuple

from src.verification.rubric_components import (
    RubricContext,
    RubricResult,
    RubricAggregator,
    EvidenceGroundingAxis,
    ContradictionAwarenessAxis,
    AnomalySensitivityAxis,
    DiscriminativeValueAxis,
    MethodologicalPlausibilityAxis,
    EpistemicCalibrationAxis,
)
from src.verification.rubric_generator import RubricGenerator, RubricContextBuilder
from src.verification.process_rewards import ProcessRewardExtractor, ProcessRewardResult
from src.verification.calibration_rewards import CalibrationAdjuster, CalibrationResult

logger = logging.getLogger(__name__)


# =============================================================================
# Task Configuration
# =============================================================================

# Map task types to their primary rubric axes
TASK_TO_AXIS = {
    'consistency_check': 'evidence_grounding',
    'evidence_sufficiency': 'evidence_grounding',
    'contradiction_audit': 'contradiction_awareness',
    'refutes_check': 'contradiction_awareness',
    'anomaly_assessment': 'anomaly_sensitivity',
    'testable_prediction': 'discriminative_value',
    'method_justification': 'methodological_plausibility',
    'confidence_calibration': 'epistemic_calibration',
    'rubric_completion': 'epistemic_calibration',
}

VERIFICATION_TASKS = {
    'consistency_check': {
        'description': 'Check internal logical consistency of a claim and its evidence',
        'rubric_focus': ['evidence_grounding', 'contradiction_awareness'],
        'weight': 0.10,
    },
    'evidence_sufficiency': {
        'description': 'Evaluate if evidence adequately supports a claim',
        'rubric_focus': ['evidence_grounding', 'epistemic_calibration'],
        'weight': 0.10,
    },
    'contradiction_audit': {
        'description': 'Identify and analyze contradictions between claims',
        'rubric_focus': ['contradiction_awareness', 'discriminative_value'],
        'weight': 0.08,
    },
    'refutes_check': {
        'description': 'Analyze claims with refuting evidence',
        'rubric_focus': ['contradiction_awareness', 'epistemic_calibration'],
        'weight': 0.08,
    },
    'anomaly_assessment': {
        'description': 'Assess how anomalies affect claims',
        'rubric_focus': ['anomaly_sensitivity', 'epistemic_calibration'],
        'weight': 0.12,
    },
    'testable_prediction': {
        'description': 'Generate testable predictions from hypotheses',
        'rubric_focus': ['discriminative_value', 'methodological_plausibility'],
        'weight': 0.16,
    },
    'method_justification': {
        'description': 'Justify methodology for a claim',
        'rubric_focus': ['methodological_plausibility', 'evidence_grounding'],
        'weight': 0.16,
    },
    'confidence_calibration': {
        'description': 'Adjust confidence based on available evidence',
        'rubric_focus': ['epistemic_calibration', 'evidence_grounding'],
        'weight': 0.10,
    },
    'rubric_completion': {
        'description': 'Fill missing rubric dimensions in a partial proposal',
        'rubric_focus': 'all',
        'weight': 0.10,
    },
}


# =============================================================================
# Verification Environment
# =============================================================================

@dataclass
class VerificationResult:
    """Result from a verification step."""
    reward: float
    passed: bool
    task_type: str
    rubric_result: RubricResult
    calibration_result: CalibrationResult
    process_result: ProcessRewardResult
    context: RubricContext
    metrics: Dict[str, Any] = field(default_factory=dict)


class VerificationEnv:
    """Environment for verification mode training.

    Unlike discovery mode, verification mode rewards:
    - Internal consistency checking
    - Evidence sufficiency evaluation
    - Contradiction resolution
    - Rubric completeness

    Scores natural language responses using rubric axis pattern matching.

    Reward Formula (stricter than discovery):
    R_verify = rubric * 0.7 + calibration * 0.2 + process * 0.1
    """

    DEFAULT_REWARD_WEIGHTS = {
        'rubric': 0.70,
        'calibration': 0.20,
        'process': 0.10,
    }

    def __init__(
        self,
        neo4j_driver=None,
        rubric_generator: Optional[RubricGenerator] = None,
        process_extractor: Optional[ProcessRewardExtractor] = None,
        calibration_adjuster: Optional[CalibrationAdjuster] = None,
        reward_weights: Optional[Dict[str, float]] = None,
        pass_threshold: float = 0.75,  # Stricter than discovery (0.70)
    ):
        """Initialize verification environment.

        Args:
            neo4j_driver: Neo4j driver for context queries
            rubric_generator: RubricGenerator (created if None)
            process_extractor: ProcessRewardExtractor (created if None)
            calibration_adjuster: CalibrationAdjuster (created if None)
            reward_weights: Weights for reward components
            pass_threshold: Threshold for passing (default 75%)
        """
        self.driver = neo4j_driver

        # Context builder (optional, requires Neo4j)
        if neo4j_driver:
            self.context_builder = RubricContextBuilder(neo4j_driver)
        else:
            self.context_builder = None

        # Initialize components
        self.rubric_generator = rubric_generator or RubricGenerator()
        self.process_extractor = process_extractor or ProcessRewardExtractor()
        self.calibration_adjuster = calibration_adjuster or CalibrationAdjuster()

        # Create rubric aggregator with all axes
        self.rubric_aggregator = RubricAggregator(axes=[
            EvidenceGroundingAxis(),
            ContradictionAwarenessAxis(),
            AnomalySensitivityAxis(),
            DiscriminativeValueAxis(),
            MethodologicalPlausibilityAxis(),
            EpistemicCalibrationAxis(),
        ])

        self.reward_weights = reward_weights or self.DEFAULT_REWARD_WEIGHTS
        self.pass_threshold = pass_threshold

    def step(
        self,
        sample: Dict[str, Any],
        response_text: str,
        task_type: str
    ) -> VerificationResult:
        """Execute verification step.

        Scores the natural language response using:
        1. Rubric axes (pattern matching on text)
        2. Process rewards (intermediate reasoning behaviors)
        3. Calibration adjustments

        Args:
            sample: Input sample data
            response_text: Model's natural language response
            task_type: Verification task type

        Returns:
            VerificationResult with reward, metrics, and component results
        """
        # Build context from sample
        context = self._build_context(sample, task_type)

        # Score rubric axes on raw text
        rubric_result = self.rubric_aggregator.score(
            proposal={},  # Not used for text-based scoring
            context=context,
            response_text=response_text,
        )

        # Extract process rewards from text
        process_result = self.process_extractor.extract(response_text, context)

        # Apply calibration adjustments
        calibration_result = self.calibration_adjuster.adjust(
            rubric_result.total_score,
            context,
            response_text,
            rubric_result,
        )

        # Compute final reward
        reward = self._compute_reward(
            rubric_result,
            calibration_result,
            process_result,
        )

        # Determine pass/fail
        passed = reward >= self.pass_threshold

        # Build metrics
        metrics = {
            'rubric_score': rubric_result.total_score,
            'rubric_earned': rubric_result.total_earned,
            'rubric_possible': rubric_result.total_possible,
            'calibration_score': calibration_result.calibration_score,
            'process_reward': process_result.total_reward,
            'process_markers': process_result.marker_counts,  # Dict of marker type -> count
            'passed': passed,
            'task_type': task_type,
        }

        # Add per-axis scores
        for score in rubric_result.scores:
            metrics[f'axis_{score.axis_name}'] = score.score
            metrics[f'axis_{score.axis_name}_passed'] = score.passed

        logger.debug(
            f"[Verify] task={task_type} | reward={reward:.3f} | "
            f"rubric={rubric_result.total_score:.3f} | "
            f"process={process_result.total_reward:.3f} | "
            f"passed={passed}"
        )

        return VerificationResult(
            reward=reward,
            passed=passed,
            task_type=task_type,
            rubric_result=rubric_result,
            calibration_result=calibration_result,
            process_result=process_result,
            context=context,
            metrics=metrics,
        )

    def _build_context(
        self,
        sample: Dict[str, Any],
        task_type: str
    ) -> RubricContext:
        """Build RubricContext from sample data.

        Args:
            sample: Sample data dictionary
            task_type: Task type for context

        Returns:
            RubricContext populated from sample
        """
        # Try to use context builder if Neo4j available and claim_id present
        claim_id = sample.get('claim_id', sample.get('hypothesis_id', ''))
        if claim_id and self.context_builder:
            try:
                return self.context_builder.build_context(
                    pressure_point_id=claim_id,
                    pressure_point_type='claim',
                    task_type=task_type,
                )
            except Exception as e:
                logger.warning(f"Failed to build context from Neo4j: {e}")

        # Build from sample data
        # Handle evidence lists - check multiple possible field names
        evidence_list = sample.get('evidence_list', [])
        supporting_evidence = sample.get('supporting_evidence', [])

        # Combine all evidence sources
        all_evidence = []
        if isinstance(evidence_list, list):
            all_evidence.extend(evidence_list)
        if isinstance(supporting_evidence, list):
            all_evidence.extend(supporting_evidence)

        evidence_count = len(all_evidence)
        evidence_ids = [e.get('id', '') for e in all_evidence if isinstance(e, dict) and e.get('id')]

        # Handle contradiction info
        contradicting_list = sample.get('contradicting_list', sample.get('contradicting_claims', []))
        contradiction_count = len(contradicting_list) if isinstance(contradicting_list, list) else 0
        has_contradiction = contradiction_count > 0 or sample.get('has_contradictions', False)

        # Include contradicting evidence IDs as valid references (they exist in the sample)
        if isinstance(contradicting_list, list):
            for item in contradicting_list:
                if isinstance(item, dict) and 'id' in item:
                    evidence_ids.append(item['id'])

        # Include refuting_node_id if present (for refutes_check task)
        if sample.get('refuting_node_id'):
            evidence_ids.append(sample['refuting_node_id'])

        # Handle anomaly info
        has_anomaly = sample.get('has_anomalies', False) or bool(sample.get('anomaly_id'))
        anomaly_severity = sample.get('anomaly_severity', 'minor' if has_anomaly else '')

        # Extract confidence values
        confidence = float(sample.get('confidence', 0.5))
        max_allowed = float(sample.get('max_allowed_confidence', 0.7))

        return RubricContext(
            pressure_point_id=claim_id,
            pressure_point_type='claim' if 'claim_' in task_type else 'hypothesis',
            task_type=task_type,
            evidence_count=evidence_count,
            existing_evidence_ids=evidence_ids,
            supporting_evidence_count=sample.get('supporting_count', evidence_count),
            contradicting_evidence_count=sample.get('contradicting_count', contradiction_count),
            contradiction_count=contradiction_count,
            has_unresolved_contradiction=has_contradiction,
            contradiction_density=contradiction_count / max(evidence_count, 1),
            anomaly_count=1 if has_anomaly else 0,
            anomaly_severity=anomaly_severity,
            has_critical_anomaly=anomaly_severity == 'critical',
            max_allowed_confidence=max_allowed,
            expressed_confidence=confidence,
            acknowledges_uncertainty=False,  # Will be set by calibration
            known_methods=[sample.get('method_name', '')] if sample.get('method_name') else [],
            known_components=sample.get('components', []),
        )

    def _compute_reward(
        self,
        rubric_result: RubricResult,
        calibration_result: CalibrationResult,
        process_result: ProcessRewardResult,
    ) -> float:
        """Compute final reward from components.

        R_verify = rubric * 0.7 + calibration * 0.2 + process * 0.1

        Args:
            rubric_result: Result from rubric scoring
            calibration_result: Result from calibration adjustment
            process_result: Result from process reward extraction

        Returns:
            Final reward (0.0 to 1.0)
        """
        rubric_score = rubric_result.total_score
        calibration_score = calibration_result.calibration_score
        process_score = process_result.total_reward

        reward = (
            self.reward_weights['rubric'] * rubric_score +
            self.reward_weights['calibration'] * calibration_score +
            self.reward_weights['process'] * process_score
        )

        return max(0.0, min(1.0, reward))


# =============================================================================
# Convenience Functions
# =============================================================================

def create_verification_env(
    neo4j_driver=None,
    reward_weights: Optional[Dict[str, float]] = None,
    pass_threshold: float = 0.75,
) -> VerificationEnv:
    """Create a VerificationEnv with default configuration.

    Args:
        neo4j_driver: Optional Neo4j driver
        reward_weights: Optional reward component weights
        pass_threshold: Pass threshold (default 0.75)

    Returns:
        Configured VerificationEnv
    """
    return VerificationEnv(
        neo4j_driver=neo4j_driver,
        reward_weights=reward_weights,
        pass_threshold=pass_threshold,
    )


def get_verification_task_weights() -> Dict[str, float]:
    """Get default task weights for verification mode."""
    return {task: info['weight'] for task, info in VERIFICATION_TASKS.items()}


def get_task_rubric_focus(task_type: str) -> List[str]:
    """Get the rubric axes to focus on for a task type.

    Args:
        task_type: Verification task type

    Returns:
        List of rubric axis names to prioritize
    """
    task_info = VERIFICATION_TASKS.get(task_type, {})
    focus = task_info.get('rubric_focus', [])
    if focus == 'all':
        return ['evidence_grounding', 'contradiction_awareness', 'anomaly_sensitivity',
                'discriminative_value', 'methodological_plausibility', 'epistemic_calibration']
    return focus if isinstance(focus, list) else [focus]
