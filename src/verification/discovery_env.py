#!/usr/bin/env python3
"""
Phase 6: Discovery-Focused Environment

Key changes from Phase 5:
1. Uses discovery-specific rubric axes (not verification-centric)
2. Lower acceptance threshold (50% vs 70%)
3. Curriculum-gated verifier critic
4. Different reward weights: rubric 0.40, novelty 0.30, process 0.15, critic 0.15

Reward Formula (Discovery Mode):
R_discovery = rubric * 0.40 + novelty * 0.30 + process * 0.15 + critic * 0.15

Terminology: Uses "acceptance_threshold" instead of "pass_threshold" to
avoid verification semantics. Acceptance means "eligible for reinforcement
continuation", not "correct".
"""

import logging
import re
from dataclasses import dataclass, field
from typing import Dict, Any, List, Optional, Tuple

# Import Phase 4 discovery components (reuse parsers, prompts)
from src.discovery.environment import (
    DiscoveryEnv,
    StepResult,
    PARSERS,
    HypothesisProposal,
    MechanismProposal,
    ExperimentProposal,
    SubQuestionProposal,
    RivalHypothesesProposal,
)
from src.common.embedding_generator import EmbeddingGenerator

# Import Phase 6 discovery rubric
from src.verification.discovery_rubric import (
    DiscoveryRubricContext,
    DiscoveryRubricResult,
    DiscoveryRubricAggregator,
    DiscoveryPenalties,
    DiscoveryBonuses,
    CONFIDENCE_BANDS,
)

# Import Phase 6 verifier critic
from src.verification.verifier_critic import CurriculumGatedCritic, create_curriculum_gated_critic

# Import Phase 5 process rewards (reuse)
from src.verification.process_rewards import ProcessRewardExtractor, ProcessRewardResult

logger = logging.getLogger(__name__)


# =============================================================================
# Discovery Task Configuration
# =============================================================================

DISCOVERY_TASKS_P6 = {
    'hypothesis_proposal': {
        'description': 'Propose a novel hypothesis addressing a pressure point',
        'rubric_focus': ['testability', 'assumption_clarity', 'novelty_value'],
        'weight': 0.25,
        'novelty_weight': 0.35,  # Higher novelty emphasis for hypotheses
    },
    'mechanism_proposal': {
        'description': 'Propose a mechanistic explanation for an anomaly',
        'rubric_focus': ['coherence', 'testability', 'pressure_point_relevance'],
        'weight': 0.20,
        'novelty_weight': 0.25,
    },
    'experiment_design': {
        'description': 'Design an experiment to test a hypothesis',
        'rubric_focus': ['testability', 'coherence'],
        'weight': 0.15,
        'novelty_weight': 0.15,  # Experiments less about novelty
    },
    'open_question_elaboration': {
        'description': 'Decompose an open question into tractable sub-questions',
        'rubric_focus': ['coherence', 'assumption_clarity', 'pressure_point_relevance'],
        'weight': 0.20,
        'novelty_weight': 0.20,
    },
    'rival_hypothesis_generation': {
        'description': 'Generate rival hypotheses for comparison',
        'rubric_focus': ['novelty_value', 'comparative_advantage', 'testability'],
        'weight': 0.20,
        'novelty_weight': 0.40,  # Rivals need high distinctiveness
    },
}


# =============================================================================
# Phase 6 Discovery Environment
# =============================================================================

class DiscoveryEnvP6(DiscoveryEnv):
    """Phase 6 discovery environment with discovery-focused rewards.

    Key differences from Phase 5 DiscoveryEnvV2:
    - Uses 6 discovery-specific rubric axes (not verification-centric)
    - Lower acceptance threshold (50% vs 70%)
    - Curriculum-gated verifier critic
    - Reward weights: rubric 0.40, novelty 0.30, process 0.15, critic 0.15
    - "Acceptance" terminology instead of "pass"

    Key principle: Discovery is NOT punished for lack of evidence, only for:
    - False certainty (overconfidence without support)
    - Ignoring known contradictions
    - Claiming evidence that doesn't exist
    """

    DEFAULT_REWARD_WEIGHTS = {
        'rubric': 0.40,      # Reduced from 0.60
        'novelty': 0.30,     # Increased from 0.20
        'process': 0.15,     # Increased from 0.10
        'critic': 0.15,      # Curriculum-gated (0.05 -> 0.10 -> 0.15)
    }

    def __init__(
        self,
        task_data: Dict[str, Any],
        tokenizer,
        task_type: str,
        neo4j_driver=None,
        discovery_context_builder=None,
        discovery_reward_aggregator=None,  # Legacy P4 (ignored)
        speculative_writer=None,
        frozen_critic=None,  # Legacy P4/P5 (replaced by curriculum critic)
        embedding_generator=None,
        max_tokens: int = 1024,
        shadow_mode: bool = True,
        failure_guards=None,
        critic_weight: float = 0.15,  # Ignored - uses curriculum
        # Phase 6 additions
        rubric_aggregator: Optional[DiscoveryRubricAggregator] = None,
        curriculum_critic: Optional[CurriculumGatedCritic] = None,
        process_extractor: Optional[ProcessRewardExtractor] = None,
        reward_weights: Optional[Dict[str, float]] = None,
        acceptance_threshold: float = 0.50,  # NOT "pass" - use "acceptance"
        current_batch: int = 0,  # For curriculum gating
    ):
        """Initialize Phase 6 discovery environment.

        Args:
            task_data: Sample dict from p4_extract_data.py
            tokenizer: Model tokenizer
            task_type: One of DISCOVERY_TASKS_P6
            neo4j_driver: Neo4j driver for graph queries
            discovery_context_builder: For building graph context
            discovery_reward_aggregator: Legacy P4 (ignored)
            speculative_writer: For writing proposals to shadow/graph
            frozen_critic: Legacy (replaced by curriculum_critic)
            embedding_generator: For generating proposal embeddings
            max_tokens: Max generation length
            shadow_mode: If True, don't write to graph
            failure_guards: Optional guard pipeline
            critic_weight: Ignored (uses curriculum gating)
            rubric_aggregator: Phase 6 discovery rubric aggregator
            curriculum_critic: Phase 6 curriculum-gated verifier critic
            process_extractor: Process reward extractor (reused from P5)
            reward_weights: Custom reward weights
            acceptance_threshold: Threshold for acceptance (default 50%)
            current_batch: Current batch index for curriculum gating
        """
        # Initialize base class (P4)
        super().__init__(
            task_data=task_data,
            tokenizer=tokenizer,
            task_type=task_type,
            neo4j_driver=neo4j_driver,
            discovery_context_builder=discovery_context_builder,
            discovery_reward_aggregator=discovery_reward_aggregator,
            speculative_writer=speculative_writer,
            frozen_critic=frozen_critic,
            embedding_generator=embedding_generator,
            max_tokens=max_tokens,
            shadow_mode=shadow_mode,
            failure_guards=failure_guards,
            critic_weight=0.0,  # Disable legacy critic
        )

        # Phase 6 components
        self.rubric_aggregator = rubric_aggregator or DiscoveryRubricAggregator()
        self.curriculum_critic = curriculum_critic
        self.process_extractor = process_extractor or ProcessRewardExtractor()

        self.reward_weights = reward_weights or self.DEFAULT_REWARD_WEIGHTS
        self.acceptance_threshold = acceptance_threshold
        self.current_batch = current_batch

        # Results tracking
        self._rubric_result: Optional[DiscoveryRubricResult] = None
        self._process_result: Optional[ProcessRewardResult] = None
        self._critic_result = None

    async def step(self, action) -> StepResult:
        """Process model response and compute discovery-focused reward.

        Reward Formula:
        R_discovery = rubric * 0.40 + novelty * 0.30 + process * 0.15 + critic * 0.15

        Key differences from P5:
        - Uses discovery-specific rubric (no evidence penalty for novel proposals)
        - Lower acceptance threshold (50%)
        - Curriculum-gated critic weight
        """
        # Decode response
        response_tokens = action.token_ids if hasattr(action, 'token_ids') else action
        self.response_text = self.tokenizer.decode(response_tokens)

        # Parse proposal
        parser = PARSERS.get(self.task_type)
        self.proposal = parser(self.response_text) if parser else None

        if self.proposal is None:
            logger.debug(
                f"Parse failed for task={self.task_type}; "
                f"response_preview={self.response_text[:300] if self.response_text else 'empty'}"
            )
            return StepResult(
                reward=0.0,
                episode_done=True,
                metrics={
                    'parse_success': 0,
                    'validation_success': 0,
                    'task_type': self.task_type,
                    'accepted': 0,
                },
            )

        # Build discovery rubric context
        context = self._build_discovery_context()

        # Compute discovery rubric score
        self._rubric_result = self.rubric_aggregator.score(
            self._proposal_to_dict(),
            context,
            self.response_text,
        )
        rubric_score = self._rubric_result.total_score

        # Compute novelty score
        novelty_score = await self._compute_novelty_score()

        # Extract process rewards
        # Note: ProcessRewardExtractor expects p5 RubricContext, so we convert
        p5_context = self._convert_to_p5_context(context)
        self._process_result = self.process_extractor.extract(
            self.response_text,
            p5_context,
        )
        process_score = self._process_result.total_reward

        # Get curriculum-gated critic score
        critic_score = 0.5  # Default baseline
        if self.curriculum_critic:
            self._critic_result = await self.curriculum_critic.evaluate(
                proposal_text=self.response_text,
                context=self._context_to_dict(context),
                batch_idx=self.current_batch,
                task_type=self.task_type,
            )
            # Use the weighted score (already curriculum-gated)
            critic_score = self._critic_result.raw_score
            # The weight is already factored in by curriculum gating
            # We use raw_score here because reward_weights already applies weight

        # Combine rewards using Phase 6 weights
        reward = (
            self.reward_weights['rubric'] * rubric_score +
            self.reward_weights['novelty'] * novelty_score +
            self.reward_weights['process'] * process_score +
            self.reward_weights['critic'] * critic_score
        )

        # Check acceptance (NOT "pass")
        accepted = rubric_score >= self.acceptance_threshold

        # Build metrics
        metrics = {
            'parse_success': 1,
            'validation_success': 1 if self.proposal.is_valid else 0,
            'validation_errors': len(self.proposal.validation_errors),
            'task_type': self.task_type,
            'confidence': self.proposal.confidence,
            'accepted': int(accepted),  # NOT "passed"
            # Rubric metrics
            'rubric_score': rubric_score,
            'rubric_earned': self._rubric_result.total_earned,
            'rubric_possible': self._rubric_result.total_possible,
            # Component scores
            'novelty_score': novelty_score,
            'process_reward': process_score,
            'critic_score': critic_score,
            # Per-axis breakdown
            'axis_scores': {
                score.axis_name: score.score
                for score in self._rubric_result.scores
            },
            # Penalties and bonuses
            'penalties_count': len(self._rubric_result.penalties_applied),
            'bonuses_count': len(self._rubric_result.bonuses_applied),
            # Process marker counts
            'process_markers': self._process_result.marker_counts,
            # Curriculum critic info
            'critic_stage': self._critic_result.stage if self._critic_result else 'none',
            'critic_weight': self._critic_result.weight if self._critic_result else 0.0,
        }

        # Add penalties/bonuses detail
        if self._rubric_result.penalties_applied:
            metrics['penalties'] = [p['type'] for p in self._rubric_result.penalties_applied]
        if self._rubric_result.bonuses_applied:
            metrics['bonuses'] = [b['type'] for b in self._rubric_result.bonuses_applied]

        # Track for speculative writes
        self._last_novelty_score = novelty_score
        self._last_grounding_score = rubric_score  # Use rubric as grounding proxy

        # Mark for speculative write if valid
        if self.proposal.is_valid and self.speculative_writer:
            self._pending_write = True

        return StepResult(
            reward=reward,
            episode_done=True,
            metrics=metrics,
        )

    def _build_discovery_context(self) -> DiscoveryRubricContext:
        """Build DiscoveryRubricContext from task data."""
        return DiscoveryRubricContext(
            pressure_point_id=self._get_pressure_point_id() or "",
            pressure_point_type=self._get_pressure_point_type(),
            pressure_point_text=self.task_data.get('pressure_point_text', ''),
            task_type=self.task_type,
            # Evidence (for calibration, not penalization)
            evidence_count=len(self.task_data.get('existing_evidence', [])),
            existing_evidence_ids=self._extract_evidence_ids(),
            supporting_evidence_count=len(self.task_data.get('supporting_evidence', [])),
            contradicting_evidence_count=len(self.task_data.get('contradicting_evidence', [])),
            # Contradictions
            contradiction_count=len(self.task_data.get('contradictions', [])),
            has_unresolved_contradiction=bool(self.task_data.get('has_contradiction')),
            # Anomaly
            has_critical_anomaly=self.task_type == 'mechanism_proposal',
            anomaly_severity=self.task_data.get('anomaly_severity', ''),
            # Calibration
            max_allowed_confidence=self._compute_max_allowed_confidence(),
            expressed_confidence=self.proposal.confidence if self.proposal else 0.5,
            # Existing hypotheses (for novelty comparison)
            existing_hypothesis_ids=self.task_data.get('existing_hypothesis_ids', []),
            existing_hypothesis_statements=self.task_data.get('existing_hypothesis_statements', []),
            # Graph structure
            open_question_importance=self.task_data.get('open_question_importance', 0.5),
            bridges_subgraphs=self.task_data.get('bridges_subgraphs', False),
        )

    def _get_pressure_point_type(self) -> str:
        """Get pressure point type based on task."""
        type_map = {
            'hypothesis_proposal': self.task_data.get('pressure_point_type', 'open_question'),
            'mechanism_proposal': 'anomaly',
            'experiment_design': 'hypothesis',
            'open_question_elaboration': 'open_question',
            'rival_hypothesis_generation': 'hypothesis',
        }
        return type_map.get(self.task_type, 'unknown')

    def _extract_evidence_ids(self) -> List[str]:
        """Extract evidence IDs from task data."""
        ids = []
        for key in ['existing_evidence', 'supporting_evidence', 'contradicting_evidence']:
            evidence_list = self.task_data.get(key, [])
            for ev in evidence_list:
                if isinstance(ev, dict) and 'id' in ev:
                    ids.append(ev['id'])
        return ids

    def _compute_max_allowed_confidence(self) -> float:
        """Compute max allowed confidence based on task type and evidence.

        Phase 6 uses task-specific confidence bands.
        """
        band = CONFIDENCE_BANDS.get(self.task_type, (0.40, 0.75))
        base_max = band[1]

        # Adjust for evidence state
        supporting = len(self.task_data.get('supporting_evidence', []))
        contradicting = len(self.task_data.get('contradicting_evidence', []))

        if contradicting > 0:
            return min(base_max, 0.6)  # Must acknowledge uncertainty
        if supporting < 2:
            return min(base_max, 0.7)  # Limited evidence

        return base_max

    def _proposal_to_dict(self) -> Dict[str, Any]:
        """Convert proposal to dictionary for rubric scoring."""
        if self.proposal is None:
            return {}

        if isinstance(self.proposal, HypothesisProposal):
            return {
                'statement': self.proposal.statement,
                'hypothesis_type': self.proposal.hypothesis_type,
                'predicted_observations': self.proposal.predicted_observations,
                'addresses_pressure_point': self.proposal.addresses_pressure_point,
                'grounding_evidence_ids': self.proposal.grounding_evidence_ids,
                'testability_reasoning': self.proposal.testability_reasoning,
                'novelty_justification': self.proposal.novelty_justification,
                'confidence': self.proposal.confidence,
            }
        elif isinstance(self.proposal, MechanismProposal):
            return {
                'name': self.proposal.name,
                'description': self.proposal.description,
                'components': self.proposal.components,
                'interactions': self.proposal.interactions,
                'level': self.proposal.level,
                'input': self.proposal.input,
                'output': self.proposal.output,
                'addresses_anomaly': self.proposal.addresses_anomaly,
                'distinguishing_predictions': self.proposal.distinguishing_predictions,
                'confidence': self.proposal.confidence,
            }
        elif isinstance(self.proposal, ExperimentProposal):
            return {
                'name': self.proposal.name,
                'description': self.proposal.description,
                'design_type': self.proposal.design_type,
                'variables_manipulated': self.proposal.variables_manipulated,
                'variables_measured': self.proposal.variables_measured,
                'controls': self.proposal.controls,
                'expected_results_if_true': self.proposal.expected_results_if_true,
                'expected_results_if_false': self.proposal.expected_results_if_false,
                'tests_hypothesis': self.proposal.tests_hypothesis,
                'uses_method': self.proposal.uses_method,
                'confidence': self.proposal.confidence,
            }
        elif isinstance(self.proposal, SubQuestionProposal):
            return {
                'sub_questions': self.proposal.sub_questions,
                'decomposition_rationale': self.proposal.decomposition_rationale,
                'ranking_criteria': self.proposal.ranking_criteria,
                'parent_question_id': self.proposal.parent_question_id,
                'confidence': self.proposal.confidence,
            }
        elif isinstance(self.proposal, RivalHypothesesProposal):
            return {
                'rival_hypotheses': self.proposal.rival_hypotheses,
                'comparison_to_original': self.proposal.comparison_to_original,
                'discriminating_tests': self.proposal.discriminating_tests,
                'original_hypothesis_id': self.proposal.original_hypothesis_id,
                'confidence': self.proposal.confidence,
            }
        return {}

    def _convert_to_p5_context(self, context: DiscoveryRubricContext):
        """Convert P6 context to P5 RubricContext for process extractor."""
        from src.verification.rubric_components import RubricContext
        return RubricContext(
            pressure_point_id=context.pressure_point_id,
            pressure_point_type=context.pressure_point_type,
            task_type=context.task_type,
            evidence_count=context.evidence_count,
            existing_evidence_ids=context.existing_evidence_ids,
            supporting_evidence_count=context.supporting_evidence_count,
            contradicting_evidence_count=context.contradicting_evidence_count,
            contradiction_count=context.contradiction_count,
            has_unresolved_contradiction=context.has_unresolved_contradiction,
            has_critical_anomaly=context.has_critical_anomaly,
            max_allowed_confidence=context.max_allowed_confidence,
            expressed_confidence=context.expressed_confidence,
        )

    def _context_to_dict(self, context: DiscoveryRubricContext) -> Dict[str, Any]:
        """Convert context to dict for critic."""
        return {
            'pressure_point_id': context.pressure_point_id,
            'pressure_point_type': context.pressure_point_type,
            'task_type': context.task_type,
            'evidence_count': context.evidence_count,
            'supporting_evidence_count': context.supporting_evidence_count,
            'contradicting_evidence_count': context.contradicting_evidence_count,
            'has_unresolved_contradiction': context.has_unresolved_contradiction,
            'max_allowed_confidence': context.max_allowed_confidence,
        }

    async def _compute_novelty_score(self) -> float:
        """Compute novelty score with task-specific weighting."""
        # Use base class novelty if available
        if self.reward_aggregator:
            try:
                result = await self._compute_discovery_reward()
                base_novelty = result.get('component_scores', {}).get('novelty_constrained', 0.5)
            except Exception:
                base_novelty = 0.5
        else:
            base_novelty = self._estimate_novelty_from_text()

        # Apply task-specific weight
        task_config = DISCOVERY_TASKS_P6.get(self.task_type, {})
        novelty_weight = task_config.get('novelty_weight', 0.25)

        # Scale novelty score by task weight
        # Higher novelty_weight means this task values novelty more
        return min(1.0, base_novelty * (1 + (novelty_weight - 0.25)))

    def _estimate_novelty_from_text(self) -> float:
        """Estimate novelty from response text patterns."""
        if not self.response_text:
            return 0.0

        text = self.response_text.lower()
        novelty_markers = 0

        patterns = [
            r'\bnov(?:el|elty)\b',
            r'\bnew\s+(?:hypothesis|mechanism|approach)\b',
            r'\bpreviously\s+(?:unknown|unexplored)\b',
            r'\bfirst\s+(?:to|time)\b',
            r'\bunique\b',
            r'\bdistinct(?:ive)?\b',
            r'\balternative\b',
            r'\bnovel\s+(?:approach|idea|explanation)\b',
        ]

        for pattern in patterns:
            if re.search(pattern, text):
                novelty_markers += 1

        return min(0.9, 0.3 + 0.12 * novelty_markers)


# =============================================================================
# Factory Function
# =============================================================================

def create_discovery_env_p6(
    task_data: Dict[str, Any],
    tokenizer,
    task_type: str,
    neo4j_driver=None,
    config: Optional[Dict[str, Any]] = None,
    current_batch: int = 0,
) -> DiscoveryEnvP6:
    """Create a DiscoveryEnvP6 with Phase 6 configuration.

    Args:
        task_data: Sample dict from p4_extract_data.py
        tokenizer: Model tokenizer
        task_type: Discovery task type
        neo4j_driver: Optional Neo4j driver
        config: Optional configuration dictionary
        current_batch: Current batch index for curriculum gating

    Returns:
        Configured DiscoveryEnvP6 instance
    """
    config = config or {}

    # Create Phase 6 rubric aggregator
    rubric_config = config.get('rubric', {})
    acceptance_threshold = rubric_config.get('acceptance_threshold', 0.50)
    rubric_aggregator = DiscoveryRubricAggregator(
        acceptance_threshold=acceptance_threshold
    )

    # Create curriculum-gated critic
    curriculum_critic = create_curriculum_gated_critic(config)

    # Create process reward extractor
    process_config = config.get('process_rewards', {})
    process_extractor = ProcessRewardExtractor(
        max_total=process_config.get('max_total', 0.25),
    )

    # Get embedding generator config
    embedding_config = config.get('embedding', {})
    embedding_generator = None
    if embedding_config.get('enabled', True):
        embedding_generator = EmbeddingGenerator(
            model=embedding_config.get('model', 'text-embedding-3-large'),
            enabled=True,
        )

    # Get reward weights
    discovery_config = config.get('curriculum', {}).get('discovery', {})
    reward_weights = discovery_config.get('reward_weights', DiscoveryEnvP6.DEFAULT_REWARD_WEIGHTS)

    return DiscoveryEnvP6(
        task_data=task_data,
        tokenizer=tokenizer,
        task_type=task_type,
        neo4j_driver=neo4j_driver,
        rubric_aggregator=rubric_aggregator,
        curriculum_critic=curriculum_critic,
        process_extractor=process_extractor,
        embedding_generator=embedding_generator,
        max_tokens=config.get('training', {}).get('max_tokens', 2048),
        shadow_mode=config.get('shadow_mode', True),
        reward_weights=reward_weights,
        acceptance_threshold=acceptance_threshold,
        current_batch=current_batch,
    )
