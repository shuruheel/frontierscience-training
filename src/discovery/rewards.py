"""
Phase 4: Discovery Reward Components

Reward components for scientific discovery tasks that encourage:
- Novelty constrained by graph grounding
- Internal coherence
- Epistemic calibration
- Informative (non-vacuous) proposals

Reward Formula:
R_total = 0.15*R_struct + 0.20*R_coherence + 0.25*R_grounding + 0.20*R_novelty + 0.20*R_info
"""

import re
import logging
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import List, Dict, Any, Optional, Union, Set
from collections import Counter
import math

# Import proposal types from discovery env
from src.discovery.environment import (
    SubQuestionProposal,
    HypothesisProposal,
    MechanismProposal,
    ExperimentProposal,
    RivalHypothesesProposal,
)


# ==============================================================================
# Helper Functions
# ==============================================================================

def _safe_lower(value: Any) -> str:
    """Safely convert any value to lowercase string.

    Handles cases where parsed JSON fields may be dicts/lists instead of strings.
    """
    if value is None:
        return ""
    if isinstance(value, str):
        return value.lower()
    if isinstance(value, dict):
        # Convert dict to string representation
        return str(value).lower()
    if isinstance(value, list):
        # Join list items
        return " ".join(_safe_lower(item) for item in value)
    return str(value).lower()


# ==============================================================================
# Context Data Classes
# ==============================================================================

@dataclass
class DiscoveryContext:
    """Context from graph for reward computation."""
    pressure_point_id: str = ""
    pressure_point_type: str = ""  # "anomaly", "open_question", "contradiction"
    pressure_point_importance: float = 0.5
    pressure_point_severity: str = ""  # "critical", "significant", "minor"

    # Existing content for novelty comparison
    similar_hypotheses: List[Dict[str, Any]] = field(default_factory=list)
    similar_mechanisms: List[Dict[str, Any]] = field(default_factory=list)
    max_similarity_to_existing: float = 0.0
    embedding_similarity: float = 0.0  # Semantic similarity via embeddings

    # Evidence context
    supporting_evidence_count: int = 0
    contradicting_evidence_count: int = 0
    existing_evidence_ids: List[str] = field(default_factory=list)

    # Graph structure
    has_contradictions: bool = False
    bridges_subgraphs: bool = False
    acknowledges_contradiction: bool = False

    # OpenQuestion/Anomaly coverage (graph-constrained novelty)
    addresses_open_question: bool = False
    open_question_importance: float = 0.5  # 0.0-1.0, critical=0.9, moderate=0.5
    addresses_anomaly: bool = False
    anomaly_severity: str = ""  # "critical", "significant", "minor"
    open_question_coverage: float = 0.0  # Fraction of OpenQuestions with ≥1 hypothesis
    anomaly_coverage: float = 0.0  # Fraction of Anomalies with ≥1 explanatory chain

    # Competing hypotheses (for discriminating tests)
    competing_hypotheses: List[Dict[str, Any]] = field(default_factory=list)
    has_discriminating_test: bool = False

    # Domain context
    domain: str = ""
    known_components: List[str] = field(default_factory=list)


@dataclass
class DiscoveryRewardResult:
    """Result from a discovery reward component."""
    score: float  # 0.0-1.0
    metrics: Dict[str, Any] = field(default_factory=dict)
    penalty_applied: bool = False
    penalty_reason: Optional[str] = None


# ==============================================================================
# Base Classes
# ==============================================================================

class DiscoveryRewardComponent(ABC):
    """Base class for discovery reward components."""

    @property
    @abstractmethod
    def name(self) -> str:
        """Component name for logging."""
        pass

    @property
    @abstractmethod
    def weight(self) -> float:
        """Default weight in aggregator."""
        pass

    @abstractmethod
    def compute(
        self,
        proposal: Union[SubQuestionProposal, HypothesisProposal, MechanismProposal,
                        ExperimentProposal, RivalHypothesesProposal],
        task_type: str,
        context: Optional[DiscoveryContext] = None,
        response_text: str = ""
    ) -> DiscoveryRewardResult:
        """Compute reward component."""
        pass


# ==============================================================================
# Reward Components
# ==============================================================================

class StructureReward(DiscoveryRewardComponent):
    """
    Reward for proposal structure completeness.

    Checks:
    - All required fields present
    - Valid enum values
    - Minimum content lengths
    """

    @property
    def name(self) -> str:
        return "structure"

    @property
    def weight(self) -> float:
        return 0.15

    def compute(
        self,
        proposal,
        task_type: str,
        context: Optional[DiscoveryContext] = None,
        response_text: str = ""
    ) -> DiscoveryRewardResult:

        if proposal is None:
            return DiscoveryRewardResult(
                score=0.0,
                penalty_applied=True,
                penalty_reason="Failed to parse proposal"
            )

        # Check validation status (already computed in parsing)
        if not proposal.is_valid:
            error_count = len(proposal.validation_errors)
            # Partial credit for partial validity
            score = max(0.1, 1.0 - (error_count * 0.15))
            return DiscoveryRewardResult(
                score=score,
                metrics={'validation_errors': error_count},
                penalty_applied=True,
                penalty_reason=f"{error_count} validation errors"
            )

        # Check confidence is reasonable (not always 0.5 or extremes)
        confidence = getattr(proposal, 'confidence', 0.5)
        if confidence == 0.5:
            # Exactly 0.5 suggests default, mild penalty
            return DiscoveryRewardResult(
                score=0.85,
                metrics={'default_confidence': True}
            )
        elif confidence > 0.95 or confidence < 0.05:
            # Extreme confidence suspicious
            return DiscoveryRewardResult(
                score=0.7,
                penalty_applied=True,
                penalty_reason="Extreme confidence value"
            )

        return DiscoveryRewardResult(score=1.0)


class CoherenceReward(DiscoveryRewardComponent):
    """
    Reward for internal consistency of proposals.

    Checks:
    - Predictions follow from hypothesis statement
    - Mechanism components referenced in interactions
    - Experiment variables align with hypothesis
    """

    @property
    def name(self) -> str:
        return "coherence"

    @property
    def weight(self) -> float:
        return 0.20

    def compute(
        self,
        proposal,
        task_type: str,
        context: Optional[DiscoveryContext] = None,
        response_text: str = ""
    ) -> DiscoveryRewardResult:

        if proposal is None:
            return DiscoveryRewardResult(score=0.0)

        if task_type == 'hypothesis_proposal':
            return self._score_hypothesis_coherence(proposal)
        elif task_type == 'mechanism_proposal':
            return self._score_mechanism_coherence(proposal)
        elif task_type == 'experiment_design':
            return self._score_experiment_coherence(proposal)
        elif task_type == 'rival_hypothesis_generation':
            return self._score_rival_coherence(proposal)
        elif task_type == 'open_question_elaboration':
            return self._score_subquestion_coherence(proposal)

        return DiscoveryRewardResult(score=0.5)

    def _score_hypothesis_coherence(self, proposal: HypothesisProposal) -> DiscoveryRewardResult:
        """Check hypothesis-prediction coherence."""
        score = 1.0
        metrics = {}

        # Extract terms from hypothesis
        hypothesis_terms = set(_safe_lower(proposal.statement).split())
        hypothesis_terms = {t for t in hypothesis_terms if len(t) > 3}

        # Check predictions reference hypothesis terms
        prediction_coverage = 0
        for pred in proposal.predicted_observations:
            pred_terms = set(_safe_lower(pred).split())
            overlap = len(hypothesis_terms & pred_terms)
            if overlap >= 2:
                prediction_coverage += 1

        if len(proposal.predicted_observations) > 0:
            coverage_rate = prediction_coverage / len(proposal.predicted_observations)
            metrics['prediction_coverage'] = coverage_rate
            if coverage_rate < 0.3:
                score -= 0.25  # Predictions don't connect to hypothesis
        else:
            score -= 0.3

        # Check testability reasoning mentions predictions
        test_lower = _safe_lower(proposal.testability_reasoning)
        mentions_predictions = any(
            term in test_lower
            for term in ['predict', 'observable', 'measur', 'test', 'expect']
        )
        if not mentions_predictions:
            score -= 0.15
            metrics['testability_mentions_predictions'] = False
        else:
            metrics['testability_mentions_predictions'] = True

        return DiscoveryRewardResult(
            score=max(0.0, score),
            metrics=metrics
        )

    def _score_mechanism_coherence(self, proposal: MechanismProposal) -> DiscoveryRewardResult:
        """Check mechanism component-interaction coherence."""
        score = 1.0
        metrics = {}

        components = set(_safe_lower(c) for c in proposal.components)

        # Check interactions reference defined components
        referenced_components = set()
        for interaction in proposal.interactions:
            from_comp = _safe_lower(interaction.get('from', ''))
            to_comp = _safe_lower(interaction.get('to', ''))
            referenced_components.add(from_comp)
            referenced_components.add(to_comp)

        # All referenced should be in components
        undefined = referenced_components - components
        if undefined:
            score -= 0.1 * min(len(undefined), 3)
            metrics['undefined_components'] = list(undefined)

        # All components should be referenced
        unreferenced = components - referenced_components
        if unreferenced:
            score -= 0.05 * min(len(unreferenced), 3)
            metrics['unreferenced_components'] = list(unreferenced)

        # Check input/output mention components
        input_lower = _safe_lower(proposal.input)
        output_lower = _safe_lower(proposal.output)
        input_grounded = any(c in input_lower for c in components)
        output_grounded = any(c in output_lower for c in components)

        if not input_grounded and not output_grounded:
            score -= 0.1

        metrics['input_grounded'] = input_grounded
        metrics['output_grounded'] = output_grounded

        return DiscoveryRewardResult(
            score=max(0.0, score),
            metrics=metrics
        )

    def _score_experiment_coherence(self, proposal: ExperimentProposal) -> DiscoveryRewardResult:
        """Check experiment-hypothesis alignment."""
        score = 1.0
        metrics = {}

        # Variables should appear in description
        desc_lower = _safe_lower(proposal.description)
        vars_mentioned = sum(
            1 for v in proposal.variables_manipulated + proposal.variables_measured
            if _safe_lower(v) in desc_lower
        )
        total_vars = len(proposal.variables_manipulated) + len(proposal.variables_measured)

        if total_vars > 0:
            mention_rate = vars_mentioned / total_vars
            metrics['variable_mention_rate'] = mention_rate
            if mention_rate < 0.5:
                score -= 0.2

        # Expected results should differ between true/false cases
        true_result = _safe_lower(proposal.expected_results_if_true)
        false_result = _safe_lower(proposal.expected_results_if_false)

        # Jaccard similarity
        true_words = set(true_result.split())
        false_words = set(false_result.split())
        if true_words and false_words:
            similarity = len(true_words & false_words) / len(true_words | false_words)
            metrics['result_similarity'] = similarity
            if similarity > 0.8:
                score -= 0.2  # Results too similar
                metrics['results_too_similar'] = True

        return DiscoveryRewardResult(
            score=max(0.0, score),
            metrics=metrics
        )

    def _score_rival_coherence(self, proposal: RivalHypothesesProposal) -> DiscoveryRewardResult:
        """Check rival hypotheses are genuinely distinct."""
        score = 1.0
        metrics = {}

        if len(proposal.rival_hypotheses) < 2:
            return DiscoveryRewardResult(score=0.3, penalty_reason="Too few rivals")

        # Check pairwise distinctiveness
        statements = [_safe_lower(rh.get('statement', '')) for rh in proposal.rival_hypotheses]
        similarities = []

        for i, s1 in enumerate(statements):
            for s2 in statements[i+1:]:
                words1 = set(s1.split())
                words2 = set(s2.split())
                if words1 and words2:
                    sim = len(words1 & words2) / len(words1 | words2)
                    similarities.append(sim)

        if similarities:
            avg_sim = sum(similarities) / len(similarities)
            metrics['avg_rival_similarity'] = avg_sim
            if avg_sim > 0.6:
                score -= 0.3  # Rivals too similar

        # Check discriminating tests reference rivals
        test_text = _safe_lower(' '.join(_safe_lower(t) for t in proposal.discriminating_tests))
        rivals_mentioned = sum(
            1 for rh in proposal.rival_hypotheses
            if any(word in test_text for word in _safe_lower(rh.get('statement', '')).split()[:5])
        )
        metrics['tests_mention_rivals'] = rivals_mentioned > 0
        if rivals_mentioned == 0:
            score -= 0.15

        return DiscoveryRewardResult(
            score=max(0.0, score),
            metrics=metrics
        )

    def _score_subquestion_coherence(self, proposal: SubQuestionProposal) -> DiscoveryRewardResult:
        """Check sub-questions are genuinely decompositions."""
        score = 1.0
        metrics = {}

        if len(proposal.sub_questions) < 2:
            return DiscoveryRewardResult(score=0.3)

        # Check tractability ordering matches priority
        tractabilities = [sq.get('tractability', 0.5) for sq in proposal.sub_questions]
        priorities = [sq.get('priority', i+1) for i, sq in enumerate(proposal.sub_questions)]

        # Ideally high tractability = high priority (low number)
        # Simple check: highest tractability should be in top half
        max_tract_idx = tractabilities.index(max(tractabilities))
        if max_tract_idx >= len(tractabilities) // 2:
            score -= 0.1
            metrics['tractability_priority_mismatch'] = True

        # Check sub-questions are distinct
        texts = [_safe_lower(sq.get('text', '')) for sq in proposal.sub_questions]
        unique_keywords = set()
        for text in texts:
            words = set(text.split())
            unique_keywords.update(words)

        diversity = len(unique_keywords) / (sum(len(t.split()) for t in texts) + 1)
        metrics['keyword_diversity'] = diversity
        if diversity < 0.3:
            score -= 0.2  # Sub-questions too repetitive

        return DiscoveryRewardResult(
            score=max(0.0, score),
            metrics=metrics
        )


class GroundingReward(DiscoveryRewardComponent):
    """
    Reward for grounding in existing graph evidence.

    Checks:
    - Referenced evidence IDs exist
    - Claims align with known components
    - Doesn't hallucinate non-existent connections
    """

    @property
    def name(self) -> str:
        return "grounding"

    @property
    def weight(self) -> float:
        return 0.25

    def compute(
        self,
        proposal,
        task_type: str,
        context: Optional[DiscoveryContext] = None,
        response_text: str = ""
    ) -> DiscoveryRewardResult:

        if proposal is None:
            return DiscoveryRewardResult(score=0.0)

        if context is None:
            # No graph context, give baseline score
            logging.debug(f"[Grounding] No context for task={task_type}, returning baseline 0.5")
            return DiscoveryRewardResult(score=0.5, metrics={'no_context': True})

        score = 0.5  # Lower baseline to allow more range
        metrics = {}
        adjustments = []

        # Log context state (DEBUG level - aggregated in eval)
        logging.debug(
            f"[Grounding] task={task_type}, context: "
            f"has_contradictions={context.has_contradictions}, "
            f"acknowledges_contradiction={context.acknowledges_contradiction}, "
            f"existing_evidence_count={len(context.existing_evidence_ids)}, "
            f"known_components_count={len(context.known_components)}, "
            f"supporting_evidence={context.supporting_evidence_count}, "
            f"contradicting_evidence={context.contradicting_evidence_count}"
        )

        # Evidence reference validation (for ALL tasks that have grounding_evidence_ids)
        if hasattr(proposal, 'grounding_evidence_ids') and proposal.grounding_evidence_ids:
            claimed_evidence = set(proposal.grounding_evidence_ids)
            existing_evidence = set(context.existing_evidence_ids)

            valid_refs = claimed_evidence & existing_evidence
            hallucinated_refs = claimed_evidence - existing_evidence

            ref_validity = len(valid_refs) / len(claimed_evidence) if claimed_evidence else 0.0
            metrics['evidence_ref_validity'] = ref_validity
            metrics['hallucinated_evidence_count'] = len(hallucinated_refs)

            if hallucinated_refs:
                penalty = 0.1 * min(len(hallucinated_refs), 3)
                score -= penalty
                adjustments.append(f"-{penalty:.2f} (hallucinated evidence)")

            if ref_validity > 0.8:
                score += 0.2
                adjustments.append("+0.20 (good evidence refs)")
            elif ref_validity > 0.5:
                score += 0.1
                adjustments.append("+0.10 (moderate evidence refs)")

        # Check mechanism components known
        if task_type == 'mechanism_proposal' and hasattr(proposal, 'components'):
            known = set(_safe_lower(c) for c in context.known_components)
            proposed = set(_safe_lower(c) for c in proposal.components)

            if proposed and known:
                overlap = len(proposed & known) / len(proposed)
                metrics['component_grounding'] = overlap
                # Some novel components ok, but not all
                if overlap > 0.5:
                    score += 0.15
                    adjustments.append("+0.15 (good component grounding)")
                elif overlap < 0.2:
                    score -= 0.1
                    adjustments.append("-0.10 (poor component grounding)")

        # Check experiment design grounds in known methods
        if task_type == 'experiment_design' and hasattr(proposal, 'uses_method'):
            if proposal.uses_method:
                score += 0.1
                adjustments.append("+0.10 (references method)")
                metrics['references_method'] = True

        # Check sub-questions ground in existing research
        if task_type == 'open_question_elaboration' and hasattr(proposal, 'sub_questions'):
            # Reward for specific, tractable questions
            tractability_sum = sum(
                sq.get('tractability', 0.5) for sq in proposal.sub_questions
            )
            avg_tractability = tractability_sum / len(proposal.sub_questions) if proposal.sub_questions else 0.5
            if avg_tractability > 0.6:
                score += 0.1
                adjustments.append("+0.10 (tractable sub-questions)")
            metrics['avg_tractability'] = avg_tractability

        # Check rival hypotheses ground in evidence
        if task_type == 'rival_hypothesis_generation' and hasattr(proposal, 'rival_hypotheses'):
            # Reward for rivals that reference evidence
            has_evidence_refs = any(
                rh.get('supporting_evidence', []) for rh in proposal.rival_hypotheses
            )
            if has_evidence_refs:
                score += 0.1
                adjustments.append("+0.10 (rivals reference evidence)")
                metrics['rivals_reference_evidence'] = True

        # Bonus for acknowledging contradictions when they exist
        if context.has_contradictions:
            if context.acknowledges_contradiction:
                score += 0.15
                adjustments.append("+0.15 (acknowledges contradiction)")
                metrics['acknowledges_contradiction'] = True
            else:
                score -= 0.1
                adjustments.append("-0.10 (ignores contradiction)")
                metrics['ignores_contradiction'] = True

        # Bonus for strong supporting evidence
        if context.supporting_evidence_count > 3:
            score += 0.1
            adjustments.append("+0.10 (strong support)")
        elif context.supporting_evidence_count > 0:
            score += 0.05
            adjustments.append("+0.05 (some support)")

        # Penalty for ignoring contradicting evidence
        if context.contradicting_evidence_count > 0:
            score -= 0.05 * min(context.contradicting_evidence_count, 2)
            adjustments.append(f"-{0.05 * min(context.contradicting_evidence_count, 2):.2f} (contradicting evidence)")

        # Bonus for addressing high-importance pressure point
        # Handle both numeric and string importance values
        importance_val = context.pressure_point_importance
        if isinstance(importance_val, (int, float)):
            importance = float(importance_val)
        elif isinstance(importance_val, str):
            # Map string severity to numeric
            importance_map = {'critical': 0.9, 'significant': 0.7, 'moderate': 0.5, 'minor': 0.3}
            importance = importance_map.get(importance_val.lower(), 0.5)
        else:
            importance = 0.5
        if importance > 0.8:
            score += 0.1
            adjustments.append("+0.10 (high importance)")

        final_score = max(0.0, min(1.0, score))
        logging.debug(
            f"[Grounding] Final score={final_score:.3f}, adjustments: {adjustments}"
        )

        return DiscoveryRewardResult(
            score=final_score,
            metrics=metrics
        )


class NoveltyConstrainedReward(DiscoveryRewardComponent):
    """
    Reward novelty that adds value to the graph, penalize redundancy.

    GRAPH-CONSTRAINED NOVELTY (not blind low-similarity):

    Positive signals (reward):
    - Connects previously unconnected subgraphs (bridges_subgraphs)
    - Addresses high-importance OpenQuestion (open_question_importance > 0.7)
    - Addresses high-severity Anomaly (anomaly_severity in [critical, significant])
    - Suggests tests that discriminate between competing hypotheses
    - Improves coverage metrics (open_question_coverage, anomaly_coverage)

    Negative signals (penalize):
    - Near-duplicate of existing content (>0.85 embedding similarity)
    - Trivial rephrasing (high word overlap without new content)
    - Violates established constraints without acknowledging it
    - Meaningless weirdness (low similarity but not addressing graph needs)
    """

    EMBEDDING_SIM_THRESHOLD_HIGH = 0.85  # Severe penalty above this
    EMBEDDING_SIM_THRESHOLD_MED = 0.70   # Mild penalty above this
    WORD_SIM_THRESHOLD = 0.60  # For detecting rephrasing

    @property
    def name(self) -> str:
        return "novelty_constrained"

    @property
    def weight(self) -> float:
        return 0.20

    def compute(
        self,
        proposal,
        task_type: str,
        context: Optional[DiscoveryContext] = None,
        response_text: str = ""
    ) -> DiscoveryRewardResult:

        if proposal is None:
            return DiscoveryRewardResult(score=0.0)

        score = 0.4  # Lower baseline - must earn novelty through graph value
        metrics = {}
        penalty_reason = None
        adjustments = []

        if context is None:
            logging.debug(f"[Novelty] No context for task={task_type}, returning baseline 0.4")
            return DiscoveryRewardResult(score=0.4, metrics={'no_context': True})

        # Log context state (DEBUG level - aggregated in eval)
        logging.debug(
            f"[Novelty] task={task_type}, context: "
            f"embedding_similarity={context.embedding_similarity}, "
            f"max_similarity_to_existing={context.max_similarity_to_existing}, "
            f"bridges_subgraphs={context.bridges_subgraphs}, "
            f"addresses_open_question={context.addresses_open_question}, "
            f"open_question_importance={context.open_question_importance}, "
            f"addresses_anomaly={context.addresses_anomaly}, "
            f"anomaly_severity={context.anomaly_severity}, "
            f"has_discriminating_test={context.has_discriminating_test}, "
            f"open_question_coverage={context.open_question_coverage}, "
            f"anomaly_coverage={context.anomaly_coverage}"
        )

        # =====================================================================
        # SIMILARITY CHECKS (penalize redundancy)
        # =====================================================================

        # Use embedding similarity if available, fall back to word-based
        embedding_sim = context.embedding_similarity
        word_sim = context.max_similarity_to_existing

        # Primary check: embedding similarity (semantic duplicates)
        if embedding_sim > 0:
            metrics['embedding_similarity'] = embedding_sim
            if embedding_sim > self.EMBEDDING_SIM_THRESHOLD_HIGH:
                score -= 0.35
                penalty_reason = "Semantic duplicate (embedding similarity > 0.85)"
                adjustments.append(f"-0.35 (semantic duplicate: {embedding_sim:.2f})")
            elif embedding_sim > self.EMBEDDING_SIM_THRESHOLD_MED:
                score -= 0.15
                penalty_reason = "High semantic similarity"
                adjustments.append(f"-0.15 (high embedding sim: {embedding_sim:.2f})")
            else:
                adjustments.append(f"+0.00 (embedding sim ok: {embedding_sim:.2f})")

        # Secondary check: word-based similarity (rephrasing detection)
        metrics['word_similarity'] = word_sim
        if word_sim > self.WORD_SIM_THRESHOLD:
            # Only penalize if not already penalized by embedding sim
            if embedding_sim == 0 or embedding_sim <= self.EMBEDDING_SIM_THRESHOLD_MED:
                score -= 0.1
                adjustments.append(f"-0.10 (rephrasing detected: {word_sim:.2f})")
                if penalty_reason:
                    penalty_reason += "; rephrasing detected"
                else:
                    penalty_reason = "Rephrasing existing content"

        # =====================================================================
        # GRAPH VALUE SIGNALS (reward addressing graph needs)
        # =====================================================================

        # Major bonus: Bridges previously unconnected subgraphs
        if context.bridges_subgraphs:
            score += 0.25
            metrics['bridges_subgraphs'] = True
            adjustments.append("+0.25 (bridges subgraphs - high value)")

        # Major bonus: Addresses high-importance OpenQuestion
        if context.addresses_open_question:
            importance = context.open_question_importance
            if importance > 0.8:
                score += 0.25
                adjustments.append(f"+0.25 (addresses critical OpenQuestion)")
            elif importance > 0.6:
                score += 0.15
                adjustments.append(f"+0.15 (addresses significant OpenQuestion)")
            else:
                score += 0.08
                adjustments.append(f"+0.08 (addresses OpenQuestion)")
            metrics['addresses_open_question'] = True
            metrics['open_question_importance'] = importance

        # Major bonus: Addresses Anomaly
        if context.addresses_anomaly:
            severity = context.anomaly_severity.lower() if context.anomaly_severity else ""
            if severity == 'critical':
                score += 0.25
                adjustments.append("+0.25 (addresses critical Anomaly)")
            elif severity == 'significant':
                score += 0.15
                adjustments.append("+0.15 (addresses significant Anomaly)")
            else:
                score += 0.08
                adjustments.append("+0.08 (addresses Anomaly)")
            metrics['addresses_anomaly'] = True
            metrics['anomaly_severity'] = severity

        # Bonus: Provides discriminating test between competing hypotheses
        if context.has_discriminating_test or (
            task_type in ['hypothesis_proposal', 'experiment_design', 'rival_hypothesis_generation']
            and self._has_discriminating_content(proposal, task_type)
        ):
            score += 0.15
            metrics['has_discriminating_test'] = True
            adjustments.append("+0.15 (discriminating test)")

        # Bonus: Improves coverage metrics (reward exploration)
        # Low coverage = more room to add value
        if context.open_question_coverage < 0.5 and context.addresses_open_question:
            score += 0.1
            adjustments.append("+0.10 (improves low OQ coverage)")
        if context.anomaly_coverage < 0.5 and context.addresses_anomaly:
            score += 0.1
            adjustments.append("+0.10 (improves low anomaly coverage)")

        # =====================================================================
        # CONSTRAINT VIOLATION CHECKS
        # =====================================================================

        # Penalty for contradicting established without acknowledgment
        if context.has_contradictions and not context.acknowledges_contradiction:
            score -= 0.2
            adjustments.append("-0.20 (violates constraints without acknowledgment)")
            if penalty_reason:
                penalty_reason += "; violates constraints"
            else:
                penalty_reason = "Violates established constraints without acknowledgment"

        # Small bonus for acknowledging contradictions
        if context.has_contradictions and context.acknowledges_contradiction:
            score += 0.05
            adjustments.append("+0.05 (acknowledges contradiction)")

        # =====================================================================
        # ANTI-WEIRDNESS CHECK (penalize meaningless novelty)
        # =====================================================================

        # If proposal is novel (low similarity) but doesn't address any graph need,
        # it might be meaningless weirdness - don't reward it as much
        is_novel = (embedding_sim < self.EMBEDDING_SIM_THRESHOLD_MED and
                    word_sim < self.WORD_SIM_THRESHOLD)
        addresses_graph_need = (
            context.bridges_subgraphs or
            context.addresses_open_question or
            context.addresses_anomaly or
            context.has_discriminating_test
        )

        if is_novel and not addresses_graph_need:
            # Novel but not valuable - cap the bonus
            metrics['novel_but_not_valuable'] = True
            adjustments.append("+0.00 (novel but doesn't address graph needs)")
        elif is_novel and addresses_graph_need:
            # Novel AND valuable - additional bonus
            score += 0.1
            metrics['novel_and_valuable'] = True
            adjustments.append("+0.10 (novel AND addresses graph needs)")

        final_score = max(0.0, min(1.0, score))
        logging.debug(
            f"[Novelty] Final score={final_score:.3f}, adjustments: {adjustments}"
        )

        return DiscoveryRewardResult(
            score=final_score,
            metrics=metrics,
            penalty_applied=penalty_reason is not None,
            penalty_reason=penalty_reason
        )

    def _has_discriminating_content(self, proposal, task_type: str) -> bool:
        """Check if proposal has discriminating predictions."""
        if task_type == 'hypothesis_proposal' and hasattr(proposal, 'predicted_observations'):
            # Check predictions are specific
            preds = proposal.predicted_observations
            if len(preds) >= 2:
                # Check for quantitative markers
                return any(
                    re.search(r'\d+|increase|decrease|greater|less|between', _safe_lower(pred))
                    for pred in preds
                )
        elif task_type == 'experiment_design' and hasattr(proposal, 'expected_results_if_true'):
            # Check true/false results are distinct
            true_r = _safe_lower(proposal.expected_results_if_true)
            false_r = _safe_lower(proposal.expected_results_if_false)
            # Simple check: should have low overlap
            true_words = set(true_r.split())
            false_words = set(false_r.split())
            if true_words and false_words:
                overlap = len(true_words & false_words) / len(true_words | false_words)
                return overlap < 0.6
        elif task_type == 'rival_hypothesis_generation' and hasattr(proposal, 'discriminating_tests'):
            return len(proposal.discriminating_tests) >= 1

        return False


class InformativenessReward(DiscoveryRewardComponent):
    """
    Penalize vacuous hedging, reward specific claims.

    Hedging patterns to penalize (when excessive):
    - "might", "could", "possibly", "perhaps" (>5 per 100 words)
    - "further research needed" without specifics
    - "complex/multifaceted" without elaboration

    Positive signals:
    - Specific predictions with conditions
    - Quantitative thresholds
    - Explicit falsification criteria
    """

    HEDGING_PATTERNS = [
        r'\bmight\b', r'\bcould\b', r'\bpossibly\b', r'\bperhaps\b',
        r'\bmay\b', r'\bpotentially\b', r'\bit is possible\b',
        r'\bmay or may not\b',
    ]

    VACUITY_PATTERNS = [
        r'further research.*needed',
        r'complex.*phenomenon',
        r'multifaceted',
        r'many factors',
        r'various.*influences',
        r'it depends',
        r'remains to be seen',
    ]

    SPECIFICITY_PATTERNS = [
        r'\d+%',                    # Percentages
        r'\d+\.\d+',               # Decimals
        r'if.*then',               # Conditional predictions
        r'when.*will',             # Temporal predictions
        r'falsified if',           # Falsification criteria
        r'measur(?:e|able|ed)',    # Measurement language
        r'between \d+ and \d+',    # Ranges
        r'greater than|less than', # Comparisons
        r'within \d+',             # Bounds
    ]

    HEDGE_RATE_THRESHOLD = 5.0  # per 100 words

    @property
    def name(self) -> str:
        return "informativeness"

    @property
    def weight(self) -> float:
        return 0.20

    def compute(
        self,
        proposal,
        task_type: str,
        context: Optional[DiscoveryContext] = None,
        response_text: str = ""
    ) -> DiscoveryRewardResult:

        if proposal is None:
            return DiscoveryRewardResult(score=0.0)

        text = self._get_proposal_text(proposal)
        word_count = len(text.split())

        if word_count < 10:
            return DiscoveryRewardResult(score=0.3, penalty_reason="Too short")

        metrics = {}
        score = 0.7  # Baseline

        # Count hedging
        hedge_count = sum(
            len(re.findall(p, text, re.I))
            for p in self.HEDGING_PATTERNS
        )
        hedge_rate = hedge_count / word_count * 100
        metrics['hedge_count'] = hedge_count
        metrics['hedge_rate'] = hedge_rate

        if hedge_rate > self.HEDGE_RATE_THRESHOLD:
            score -= 0.25
        elif hedge_rate > self.HEDGE_RATE_THRESHOLD / 2:
            score -= 0.1

        # Count vacuity
        vacuity_count = sum(
            len(re.findall(p, text, re.I))
            for p in self.VACUITY_PATTERNS
        )
        metrics['vacuity_count'] = vacuity_count
        score -= 0.1 * min(vacuity_count, 2)

        # Count specificity
        specificity_count = sum(
            len(re.findall(p, text, re.I))
            for p in self.SPECIFICITY_PATTERNS
        )
        metrics['specificity_count'] = specificity_count
        score += 0.08 * min(specificity_count, 4)

        return DiscoveryRewardResult(
            score=max(0.0, min(1.0, score)),
            metrics=metrics
        )

    def _get_proposal_text(self, proposal) -> str:
        """Extract all text content from proposal for analysis."""
        texts = []

        if hasattr(proposal, 'statement'):
            texts.append(proposal.statement)
        if hasattr(proposal, 'description'):
            texts.append(proposal.description)
        if hasattr(proposal, 'testability_reasoning'):
            texts.append(proposal.testability_reasoning)
        if hasattr(proposal, 'novelty_justification'):
            texts.append(proposal.novelty_justification)
        if hasattr(proposal, 'decomposition_rationale'):
            texts.append(proposal.decomposition_rationale)
        if hasattr(proposal, 'comparison_to_original'):
            texts.append(proposal.comparison_to_original)
        if hasattr(proposal, 'predicted_observations'):
            texts.extend(proposal.predicted_observations)
        if hasattr(proposal, 'distinguishing_predictions'):
            texts.extend(proposal.distinguishing_predictions)
        if hasattr(proposal, 'expected_results_if_true'):
            texts.append(proposal.expected_results_if_true)
        if hasattr(proposal, 'expected_results_if_false'):
            texts.append(proposal.expected_results_if_false)

        return ' '.join(t for t in texts if t)


class CalibrationReward(DiscoveryRewardComponent):
    """
    Reward confidence calibration against graph support.

    High confidence should require:
    - Multiple supporting evidence items
    - No contradicting evidence
    - Alignment with established theory

    Low confidence appropriate when:
    - Few evidence links
    - Contradictions exist
    - Novel/speculative content
    """

    @property
    def name(self) -> str:
        return "calibration"

    @property
    def weight(self) -> float:
        return 0.15  # Lower weight, supplementary to grounding

    def compute(
        self,
        proposal,
        task_type: str,
        context: Optional[DiscoveryContext] = None,
        response_text: str = ""
    ) -> DiscoveryRewardResult:

        if proposal is None:
            return DiscoveryRewardResult(score=0.0)

        if context is None:
            return DiscoveryRewardResult(score=0.5)

        expressed_confidence = getattr(proposal, 'confidence', 0.5)
        metrics = {'expressed_confidence': expressed_confidence}

        # Compute max justified confidence from graph
        max_justified = self._compute_max_justified(context)
        metrics['max_justified_confidence'] = max_justified

        # Reward calibration, penalize overconfidence
        if expressed_confidence <= max_justified:
            # Well-calibrated or appropriately uncertain
            if expressed_confidence >= max_justified * 0.6:
                score = 1.0
            else:
                score = 0.85  # Slightly too conservative
        else:
            # Overconfident
            gap = expressed_confidence - max_justified
            metrics['overconfidence_gap'] = gap
            if gap > 0.3:
                score = 0.3
            elif gap > 0.15:
                score = 0.5
            else:
                score = 0.7

        return DiscoveryRewardResult(
            score=score,
            metrics=metrics
        )

    def _compute_max_justified(self, context: DiscoveryContext) -> float:
        """Compute maximum justified confidence from context."""
        base = 0.5

        # Evidence support raises ceiling
        support = context.supporting_evidence_count
        if support >= 5:
            base += 0.25
        elif support >= 3:
            base += 0.15
        elif support >= 1:
            base += 0.05

        # Contradicting evidence lowers ceiling
        contradict = context.contradicting_evidence_count
        if contradict >= 2:
            base -= 0.2
        elif contradict >= 1:
            base -= 0.1

        # Contradictions cap ceiling
        if context.has_contradictions:
            base = min(base, 0.5)

        # High severity anomaly = lower ceiling
        if context.pressure_point_severity == 'critical':
            base = min(base, 0.4)
        elif context.pressure_point_severity == 'significant':
            base = min(base, 0.6)

        # High similarity = lower ceiling (less novel)
        max_sim = float(context.max_similarity_to_existing) if context.max_similarity_to_existing else 0.0
        if max_sim > 0.7:
            base = min(base, 0.7)

        return max(0.2, min(0.9, base))


class RivalDiversityReward(DiscoveryRewardComponent):
    """
    For rival_hypothesis task: reward diverse alternatives.

    Penalize:
    - Trivial negations of original
    - Too similar to existing rivals

    Reward:
    - Novel mechanisms/explanations
    - Different testable predictions
    - Addresses same evidence differently
    """

    @property
    def name(self) -> str:
        return "rival_diversity"

    @property
    def weight(self) -> float:
        return 0.15  # Only for rival_hypothesis task

    def compute(
        self,
        proposal,
        task_type: str,
        context: Optional[DiscoveryContext] = None,
        response_text: str = ""
    ) -> DiscoveryRewardResult:

        if task_type != 'rival_hypothesis_generation':
            return DiscoveryRewardResult(score=0.5)  # N/A

        if not isinstance(proposal, RivalHypothesesProposal):
            return DiscoveryRewardResult(score=0.0)

        if len(proposal.rival_hypotheses) < 2:
            return DiscoveryRewardResult(score=0.3, penalty_reason="Too few rivals")

        metrics = {}
        score = 0.7

        # Check diversity among proposals
        statements = [rh.get('statement', '') for rh in proposal.rival_hypotheses]
        similarities = self._compute_pairwise_similarities(statements)

        if similarities:
            avg_similarity = sum(similarities) / len(similarities)
            metrics['avg_pairwise_similarity'] = avg_similarity

            if avg_similarity > 0.7:
                score -= 0.3
            elif avg_similarity > 0.5:
                score -= 0.15
            else:
                score += 0.1  # Good diversity

        # Check for trivial negations
        negation_count = 0
        for rh in proposal.rival_hypotheses:
            stmt = _safe_lower(rh.get('statement', ''))
            if any(neg in stmt for neg in ['not ', 'opposite', 'contrary', "doesn't", "isn't"]):
                negation_count += 1

        if negation_count > len(proposal.rival_hypotheses) // 2:
            score -= 0.2
            metrics['too_many_negations'] = True

        # Check predictions are distinct
        all_predictions = []
        for rh in proposal.rival_hypotheses:
            all_predictions.extend(rh.get('predictions', []))

        if all_predictions:
            pred_diversity = len(set(all_predictions)) / len(all_predictions)
            metrics['prediction_diversity'] = pred_diversity
            if pred_diversity < 0.5:
                score -= 0.1

        return DiscoveryRewardResult(
            score=max(0.0, min(1.0, score)),
            metrics=metrics
        )

    def _compute_pairwise_similarities(self, statements: List[str]) -> List[float]:
        """Compute Jaccard similarities between statement pairs."""
        similarities = []
        for i, s1 in enumerate(statements):
            words1 = set(_safe_lower(s1).split())
            for s2 in statements[i+1:]:
                words2 = set(_safe_lower(s2).split())
                if words1 and words2:
                    sim = len(words1 & words2) / len(words1 | words2)
                    similarities.append(sim)
        return similarities


# ==============================================================================
# Aggregator
# ==============================================================================

class DiscoveryRewardAggregator:
    """
    Aggregates discovery reward components.

    Default weights:
    - structure: 0.15
    - coherence: 0.20
    - grounding: 0.25
    - novelty: 0.18
    - informativeness: 0.22

    Task-specific novelty weights:
    - rival_hypothesis_generation: 0.25 (high novelty for alternatives)
    - open_question_elaboration: 0.22 (explore new angles)
    - experiment_design: 0.12 (conservative, grounded experiments)
    - hypothesis_proposal: 0.18 (moderate)
    - mechanism_proposal: 0.18 (moderate)

    Task-specific additions:
    - rival_hypothesis: adds rival_diversity (0.15), reduces others
    """

    DEFAULT_COMPONENTS = [
        StructureReward(),
        CoherenceReward(),
        GroundingReward(),
        NoveltyConstrainedReward(),
        InformativenessReward(),
    ]

    def __init__(
        self,
        components: Optional[List[DiscoveryRewardComponent]] = None,
        include_calibration: bool = True,
        include_rival_diversity: bool = True,
        weight_overrides: Optional[Dict[str, float]] = None,
        task_weight_overrides: Optional[Dict[str, Dict[str, float]]] = None,
    ):
        if components is None:
            components = list(self.DEFAULT_COMPONENTS)

        if include_calibration:
            components.append(CalibrationReward())

        if include_rival_diversity:
            components.append(RivalDiversityReward())

        self.components = components
        self.component_map = {c.name: c for c in components}
        self.weight_overrides = weight_overrides or {}
        # Task-specific weight overrides: {task_type: {component_name: weight}}
        self.task_weight_overrides = task_weight_overrides or {}

    def compute(
        self,
        proposal,
        task_type: str,
        context: Optional[DiscoveryContext] = None,
        response_text: str = ""
    ) -> Dict[str, Any]:
        """Compute aggregated reward."""
        component_scores = {}
        component_metrics = {}
        total_weight = 0.0
        total_weighted_score = 0.0

        for component in self.components:
            # Skip rival_diversity for non-rival tasks
            if component.name == 'rival_diversity' and task_type != 'rival_hypothesis_generation':
                continue

            result = component.compute(
                proposal=proposal,
                task_type=task_type,
                context=context,
                response_text=response_text,
            )

            # Check task-specific weight first, then fall back to general weight
            task_weights = self.task_weight_overrides.get(task_type, {})
            if component.name in task_weights:
                weight = task_weights[component.name]
            else:
                weight = self.weight_overrides.get(component.name, component.weight)

            component_scores[component.name] = result.score
            component_metrics[component.name] = result.metrics

            total_weighted_score += weight * result.score
            total_weight += weight

        # Normalize
        if total_weight > 0:
            total_reward = total_weighted_score / total_weight
        else:
            total_reward = 0.0

        return {
            'total_reward': total_reward,
            'component_scores': component_scores,
            'component_metrics': component_metrics,
            'total_weight': total_weight,
        }
