"""
Phase 7: Promotion Gate

The 5th stage of the gating pipeline that makes the final decision:
- auto_promote: Action is automatically promoted (high confidence edges)
- human_review: Action requires human review (nodes, structural changes)
- reject: Action is rejected

Promotion Rules:
- propose_edge: Auto if conf > 0.85 AND validator > 0.80 AND semantic > 0.75
- update_node: Human review if extraction_confidence changes
- add_node: ALWAYS human review
- split_node: ALWAYS human review
- merge_nodes: ALWAYS human review
- retype_node: ALWAYS human review
- deprecate_node: ALWAYS human review

Includes Regret Proxy computation for future cleanup cost estimation.
"""

import logging
from dataclasses import dataclass, field
from typing import Dict, Any, List, Optional, Tuple
from enum import Enum

logger = logging.getLogger(__name__)

# Import action schema
from src.graph_improvement.action_schema import (
    ActionType,
    BaseGraphAction,
    ProposeEdgeAction,
    AddNodeAction,
    UpdateNodeAction,
)


# ==============================================================================
# Promotion Decisions
# ==============================================================================

class PromotionDecision(str, Enum):
    """Promotion gate decision."""
    AUTO_PROMOTE = "auto_promote"  # Directly promote to probationary/main
    HUMAN_REVIEW = "human_review"  # Queue for human review
    REJECT = "reject"  # Reject the action


@dataclass
class PromotionResult:
    """Result of promotion gate evaluation."""
    decision: PromotionDecision
    layer: str  # "probationary" or "main" if promoted
    confidence: float  # Gate confidence in decision
    reasons: List[str] = field(default_factory=list)
    regret_score: float = 0.0  # Estimated future cleanup cost
    review_priority: float = 0.0  # Priority if human_review


@dataclass
class PromotionThresholds:
    """Thresholds for auto-promotion decisions."""
    # ProposeEdge thresholds
    edge_confidence: float = 0.85
    edge_validation_score: float = 0.80
    edge_semantic_score: float = 0.75

    # UpdateNode thresholds
    update_confidence_change_threshold: float = 0.1  # Changes above this need review

    # Regret thresholds
    max_regret_for_auto: float = 0.15  # Reject if regret > this

    # Critic threshold
    min_critic_score: float = 0.6


DEFAULT_THRESHOLDS = PromotionThresholds()


# ==============================================================================
# Regret Proxy (KEY INNOVATION)
# ==============================================================================

class RegretProxy:
    """
    Approximate expected future cleanup cost.

    Pushes agent away from "clever but messy" edits toward
    boring but durable knowledge.

    Components:
    - Node degree explosion risk (0-0.3)
    - Ontology boundary strain (0-0.3)
    - Duplication probability (0-0.2)
    - Validator disagreement variance (0-0.2)
    """

    def __init__(
        self,
        neo4j_driver=None,
        degree_threshold: int = 10,
        distance_threshold: float = 0.4,
        similarity_threshold: float = 0.7,
        variance_threshold: float = 0.1,
    ):
        """Initialize regret proxy.

        Args:
            neo4j_driver: Neo4j driver for graph queries
            degree_threshold: Degree above which regret increases
            distance_threshold: Distance from centroid above which regret increases
            similarity_threshold: Similarity above which duplication risk increases
            variance_threshold: Validator variance above which regret increases
        """
        self.driver = neo4j_driver
        self.degree_threshold = degree_threshold
        self.distance_threshold = distance_threshold
        self.similarity_threshold = similarity_threshold
        self.variance_threshold = variance_threshold

    def compute(
        self,
        action: BaseGraphAction,
        context: Optional[Dict[str, Any]] = None,
    ) -> Tuple[float, Dict[str, float]]:
        """Compute regret score for an action.

        Args:
            action: The graph action to evaluate
            context: Additional context (validator_scores, embedding, etc.)

        Returns:
            Tuple of (total_regret, component_scores)
        """
        context = context or {}
        components = {}
        total_regret = 0.0

        # Node degree explosion risk (0-0.3)
        degree_risk = self._compute_degree_risk(action, context)
        components['degree_risk'] = degree_risk
        total_regret += degree_risk

        # Ontology boundary strain (0-0.3)
        boundary_strain = self._compute_boundary_strain(action, context)
        components['boundary_strain'] = boundary_strain
        total_regret += boundary_strain

        # Duplication probability (0-0.2)
        duplication_risk = self._compute_duplication_risk(action, context)
        components['duplication_risk'] = duplication_risk
        total_regret += duplication_risk

        # Validator disagreement variance (0-0.2)
        validator_variance = self._compute_validator_variance(context)
        components['validator_variance'] = validator_variance
        total_regret += validator_variance

        return min(1.0, total_regret), components

    def _compute_degree_risk(
        self,
        action: BaseGraphAction,
        context: Dict[str, Any],
    ) -> float:
        """Compute risk of node degree explosion."""
        if action.action_type == ActionType.ADD_NODE.value:
            add_action = action  # type: AddNodeAction
            expected_degree = len(add_action.proposed_edges)

            if expected_degree > self.degree_threshold:
                risk = 0.3 * min(1.0, (expected_degree - self.degree_threshold) / 20)
                return risk

        elif action.action_type == ActionType.PROPOSE_EDGE.value:
            # Check if either node has high degree
            source_degree = context.get('source_degree', 0)
            target_degree = context.get('target_degree', 0)
            max_degree = max(source_degree, target_degree)

            if max_degree > self.degree_threshold * 3:  # Higher threshold for edges
                risk = 0.2 * min(1.0, (max_degree - self.degree_threshold * 3) / 50)
                return risk

        return 0.0

    def _compute_boundary_strain(
        self,
        action: BaseGraphAction,
        context: Dict[str, Any],
    ) -> float:
        """Compute distance from type centroid in embedding space."""
        embedding = context.get('embedding')
        type_centroid = context.get('type_centroid')

        if embedding is None or type_centroid is None:
            return 0.0

        distance = self._cosine_distance(embedding, type_centroid)

        if distance > self.distance_threshold:
            strain = 0.3 * min(1.0, (distance - self.distance_threshold) / 0.3)
            return strain

        return 0.0

    def _compute_duplication_risk(
        self,
        action: BaseGraphAction,
        context: Dict[str, Any],
    ) -> float:
        """Compute probability of duplicate based on similarity."""
        max_similarity = context.get('max_similarity_to_existing', 0.0)

        if max_similarity > self.similarity_threshold:
            risk = 0.2 * (max_similarity - self.similarity_threshold) / 0.3
            return min(0.2, risk)

        return 0.0

    def _compute_validator_variance(
        self,
        context: Dict[str, Any],
    ) -> float:
        """Compute variance in validator scores."""
        validator_scores = context.get('validator_scores', [])

        if len(validator_scores) < 2:
            return 0.0

        mean = sum(validator_scores) / len(validator_scores)
        variance = sum((s - mean) ** 2 for s in validator_scores) / len(validator_scores)

        if variance > self.variance_threshold:
            risk = 0.2 * min(1.0, variance / 0.2)
            return risk

        return 0.0

    def _cosine_distance(self, a: List[float], b: List[float]) -> float:
        """Compute cosine distance (1 - similarity)."""
        if len(a) != len(b):
            return 1.0

        dot_product = sum(x * y for x, y in zip(a, b))
        norm_a = sum(x * x for x in a) ** 0.5
        norm_b = sum(x * x for x in b) ** 0.5

        if norm_a == 0 or norm_b == 0:
            return 1.0

        similarity = dot_product / (norm_a * norm_b)
        return 1.0 - similarity


# ==============================================================================
# Promotion Gate
# ==============================================================================

class PromotionGate:
    """
    Final gating stage that makes promotion decisions.

    Combines validation scores, semantic scores, regret proxy,
    and action-type-specific rules to decide:
    - auto_promote: High-confidence edges go to probationary
    - human_review: Nodes and structural changes need review
    - reject: Low scores or high regret
    """

    def __init__(
        self,
        neo4j_driver=None,
        thresholds: PromotionThresholds = None,
    ):
        """Initialize promotion gate.

        Args:
            neo4j_driver: Neo4j driver for graph queries
            thresholds: Promotion thresholds configuration
        """
        self.driver = neo4j_driver
        self.thresholds = thresholds or DEFAULT_THRESHOLDS
        self.regret_proxy = RegretProxy(neo4j_driver)

    def evaluate(
        self,
        action: BaseGraphAction,
        validation_score: float,
        semantic_score: float,
        critic_score: float,
        context: Optional[Dict[str, Any]] = None,
    ) -> PromotionResult:
        """Evaluate an action for promotion.

        Args:
            action: The action to evaluate
            validation_score: Score from validation pipeline
            semantic_score: Score from semantic plausibility check
            critic_score: Score from frozen critic
            context: Additional context for regret computation

        Returns:
            PromotionResult with decision and reasons
        """
        context = context or {}

        # Compute regret
        regret_score, regret_components = self.regret_proxy.compute(action, context)

        # Store validator scores for variance computation
        context['validator_scores'] = [validation_score, semantic_score, critic_score]

        # Route to action-specific evaluation
        if action.action_type == ActionType.PROPOSE_EDGE.value:
            return self._evaluate_edge(
                action, validation_score, semantic_score, critic_score,
                regret_score, regret_components, context
            )

        elif action.action_type == ActionType.UPDATE_NODE.value:
            return self._evaluate_update(
                action, validation_score, semantic_score, critic_score,
                regret_score, context
            )

        elif action.action_type in {
            ActionType.ADD_NODE.value, ActionType.SPLIT_NODE.value,
            ActionType.MERGE_NODES.value, ActionType.RETYPE_NODE.value,
            ActionType.DEPRECATE_NODE.value
        }:
            # These always require human review
            return self._evaluate_structural(
                action, validation_score, semantic_score, critic_score,
                regret_score, context
            )

        else:
            return PromotionResult(
                decision=PromotionDecision.REJECT,
                layer="speculative",
                confidence=0.0,
                reasons=[f"Unknown action type: {action.action_type}"],
                regret_score=regret_score,
            )

    def _evaluate_edge(
        self,
        action: ProposeEdgeAction,
        validation_score: float,
        semantic_score: float,
        critic_score: float,
        regret_score: float,
        regret_components: Dict[str, float],
        context: Dict[str, Any],
    ) -> PromotionResult:
        """Evaluate ProposeEdge for auto-promotion."""
        reasons = []

        # Check for rejection conditions first
        if validation_score < 0.5:
            return PromotionResult(
                decision=PromotionDecision.REJECT,
                layer="speculative",
                confidence=validation_score,
                reasons=["Validation score too low"],
                regret_score=regret_score,
            )

        if regret_score > self.thresholds.max_regret_for_auto:
            reasons.append(f"High regret score: {regret_score:.2f}")
            # Don't reject, but require review
            return PromotionResult(
                decision=PromotionDecision.HUMAN_REVIEW,
                layer="probationary",
                confidence=0.5,
                reasons=reasons + [f"Regret components: {regret_components}"],
                regret_score=regret_score,
                review_priority=regret_score * 0.5,
            )

        # Check for auto-promotion conditions
        confidence = action.confidence if hasattr(action, 'confidence') else 0.5

        meets_thresholds = (
            confidence >= self.thresholds.edge_confidence and
            validation_score >= self.thresholds.edge_validation_score and
            semantic_score >= self.thresholds.edge_semantic_score and
            critic_score >= self.thresholds.min_critic_score
        )

        if meets_thresholds:
            reasons.append("Meets all auto-promotion thresholds")
            return PromotionResult(
                decision=PromotionDecision.AUTO_PROMOTE,
                layer="probationary",
                confidence=min(confidence, validation_score, semantic_score),
                reasons=reasons,
                regret_score=regret_score,
            )

        # Otherwise, human review
        if confidence < self.thresholds.edge_confidence:
            reasons.append(f"Confidence ({confidence:.2f}) below threshold ({self.thresholds.edge_confidence})")
        if validation_score < self.thresholds.edge_validation_score:
            reasons.append(f"Validation ({validation_score:.2f}) below threshold")
        if semantic_score < self.thresholds.edge_semantic_score:
            reasons.append(f"Semantic ({semantic_score:.2f}) below threshold")
        if critic_score < self.thresholds.min_critic_score:
            reasons.append(f"Critic ({critic_score:.2f}) below threshold")

        # Compute review priority based on how close to thresholds
        priority = (confidence + validation_score + semantic_score + critic_score) / 4.0

        return PromotionResult(
            decision=PromotionDecision.HUMAN_REVIEW,
            layer="probationary",
            confidence=priority,
            reasons=reasons,
            regret_score=regret_score,
            review_priority=priority,
        )

    def _evaluate_update(
        self,
        action: UpdateNodeAction,
        validation_score: float,
        semantic_score: float,
        critic_score: float,
        regret_score: float,
        context: Dict[str, Any],
    ) -> PromotionResult:
        """Evaluate UpdateNode action."""
        reasons = []

        # Check for rejection
        if validation_score < 0.5:
            return PromotionResult(
                decision=PromotionDecision.REJECT,
                layer="speculative",
                confidence=validation_score,
                reasons=["Validation score too low"],
                regret_score=regret_score,
            )

        # Check if confidence is changing significantly
        confidence_change = action.confidence_change
        if confidence_change is not None:
            # Convert to float if string
            if isinstance(confidence_change, str):
                try:
                    confidence_change = float(confidence_change)
                except (ValueError, TypeError):
                    confidence_change = 0.0
            if abs(confidence_change) > self.thresholds.update_confidence_change_threshold:
                reasons.append(
                    f"Significant confidence change ({confidence_change:.2f}) requires review"
                )
                return PromotionResult(
                    decision=PromotionDecision.HUMAN_REVIEW,
                    layer="probationary",
                    confidence=validation_score,
                    reasons=reasons,
                    regret_score=regret_score,
                    review_priority=abs(confidence_change),
                )

        # Minor updates can be auto-promoted if scores are high
        avg_score = (validation_score + semantic_score + critic_score) / 3.0
        if avg_score >= 0.8 and regret_score < self.thresholds.max_regret_for_auto:
            reasons.append("Minor update with high scores - auto-promoting")
            return PromotionResult(
                decision=PromotionDecision.AUTO_PROMOTE,
                layer="probationary",
                confidence=avg_score,
                reasons=reasons,
                regret_score=regret_score,
            )

        # Otherwise human review
        reasons.append("Update action requires human review")
        return PromotionResult(
            decision=PromotionDecision.HUMAN_REVIEW,
            layer="probationary",
            confidence=avg_score,
            reasons=reasons,
            regret_score=regret_score,
            review_priority=avg_score * 0.8,
        )

    def _evaluate_structural(
        self,
        action: BaseGraphAction,
        validation_score: float,
        semantic_score: float,
        critic_score: float,
        regret_score: float,
        context: Dict[str, Any],
    ) -> PromotionResult:
        """Evaluate structural actions (add_node, split, merge, retype, deprecate).

        These ALWAYS require human review.
        """
        reasons = [f"{action.action_type} always requires human review"]

        # Check for rejection
        if validation_score < 0.4:
            return PromotionResult(
                decision=PromotionDecision.REJECT,
                layer="speculative",
                confidence=validation_score,
                reasons=["Validation score too low for structural action"],
                regret_score=regret_score,
            )

        avg_score = (validation_score + semantic_score + critic_score) / 3.0

        # Compute review priority based on impact
        priority = avg_score

        # Structural actions that affect more nodes get higher priority
        if action.action_type == ActionType.ADD_NODE.value:
            add_action = action  # type: AddNodeAction
            priority *= 1.0 + 0.1 * len(add_action.proposed_edges)

        elif action.action_type == ActionType.MERGE_NODES.value:
            # More nodes = more impactful = higher priority
            from src.graph_improvement.action_schema import MergeNodesAction
            merge_action = action  # type: MergeNodesAction
            priority *= 1.0 + 0.1 * len(merge_action.node_ids)

        elif action.action_type in {ActionType.SPLIT_NODE.value, ActionType.RETYPE_NODE.value}:
            priority *= 1.1  # Structural changes are impactful

        return PromotionResult(
            decision=PromotionDecision.HUMAN_REVIEW,
            layer="probationary",
            confidence=avg_score,
            reasons=reasons,
            regret_score=regret_score,
            review_priority=priority,
        )


# ==============================================================================
# Convenience Functions
# ==============================================================================

def evaluate_for_promotion(
    action: BaseGraphAction,
    scores: Dict[str, float],
    context: Optional[Dict[str, Any]] = None,
    thresholds: Optional[PromotionThresholds] = None,
) -> PromotionResult:
    """Convenience function to evaluate an action for promotion.

    Args:
        action: The action to evaluate
        scores: Dict with 'validation', 'semantic', 'critic' scores
        context: Additional context for regret computation
        thresholds: Optional custom thresholds

    Returns:
        PromotionResult with decision
    """
    gate = PromotionGate(thresholds=thresholds)

    return gate.evaluate(
        action=action,
        validation_score=scores.get('validation', 0.5),
        semantic_score=scores.get('semantic', 0.5),
        critic_score=scores.get('critic', 0.5),
        context=context,
    )
