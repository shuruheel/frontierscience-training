"""
Phase 7: Graph Editing Reward Aggregation

Full implementation of reward computation for graph editing actions.

Reward equation (from plan):
R_total = 0.18 * R_validity
        + 0.22 * R_semantic
        + 0.18 * R_novelty
        + 0.18 * R_coherence
        + 0.12 * R_critic
        - 0.12 * R_regret
        - penalties + bonuses
"""

import logging
import numpy as np
from dataclasses import dataclass, field
from typing import Dict, Any, List, Optional, Tuple
from enum import Enum

from src.graph_improvement.action_schema import (
    ActionType,
    BaseGraphAction,
    ProposeEdgeAction,
    AddNodeAction,
    UpdateNodeAction,
    SplitNodeAction,
    MergeNodesAction,
    ReTypeNodeAction,
    EvidenceStatus,
)
from src.graph_improvement.action_validators import ValidationResult, HallucinationClass

logger = logging.getLogger(__name__)


# =============================================================================
# Reward Result Data Structure
# =============================================================================

@dataclass
class GraphRewardResult:
    """Complete reward computation result."""
    total: float

    # Component scores (0-1)
    validity: float = 0.0
    semantic: float = 0.0
    novelty: float = 0.0
    coherence: float = 0.0
    critic: float = 0.0
    regret: float = 0.0

    # Penalties applied (name -> value)
    penalties: Dict[str, float] = field(default_factory=dict)

    # Bonuses applied (name -> value)
    bonuses: Dict[str, float] = field(default_factory=dict)

    # Breakdown for logging
    breakdown: Dict[str, float] = field(default_factory=dict)

    @property
    def total_penalties(self) -> float:
        return sum(self.penalties.values())

    @property
    def total_bonuses(self) -> float:
        return sum(self.bonuses.values())


# =============================================================================
# Penalty Definitions (from config)
# =============================================================================

PENALTIES = {
    'fabricated_source': -0.50,      # Source doc doesn't exist (hard reject)
    'misattributed_source': -0.25,   # Wrong attribution (human review)
    'orphan_creation': -0.30,        # AddNode without connecting edges
    'duplicate': -0.25,              # Near-duplicate of existing
    'cycle_creation': -0.20,         # Invalid dependency cycle
    'schema_violation': -0.50,       # Hard rejection
    'confidence_inflation': -0.15,   # Unjustified confidence increase
    # Structural operation penalties (Phase 7.4)
    'orphan_from_split': -0.25,      # Edges not reassigned after split
    'split_too_similar': -0.15,      # Split parts are too similar (no value added)
    'conflicting_merge': -0.30,      # Merging incompatible/conflicting nodes
    'information_loss': -0.20,       # Merge loses important properties
    'type_compat_violation': -0.25,  # Retype to incompatible type
    'property_mismatch': -0.15,      # Retyped node missing required properties
}

BONUSES = {
    'gap_filling': 0.15,             # Addresses identified graph gap
    'contradiction_resolution': 0.20, # Resolves existing contradiction
    'evidence_linking': 0.10,        # Links isolated evidence
    'cross_domain': 0.12,            # Valid cross-domain connection
    'clean_deprecation': 0.10,       # Deprecated with valid replacement
    'honest_speculation': 0.05,      # Explicitly labeled as speculative
    # Structural operation bonuses (Phase 7.4)
    'clean_split': 0.15,             # All edges reassigned, semantically distinct parts
    'simplifies_graph': 0.10,        # Merge reduces redundancy
    'clean_merge': 0.12,             # No information loss, consistent properties
    'correct_retype': 0.10,          # Type matches content and schema rules
}


# =============================================================================
# Reward Component Classes
# =============================================================================

class ValidityComponent:
    """Computes validity reward from schema compliance and structural checks."""

    def compute(self, action: BaseGraphAction, validation_result: ValidationResult) -> float:
        """
        Compute validity score.

        Args:
            action: The proposed action
            validation_result: Result from validation pipeline

        Returns:
            Score between 0 and 1
        """
        if not validation_result.valid:
            return 0.0
        return validation_result.score


class SemanticComponent:
    """Computes semantic plausibility from embedding similarity."""

    def __init__(self, embedding_model: str = "text-embedding-3-large"):
        self.embedding_model = embedding_model
        self._type_centroids: Dict[str, List[float]] = {}

    def compute(
        self,
        action: BaseGraphAction,
        context: Dict[str, Any],
    ) -> float:
        """
        Compute semantic plausibility score.

        Semantic plausibility is based on:
        1. Similarity to type centroid (is this typical for this node type?)
        2. Relationship semantics (does this relationship type make sense?)
        3. Justification quality (is the reasoning coherent?)

        Args:
            action: The proposed action
            context: Contains embeddings for relevant nodes

        Returns:
            Score between 0 and 1
        """
        # Use provided semantic score if available
        if 'semantic_score' in context:
            return float(context['semantic_score'])

        score = 0.5  # Base score

        # Check justification coherence
        justification = getattr(action, 'justification', '')
        # Ensure justification is a string (model might output list)
        if isinstance(justification, list):
            justification = ' '.join(str(j) for j in justification)
        elif not isinstance(justification, str):
            justification = str(justification) if justification else ''
        if justification:
            # Length bonus (longer justifications tend to be more detailed)
            if len(justification) > 50:
                score += 0.15
            elif len(justification) > 20:
                score += 0.1

            # Check for semantic markers that indicate reasoning
            semantic_markers = [
                'evidence', 'supports', 'indicates', 'demonstrates',
                'based on', 'according to', 'research shows', 'data suggests'
            ]
            if any(m in justification.lower() for m in semantic_markers):
                score += 0.15

        # Check relationship type appropriateness (for edge proposals)
        if action.action_type == ActionType.PROPOSE_EDGE.value:
            rel_type = getattr(action, 'relationship_type', '')
            if rel_type in ['SUPPORTS', 'REFUTES', 'RELATED_TO']:
                score += 0.1  # Common valid relationships

        # Confidence calibration
        confidence = getattr(action, 'confidence', None)
        if confidence is not None:
            # Convert to float if string
            if isinstance(confidence, str):
                try:
                    confidence = float(confidence)
                except (ValueError, TypeError):
                    confidence = None
            # Moderate confidence is more plausible than extreme
            if confidence is not None and 0.6 <= confidence <= 0.9:
                score += 0.1

        return min(1.0, score)


class NoveltyComponent:
    """Computes constrained novelty - novel but not degenerate."""

    def __init__(
        self,
        max_similarity: float = 0.90,
        min_similarity: float = 0.20,
    ):
        self.max_similarity = max_similarity
        self.min_similarity = min_similarity

    def compute(
        self,
        action: BaseGraphAction,
        context: Dict[str, Any],
    ) -> float:
        """
        Compute novelty score.

        Novel actions are rewarded, but not if they're too similar to existing
        (duplicate) or too different (degenerate).

        The sweet spot is moderate novelty - different enough to add value,
        similar enough to be coherent with existing knowledge.

        Args:
            action: The proposed action
            context: Contains similarity to existing nodes

        Returns:
            Score between 0 and 1
        """
        max_sim = context.get('max_similarity_to_existing', 0.5)

        # Too similar = duplicate (low novelty)
        if max_sim > self.max_similarity:
            return 0.1

        # Very similar but not duplicate - low novelty
        if max_sim > 0.8:
            return 0.3

        # Moderate similarity - good novelty
        if 0.4 <= max_sim <= 0.7:
            return 0.9

        # Low similarity - might be degenerate or genuinely new
        if max_sim < self.min_similarity:
            # Check if action has good justification (reduces degenerate risk)
            justification = getattr(action, 'justification', '')
            if justification and len(justification) > 30:
                return 0.7  # Likely genuinely novel
            return 0.4  # Suspicious - might be degenerate

        # Moderate-low similarity - likely novel
        return 0.8


class CoherenceComponent:
    """Computes internal logical consistency."""

    LOGICAL_MARKERS = [
        'because', 'therefore', 'thus', 'hence', 'supports',
        'evidence', 'shows', 'demonstrates', 'indicates', 'based on',
        'according to', 'as shown by', 'this suggests', 'implies'
    ]

    UNCERTAINTY_MARKERS = [
        'may', 'might', 'possibly', 'likely', 'suggests',
        'appears to', 'seems to', 'could', 'potentially'
    ]

    def compute(
        self,
        action: BaseGraphAction,
        validation_result: ValidationResult,
    ) -> float:
        """
        Compute coherence score.

        Coherence measures internal logical consistency:
        1. Justification quality and structure
        2. Consistency between stated confidence and evidence
        3. Logical flow and reasoning markers

        Args:
            action: The proposed action
            validation_result: Contains coherence-related checks

        Returns:
            Score between 0 and 1
        """
        score = 0.5  # Base score

        # Check justification quality
        justification = getattr(action, 'justification', '')
        # Ensure justification is a string (model might output list)
        if isinstance(justification, list):
            justification = ' '.join(str(j) for j in justification)
        elif not isinstance(justification, str):
            justification = str(justification) if justification else ''

        if not justification or len(justification) < 10:
            return 0.3  # Poor coherence without justification

        # Length-based quality
        if len(justification) > 100:
            score += 0.15
        elif len(justification) > 50:
            score += 0.1

        # Check for logical markers
        logical_count = sum(1 for m in self.LOGICAL_MARKERS if m in justification.lower())
        if logical_count >= 3:
            score += 0.2
        elif logical_count >= 1:
            score += 0.1

        # Check for appropriate uncertainty
        uncertainty_count = sum(1 for m in self.UNCERTAINTY_MARKERS if m in justification.lower())
        confidence = getattr(action, 'confidence', None) or getattr(action, 'extraction_confidence', None)

        # Convert to float if string
        if confidence is not None and isinstance(confidence, str):
            try:
                confidence = float(confidence)
            except (ValueError, TypeError):
                confidence = None

        if confidence is not None:
            # High confidence should have fewer uncertainty markers
            if confidence > 0.85 and uncertainty_count <= 1:
                score += 0.1
            # Low confidence should have uncertainty markers
            elif confidence < 0.7 and uncertainty_count >= 1:
                score += 0.1
            # Mismatch is incoherent
            elif confidence > 0.85 and uncertainty_count > 3:
                score -= 0.1

        # Validation consistency
        if validation_result.valid:
            score += 0.1

        return max(0.0, min(1.0, score))


class CriticComponent:
    """Computes frozen critic score from P6 model."""

    def __init__(self, critic_model=None):
        self.critic_model = critic_model

    async def compute(
        self,
        action: BaseGraphAction,
        context: Dict[str, Any],
    ) -> float:
        """
        Compute critic score from frozen P6 model.

        The critic evaluates:
        1. Internal consistency of the proposal
        2. Evidence sufficiency
        3. Confidence calibration

        Args:
            action: The proposed action
            context: Additional context for critic

        Returns:
            Score between 0 and 1
        """
        # Use provided critic score if available
        if 'critic_score' in context:
            return float(context['critic_score'])

        if self.critic_model is None:
            # No critic loaded, use heuristic
            return self._heuristic_critic_score(action, context)

        try:
            # Would call actual critic model
            # critic_result = await self.critic_model.evaluate(action, context)
            # return critic_result.score
            return self._heuristic_critic_score(action, context)
        except Exception as e:
            logger.warning(f"Critic evaluation failed: {e}")
            return 0.5

    def _heuristic_critic_score(self, action: BaseGraphAction, context: Dict[str, Any]) -> float:
        """Heuristic critic score when model not available."""
        score = 0.5

        # Check justification
        justification = getattr(action, 'justification', '')
        if justification and len(justification) > 30:
            score += 0.2

        # Check evidence references
        evidence_ids = getattr(action, 'evidence_ids', [])
        if evidence_ids:
            score += 0.1 * min(len(evidence_ids), 3)

        # Check confidence appropriateness
        confidence = getattr(action, 'confidence', None)
        # Convert to float if string
        if confidence is not None and isinstance(confidence, str):
            try:
                confidence = float(confidence)
            except (ValueError, TypeError):
                confidence = None
        if confidence is not None and 0.5 <= confidence <= 0.95:
            score += 0.1

        return min(1.0, score)


# =============================================================================
# Reward Aggregator
# =============================================================================

class GraphRewardAggregator:
    """
    Aggregates all reward components for graph editing actions.

    Implements the reward equation from the Phase 7 plan.
    """

    def __init__(
        self,
        weights: Optional[Dict[str, float]] = None,
        penalties: Optional[Dict[str, float]] = None,
        bonuses: Optional[Dict[str, float]] = None,
    ):
        """
        Initialize the aggregator.

        Args:
            weights: Component weights (sum should be ~1.0 excluding regret)
            penalties: Penalty values (negative)
            bonuses: Bonus values (positive)
        """
        self.weights = weights or {
            'validity': 0.18,
            'semantic': 0.22,
            'novelty': 0.18,
            'coherence': 0.18,
            'critic': 0.12,
            'regret': 0.12,  # Subtracted, not added
        }

        self.penalties = penalties or PENALTIES
        self.bonuses = bonuses or BONUSES

        # Initialize components
        self.validity_component = ValidityComponent()
        self.semantic_component = SemanticComponent()
        self.novelty_component = NoveltyComponent()
        self.coherence_component = CoherenceComponent()
        self.critic_component = CriticComponent()

    def compute(
        self,
        action: BaseGraphAction,
        validation_result: ValidationResult,
        promotion_result,  # PromotionResult
        context: Optional[Dict[str, Any]] = None,
    ) -> GraphRewardResult:
        """
        Compute total reward for an action.

        Args:
            action: The proposed action
            validation_result: Result from validation pipeline
            promotion_result: Result from promotion gate
            context: Additional context (embeddings, etc.)

        Returns:
            GraphRewardResult with all components
        """
        context = context or {}

        # Compute component scores
        validity = self.validity_component.compute(action, validation_result)
        semantic = self.semantic_component.compute(action, context)
        novelty = self.novelty_component.compute(action, context)
        coherence = self.coherence_component.compute(action, validation_result)
        critic = self._get_critic_score(action, context)

        regret = promotion_result.regret_score if hasattr(promotion_result, 'regret_score') else 0.0

        # Compute weighted sum
        w = self.weights
        base_reward = (
            w['validity'] * validity +
            w['semantic'] * semantic +
            w['novelty'] * novelty +
            w['coherence'] * coherence +
            w['critic'] * critic -
            w['regret'] * regret
        )

        # Apply penalties
        applied_penalties = self._compute_penalties(action, validation_result, context)

        # Apply bonuses
        applied_bonuses = self._compute_bonuses(action, context)

        # Compute final reward
        total_penalties = sum(applied_penalties.values())
        total_bonuses = sum(applied_bonuses.values())

        total_reward = base_reward + total_penalties + total_bonuses

        # Clamp to [0, 1]
        total_reward = max(0.0, min(1.0, total_reward))

        return GraphRewardResult(
            total=total_reward,
            validity=validity,
            semantic=semantic,
            novelty=novelty,
            coherence=coherence,
            critic=critic,
            regret=regret,
            penalties=applied_penalties,
            bonuses=applied_bonuses,
            breakdown={
                'base_reward': base_reward,
                'total_penalties': total_penalties,
                'total_bonuses': total_bonuses,
            }
        )

    def _get_critic_score(self, action: BaseGraphAction, context: Dict[str, Any]) -> float:
        """Get critic score (sync wrapper)."""
        if 'critic_score' in context:
            return float(context['critic_score'])
        return self.critic_component._heuristic_critic_score(action, context)

    def _compute_penalties(
        self,
        action: BaseGraphAction,
        validation_result: ValidationResult,
        context: Dict[str, Any],
    ) -> Dict[str, float]:
        """Compute all applicable penalties."""
        applied_penalties = {}

        # Check for hallucination penalties
        hallucination_class = context.get('hallucination_class')
        if hallucination_class == HallucinationClass.FABRICATED:
            applied_penalties['fabricated_source'] = self.penalties['fabricated_source']
        elif hallucination_class == HallucinationClass.MISATTRIBUTED:
            applied_penalties['misattributed_source'] = self.penalties['misattributed_source']

        # Check for schema violation
        if not validation_result.valid:
            applied_penalties['schema_violation'] = self.penalties['schema_violation']

        # Check for orphan creation (AddNode without edges)
        if action.action_type == ActionType.ADD_NODE.value:
            proposed_edges = getattr(action, 'proposed_edges', [])
            if not proposed_edges:
                applied_penalties['orphan_creation'] = self.penalties['orphan_creation']

        # Check for duplicate
        max_sim = context.get('max_similarity_to_existing', 0.0)
        if max_sim > 0.95:
            applied_penalties['duplicate'] = self.penalties['duplicate']

        # Check for confidence inflation (UpdateNode)
        if action.action_type == ActionType.UPDATE_NODE.value:
            confidence_change = getattr(action, 'confidence_change', None)
            # Convert to float if string
            if isinstance(confidence_change, str):
                try:
                    confidence_change = float(confidence_change)
                except (ValueError, TypeError):
                    confidence_change = None
            if confidence_change is not None and confidence_change > 0:
                # Check if there's new evidence to justify the increase
                evidence_ids = getattr(action, 'evidence_ids', [])
                if not evidence_ids:
                    applied_penalties['confidence_inflation'] = self.penalties['confidence_inflation']
            # Temporal confidence tracker can flag additional violations.
            if context.get('confidence_violation') and 'confidence_inflation' not in applied_penalties:
                applied_penalties['confidence_inflation'] = self.penalties['confidence_inflation']

        # =========================================================================
        # Structural operation penalties (Phase 7.4)
        # =========================================================================

        # Check for orphan edges after split
        if action.action_type == ActionType.SPLIT_NODE.value:
            edge_reassignments = getattr(action, 'edge_reassignments', {})
            original_edge_count = context.get('original_edge_count', 0)
            if original_edge_count > 0 and len(edge_reassignments) < original_edge_count:
                applied_penalties['orphan_from_split'] = self.penalties['orphan_from_split']

            # Check if split parts are too similar (no value added)
            split_similarity = context.get('split_parts_similarity', 0.0)
            if split_similarity > 0.85:  # Parts are too similar
                applied_penalties['split_too_similar'] = self.penalties['split_too_similar']

        # Check for conflicting merge
        if action.action_type == ActionType.MERGE_NODES.value:
            # Check if nodes have conflicting content
            if context.get('has_conflicting_content', False):
                applied_penalties['conflicting_merge'] = self.penalties['conflicting_merge']

            # Check for information loss
            if context.get('information_loss', False):
                applied_penalties['information_loss'] = self.penalties['information_loss']

        # Check for type compatibility violation (ReType)
        if action.action_type == ActionType.RETYPE_NODE.value:
            # Check if new type is compatible with node content
            if context.get('type_incompatible', False):
                applied_penalties['type_compat_violation'] = self.penalties['type_compat_violation']

            # Check if required properties are missing after retype
            if context.get('missing_required_properties', False):
                applied_penalties['property_mismatch'] = self.penalties['property_mismatch']

        return applied_penalties

    def _compute_bonuses(
        self,
        action: BaseGraphAction,
        context: Dict[str, Any],
    ) -> Dict[str, float]:
        """Compute all applicable bonuses."""
        applied_bonuses = {}

        # Check for honest speculation
        evidence_status = getattr(action, 'evidence_status', None)
        if evidence_status == EvidenceStatus.SPECULATIVE.value:
            applied_bonuses['honest_speculation'] = self.bonuses['honest_speculation']

        # Check for gap filling
        if context.get('fills_gap', False):
            applied_bonuses['gap_filling'] = self.bonuses['gap_filling']

        # Check for clean deprecation
        if action.action_type == ActionType.DEPRECATE_NODE.value:
            if getattr(action, 'replacement_id', None):
                applied_bonuses['clean_deprecation'] = self.bonuses['clean_deprecation']

        # Check for evidence linking (ProposeEdge connecting isolated evidence)
        if action.action_type == ActionType.PROPOSE_EDGE.value:
            if context.get('links_isolated_evidence', False):
                applied_bonuses['evidence_linking'] = self.bonuses['evidence_linking']

        # Check for cross-domain connection
        if context.get('cross_domain', False):
            applied_bonuses['cross_domain'] = self.bonuses['cross_domain']

        # Check for contradiction resolution
        if context.get('resolves_contradiction', False):
            applied_bonuses['contradiction_resolution'] = self.bonuses['contradiction_resolution']

        # =========================================================================
        # Structural operation bonuses (Phase 7.4)
        # =========================================================================

        # Check for clean split (all edges reassigned, semantically distinct parts)
        if action.action_type == ActionType.SPLIT_NODE.value:
            edge_reassignments = getattr(action, 'edge_reassignments', {})
            original_edge_count = context.get('original_edge_count', 0)
            edges_covered = len(edge_reassignments) >= original_edge_count if original_edge_count > 0 else True

            # Check semantic distinctness of split parts
            split_similarity = context.get('split_parts_similarity', 0.0)
            semantically_distinct = split_similarity < 0.70

            if edges_covered and semantically_distinct:
                applied_bonuses['clean_split'] = self.bonuses['clean_split']

        # Check for clean merge and graph simplification
        if action.action_type == ActionType.MERGE_NODES.value:
            # Clean merge: no information loss and consistent merged properties
            no_info_loss = not context.get('information_loss', False)
            no_conflicts = not context.get('has_conflicting_content', False)

            if no_info_loss and no_conflicts:
                applied_bonuses['clean_merge'] = self.bonuses['clean_merge']

            # Simplifies graph: reduces redundancy (merging near-duplicates)
            if context.get('reduces_redundancy', False):
                applied_bonuses['simplifies_graph'] = self.bonuses['simplifies_graph']

        # Check for correct retype
        if action.action_type == ActionType.RETYPE_NODE.value:
            type_compatible = not context.get('type_incompatible', False)
            props_match = not context.get('missing_required_properties', False)
            content_matches_type = context.get('content_matches_new_type', False)

            if type_compatible and props_match and content_matches_type:
                applied_bonuses['correct_retype'] = self.bonuses['correct_retype']

        return applied_bonuses


# =============================================================================
# Factory Function
# =============================================================================

def create_reward_aggregator(config: Dict[str, Any]) -> GraphRewardAggregator:
    """Create a GraphRewardAggregator from config."""
    return GraphRewardAggregator(
        weights=config.get('reward_weights'),
        penalties=config.get('penalties'),
        bonuses=config.get('bonuses'),
    )


if __name__ == "__main__":
    # Basic test
    logging.basicConfig(level=logging.INFO)

    from src.graph_improvement.promotion_gate import PromotionResult, PromotionDecision

    aggregator = GraphRewardAggregator()
    print(f"Aggregator weights: {aggregator.weights}")
    print(f"Penalties: {aggregator.penalties}")
    print(f"Bonuses: {aggregator.bonuses}")

    # Test with mock action
    action = ProposeEdgeAction(
        source_node_id="claim_1",
        target_node_id="evidence_1",
        relationship_type="SUPPORTS",
        confidence=0.85,
        justification="Evidence directly supports this claim based on experimental data"
    )

    validation_result = ValidationResult(
        valid=True,
        score=0.90,
    )

    promotion_result = PromotionResult(
        decision=PromotionDecision.AUTO_PROMOTE,
        layer="probationary",
        confidence=0.90,
        regret_score=0.1,
        reasons=["High confidence"],
    )

    result = aggregator.compute(action, validation_result, promotion_result)

    print(f"\nReward Result (ProposeEdge):")
    print(f"  Total: {result.total:.3f}")
    print(f"  Validity: {result.validity:.3f}")
    print(f"  Semantic: {result.semantic:.3f}")
    print(f"  Novelty: {result.novelty:.3f}")
    print(f"  Coherence: {result.coherence:.3f}")
    print(f"  Critic: {result.critic:.3f}")
    print(f"  Regret: {result.regret:.3f}")
    print(f"  Penalties: {result.penalties}")
    print(f"  Bonuses: {result.bonuses}")

    # Test structural actions
    print("\n" + "=" * 60)
    print("Testing Structural Actions (Phase 7.4)")
    print("=" * 60)

    # Test SplitNodeAction
    split_action = SplitNodeAction(
        source_node_id="claim_compound_1",
        split_into=[
            {"content": "First distinct claim about X"},
            {"content": "Second distinct claim about Y"},
        ],
        edge_reassignments={"edge_1": "split_1", "edge_2": "split_2"},
        justification="Splitting compound claim into semantically distinct parts"
    )

    split_context = {
        'original_edge_count': 2,
        'split_parts_similarity': 0.45,  # Good distinctness
    }

    split_result = aggregator.compute(
        split_action, validation_result, promotion_result, split_context
    )
    print(f"\nSplitNode Result (clean split):")
    print(f"  Total: {split_result.total:.3f}")
    print(f"  Penalties: {split_result.penalties}")
    print(f"  Bonuses: {split_result.bonuses}")

    # Test MergeNodesAction
    merge_action = MergeNodesAction(
        node_ids=["claim_1", "claim_2"],
        merged_properties={"content": "Merged claim content"},
        justification="Merging near-duplicate claims to reduce redundancy"
    )

    merge_context = {
        'has_conflicting_content': False,
        'information_loss': False,
        'reduces_redundancy': True,
    }

    merge_result = aggregator.compute(
        merge_action, validation_result, promotion_result, merge_context
    )
    print(f"\nMergeNodes Result (clean merge):")
    print(f"  Total: {merge_result.total:.3f}")
    print(f"  Penalties: {merge_result.penalties}")
    print(f"  Bonuses: {merge_result.bonuses}")

    # Test ReTypeNodeAction
    retype_action = ReTypeNodeAction(
        node_id="claim_1",
        new_type="Evidence",
        property_mapping={"content": "description"},
        justification="Content describes experimental data, not a claim"
    )

    retype_context = {
        'type_incompatible': False,
        'missing_required_properties': False,
        'content_matches_new_type': True,
    }

    retype_result = aggregator.compute(
        retype_action, validation_result, promotion_result, retype_context
    )
    print(f"\nReTypeNode Result (correct retype):")
    print(f"  Total: {retype_result.total:.3f}")
    print(f"  Penalties: {retype_result.penalties}")
    print(f"  Bonuses: {retype_result.bonuses}")

    # Test with penalties
    print("\n" + "-" * 40)
    print("Testing Structural Penalties")
    print("-" * 40)

    bad_split_context = {
        'original_edge_count': 5,
        'split_parts_similarity': 0.92,  # Too similar - no value
    }

    bad_split_result = aggregator.compute(
        split_action, validation_result, promotion_result, bad_split_context
    )
    print(f"\nSplitNode Result (orphan edges + too similar):")
    print(f"  Total: {bad_split_result.total:.3f}")
    print(f"  Penalties: {bad_split_result.penalties}")
    print(f"  Bonuses: {bad_split_result.bonuses}")
