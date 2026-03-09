"""
Phase 7: Graph Writer with Three-Layer Architecture

Writes proposed graph modifications through Speculative -> Probationary -> Main layers.

Three-Layer Architecture:
- Speculative Layer: In-memory + JSON persistence. All proposals start here.
- Probationary Layer: Neo4j partition (query-isolated). Validated but unproven proposals.
- Main Graph: Production Neo4j. Proven knowledge only.

Features:
- Supports all 7 action types (ProposeEdge, AddNode, UpdateNode, Split, Merge, Retype, Deprecate)
- Temporal validation tracking (survival across epochs, contradiction checks, downstream utility)
- Inverse operation support for rollback
- Diversity tracking with embedding similarity
- Graph metrics for evaluation

Forked from: p4_speculative_writer.py
"""

import uuid
import json
import logging
import time
from dataclasses import dataclass, field, asdict
from typing import List, Dict, Any, Optional, Set, Tuple
from datetime import datetime
from collections import defaultdict
from enum import Enum

logger = logging.getLogger(__name__)

# Import action schema
from src.graph_improvement.action_schema import (
    ActionType,
    EvidenceStatus,
    ProposalStatus,
    EdgeHandling,
    BaseGraphAction,
    ProposeEdgeAction,
    AddNodeAction,
    UpdateNodeAction,
    SplitNodeAction,
    MergeNodesAction,
    ReTypeNodeAction,
    DeprecateNodeAction,
    create_action_from_dict,
)


# ==============================================================================
# Layer Management
# ==============================================================================

class GraphLayer(str, Enum):
    """Graph layer for three-layer architecture."""
    SPECULATIVE = "speculative"  # In-memory + JSON
    PROBATIONARY = "probationary"  # Neo4j partition (query-isolated)
    MAIN = "main"  # Production Neo4j


@dataclass
class LayerEntry:
    """Entry in a graph layer with temporal tracking."""
    action: BaseGraphAction
    layer: GraphLayer
    created_at: str
    created_at_epoch: int = 0  # Training epoch when created

    # Temporal validation tracking
    epochs_survived: int = 0
    last_validated_epoch: int = 0
    contradiction_count: int = 0
    used_in_reasoning_chains: int = 0  # Downstream utility

    # Promotion/rejection tracking
    promotion_score: float = 0.0
    review_priority: float = 0.0
    reviewer_notes: str = ""

    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary for JSON serialization."""
        action_type = getattr(self.action, "action_type", None)
        if hasattr(action_type, "value"):
            action_type = action_type.value
        return {
            'action': asdict(self.action),
            'action_type': str(action_type) if action_type is not None else "",
            'layer': self.layer.value,
            'created_at': self.created_at,
            'created_at_epoch': self.created_at_epoch,
            'epochs_survived': self.epochs_survived,
            'last_validated_epoch': self.last_validated_epoch,
            'contradiction_count': self.contradiction_count,
            'used_in_reasoning_chains': self.used_in_reasoning_chains,
            'promotion_score': self.promotion_score,
            'review_priority': self.review_priority,
            'reviewer_notes': self.reviewer_notes,
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> 'LayerEntry':
        """Create from dictionary."""
        action_data = data.get('action', {})
        action = create_action_from_dict(action_data)

        return cls(
            action=action,
            layer=GraphLayer(data.get('layer', 'speculative')),
            created_at=data.get('created_at', ''),
            created_at_epoch=data.get('created_at_epoch', 0),
            epochs_survived=data.get('epochs_survived', 0),
            last_validated_epoch=data.get('last_validated_epoch', 0),
            contradiction_count=data.get('contradiction_count', 0),
            used_in_reasoning_chains=data.get('used_in_reasoning_chains', 0),
            promotion_score=data.get('promotion_score', 0.0),
            review_priority=data.get('review_priority', 0.0),
            reviewer_notes=data.get('reviewer_notes', ''),
        )


# ==============================================================================
# Neo4j Query Helpers
# ==============================================================================

def neo4j_query_with_retry(
    driver,
    query: str,
    params: Dict[str, Any],
    max_retries: int = 3,
    retry_delay: float = 1.0,
) -> Optional[List[Any]]:
    """Execute a Neo4j query with retry logic for transient failures."""
    if not driver:
        return None

    last_error = None
    for attempt in range(max_retries):
        try:
            with driver.session() as session:
                result = session.run(query, **params)
                return list(result)
        except Exception as e:
            last_error = e
            error_msg = str(e).lower()
            if any(x in error_msg for x in ['broken pipe', 'connection', 'routing', 'timeout']):
                if attempt < max_retries - 1:
                    logger.warning(f"Neo4j query failed (attempt {attempt + 1}/{max_retries}): {e}")
                    time.sleep(retry_delay * (attempt + 1))
                    continue
            break

    logger.error(f"Neo4j query failed after {max_retries} attempts: {last_error}")
    return None


# ==============================================================================
# Graph Writer with Three-Layer Architecture
# ==============================================================================

class GraphWriter:
    """
    Writes graph actions through three-layer architecture.

    Speculative -> Probationary -> Main

    All actions start in speculative layer (in-memory).
    Validated actions can be promoted to probationary layer (Neo4j partition).
    Proven actions (temporal validation) can be promoted to main graph.
    """

    # Probationary layer property marker
    PROBATIONARY_MARKER = "_p7_probationary"

    def __init__(
        self,
        driver=None,
        model_checkpoint: str = "",
        current_epoch: int = 0,
        shadow_mode: bool = True,
        diversity_window: int = 100,
        diversity_threshold: float = 0.80,
        epochs_for_promotion: int = 5,  # Survive N epochs before promotion
    ):
        """Initialize graph writer.

        Args:
            driver: Neo4j driver (optional if shadow_mode=True)
            model_checkpoint: Model checkpoint name for provenance
            current_epoch: Current training epoch
            shadow_mode: If True, speculative layer only (no Neo4j writes)
            diversity_window: Number of recent embeddings to track
            diversity_threshold: Similarity threshold for diversity penalty
            epochs_for_promotion: Epochs an action must survive for auto-promotion
        """
        self.driver = driver
        self.model_checkpoint = model_checkpoint
        self.current_epoch = current_epoch
        self.shadow_mode = shadow_mode
        self.diversity_window = diversity_window
        self.diversity_threshold = diversity_threshold
        self.epochs_for_promotion = epochs_for_promotion

        # Three-layer storage
        self._speculative: Dict[str, LayerEntry] = {}  # action_hash -> LayerEntry
        self._probationary: Dict[str, LayerEntry] = {}  # action_hash -> LayerEntry

        # Diversity tracking
        self._recent_embeddings: List[List[float]] = []
        self._recent_texts: List[str] = []

        # Statistics
        self._stats = {
            'speculative_writes': 0,
            'probationary_promotions': 0,
            'main_promotions': 0,
            'rejections': 0,
            'rollbacks': 0,
            'by_action_type': defaultdict(int),
        }

        # Graph metrics
        self._metrics = {
            'total_actions': 0,
            'valid_actions': 0,
            'duplicate_rejections': 0,  # Renamed from duplicate_actions for clarity
            'diversity_penalties': 0,
        }

    def update_epoch(self, epoch: int):
        """Update current training epoch."""
        self.current_epoch = epoch

    # --------------------------------------------------------------------------
    # Write Methods (All Actions Start in Speculative Layer)
    # --------------------------------------------------------------------------

    async def write_action(
        self,
        action: BaseGraphAction,
        validation_score: float = 0.0,
        semantic_score: float = 0.0,
        novelty_score: float = 0.0,
        critic_score: float = 0.0,
    ) -> Tuple[str, bool]:
        """Write an action to the speculative layer.

        Args:
            action: The graph action to write
            validation_score: Score from validation pipeline
            semantic_score: Score from semantic plausibility check
            novelty_score: Score from novelty computation
            critic_score: Score from frozen critic

        Returns:
            Tuple of (action_hash, is_duplicate)
        """
        # Compute action hash for deduplication
        action_hash = action.compute_hash()

        # Check for duplicates
        if action_hash in self._speculative or action_hash in self._probationary:
            self._metrics['duplicate_rejections'] += 1
            return action_hash, True

        # Update action scores
        action.validation_score = validation_score
        action.semantic_score = semantic_score
        action.novelty_score = novelty_score
        action.critic_score = critic_score

        # Create layer entry
        entry = LayerEntry(
            action=action,
            layer=GraphLayer.SPECULATIVE,
            created_at=datetime.now().isoformat(),
            created_at_epoch=self.current_epoch,
            promotion_score=self._compute_promotion_score(action),
        )

        # Write to speculative layer
        self._speculative[action_hash] = entry

        # Update stats
        self._stats['speculative_writes'] += 1
        action_type = getattr(action, "action_type", None)
        if hasattr(action_type, "value"):
            action_type = action_type.value
        self._stats['by_action_type'][str(action_type) if action_type is not None else ""] += 1
        self._metrics['total_actions'] += 1

        return action_hash, False

    def _compute_promotion_score(self, action: BaseGraphAction) -> float:
        """Compute initial promotion score for an action."""
        # Weighted average of scores
        weights = {
            'validation': 0.30,
            'semantic': 0.25,
            'novelty': 0.20,
            'critic': 0.25,
        }

        score = (
            weights['validation'] * action.validation_score +
            weights['semantic'] * action.semantic_score +
            weights['novelty'] * action.novelty_score +
            weights['critic'] * action.critic_score
        )

        return score

    # --------------------------------------------------------------------------
    # Action-Specific Write Helpers
    # --------------------------------------------------------------------------

    async def write_edge(
        self,
        source_node_id: str,
        target_node_id: str,
        relationship_type: str,
        confidence: float,
        justification: str,
        evidence_ids: Optional[List[str]] = None,
        evidence_status: EvidenceStatus = EvidenceStatus.VERIFIED,
        **scores,
    ) -> Tuple[str, bool]:
        """Write a ProposeEdge action."""
        action = ProposeEdgeAction(
            source_node_id=source_node_id,
            target_node_id=target_node_id,
            relationship_type=relationship_type,
            confidence=confidence,
            justification=justification,
            evidence_ids=evidence_ids or [],
            evidence_status=evidence_status,
            proposed_by_model=self.model_checkpoint,
            proposed_at_epoch=self.current_epoch,
        )
        return await self.write_action(action, **scores)

    async def write_node(
        self,
        node_type: str,
        properties: Dict[str, Any],
        source_doc_id: str,
        source_location: str,
        extraction_confidence: float,
        proposed_edges: Optional[List[Dict[str, Any]]] = None,
        justification: str = "",
        **scores,
    ) -> Tuple[str, bool]:
        """Write an AddNode action."""
        action = AddNodeAction(
            node_type=node_type,
            properties=properties,
            source_doc_id=source_doc_id,
            source_location=source_location,
            extraction_confidence=extraction_confidence,
            proposed_edges=proposed_edges or [],
            justification=justification,
            proposed_by_model=self.model_checkpoint,
            proposed_at_epoch=self.current_epoch,
        )
        return await self.write_action(action, **scores)

    async def write_update(
        self,
        node_id: str,
        property_updates: Dict[str, Any],
        justification: str,
        evidence_ids: Optional[List[str]] = None,
        confidence_change: Optional[float] = None,
        **scores,
    ) -> Tuple[str, bool]:
        """Write an UpdateNode action."""
        action = UpdateNodeAction(
            node_id=node_id,
            property_updates=property_updates,
            justification=justification,
            evidence_ids=evidence_ids or [],
            confidence_change=confidence_change,
            proposed_by_model=self.model_checkpoint,
            proposed_at_epoch=self.current_epoch,
        )
        return await self.write_action(action, **scores)

    async def write_split(
        self,
        source_node_id: str,
        split_into: List[Dict[str, Any]],
        edge_reassignments: Dict[str, str],
        justification: str,
        **scores,
    ) -> Tuple[str, bool]:
        """Write a SplitNode action."""
        action = SplitNodeAction(
            source_node_id=source_node_id,
            split_into=split_into,
            edge_reassignments=edge_reassignments,
            justification=justification,
            proposed_by_model=self.model_checkpoint,
            proposed_at_epoch=self.current_epoch,
        )
        return await self.write_action(action, **scores)

    async def write_merge(
        self,
        node_ids: List[str],
        merged_properties: Dict[str, Any],
        edge_handling: EdgeHandling,
        justification: str,
        **scores,
    ) -> Tuple[str, bool]:
        """Write a MergeNodes action."""
        action = MergeNodesAction(
            node_ids=node_ids,
            merged_properties=merged_properties,
            edge_handling=edge_handling,
            justification=justification,
            proposed_by_model=self.model_checkpoint,
            proposed_at_epoch=self.current_epoch,
        )
        return await self.write_action(action, **scores)

    async def write_retype(
        self,
        node_id: str,
        new_type: str,
        property_mapping: Dict[str, str],
        justification: str,
        **scores,
    ) -> Tuple[str, bool]:
        """Write a ReTypeNode action."""
        action = ReTypeNodeAction(
            node_id=node_id,
            new_type=new_type,
            property_mapping=property_mapping,
            justification=justification,
            proposed_by_model=self.model_checkpoint,
            proposed_at_epoch=self.current_epoch,
        )
        return await self.write_action(action, **scores)

    async def write_deprecate(
        self,
        node_id: str,
        replacement_id: Optional[str],
        justification: str,
        **scores,
    ) -> Tuple[str, bool]:
        """Write a DeprecateNode action."""
        action = DeprecateNodeAction(
            node_id=node_id,
            replacement_id=replacement_id,
            justification=justification,
            proposed_by_model=self.model_checkpoint,
            proposed_at_epoch=self.current_epoch,
        )
        return await self.write_action(action, **scores)

    # --------------------------------------------------------------------------
    # Layer Promotion Methods
    # --------------------------------------------------------------------------

    async def promote_to_probationary(
        self,
        action_hash: str,
        reviewer_notes: str = "",
    ) -> bool:
        """Promote an action from speculative to probationary layer.

        Probationary actions are written to Neo4j but query-isolated
        via the PROBATIONARY_MARKER property.
        """
        if action_hash not in self._speculative:
            logger.warning(f"Action {action_hash} not found in speculative layer")
            return False

        entry = self._speculative[action_hash]
        entry.layer = GraphLayer.PROBATIONARY
        entry.reviewer_notes = reviewer_notes

        # Move to probationary storage
        self._probationary[action_hash] = entry
        del self._speculative[action_hash]

        # Write to Neo4j probationary partition if not in shadow mode
        if not self.shadow_mode and self.driver:
            await self._write_to_probationary_neo4j(entry)

        self._stats['probationary_promotions'] += 1
        entry.action.status = ProposalStatus.UNDER_REVIEW

        return True

    async def promote_to_main(
        self,
        action_hash: str,
        reviewer_notes: str = "",
    ) -> bool:
        """Promote an action from probationary to main graph.

        This is the final promotion - the action becomes part of production.
        """
        if action_hash not in self._probationary:
            logger.warning(f"Action {action_hash} not found in probationary layer")
            return False

        entry = self._probationary[action_hash]

        # Validate temporal requirements
        if entry.epochs_survived < self.epochs_for_promotion:
            logger.info(
                f"Action {action_hash} has only survived {entry.epochs_survived} epochs "
                f"(need {self.epochs_for_promotion})"
            )
            return False

        # Check for contradictions
        if entry.contradiction_count > 0:
            logger.warning(
                f"Action {action_hash} has {entry.contradiction_count} contradictions, "
                f"cannot promote to main"
            )
            return False

        entry.layer = GraphLayer.MAIN
        entry.reviewer_notes = reviewer_notes

        # Write to main Neo4j graph
        if not self.shadow_mode and self.driver:
            await self._write_to_main_neo4j(entry)

        # Remove from probationary
        del self._probationary[action_hash]

        self._stats['main_promotions'] += 1
        entry.action.status = ProposalStatus.APPROVED

        return True

    async def _write_to_probationary_neo4j(self, entry: LayerEntry):
        """Write action to Neo4j probationary partition."""
        action = entry.action

        if action.action_type == ActionType.PROPOSE_EDGE:
            await self._write_edge_to_neo4j(action, probationary=True)
        elif action.action_type == ActionType.ADD_NODE:
            await self._write_node_to_neo4j(action, probationary=True)
        # Other action types require human review in main graph
        else:
            logger.info(f"Action type {action.action_type} requires human review for Neo4j write")

    async def _write_to_main_neo4j(self, entry: LayerEntry):
        """Write action to main Neo4j graph."""
        action = entry.action

        if action.action_type == ActionType.PROPOSE_EDGE:
            await self._write_edge_to_neo4j(action, probationary=False)
        elif action.action_type == ActionType.ADD_NODE:
            await self._write_node_to_neo4j(action, probationary=False)
        elif action.action_type == ActionType.UPDATE_NODE:
            await self._apply_update_to_neo4j(action)
        elif action.action_type == ActionType.DEPRECATE_NODE:
            await self._apply_deprecation_to_neo4j(action)
        # Structural actions (split, merge, retype) require special handling
        else:
            logger.warning(
                f"Action type {action.action_type} requires manual Neo4j application"
            )

    async def _write_edge_to_neo4j(
        self,
        action: ProposeEdgeAction,
        probationary: bool = False,
    ):
        """Write edge to Neo4j."""
        if not self.driver:
            return

        props = {
            'confidence': action.confidence,
            'justification': action.justification,
            'evidence_ids': action.evidence_ids,
            'evidence_status': action.evidence_status.value,
            'proposed_by_model': action.proposed_by_model,
            'proposed_at_epoch': action.proposed_at_epoch,
            'status': action.status.value,
        }

        if probationary:
            props[self.PROBATIONARY_MARKER] = True

        query = f"""
        MATCH (source {{id: $source_id}})
        MATCH (target {{id: $target_id}})
        CREATE (source)-[r:{action.relationship_type} $props]->(target)
        RETURN r
        """

        neo4j_query_with_retry(
            self.driver,
            query,
            {
                'source_id': action.source_node_id,
                'target_id': action.target_node_id,
                'props': props,
            },
        )

    async def _write_node_to_neo4j(
        self,
        action: AddNodeAction,
        probationary: bool = False,
    ):
        """Write node to Neo4j."""
        if not self.driver:
            return

        node_id = f"p7_{action.node_type.lower()}_{uuid.uuid4().hex[:12]}"

        props = {
            'id': node_id,
            **action.properties,
            'source_doc_id': action.source_doc_id,
            'source_location': action.source_location,
            'extraction_confidence': action.extraction_confidence,
            'proposed_by_model': action.proposed_by_model,
            'proposed_at_epoch': action.proposed_at_epoch,
            'status': action.status.value,
            'agent_type': 'ai_system',
        }

        if probationary:
            props[self.PROBATIONARY_MARKER] = True

        # Serialize complex properties
        for key, value in list(props.items()):
            if isinstance(value, (dict, list)):
                props[key] = json.dumps(value)

        query = f"""
        CREATE (n:{action.node_type} $props)
        RETURN n.id AS id
        """

        neo4j_query_with_retry(self.driver, query, {'props': props})

        # Create proposed edges
        for edge_spec in action.proposed_edges:
            edge_query = f"""
            MATCH (source {{id: $source_id}})
            MATCH (target {{id: $target_id}})
            CREATE (source)-[:{edge_spec.get('relationship_type', 'RELATED_TO')}]->(target)
            """
            neo4j_query_with_retry(
                self.driver,
                edge_query,
                {
                    'source_id': node_id if edge_spec.get('direction') == 'outgoing' else edge_spec.get('target_id'),
                    'target_id': edge_spec.get('target_id') if edge_spec.get('direction') == 'outgoing' else node_id,
                },
            )

    async def _apply_update_to_neo4j(self, action: UpdateNodeAction):
        """Apply node update to Neo4j."""
        if not self.driver:
            return

        set_clauses = []
        params = {'node_id': action.node_id}

        for key, value in action.property_updates.items():
            param_name = f"prop_{key}"
            set_clauses.append(f"n.{key} = ${param_name}")
            params[param_name] = value

        if not set_clauses:
            return

        query = f"""
        MATCH (n {{id: $node_id}})
        SET {', '.join(set_clauses)}
        RETURN n
        """

        neo4j_query_with_retry(self.driver, query, params)

    async def _apply_deprecation_to_neo4j(self, action: DeprecateNodeAction):
        """Apply node deprecation to Neo4j."""
        if not self.driver:
            return

        query = """
        MATCH (n {id: $node_id})
        SET n.deprecated = true,
            n.deprecated_at = datetime(),
            n.replacement_id = $replacement_id,
            n.deprecation_reason = $justification
        RETURN n
        """

        neo4j_query_with_retry(
            self.driver,
            query,
            {
                'node_id': action.node_id,
                'replacement_id': action.replacement_id or '',
                'justification': action.justification,
            },
        )

    # --------------------------------------------------------------------------
    # Temporal Validation Methods
    # --------------------------------------------------------------------------

    def validate_epoch(self, current_epoch: int):
        """Validate all entries at epoch boundary.

        Updates epochs_survived and checks for contradictions.
        Call this at the end of each training epoch.
        """
        # Validate speculative entries
        for entry in self._speculative.values():
            if entry.created_at_epoch < current_epoch:
                entry.epochs_survived = current_epoch - entry.created_at_epoch
                entry.last_validated_epoch = current_epoch

        # Validate probationary entries
        for entry in self._probationary.values():
            if entry.created_at_epoch < current_epoch:
                entry.epochs_survived = current_epoch - entry.created_at_epoch
                entry.last_validated_epoch = current_epoch

    def record_contradiction(self, action_hash: str):
        """Record that an action caused or was involved in a contradiction."""
        if action_hash in self._speculative:
            self._speculative[action_hash].contradiction_count += 1
        elif action_hash in self._probationary:
            self._probationary[action_hash].contradiction_count += 1

    def record_usage(self, action_hash: str):
        """Record that an action was used in a successful reasoning chain."""
        if action_hash in self._speculative:
            self._speculative[action_hash].used_in_reasoning_chains += 1
        elif action_hash in self._probationary:
            self._probationary[action_hash].used_in_reasoning_chains += 1

    def get_promotion_candidates(
        self,
        min_epochs: int = None,
        min_score: float = 0.0,
    ) -> List[Tuple[str, LayerEntry]]:
        """Get entries ready for promotion to next layer.

        Returns speculative entries ready for probationary,
        and probationary entries ready for main.
        """
        min_epochs = min_epochs or self.epochs_for_promotion
        candidates = []

        # Speculative -> Probationary candidates
        for hash_, entry in self._speculative.items():
            if (entry.epochs_survived >= min_epochs and
                entry.promotion_score >= min_score and
                entry.contradiction_count == 0):
                candidates.append((hash_, entry))

        # Probationary -> Main candidates
        for hash_, entry in self._probationary.items():
            if (entry.epochs_survived >= min_epochs and
                entry.promotion_score >= min_score and
                entry.contradiction_count == 0 and
                entry.used_in_reasoning_chains > 0):
                candidates.append((hash_, entry))

        return sorted(candidates, key=lambda x: -x[1].promotion_score)

    def decay_unused(self, max_epochs_without_use: int = 10):
        """Decay (remove) entries that haven't been used.

        Healthy graphs also delete - this implements deletion pressure.
        """
        to_remove_spec = []
        to_remove_prob = []

        for hash_, entry in self._speculative.items():
            if (entry.epochs_survived > max_epochs_without_use and
                entry.used_in_reasoning_chains == 0):
                to_remove_spec.append(hash_)

        for hash_, entry in self._probationary.items():
            if (entry.epochs_survived > max_epochs_without_use and
                entry.used_in_reasoning_chains == 0):
                to_remove_prob.append(hash_)

        for hash_ in to_remove_spec:
            del self._speculative[hash_]
            self._stats['rejections'] += 1

        for hash_ in to_remove_prob:
            del self._probationary[hash_]
            self._stats['rejections'] += 1

        return len(to_remove_spec) + len(to_remove_prob)

    # --------------------------------------------------------------------------
    # Rollback Methods
    # --------------------------------------------------------------------------

    async def rollback_action(self, action_hash: str) -> bool:
        """Rollback an action using its inverse operation."""
        entry = None

        if action_hash in self._speculative:
            entry = self._speculative[action_hash]
            del self._speculative[action_hash]
        elif action_hash in self._probationary:
            entry = self._probationary[action_hash]
            del self._probationary[action_hash]
            # Also need to undo Neo4j write
            if not self.shadow_mode and self.driver:
                await self._apply_inverse_to_neo4j(entry.action)

        if entry:
            entry.action.status = ProposalStatus.ROLLED_BACK
            self._stats['rollbacks'] += 1
            return True

        return False

    async def _apply_inverse_to_neo4j(self, action: BaseGraphAction):
        """Apply inverse operation to Neo4j."""
        inverse = action.get_inverse_action()
        if not inverse or not self.driver:
            return

        # Handle inverse based on type
        if action.action_type == ActionType.PROPOSE_EDGE:
            # Delete the edge
            query = f"""
            MATCH (s {{id: $source_id}})-[r:{action.relationship_type}]->(t {{id: $target_id}})
            DELETE r
            """
            neo4j_query_with_retry(
                self.driver,
                query,
                {'source_id': action.source_node_id, 'target_id': action.target_node_id},
            )
        elif action.action_type == ActionType.ADD_NODE:
            # Delete the node (would need to track created node_id)
            logger.warning("AddNode rollback requires tracking created node ID")
        elif action.action_type == ActionType.UPDATE_NODE:
            # Restore original values (stored in inverse)
            if 'original_values' in inverse:
                set_clauses = []
                params = {'node_id': action.node_id}
                for key, value in inverse['original_values'].items():
                    param_name = f"prop_{key}"
                    set_clauses.append(f"n.{key} = ${param_name}")
                    params[param_name] = value

                if set_clauses:
                    query = f"""
                    MATCH (n {{id: $node_id}})
                    SET {', '.join(set_clauses)}
                    """
                    neo4j_query_with_retry(self.driver, query, params)

    # --------------------------------------------------------------------------
    # Diversity Tracking
    # --------------------------------------------------------------------------

    def check_diversity(
        self,
        embedding: Optional[List[float]] = None,
        text: str = "",
    ) -> Dict[str, Any]:
        """Check if an action is sufficiently diverse from recent actions."""
        if not self._recent_embeddings and not self._recent_texts:
            return {'is_diverse': True, 'max_similarity': 0.0, 'penalty': 0.0}

        max_similarity = 0.0

        if embedding and self._recent_embeddings:
            for recent_emb in self._recent_embeddings:
                similarity = self._cosine_similarity(embedding, recent_emb)
                max_similarity = max(max_similarity, similarity)
        elif text and self._recent_texts:
            text_words = set(text.lower().split())
            for recent_text in self._recent_texts:
                recent_words = set(recent_text.lower().split())
                if text_words and recent_words:
                    overlap = len(text_words & recent_words)
                    union = len(text_words | recent_words)
                    similarity = overlap / union if union > 0 else 0.0
                    max_similarity = max(max_similarity, similarity)

        is_diverse = max_similarity < self.diversity_threshold
        penalty = 0.0 if is_diverse else (max_similarity - self.diversity_threshold) * 0.5

        if not is_diverse:
            self._metrics['diversity_penalties'] += 1

        return {
            'is_diverse': is_diverse,
            'max_similarity': max_similarity,
            'penalty': penalty,
        }

    def update_diversity_window(
        self,
        embedding: Optional[List[float]] = None,
        text: str = "",
    ):
        """Add an action to the diversity tracking window."""
        if embedding:
            self._recent_embeddings.append(embedding)
            if len(self._recent_embeddings) > self.diversity_window:
                self._recent_embeddings.pop(0)

        if text:
            self._recent_texts.append(text[:500])
            if len(self._recent_texts) > self.diversity_window:
                self._recent_texts.pop(0)

    def _cosine_similarity(self, vec1: List[float], vec2: List[float]) -> float:
        """Compute cosine similarity between two vectors."""
        if len(vec1) != len(vec2):
            return 0.0

        dot_product = sum(a * b for a, b in zip(vec1, vec2))
        norm1 = sum(a * a for a in vec1) ** 0.5
        norm2 = sum(b * b for b in vec2) ** 0.5

        if norm1 == 0 or norm2 == 0:
            return 0.0

        return dot_product / (norm1 * norm2)

    # --------------------------------------------------------------------------
    # Statistics and Persistence
    # --------------------------------------------------------------------------

    def get_stats(self) -> Dict[str, Any]:
        """Get writer statistics.

        Metrics clarification:
        - attempts_total: Total proposals generated (successful + rejected duplicates)
        - successful_writes: Accepted unique proposals (speculative_writes)
        - duplicate_rejections: Rejected because hash already existed
        - duplicate_rate: Fraction of attempts that were duplicates
        """
        # Compute derived metrics
        attempts_total = self._stats['speculative_writes'] + self._metrics['duplicate_rejections']
        duplicate_rate = (
            self._metrics['duplicate_rejections'] / attempts_total
            if attempts_total > 0 else 0.0
        )

        return {
            'speculative_count': len(self._speculative),
            'probationary_count': len(self._probationary),
            # Include computed metrics
            'attempts_total': attempts_total,
            'duplicate_rate': duplicate_rate,
            **self._stats,
            **self._metrics,
        }

    def get_duplicate_clusters(self) -> Dict[str, Any]:
        """Analyze duplicate patterns in the speculative layer.

        Groups actions by content similarity to understand duplicate causes:
        - Same action in different batches (expected behavior)
        - Same action within same batch (may need diversity adjustment)
        - High cluster size (model is stuck, increase novelty weight)

        Returns:
            Dict with cluster statistics for duplicate analysis
        """
        from statistics import mean, stdev

        if not self._speculative:
            return {
                'total_clusters': 0,
                'mean_cluster_size': 0.0,
                'max_cluster_size': 0,
                'clusters_with_size_gt_5': 0,
                'clusters_with_size_gt_10': 0,
                'largest_clusters': [],
            }

        # Group by action content (type + key identifiers)
        clusters: Dict[str, List[Tuple[str, LayerEntry]]] = defaultdict(list)

        for hash_, entry in self._speculative.items():
            action = entry.action
            # Create content key based on action type and core identifiers
            if hasattr(action, 'source_node_id') and hasattr(action, 'target_node_id'):
                # ProposeEdge
                content_key = f"{action.action_type}:{action.source_node_id}:{action.target_node_id}:{action.relationship_type}"
            elif hasattr(action, 'node_id'):
                # UpdateNode, DeprecateNode, ReTypeNode
                content_key = f"{action.action_type}:{action.node_id}"
            elif hasattr(action, 'node_ids'):
                # MergeNodes
                content_key = f"{action.action_type}:{':'.join(sorted(action.node_ids))}"
            elif hasattr(action, 'node_type'):
                # AddNode - use type + first 100 chars of content
                props_str = str(action.properties)[:100]
                content_key = f"{action.action_type}:{action.node_type}:{hash(props_str)}"
            else:
                content_key = f"{action.action_type}:{hash_}"

            clusters[content_key].append((hash_, entry))

        # Compute statistics
        cluster_sizes = [len(c) for c in clusters.values()]

        result = {
            'total_clusters': len(clusters),
            'mean_cluster_size': mean(cluster_sizes) if cluster_sizes else 0.0,
            'stdev_cluster_size': stdev(cluster_sizes) if len(cluster_sizes) > 1 else 0.0,
            'max_cluster_size': max(cluster_sizes) if cluster_sizes else 0,
            'clusters_with_size_gt_5': sum(1 for s in cluster_sizes if s > 5),
            'clusters_with_size_gt_10': sum(1 for s in cluster_sizes if s > 10),
        }

        # Get top 5 largest clusters for inspection
        sorted_clusters = sorted(clusters.items(), key=lambda x: -len(x[1]))[:5]
        result['largest_clusters'] = [
            {
                'content_key': key[:100],  # Truncate for readability
                'size': len(entries),
                'epochs': list(set(e.created_at_epoch for _, e in entries)),
                'sample_justification': entries[0][1].action.justification[:200] if entries else '',
            }
            for key, entries in sorted_clusters
        ]

        return result

    def get_layer_summary(self) -> Dict[str, Any]:
        """Get summary of all layers."""
        spec_by_type = defaultdict(int)
        prob_by_type = defaultdict(int)

        for entry in self._speculative.values():
            action_type = getattr(entry.action, "action_type", None)
            if hasattr(action_type, "value"):
                action_type = action_type.value
            spec_by_type[str(action_type) if action_type is not None else ""] += 1

        for entry in self._probationary.values():
            action_type = getattr(entry.action, "action_type", None)
            if hasattr(action_type, "value"):
                action_type = action_type.value
            prob_by_type[str(action_type) if action_type is not None else ""] += 1

        return {
            'speculative': {
                'total': len(self._speculative),
                'by_type': dict(spec_by_type),
            },
            'probationary': {
                'total': len(self._probationary),
                'by_type': dict(prob_by_type),
            },
        }

    def save_to_json(self, output_path: str) -> str:
        """Save all layers to JSON file."""
        from pathlib import Path

        output_path = Path(output_path)
        if output_path.is_dir():
            output_path.mkdir(parents=True, exist_ok=True)
            timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
            file_path = output_path / f"graph_writer_{timestamp}.json"
        else:
            file_path = output_path
            file_path.parent.mkdir(parents=True, exist_ok=True)

        data = {
            'metadata': {
                'saved_at': datetime.now().isoformat(),
                'model_checkpoint': self.model_checkpoint,
                'current_epoch': self.current_epoch,
                'epochs_for_promotion': self.epochs_for_promotion,
            },
            'speculative': {
                hash_: entry.to_dict()
                for hash_, entry in self._speculative.items()
            },
            'probationary': {
                hash_: entry.to_dict()
                for hash_, entry in self._probationary.items()
            },
            'stats': self.get_stats(),
        }

        with open(file_path, 'w') as f:
            json.dump(data, f, indent=2, default=str)

        logger.info(f"Saved graph writer state to {file_path}")
        return str(file_path)

    def load_from_json(self, file_path: str) -> int:
        """Load state from JSON file."""
        with open(file_path, 'r') as f:
            data = json.load(f)

        # Load metadata
        metadata = data.get('metadata', {})
        self.current_epoch = metadata.get('current_epoch', 0)
        self.epochs_for_promotion = metadata.get('epochs_for_promotion', 5)

        # Load layers
        for hash_, entry_dict in data.get('speculative', {}).items():
            self._speculative[hash_] = LayerEntry.from_dict(entry_dict)

        for hash_, entry_dict in data.get('probationary', {}).items():
            self._probationary[hash_] = LayerEntry.from_dict(entry_dict)

        total = len(self._speculative) + len(self._probationary)
        logger.info(f"Loaded {total} entries from {file_path}")
        return total

    def clear(self, clear_diversity: bool = False):
        """Clear all layers."""
        self._speculative.clear()
        self._probationary.clear()

        if clear_diversity:
            self._recent_embeddings.clear()
            self._recent_texts.clear()

        # Reset metrics (keep stats for cumulative tracking)
        self._metrics = {
            'total_actions': 0,
            'valid_actions': 0,
            'duplicate_rejections': 0,
            'diversity_penalties': 0,
        }
