#!/usr/bin/env python3
"""
Phase 7: Probationary Layer Manager

Manages the two-tier review system for graph modifications:

1. SPECULATIVE LAYER (in-memory):
   - Proposals during training iteration
   - Managed by p7_graph_writer.py
   - Lives only for duration of training batch

2. PROBATIONARY LAYER (Neo4j partitioned):
   - Validated proposals written to Neo4j
   - Marked with `probationary: true` and metadata
   - Subject to human review or promotion gate

3. MAIN GRAPH:
   - Promoted nodes/edges after approval
   - `probationary` marker removed
   - Full citizen nodes

Key Features:
- Neo4j partition management via property markers
- Human review queue integration
- Automated promotion based on confidence thresholds
- Rollback support for failed promotions
- Metrics tracking

Usage:
    from src.graph_improvement.probationary_layer import ProbationaryLayerManager

    manager = ProbationaryLayerManager(driver)

    # Apply validated proposal to probationary layer
    entry_id = manager.apply_to_probationary(proposal)

    # Review queue
    pending = manager.get_pending_review()

    # Promote to main graph
    manager.promote_to_main(entry_id)

    # Or reject
    manager.reject_proposal(entry_id, reason="...")
"""

import json
import logging
import uuid
from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum
from typing import Dict, Any, List, Optional, Tuple

logger = logging.getLogger(__name__)


# =============================================================================
# Types and Enums
# =============================================================================

class ReviewStatus(str, Enum):
    """Status of items in probationary layer."""
    PENDING = "pending"           # Awaiting review
    UNDER_REVIEW = "under_review" # Currently being reviewed
    APPROVED = "approved"         # Approved, ready for promotion
    PROMOTED = "promoted"         # Moved to main graph
    REJECTED = "rejected"         # Failed review
    ROLLED_BACK = "rolled_back"   # Was promoted but rolled back


class ActionType(str, Enum):
    """Graph action types."""
    PROPOSE_EDGE = "propose_edge"
    ADD_NODE = "add_node"
    UPDATE_NODE = "update_node"
    DEPRECATE_NODE = "deprecate_node"


@dataclass
class ProbationaryEntry:
    """A proposal entry in the probationary layer."""
    entry_id: str
    action_type: str
    status: ReviewStatus = ReviewStatus.PENDING

    # Action details
    action_data: Dict[str, Any] = field(default_factory=dict)

    # Scores from validation pipeline
    validation_score: float = 0.0
    semantic_score: float = 0.0
    novelty_score: float = 0.0
    critic_score: float = 0.0
    final_score: float = 0.0

    # Metadata
    proposed_by_model: str = ""
    proposed_at_epoch: int = 0
    created_at: str = ""
    reviewed_at: Optional[str] = None
    promoted_at: Optional[str] = None
    reviewer_id: Optional[str] = None
    review_notes: Optional[str] = None

    # For rollback
    rollback_data: Optional[Dict[str, Any]] = None

    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary."""
        return {
            'entry_id': self.entry_id,
            'action_type': self.action_type,
            'status': self.status.value if isinstance(self.status, Enum) else self.status,
            'action_data': self.action_data,
            'validation_score': self.validation_score,
            'semantic_score': self.semantic_score,
            'novelty_score': self.novelty_score,
            'critic_score': self.critic_score,
            'final_score': self.final_score,
            'proposed_by_model': self.proposed_by_model,
            'proposed_at_epoch': self.proposed_at_epoch,
            'created_at': self.created_at,
            'reviewed_at': self.reviewed_at,
            'promoted_at': self.promoted_at,
            'reviewer_id': self.reviewer_id,
            'review_notes': self.review_notes,
            'rollback_data': self.rollback_data,
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> 'ProbationaryEntry':
        """Create from dictionary."""
        status = data.get('status', 'pending')
        if isinstance(status, str):
            status = ReviewStatus(status)
        return cls(
            entry_id=data.get('entry_id', ''),
            action_type=data.get('action_type', ''),
            status=status,
            action_data=data.get('action_data', {}),
            validation_score=float(data.get('validation_score', 0.0)),
            semantic_score=float(data.get('semantic_score', 0.0)),
            novelty_score=float(data.get('novelty_score', 0.0)),
            critic_score=float(data.get('critic_score', 0.0)),
            final_score=float(data.get('final_score', 0.0)),
            proposed_by_model=data.get('proposed_by_model', ''),
            proposed_at_epoch=int(data.get('proposed_at_epoch', 0)),
            created_at=data.get('created_at', ''),
            reviewed_at=data.get('reviewed_at'),
            promoted_at=data.get('promoted_at'),
            reviewer_id=data.get('reviewer_id'),
            review_notes=data.get('review_notes'),
            rollback_data=data.get('rollback_data'),
        )


# =============================================================================
# Probationary Layer Manager
# =============================================================================

class ProbationaryLayerManager:
    """
    Manages the probationary layer for graph modifications.

    Handles:
    - Writing validated proposals to Neo4j with probationary markers
    - Querying pending items for review
    - Promoting approved items to main graph
    - Rejecting and rolling back items
    """

    def __init__(
        self,
        driver,
        auto_promote_threshold: float = 0.85,
        require_human_review_types: Optional[List[str]] = None,
        probationary_ttl_hours: int = 168,  # 7 days
    ):
        """
        Initialize the probationary layer manager.

        Args:
            driver: Neo4j driver instance
            auto_promote_threshold: Score threshold for automatic promotion
            require_human_review_types: Action types that always require human review
            probationary_ttl_hours: Time-to-live for probationary items before auto-rejection
        """
        self.driver = driver
        self.auto_promote_threshold = auto_promote_threshold
        self.require_human_review_types = require_human_review_types or [
            ActionType.ADD_NODE.value,
            ActionType.DEPRECATE_NODE.value,
        ]
        self.probationary_ttl_hours = probationary_ttl_hours

        # Initialize probationary registry (metadata stored in Neo4j)
        self._registry_initialized = False

    def _ensure_registry(self):
        """Ensure the probationary registry node exists."""
        if self._registry_initialized:
            return

        with self.driver.session() as session:
            session.run("""
                MERGE (r:_ProbationaryRegistry {name: 'registry'})
                ON CREATE SET
                    r.created_at = datetime(),
                    r.total_entries = 0,
                    r.total_promoted = 0,
                    r.total_rejected = 0
            """)
        self._registry_initialized = True

    # =========================================================================
    # Apply Proposals to Probationary Layer
    # =========================================================================

    def apply_to_probationary(
        self,
        action_data: Dict[str, Any],
        validation_score: float = 0.0,
        semantic_score: float = 0.0,
        novelty_score: float = 0.0,
        critic_score: float = 0.0,
        model_name: str = "",
        epoch: int = 0,
    ) -> str:
        """
        Apply a validated proposal to the probationary layer.

        Args:
            action_data: The action dictionary (with action_type, etc.)
            validation_score: Score from validation pipeline
            semantic_score: Score from semantic validation
            novelty_score: Score from novelty check
            critic_score: Score from critic model
            model_name: Name of model that proposed this
            epoch: Training epoch when proposed

        Returns:
            entry_id: Unique ID for the probationary entry
        """
        self._ensure_registry()

        action_type = action_data.get('action_type', '')
        entry_id = f"prob_{action_type}_{uuid.uuid4().hex[:12]}"

        # Compute final score
        final_score = (
            0.30 * validation_score +
            0.25 * semantic_score +
            0.20 * novelty_score +
            0.25 * critic_score
        )

        # Create entry
        entry = ProbationaryEntry(
            entry_id=entry_id,
            action_type=action_type,
            status=ReviewStatus.PENDING,
            action_data=action_data,
            validation_score=validation_score,
            semantic_score=semantic_score,
            novelty_score=novelty_score,
            critic_score=critic_score,
            final_score=final_score,
            proposed_by_model=model_name,
            proposed_at_epoch=epoch,
            created_at=datetime.utcnow().isoformat(),
        )

        # Apply to Neo4j based on action type
        if action_type == ActionType.PROPOSE_EDGE.value:
            self._apply_edge_probationary(entry)
        elif action_type == ActionType.ADD_NODE.value:
            self._apply_node_probationary(entry)
        elif action_type == ActionType.UPDATE_NODE.value:
            self._apply_update_probationary(entry)
        elif action_type == ActionType.DEPRECATE_NODE.value:
            self._apply_deprecate_probationary(entry)
        else:
            raise ValueError(f"Unknown action type: {action_type}")

        # Update registry
        self._update_registry_count('total_entries', 1)

        # Check for auto-promotion
        if self._can_auto_promote(entry):
            self.promote_to_main(entry_id, auto_promoted=True)

        return entry_id

    def _apply_edge_probationary(self, entry: ProbationaryEntry):
        """Apply a propose_edge action to probationary layer."""
        data = entry.action_data

        with self.driver.session() as session:
            # Create the relationship with probationary marker
            result = session.run("""
                MATCH (source {id: $source_id})
                MATCH (target {id: $target_id})
                CREATE (source)-[r:%s {
                    probationary: true,
                    entry_id: $entry_id,
                    confidence: $confidence,
                    justification: $justification,
                    evidence_status: $evidence_status,
                    created_by: 'phase7_probationary',
                    created_at: datetime(),
                    validation_score: $validation_score,
                    final_score: $final_score
                }]->(target)
                RETURN id(r) as rel_id
            """ % data.get('relationship_type', 'RELATED_TO'),
                source_id=data.get('source_node_id', ''),
                target_id=data.get('target_node_id', ''),
                entry_id=entry.entry_id,
                confidence=data.get('confidence', 0.5),
                justification=data.get('justification', ''),
                evidence_status=data.get('evidence_status', 'verified'),
                validation_score=entry.validation_score,
                final_score=entry.final_score,
            )

            record = result.single()
            if record:
                entry.rollback_data = {
                    'rel_id': record['rel_id'],
                    'relationship_type': data.get('relationship_type'),
                    'source_node_id': data.get('source_node_id'),
                    'target_node_id': data.get('target_node_id'),
                }

            # Store entry metadata
            self._store_entry_metadata(session, entry)

    def _apply_node_probationary(self, entry: ProbationaryEntry):
        """Apply an add_node action to probationary layer."""
        data = entry.action_data
        node_type = data.get('node_type', 'Entity')
        properties = data.get('properties', {})

        # Generate node ID
        node_id = f"prob_node_{uuid.uuid4().hex[:12]}"

        with self.driver.session() as session:
            # Create the node with probationary marker
            props_str = ", ".join(f"n.{k} = ${k}" for k in properties.keys())

            result = session.run(f"""
                CREATE (n:{node_type} {{
                    id: $node_id,
                    probationary: true,
                    entry_id: $entry_id,
                    source_doc_id: $source_doc_id,
                    source_location: $source_location,
                    extraction_confidence: $extraction_confidence,
                    created_by: 'phase7_probationary',
                    created_at: datetime(),
                    validation_score: $validation_score,
                    final_score: $final_score
                }})
                SET {props_str if props_str else 'n.created = true'}
                RETURN n.id as node_id, id(n) as internal_id
            """,
                node_id=node_id,
                entry_id=entry.entry_id,
                source_doc_id=data.get('source_doc_id', ''),
                source_location=data.get('source_location', ''),
                extraction_confidence=data.get('extraction_confidence', 0.5),
                validation_score=entry.validation_score,
                final_score=entry.final_score,
                **properties,
            )

            record = result.single()
            if record:
                entry.action_data['created_node_id'] = record['node_id']
                entry.rollback_data = {
                    'node_id': record['node_id'],
                    'internal_id': record['internal_id'],
                    'node_type': node_type,
                }

            # Create proposed edges (also probationary)
            for edge in data.get('proposed_edges', []):
                target_id = edge.get('target_id', '')
                rel_type = edge.get('relationship_type', 'RELATED_TO')
                direction = edge.get('direction', 'outgoing')

                if direction == 'outgoing':
                    session.run(f"""
                        MATCH (source {{id: $source_id}})
                        MATCH (target {{id: $target_id}})
                        CREATE (source)-[r:{rel_type} {{
                            probationary: true,
                            parent_entry_id: $entry_id,
                            created_by: 'phase7_probationary'
                        }}]->(target)
                    """,
                        source_id=node_id,
                        target_id=target_id,
                        entry_id=entry.entry_id,
                    )
                else:
                    session.run(f"""
                        MATCH (source {{id: $source_id}})
                        MATCH (target {{id: $target_id}})
                        CREATE (source)-[r:{rel_type} {{
                            probationary: true,
                            parent_entry_id: $entry_id,
                            created_by: 'phase7_probationary'
                        }}]->(target)
                    """,
                        source_id=target_id,
                        target_id=node_id,
                        entry_id=entry.entry_id,
                    )

            # Store entry metadata
            self._store_entry_metadata(session, entry)

    def _apply_update_probationary(self, entry: ProbationaryEntry):
        """Apply an update_node action to probationary layer."""
        data = entry.action_data
        node_id = data.get('node_id', '')
        updates = data.get('property_updates', {})

        with self.driver.session() as session:
            # First, capture current values for rollback
            result = session.run("""
                MATCH (n {id: $node_id})
                RETURN properties(n) as props, labels(n) as labels
            """, node_id=node_id)

            record = result.single()
            if not record:
                raise ValueError(f"Node not found: {node_id}")

            current_props = record['props']

            # Store original values for rollback
            entry.rollback_data = {
                'node_id': node_id,
                'original_values': {k: current_props.get(k) for k in updates.keys()},
            }

            # Apply updates as probationary (store in special property)
            session.run("""
                MATCH (n {id: $node_id})
                SET n._probationary_updates = $updates_json,
                    n._probationary_entry_id = $entry_id,
                    n._update_pending = true
            """,
                node_id=node_id,
                updates_json=json.dumps(updates),
                entry_id=entry.entry_id,
            )

            # Store entry metadata
            self._store_entry_metadata(session, entry)

    def _apply_deprecate_probationary(self, entry: ProbationaryEntry):
        """Apply a deprecate_node action to probationary layer."""
        data = entry.action_data
        node_id = data.get('node_id', '')

        with self.driver.session() as session:
            # Mark node for deprecation (probationary)
            result = session.run("""
                MATCH (n {id: $node_id})
                SET n._deprecation_pending = true,
                    n._deprecation_entry_id = $entry_id,
                    n._replacement_id = $replacement_id
                RETURN n.deprecated as was_deprecated
            """,
                node_id=node_id,
                entry_id=entry.entry_id,
                replacement_id=data.get('replacement_id'),
            )

            record = result.single()
            entry.rollback_data = {
                'node_id': node_id,
                'was_deprecated': record['was_deprecated'] if record else False,
            }

            # Store entry metadata
            self._store_entry_metadata(session, entry)

    def _store_entry_metadata(self, session, entry: ProbationaryEntry):
        """Store entry metadata in Neo4j."""
        session.run("""
            CREATE (e:_ProbationaryEntry {
                entry_id: $entry_id,
                action_type: $action_type,
                status: $status,
                action_data_json: $action_data_json,
                validation_score: $validation_score,
                semantic_score: $semantic_score,
                novelty_score: $novelty_score,
                critic_score: $critic_score,
                final_score: $final_score,
                proposed_by_model: $proposed_by_model,
                proposed_at_epoch: $proposed_at_epoch,
                created_at: datetime(),
                rollback_data_json: $rollback_data_json
            })
        """,
            entry_id=entry.entry_id,
            action_type=entry.action_type,
            status=entry.status.value,
            action_data_json=json.dumps(entry.action_data),
            validation_score=entry.validation_score,
            semantic_score=entry.semantic_score,
            novelty_score=entry.novelty_score,
            critic_score=entry.critic_score,
            final_score=entry.final_score,
            proposed_by_model=entry.proposed_by_model,
            proposed_at_epoch=entry.proposed_at_epoch,
            rollback_data_json=json.dumps(entry.rollback_data) if entry.rollback_data else None,
        )

    # =========================================================================
    # Query Methods
    # =========================================================================

    def get_pending_review(
        self,
        action_type: Optional[str] = None,
        limit: int = 100,
        min_score: float = 0.0,
    ) -> List[ProbationaryEntry]:
        """
        Get pending entries for review.

        Args:
            action_type: Filter by action type (optional)
            limit: Maximum entries to return
            min_score: Minimum final_score to include

        Returns:
            List of ProbationaryEntry objects
        """
        with self.driver.session() as session:
            query = """
                MATCH (e:_ProbationaryEntry)
                WHERE e.status = 'pending'
                AND e.final_score >= $min_score
            """
            if action_type:
                query += " AND e.action_type = $action_type"

            query += """
                RETURN e
                ORDER BY e.final_score DESC, e.created_at ASC
                LIMIT $limit
            """

            result = session.run(
                query,
                action_type=action_type,
                min_score=min_score,
                limit=limit,
            )

            entries = []
            for record in result:
                node = record['e']
                entry = ProbationaryEntry(
                    entry_id=node['entry_id'],
                    action_type=node['action_type'],
                    status=ReviewStatus(node['status']),
                    action_data=json.loads(node.get('action_data_json', '{}')),
                    validation_score=node.get('validation_score', 0.0),
                    semantic_score=node.get('semantic_score', 0.0),
                    novelty_score=node.get('novelty_score', 0.0),
                    critic_score=node.get('critic_score', 0.0),
                    final_score=node.get('final_score', 0.0),
                    proposed_by_model=node.get('proposed_by_model', ''),
                    proposed_at_epoch=node.get('proposed_at_epoch', 0),
                    created_at=str(node.get('created_at', '')),
                    rollback_data=json.loads(node.get('rollback_data_json', 'null')),
                )
                entries.append(entry)

            return entries

    def get_entry(self, entry_id: str) -> Optional[ProbationaryEntry]:
        """Get a specific entry by ID."""
        with self.driver.session() as session:
            result = session.run("""
                MATCH (e:_ProbationaryEntry {entry_id: $entry_id})
                RETURN e
            """, entry_id=entry_id)

            record = result.single()
            if not record:
                return None

            node = record['e']
            return ProbationaryEntry(
                entry_id=node['entry_id'],
                action_type=node['action_type'],
                status=ReviewStatus(node['status']),
                action_data=json.loads(node.get('action_data_json', '{}')),
                validation_score=node.get('validation_score', 0.0),
                semantic_score=node.get('semantic_score', 0.0),
                novelty_score=node.get('novelty_score', 0.0),
                critic_score=node.get('critic_score', 0.0),
                final_score=node.get('final_score', 0.0),
                proposed_by_model=node.get('proposed_by_model', ''),
                proposed_at_epoch=node.get('proposed_at_epoch', 0),
                created_at=str(node.get('created_at', '')),
                reviewed_at=str(node.get('reviewed_at', '')) if node.get('reviewed_at') else None,
                promoted_at=str(node.get('promoted_at', '')) if node.get('promoted_at') else None,
                reviewer_id=node.get('reviewer_id'),
                review_notes=node.get('review_notes'),
                rollback_data=json.loads(node.get('rollback_data_json', 'null')),
            )

    def get_probationary_stats(self) -> Dict[str, Any]:
        """Get statistics about the probationary layer."""
        with self.driver.session() as session:
            # Count by status
            result = session.run("""
                MATCH (e:_ProbationaryEntry)
                RETURN e.status as status, e.action_type as action_type, count(*) as count
            """)

            stats = {
                'by_status': {},
                'by_action_type': {},
                'total': 0,
            }

            for record in result:
                status = record['status']
                action_type = record['action_type']
                count = record['count']

                stats['total'] += count
                stats['by_status'][status] = stats['by_status'].get(status, 0) + count
                stats['by_action_type'][action_type] = stats['by_action_type'].get(action_type, 0) + count

            # Get registry stats
            result = session.run("""
                MATCH (r:_ProbationaryRegistry {name: 'registry'})
                RETURN r.total_entries as total_entries,
                       r.total_promoted as total_promoted,
                       r.total_rejected as total_rejected
            """)

            record = result.single()
            if record:
                stats['total_entries'] = record['total_entries'] or 0
                stats['total_promoted'] = record['total_promoted'] or 0
                stats['total_rejected'] = record['total_rejected'] or 0
                stats['promotion_rate'] = (
                    stats['total_promoted'] / max(1, stats['total_entries'])
                )

            return stats

    # =========================================================================
    # Promotion and Rejection
    # =========================================================================

    def _can_auto_promote(self, entry: ProbationaryEntry) -> bool:
        """Check if entry can be auto-promoted."""
        # Never auto-promote types that require human review
        if entry.action_type in self.require_human_review_types:
            return False

        # Check score threshold
        return entry.final_score >= self.auto_promote_threshold

    def promote_to_main(
        self,
        entry_id: str,
        reviewer_id: Optional[str] = None,
        review_notes: Optional[str] = None,
        auto_promoted: bool = False,
    ) -> bool:
        """
        Promote a probationary entry to the main graph.

        Args:
            entry_id: Entry to promote
            reviewer_id: ID of reviewer (if human)
            review_notes: Notes from review
            auto_promoted: If True, this was auto-promoted

        Returns:
            True if promotion successful
        """
        entry = self.get_entry(entry_id)
        if not entry:
            logger.error(f"Entry not found: {entry_id}")
            return False

        if entry.status not in [ReviewStatus.PENDING, ReviewStatus.APPROVED]:
            logger.warning(f"Cannot promote entry with status: {entry.status}")
            return False

        action_type = entry.action_type

        with self.driver.session() as session:
            try:
                if action_type == ActionType.PROPOSE_EDGE.value:
                    self._promote_edge(session, entry)
                elif action_type == ActionType.ADD_NODE.value:
                    self._promote_node(session, entry)
                elif action_type == ActionType.UPDATE_NODE.value:
                    self._promote_update(session, entry)
                elif action_type == ActionType.DEPRECATE_NODE.value:
                    self._promote_deprecate(session, entry)

                # Update entry status
                session.run("""
                    MATCH (e:_ProbationaryEntry {entry_id: $entry_id})
                    SET e.status = 'promoted',
                        e.promoted_at = datetime(),
                        e.reviewer_id = $reviewer_id,
                        e.review_notes = $review_notes,
                        e.auto_promoted = $auto_promoted
                """,
                    entry_id=entry_id,
                    reviewer_id=reviewer_id or ('system' if auto_promoted else None),
                    review_notes=review_notes or ('Auto-promoted based on score' if auto_promoted else None),
                    auto_promoted=auto_promoted,
                )

                # Update registry
                self._update_registry_count('total_promoted', 1)

                logger.info(f"Promoted entry {entry_id} to main graph")
                return True

            except Exception as e:
                logger.error(f"Failed to promote {entry_id}: {e}")
                return False

    def _promote_edge(self, session, entry: ProbationaryEntry):
        """Promote edge to main graph."""
        rollback = entry.rollback_data or {}

        # Remove probationary marker
        session.run("""
            MATCH ()-[r {entry_id: $entry_id}]->()
            REMOVE r.probationary
            SET r.promoted_at = datetime()
        """, entry_id=entry.entry_id)

    def _promote_node(self, session, entry: ProbationaryEntry):
        """Promote node to main graph."""
        node_id = entry.action_data.get('created_node_id')
        if not node_id:
            raise ValueError("No created_node_id in entry")

        # Remove probationary marker from node
        session.run("""
            MATCH (n {id: $node_id})
            REMOVE n.probationary
            SET n.promoted_at = datetime()
        """, node_id=node_id)

        # Remove probationary marker from edges
        session.run("""
            MATCH (n {id: $node_id})-[r {parent_entry_id: $entry_id}]-()
            REMOVE r.probationary, r.parent_entry_id
            SET r.promoted_at = datetime()
        """, node_id=node_id, entry_id=entry.entry_id)

    def _promote_update(self, session, entry: ProbationaryEntry):
        """Promote update to main graph."""
        node_id = entry.action_data.get('node_id')
        updates = entry.action_data.get('property_updates', {})

        # Apply updates
        for key, value in updates.items():
            session.run(f"""
                MATCH (n {{id: $node_id}})
                SET n.`{key}` = $value
            """, node_id=node_id, value=value)

        # Clear probationary markers
        session.run("""
            MATCH (n {id: $node_id})
            REMOVE n._probationary_updates, n._probationary_entry_id, n._update_pending
            SET n.last_updated_at = datetime()
        """, node_id=node_id)

    def _promote_deprecate(self, session, entry: ProbationaryEntry):
        """Promote deprecation to main graph."""
        node_id = entry.action_data.get('node_id')
        replacement_id = entry.action_data.get('replacement_id')

        # Mark as deprecated
        session.run("""
            MATCH (n {id: $node_id})
            SET n.deprecated = true,
                n.deprecated_at = datetime(),
                n.replacement_id = $replacement_id
            REMOVE n._deprecation_pending, n._deprecation_entry_id, n._replacement_id
        """, node_id=node_id, replacement_id=replacement_id)

    def reject_proposal(
        self,
        entry_id: str,
        reason: str,
        reviewer_id: Optional[str] = None,
    ) -> bool:
        """
        Reject a probationary entry.

        Args:
            entry_id: Entry to reject
            reason: Reason for rejection
            reviewer_id: ID of reviewer

        Returns:
            True if rejection successful
        """
        entry = self.get_entry(entry_id)
        if not entry:
            logger.error(f"Entry not found: {entry_id}")
            return False

        action_type = entry.action_type

        with self.driver.session() as session:
            try:
                # Rollback based on action type
                if action_type == ActionType.PROPOSE_EDGE.value:
                    self._rollback_edge(session, entry)
                elif action_type == ActionType.ADD_NODE.value:
                    self._rollback_node(session, entry)
                elif action_type == ActionType.UPDATE_NODE.value:
                    self._rollback_update(session, entry)
                elif action_type == ActionType.DEPRECATE_NODE.value:
                    self._rollback_deprecate(session, entry)

                # Update entry status
                session.run("""
                    MATCH (e:_ProbationaryEntry {entry_id: $entry_id})
                    SET e.status = 'rejected',
                        e.reviewed_at = datetime(),
                        e.reviewer_id = $reviewer_id,
                        e.review_notes = $reason
                """,
                    entry_id=entry_id,
                    reviewer_id=reviewer_id,
                    reason=reason,
                )

                # Update registry
                self._update_registry_count('total_rejected', 1)

                logger.info(f"Rejected entry {entry_id}: {reason}")
                return True

            except Exception as e:
                logger.error(f"Failed to reject {entry_id}: {e}")
                return False

    def _rollback_edge(self, session, entry: ProbationaryEntry):
        """Rollback (delete) a probationary edge."""
        session.run("""
            MATCH ()-[r {entry_id: $entry_id}]->()
            DELETE r
        """, entry_id=entry.entry_id)

    def _rollback_node(self, session, entry: ProbationaryEntry):
        """Rollback (delete) a probationary node and its edges."""
        node_id = entry.action_data.get('created_node_id')
        if not node_id:
            return

        # Delete edges first
        session.run("""
            MATCH (n {id: $node_id})-[r]-()
            DELETE r
        """, node_id=node_id)

        # Delete node
        session.run("""
            MATCH (n {id: $node_id})
            DELETE n
        """, node_id=node_id)

    def _rollback_update(self, session, entry: ProbationaryEntry):
        """Rollback probationary update markers."""
        node_id = entry.action_data.get('node_id')

        session.run("""
            MATCH (n {id: $node_id})
            REMOVE n._probationary_updates, n._probationary_entry_id, n._update_pending
        """, node_id=node_id)

    def _rollback_deprecate(self, session, entry: ProbationaryEntry):
        """Rollback deprecation markers."""
        node_id = entry.action_data.get('node_id')

        session.run("""
            MATCH (n {id: $node_id})
            REMOVE n._deprecation_pending, n._deprecation_entry_id, n._replacement_id
        """, node_id=node_id)

    # =========================================================================
    # Utility Methods
    # =========================================================================

    def _update_registry_count(self, field: str, delta: int):
        """Update a count in the registry."""
        with self.driver.session() as session:
            session.run(f"""
                MATCH (r:_ProbationaryRegistry {{name: 'registry'}})
                SET r.{field} = coalesce(r.{field}, 0) + $delta
            """, delta=delta)

    def cleanup_expired(self) -> int:
        """Clean up expired probationary entries."""
        with self.driver.session() as session:
            result = session.run("""
                MATCH (e:_ProbationaryEntry)
                WHERE e.status = 'pending'
                AND e.created_at < datetime() - duration({hours: $ttl_hours})
                WITH e
                MATCH (e)
                SET e.status = 'rejected',
                    e.review_notes = 'Auto-rejected: TTL expired'
                RETURN count(e) as expired_count
            """, ttl_hours=self.probationary_ttl_hours)

            record = result.single()
            count = record['expired_count'] if record else 0

            if count > 0:
                logger.info(f"Cleaned up {count} expired probationary entries")
                self._update_registry_count('total_rejected', count)

            return count

    def bulk_promote(
        self,
        entry_ids: List[str],
        reviewer_id: Optional[str] = None,
    ) -> Tuple[int, int]:
        """
        Bulk promote multiple entries.

        Returns:
            Tuple of (successful, failed) counts
        """
        successful = 0
        failed = 0

        for entry_id in entry_ids:
            if self.promote_to_main(entry_id, reviewer_id=reviewer_id):
                successful += 1
            else:
                failed += 1

        return successful, failed

    def bulk_reject(
        self,
        entry_ids: List[str],
        reason: str,
        reviewer_id: Optional[str] = None,
    ) -> Tuple[int, int]:
        """
        Bulk reject multiple entries.

        Returns:
            Tuple of (successful, failed) counts
        """
        successful = 0
        failed = 0

        for entry_id in entry_ids:
            if self.reject_proposal(entry_id, reason, reviewer_id=reviewer_id):
                successful += 1
            else:
                failed += 1

        return successful, failed


# =============================================================================
# Convenience Functions
# =============================================================================

def create_probationary_manager(
    neo4j_uri: str,
    neo4j_user: str,
    neo4j_password: str,
    **kwargs,
) -> ProbationaryLayerManager:
    """
    Create a ProbationaryLayerManager with Neo4j connection.

    Args:
        neo4j_uri: Neo4j connection URI
        neo4j_user: Neo4j username
        neo4j_password: Neo4j password
        **kwargs: Additional arguments for ProbationaryLayerManager

    Returns:
        Configured ProbationaryLayerManager
    """
    from neo4j import GraphDatabase

    driver = GraphDatabase.driver(neo4j_uri, auth=(neo4j_user, neo4j_password))
    return ProbationaryLayerManager(driver, **kwargs)


# =============================================================================
# CLI for Testing
# =============================================================================

def main():
    """CLI for testing probationary layer operations."""
    import argparse
    import os
    from dotenv import load_dotenv

    load_dotenv('../.env')
    load_dotenv('../../.env')

    parser = argparse.ArgumentParser(description='Probationary Layer Manager CLI')
    parser.add_argument('--stats', action='store_true', help='Show statistics')
    parser.add_argument('--pending', action='store_true', help='List pending entries')
    parser.add_argument('--promote', type=str, help='Promote entry by ID')
    parser.add_argument('--reject', type=str, help='Reject entry by ID')
    parser.add_argument('--reason', type=str, default='Rejected via CLI', help='Rejection reason')
    parser.add_argument('--cleanup', action='store_true', help='Cleanup expired entries')
    parser.add_argument('--limit', type=int, default=20, help='Limit for pending list')

    args = parser.parse_args()

    # Connect to Neo4j
    neo4j_uri = os.getenv('NEO4J_URI', 'bolt://localhost:7687')
    neo4j_user = os.getenv('NEO4J_USERNAME', 'neo4j')
    neo4j_password = os.getenv('NEO4J_PASSWORD', '')

    manager = create_probationary_manager(neo4j_uri, neo4j_user, neo4j_password)

    if args.stats:
        stats = manager.get_probationary_stats()
        print("\n=== Probationary Layer Statistics ===")
        print(f"Total entries: {stats.get('total_entries', 0)}")
        print(f"Total promoted: {stats.get('total_promoted', 0)}")
        print(f"Total rejected: {stats.get('total_rejected', 0)}")
        print(f"Promotion rate: {stats.get('promotion_rate', 0):.1%}")
        print("\nBy status:")
        for status, count in stats.get('by_status', {}).items():
            print(f"  {status}: {count}")
        print("\nBy action type:")
        for action_type, count in stats.get('by_action_type', {}).items():
            print(f"  {action_type}: {count}")

    elif args.pending:
        entries = manager.get_pending_review(limit=args.limit)
        print(f"\n=== Pending Review ({len(entries)} entries) ===")
        for entry in entries:
            print(f"\n{entry.entry_id}:")
            print(f"  Type: {entry.action_type}")
            print(f"  Score: {entry.final_score:.3f}")
            print(f"  Created: {entry.created_at}")

    elif args.promote:
        if manager.promote_to_main(args.promote, reviewer_id='cli_user'):
            print(f"Successfully promoted: {args.promote}")
        else:
            print(f"Failed to promote: {args.promote}")

    elif args.reject:
        if manager.reject_proposal(args.reject, args.reason, reviewer_id='cli_user'):
            print(f"Successfully rejected: {args.reject}")
        else:
            print(f"Failed to reject: {args.reject}")

    elif args.cleanup:
        count = manager.cleanup_expired()
        print(f"Cleaned up {count} expired entries")

    else:
        parser.print_help()


if __name__ == '__main__':
    main()
