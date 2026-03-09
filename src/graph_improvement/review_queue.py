"""
Phase 7: Triaged Review Queue with Economic Prioritization

Key Innovation: Priority queue based on expected value, not FIFO.
This reduces human review cost without lowering epistemic standards.

Priority factors:
- Graph impact potential (0-0.4): High-degree nodes are more impactful
- Downstream dependencies (0-0.3): Nodes referenced by many others are critical
- Uncertainty reduction potential (0-0.2): Gap-filling is valuable
- Batch approval eligibility (-0.1): Low-impact items can be batched
"""

import json
import logging
import heapq
from dataclasses import dataclass, field, asdict
from datetime import datetime
from enum import Enum
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Set
from collections import defaultdict

from src.graph_improvement.action_schema import (
    BaseGraphAction, ProposeEdgeAction, AddNodeAction, UpdateNodeAction,
    SplitNodeAction, MergeNodesAction, ReTypeNodeAction, DeprecateNodeAction,
    ProposalStatus
)

logger = logging.getLogger(__name__)


class ReviewDecision(str, Enum):
    """Possible decisions for a review item."""
    PENDING = "pending"
    APPROVED = "approved"
    REJECTED = "rejected"
    DEFERRED = "deferred"  # Need more information
    BATCH_APPROVED = "batch_approved"  # Auto-approved as low-impact


class ReviewUrgency(str, Enum):
    """Urgency levels for review items."""
    CRITICAL = "critical"      # Review immediately (high impact, potential issues)
    HIGH = "high"              # Review soon (structural changes)
    NORMAL = "normal"          # Standard review queue
    LOW = "low"                # Can be batched
    BATCH_ELIGIBLE = "batch"   # Safe for batch approval


@dataclass
class ReviewItem:
    """An item in the review queue."""
    item_id: str
    action: BaseGraphAction
    priority: float  # Higher = review sooner
    urgency: ReviewUrgency

    # Validation context
    validation_scores: Dict[str, float] = field(default_factory=dict)
    gating_results: Dict[str, Any] = field(default_factory=dict)
    regret_estimate: float = 0.0

    # Priority breakdown
    priority_breakdown: Dict[str, float] = field(default_factory=dict)

    # Timestamps
    created_at: datetime = field(default_factory=datetime.now)
    reviewed_at: Optional[datetime] = None

    # Review state
    decision: ReviewDecision = ReviewDecision.PENDING
    reviewer_notes: str = ""

    # Grouping for batch review
    batch_group: Optional[str] = None  # Similar items can be grouped

    def __lt__(self, other: 'ReviewItem') -> bool:
        """For heap ordering - higher priority comes first (negative for min-heap)."""
        return self.priority > other.priority

    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary for serialization."""
        return {
            'item_id': self.item_id,
            'action': asdict(self.action),
            'action_type': self.action.action_type,
            'priority': self.priority,
            'urgency': self.urgency.value,
            'validation_scores': self.validation_scores,
            'gating_results': self.gating_results,
            'regret_estimate': self.regret_estimate,
            'priority_breakdown': self.priority_breakdown,
            'created_at': self.created_at.isoformat(),
            'reviewed_at': self.reviewed_at.isoformat() if self.reviewed_at else None,
            'decision': self.decision.value,
            'reviewer_notes': self.reviewer_notes,
            'batch_group': self.batch_group
        }


@dataclass
class BatchGroup:
    """A group of similar items for batch review."""
    group_id: str
    group_type: str  # e.g., "edge_same_type", "node_same_type"
    items: List[str] = field(default_factory=list)  # item_ids
    common_attributes: Dict[str, Any] = field(default_factory=dict)

    @property
    def size(self) -> int:
        return len(self.items)


class GraphContext:
    """Context for computing review priorities (queries the graph)."""

    def __init__(self, driver=None):
        """Initialize with optional Neo4j driver."""
        self.driver = driver
        self._dependency_cache: Dict[str, int] = {}
        self._gap_cache: Set[str] = set()

    def count_downstream_dependencies(self, node_id: str) -> int:
        """Count nodes that depend on this node."""
        if node_id in self._dependency_cache:
            return self._dependency_cache[node_id]

        if not self.driver:
            return 0

        try:
            with self.driver.session() as session:
                # Count nodes that reference this node via any relationship
                result = session.run("""
                    MATCH (n)-[r]->(target {id: $node_id})
                    RETURN count(DISTINCT n) as downstream
                """, node_id=node_id)
                count = result.single()['downstream']
                self._dependency_cache[node_id] = count
                return count
        except Exception as e:
            logger.warning(f"Failed to count dependencies for {node_id}: {e}")
            return 0

    def is_identified_gap(self, action: BaseGraphAction) -> bool:
        """Check if this action addresses an identified gap in the graph."""
        # Check if action references a known gap
        if hasattr(action, 'fills_gap') and action.fills_gap:
            return True

        # Check justification for gap-filling language
        justification = getattr(action, 'justification', '')
        gap_indicators = [
            'missing', 'gap', 'incomplete', 'lacks',
            'no existing', 'not connected', 'orphan'
        ]
        return any(ind in justification.lower() for ind in gap_indicators)

    def get_node_degree(self, node_id: str) -> int:
        """Get the degree (number of connections) of a node."""
        if not self.driver:
            return 0

        try:
            with self.driver.session() as session:
                result = session.run("""
                    MATCH (n {id: $node_id})-[r]-()
                    RETURN count(r) as degree
                """, node_id=node_id)
                return result.single()['degree']
        except Exception:
            return 0

    def get_type_frequency(self, node_type: str) -> int:
        """Get the frequency of a node type in the graph."""
        if not self.driver:
            return 100  # Default assumption

        try:
            with self.driver.session() as session:
                result = session.run(f"""
                    MATCH (n:{node_type})
                    RETURN count(n) as freq
                """)
                return result.single()['freq']
        except Exception:
            return 100


class TriagedReviewQueue:
    """
    Priority queue for human review based on expected value, not FIFO.

    Key Features:
    - Economic prioritization by impact potential
    - Batch approval for low-impact items
    - Grouping of similar items for efficient review
    - Persistence to JSON for cross-session continuity
    """

    # Priority weights
    IMPACT_WEIGHT = 0.40      # Graph impact potential
    DEPENDENCY_WEIGHT = 0.30  # Downstream dependencies
    GAP_FILL_WEIGHT = 0.20    # Uncertainty reduction potential
    BATCH_PENALTY = 0.10      # Penalty for batch-eligible items

    # Batch thresholds
    LOW_IMPACT_THRESHOLD = 0.25  # Items below this can be batch-approved
    BATCH_SIZE = 10              # Default batch size for review

    def __init__(self, graph_context: Optional[GraphContext] = None,
                 persistence_path: Optional[Path] = None):
        """
        Initialize the review queue.

        Args:
            graph_context: Context for graph queries
            persistence_path: Path to persist queue state
        """
        self.graph_context = graph_context or GraphContext()
        self.persistence_path = persistence_path

        # Main queue (heap)
        self._queue: List[ReviewItem] = []

        # Index by item_id for fast lookup
        self._items: Dict[str, ReviewItem] = {}

        # Batch groups
        self._batch_groups: Dict[str, BatchGroup] = {}

        # Statistics
        self._stats = {
            'total_added': 0,
            'total_approved': 0,
            'total_rejected': 0,
            'total_batch_approved': 0,
            'total_deferred': 0
        }

        # Load from persistence if available
        if persistence_path and persistence_path.exists():
            self._load_from_file()

    def add_item(self, action: BaseGraphAction,
                 validation_scores: Dict[str, float],
                 gating_results: Dict[str, Any],
                 regret_estimate: float = 0.0,
                 item_id: Optional[str] = None) -> str:
        """
        Add an action to the review queue.

        Args:
            action: The action requiring review
            validation_scores: Scores from validators
            gating_results: Results from gating pipeline
            regret_estimate: Estimated future cleanup cost
            item_id: Optional explicit ID

        Returns:
            The item ID
        """
        # Generate item ID if not provided
        if item_id is None:
            item_id = f"review_{datetime.now().strftime('%Y%m%d_%H%M%S')}_{self._stats['total_added']}"

        # Compute priority
        priority, breakdown = self.compute_priority(action, validation_scores, regret_estimate)

        # Determine urgency
        urgency = self._determine_urgency(action, priority, validation_scores)

        # Create review item
        item = ReviewItem(
            item_id=item_id,
            action=action,
            priority=priority,
            urgency=urgency,
            validation_scores=validation_scores,
            gating_results=gating_results,
            regret_estimate=regret_estimate,
            priority_breakdown=breakdown
        )

        # Add to structures
        self._items[item_id] = item
        heapq.heappush(self._queue, item)

        # Try to assign to batch group
        self._assign_batch_group(item)

        self._stats['total_added'] += 1

        logger.info(f"Added review item {item_id}: priority={priority:.3f}, urgency={urgency.value}")

        return item_id

    def compute_priority(self, action: BaseGraphAction,
                        validation_scores: Dict[str, float],
                        regret_estimate: float = 0.0) -> Tuple[float, Dict[str, float]]:
        """
        Compute priority for an action. Higher = review sooner.

        Args:
            action: The action to prioritize
            validation_scores: Scores from validation pipeline
            regret_estimate: Future cleanup cost estimate

        Returns:
            (priority, breakdown_dict)
        """
        breakdown = {}
        priority = 0.0

        # 1. Graph impact potential (0-0.4)
        impact = self._compute_impact_score(action)
        breakdown['impact'] = impact
        priority += self.IMPACT_WEIGHT * impact

        # 2. Downstream dependencies (0-0.3)
        dependency = self._compute_dependency_score(action)
        breakdown['dependency'] = dependency
        priority += self.DEPENDENCY_WEIGHT * dependency

        # 3. Uncertainty reduction potential (0-0.2)
        gap_fill = 1.0 if self.graph_context.is_identified_gap(action) else 0.0
        breakdown['gap_fill'] = gap_fill
        priority += self.GAP_FILL_WEIGHT * gap_fill

        # 4. Batch eligibility penalty (-0.1)
        if self._is_batch_eligible(action, validation_scores):
            breakdown['batch_penalty'] = -self.BATCH_PENALTY
            priority -= self.BATCH_PENALTY
        else:
            breakdown['batch_penalty'] = 0.0

        # 5. Regret adjustment - high regret increases priority
        regret_boost = regret_estimate * 0.2  # Up to 0.2 boost for high regret
        breakdown['regret_boost'] = regret_boost
        priority += regret_boost

        # 6. Validation score adjustment - lower scores need more attention
        avg_validation = sum(validation_scores.values()) / max(1, len(validation_scores))
        uncertainty_boost = (1.0 - avg_validation) * 0.15
        breakdown['uncertainty_boost'] = uncertainty_boost
        priority += uncertainty_boost

        breakdown['total'] = priority

        return priority, breakdown

    def _compute_impact_score(self, action: BaseGraphAction) -> float:
        """Compute graph impact potential (0-1)."""
        action_type = action.action_type

        if action_type == "add_node":
            # Impact based on proposed edges
            edge_count = len(getattr(action, 'proposed_edges', []))
            return min(1.0, edge_count / 10)

        elif action_type in ("split_node", "merge_nodes", "retype_node"):
            # Structural changes are always high-impact
            return 0.85

        elif action_type == "deprecate_node":
            # Deprecation impact depends on replacement
            has_replacement = getattr(action, 'replacement_id', None) is not None
            return 0.7 if has_replacement else 0.9

        elif action_type == "update_node":
            # Updates have moderate impact
            return 0.5

        elif action_type == "propose_edge":
            # Edge impact based on node degrees
            source_id = getattr(action, 'source_node_id', '')
            target_id = getattr(action, 'target_node_id', '')
            source_degree = self.graph_context.get_node_degree(source_id)
            target_degree = self.graph_context.get_node_degree(target_id)
            avg_degree = (source_degree + target_degree) / 2
            return min(1.0, avg_degree / 20)

        return 0.5  # Default

    def _compute_dependency_score(self, action: BaseGraphAction) -> float:
        """Compute downstream dependency score (0-1)."""
        # Get the primary node being affected
        node_id = None

        if hasattr(action, 'node_id'):
            node_id = action.node_id
        elif hasattr(action, 'source_node_id'):
            node_id = action.source_node_id
        elif hasattr(action, 'node_ids'):
            # For merge, use first node
            node_ids = getattr(action, 'node_ids', [])
            node_id = node_ids[0] if node_ids else None

        if not node_id:
            return 0.0

        downstream = self.graph_context.count_downstream_dependencies(node_id)
        return min(1.0, downstream / 50)

    def _is_batch_eligible(self, action: BaseGraphAction,
                          validation_scores: Dict[str, float]) -> bool:
        """Check if action is eligible for batch approval."""
        # Only edges can be batch-eligible
        if action.action_type != "propose_edge":
            return False

        # Must have high validation scores
        avg_score = sum(validation_scores.values()) / max(1, len(validation_scores))
        if avg_score < 0.85:
            return False

        # Must have high confidence
        confidence = getattr(action, 'confidence', 0.0)
        if confidence < 0.80:
            return False

        return True

    def _determine_urgency(self, action: BaseGraphAction,
                          priority: float,
                          validation_scores: Dict[str, float]) -> ReviewUrgency:
        """Determine urgency level for an item."""
        # Critical: structural changes with concerns
        if action.action_type in ("split_node", "merge_nodes", "deprecate_node"):
            avg_score = sum(validation_scores.values()) / max(1, len(validation_scores))
            if avg_score < 0.7:
                return ReviewUrgency.CRITICAL
            return ReviewUrgency.HIGH

        # High: node changes
        if action.action_type in ("add_node", "retype_node", "update_node"):
            return ReviewUrgency.HIGH

        # Batch-eligible
        if self._is_batch_eligible(action, validation_scores):
            return ReviewUrgency.BATCH_ELIGIBLE

        # Normal/Low based on priority
        if priority >= 0.5:
            return ReviewUrgency.NORMAL
        elif priority >= 0.25:
            return ReviewUrgency.LOW
        else:
            return ReviewUrgency.BATCH_ELIGIBLE

    def _assign_batch_group(self, item: ReviewItem) -> None:
        """Assign item to a batch group if applicable."""
        if item.urgency != ReviewUrgency.BATCH_ELIGIBLE:
            return

        action = item.action

        # Create group key based on action characteristics
        if action.action_type == "propose_edge":
            rel_type = getattr(action, 'relationship_type', 'unknown')
            group_key = f"edge_{rel_type}"
        else:
            return  # Only edges can be batched

        # Get or create batch group
        if group_key not in self._batch_groups:
            self._batch_groups[group_key] = BatchGroup(
                group_id=group_key,
                group_type="edge_same_type",
                common_attributes={'relationship_type': rel_type}
            )

        self._batch_groups[group_key].items.append(item.item_id)
        item.batch_group = group_key

    def get_next_batch(self, batch_size: Optional[int] = None) -> List[ReviewItem]:
        """
        Get next batch of items to review, sorted by priority.

        Args:
            batch_size: Number of items to retrieve (default: BATCH_SIZE)

        Returns:
            List of review items
        """
        batch_size = batch_size or self.BATCH_SIZE

        # Get pending items sorted by priority
        pending = [item for item in self._items.values()
                   if item.decision == ReviewDecision.PENDING]
        pending.sort(key=lambda x: -x.priority)

        return pending[:batch_size]

    def get_by_urgency(self, urgency: ReviewUrgency,
                       limit: int = 10) -> List[ReviewItem]:
        """Get pending items by urgency level."""
        return [
            item for item in self._items.values()
            if item.urgency == urgency and item.decision == ReviewDecision.PENDING
        ][:limit]

    def get_batch_group(self, group_id: str) -> Optional[BatchGroup]:
        """Get a batch group by ID."""
        return self._batch_groups.get(group_id)

    def get_batch_groups(self) -> List[BatchGroup]:
        """Get all batch groups with pending items."""
        return [
            group for group in self._batch_groups.values()
            if any(self._items.get(item_id, ReviewItem("", None, 0, ReviewUrgency.LOW)).decision == ReviewDecision.PENDING
                   for item_id in group.items)
        ]

    def approve(self, item_id: str, notes: str = "") -> bool:
        """Approve a review item."""
        if item_id not in self._items:
            logger.warning(f"Item {item_id} not found in queue")
            return False

        item = self._items[item_id]
        item.decision = ReviewDecision.APPROVED
        item.reviewed_at = datetime.now()
        item.reviewer_notes = notes

        self._stats['total_approved'] += 1

        logger.info(f"Approved review item {item_id}")
        return True

    def reject(self, item_id: str, notes: str = "") -> bool:
        """Reject a review item."""
        if item_id not in self._items:
            logger.warning(f"Item {item_id} not found in queue")
            return False

        item = self._items[item_id]
        item.decision = ReviewDecision.REJECTED
        item.reviewed_at = datetime.now()
        item.reviewer_notes = notes

        self._stats['total_rejected'] += 1

        logger.info(f"Rejected review item {item_id}")
        return True

    def defer(self, item_id: str, notes: str = "") -> bool:
        """Defer a review item (need more information)."""
        if item_id not in self._items:
            logger.warning(f"Item {item_id} not found in queue")
            return False

        item = self._items[item_id]
        item.decision = ReviewDecision.DEFERRED
        item.reviewed_at = datetime.now()
        item.reviewer_notes = notes

        self._stats['total_deferred'] += 1

        logger.info(f"Deferred review item {item_id}")
        return True

    def batch_approve_low_impact(self, threshold: Optional[float] = None) -> int:
        """
        Auto-approve low-impact items below threshold.

        Args:
            threshold: Priority threshold (default: LOW_IMPACT_THRESHOLD)

        Returns:
            Number of items batch-approved
        """
        threshold = threshold or self.LOW_IMPACT_THRESHOLD

        low_impact = [
            item for item in self._items.values()
            if item.priority < threshold
            and item.decision == ReviewDecision.PENDING
            and item.urgency == ReviewUrgency.BATCH_ELIGIBLE
        ]

        count = 0
        for item in low_impact:
            item.decision = ReviewDecision.BATCH_APPROVED
            item.reviewed_at = datetime.now()
            item.reviewer_notes = f"Batch-approved (priority {item.priority:.3f} < {threshold})"
            count += 1

        self._stats['total_batch_approved'] += count

        if count > 0:
            logger.info(f"Batch-approved {count} low-impact items (threshold={threshold})")

        return count

    def batch_approve_group(self, group_id: str, notes: str = "") -> int:
        """
        Approve all items in a batch group.

        Args:
            group_id: The batch group ID
            notes: Review notes

        Returns:
            Number of items approved
        """
        if group_id not in self._batch_groups:
            logger.warning(f"Batch group {group_id} not found")
            return 0

        group = self._batch_groups[group_id]
        count = 0

        for item_id in group.items:
            if item_id in self._items:
                item = self._items[item_id]
                if item.decision == ReviewDecision.PENDING:
                    item.decision = ReviewDecision.BATCH_APPROVED
                    item.reviewed_at = datetime.now()
                    item.reviewer_notes = notes or f"Batch-approved as part of group {group_id}"
                    count += 1

        self._stats['total_batch_approved'] += count

        logger.info(f"Batch-approved {count} items in group {group_id}")
        return count

    def get_approved_actions(self) -> List[BaseGraphAction]:
        """Get all approved actions (for promotion to graph)."""
        return [
            item.action for item in self._items.values()
            if item.decision in (ReviewDecision.APPROVED, ReviewDecision.BATCH_APPROVED)
        ]

    def get_stats(self) -> Dict[str, Any]:
        """Get queue statistics."""
        pending = sum(1 for item in self._items.values()
                     if item.decision == ReviewDecision.PENDING)

        urgency_counts = defaultdict(int)
        for item in self._items.values():
            if item.decision == ReviewDecision.PENDING:
                urgency_counts[item.urgency.value] += 1

        return {
            **self._stats,
            'pending': pending,
            'queue_size': len(self._items),
            'batch_groups': len(self._batch_groups),
            'urgency_distribution': dict(urgency_counts)
        }

    def save_to_file(self, path: Optional[Path] = None) -> None:
        """Save queue state to JSON file."""
        path = path or self.persistence_path
        if path is None:
            logger.warning("No persistence path specified")
            return

        data = {
            'items': {
                item_id: item.to_dict()
                for item_id, item in self._items.items()
            },
            'batch_groups': {
                group_id: asdict(group)
                for group_id, group in self._batch_groups.items()
            },
            'stats': self._stats,
            'saved_at': datetime.now().isoformat()
        }

        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, 'w') as f:
            json.dump(data, f, indent=2, default=str)

        logger.info(f"Saved review queue to {path}")

    def _load_from_file(self) -> None:
        """Load queue state from JSON file."""
        if not self.persistence_path or not self.persistence_path.exists():
            return

        try:
            with open(self.persistence_path, 'r') as f:
                data = json.load(f)

            # Load stats
            self._stats.update(data.get('stats', {}))

            # Load batch groups
            for group_id, group_data in data.get('batch_groups', {}).items():
                self._batch_groups[group_id] = BatchGroup(**group_data)

            logger.info(f"Loaded review queue from {self.persistence_path}")
            logger.info(f"Queue stats: {self._stats}")

        except Exception as e:
            logger.error(f"Failed to load review queue: {e}")

    def clear_completed(self) -> int:
        """Remove all completed (non-pending) items from queue."""
        completed_ids = [
            item_id for item_id, item in self._items.items()
            if item.decision != ReviewDecision.PENDING
        ]

        for item_id in completed_ids:
            del self._items[item_id]

        # Rebuild heap
        self._queue = [item for item in self._items.values()]
        heapq.heapify(self._queue)

        logger.info(f"Cleared {len(completed_ids)} completed items")
        return len(completed_ids)

    def __len__(self) -> int:
        """Return number of pending items."""
        return sum(1 for item in self._items.values()
                   if item.decision == ReviewDecision.PENDING)

    def __repr__(self) -> str:
        stats = self.get_stats()
        return f"TriagedReviewQueue(pending={stats['pending']}, total={stats['queue_size']})"


class ReviewQueueReporter:
    """Generate reports from the review queue."""

    def __init__(self, queue: TriagedReviewQueue):
        self.queue = queue

    def generate_summary(self) -> str:
        """Generate a summary report."""
        stats = self.queue.get_stats()

        lines = [
            "=" * 60,
            "REVIEW QUEUE SUMMARY",
            "=" * 60,
            "",
            f"Queue Size: {stats['queue_size']}",
            f"  - Pending: {stats['pending']}",
            f"  - Approved: {stats['total_approved']}",
            f"  - Rejected: {stats['total_rejected']}",
            f"  - Batch Approved: {stats['total_batch_approved']}",
            f"  - Deferred: {stats['total_deferred']}",
            "",
            "Urgency Distribution:",
        ]

        for urgency, count in stats['urgency_distribution'].items():
            lines.append(f"  - {urgency}: {count}")

        lines.extend([
            "",
            f"Batch Groups: {stats['batch_groups']}",
            "=" * 60
        ])

        return "\n".join(lines)

    def generate_review_manifest(self, batch_size: int = 20) -> str:
        """Generate a manifest for human reviewers."""
        batch = self.queue.get_next_batch(batch_size)

        lines = [
            "=" * 60,
            "REVIEW MANIFEST",
            f"Generated: {datetime.now().isoformat()}",
            "=" * 60,
            ""
        ]

        # Group by urgency
        by_urgency = defaultdict(list)
        for item in batch:
            by_urgency[item.urgency].append(item)

        for urgency in [ReviewUrgency.CRITICAL, ReviewUrgency.HIGH,
                        ReviewUrgency.NORMAL, ReviewUrgency.LOW]:
            items = by_urgency.get(urgency, [])
            if not items:
                continue

            lines.append(f"\n## {urgency.value.upper()} URGENCY ({len(items)} items)")
            lines.append("-" * 40)

            for item in items:
                action = item.action
                lines.extend([
                    f"\nID: {item.item_id}",
                    f"Type: {action.action_type}",
                    f"Priority: {item.priority:.3f}",
                    f"Regret Estimate: {item.regret_estimate:.3f}",
                    f"Justification: {getattr(action, 'justification', 'N/A')[:100]}...",
                    ""
                ])

        # Show batch groups
        batch_groups = self.queue.get_batch_groups()
        if batch_groups:
            lines.append("\n## BATCH GROUPS (can be reviewed together)")
            lines.append("-" * 40)
            for group in batch_groups:
                lines.append(f"\nGroup: {group.group_id} ({group.size} items)")
                lines.append(f"Common: {group.common_attributes}")

        return "\n".join(lines)


# Convenience functions
def create_review_queue(driver=None, persistence_path: Optional[str] = None) -> TriagedReviewQueue:
    """Create a review queue with optional Neo4j connection."""
    context = GraphContext(driver)
    path = Path(persistence_path) if persistence_path else None
    return TriagedReviewQueue(graph_context=context, persistence_path=path)


if __name__ == "__main__":
    # Test the review queue
    logging.basicConfig(level=logging.INFO)

    # Create queue
    queue = TriagedReviewQueue()

    # Add some test items
    from src.graph_improvement.action_schema import ProposeEdgeAction, AddNodeAction

    # Test edge action
    edge_action = ProposeEdgeAction(
        source_node_id="node_1",
        target_node_id="node_2",
        relationship_type="SUPPORTS",
        confidence=0.85,
        justification="Evidence supports this claim",
        evidence_ids=["ev1", "ev2"]
    )

    queue.add_item(
        action=edge_action,
        validation_scores={'schema': 1.0, 'semantic': 0.85, 'hallucination': 1.0},
        gating_results={'passed': True},
        regret_estimate=0.15
    )

    # Test node action
    node_action = AddNodeAction(
        node_type="Claim",
        properties={'content': 'Test claim', 'claim_type': 'empirical'},
        source_doc_id="doc_1",
        source_location="p. 42",
        extraction_confidence=0.9,
        proposed_edges=[{'target': 'node_3', 'type': 'SUPPORTS'}],
        justification="Fills gap in reasoning chain"
    )

    queue.add_item(
        action=node_action,
        validation_scores={'schema': 1.0, 'semantic': 0.75, 'hallucination': 0.95},
        gating_results={'passed': True},
        regret_estimate=0.25
    )

    # Print stats
    print(queue.get_stats())

    # Generate report
    reporter = ReviewQueueReporter(queue)
    print(reporter.generate_summary())
