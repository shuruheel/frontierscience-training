"""
Phase 7: Drift Controller with Semantic Drift Detection

Extended drift controller for graph self-improvement with:
- Structural drift metrics (from P3)
- Semantic drift metrics (NEW): centroid shift, KL divergence, contradiction topology
- Node metrics: orphan rate, duplicate rate, action type entropy
- Confidence trajectory tracking

Key Innovation: Graphs rot semantically before structurally.
Semantic drift catches meaning changes before topology breakdown.

Forked from: p3_drift_controller.py
"""

import math
import logging
from dataclasses import dataclass, field
from typing import Dict, Any, List, Optional, Set, Tuple
from datetime import datetime
from collections import defaultdict
from enum import Enum

logger = logging.getLogger(__name__)

# Import action schema
from src.graph_improvement.action_schema import ActionType


# ==============================================================================
# Configuration
# ==============================================================================

@dataclass
class DriftThresholds:
    """Thresholds for drift detection.

    Structural Drift (from P3):
        - edge_density_increase: Max fractional increase in total edges
        - single_type_increase: Max fractional increase for any edge type
        - confidence_shift: Max Wasserstein distance in confidence distribution
        - self_reinforcement_rate: Max rate of self-referential proposals

    Semantic Drift (NEW):
        - centroid_shift: Max embedding centroid shift per node type
        - kl_divergence: Max KL divergence in relationship distribution
        - contradiction_topology_rate: Max new contradiction rate per epoch

    Node Metrics:
        - orphan_rate: Max rate of orphan nodes created
        - duplicate_rate: Max rate of duplicate nodes detected
        - node_type_entropy: Minimum entropy (prevent node type collapse)
        - action_type_entropy: Minimum entropy (prevent action type collapse)
    """
    # Structural drift
    edge_density_increase: float = 0.20
    single_type_increase: float = 0.50
    confidence_shift: float = 0.15
    self_reinforcement_rate: float = 0.30

    # Semantic drift (NEW)
    centroid_shift: float = 0.15  # Max embedding centroid shift per type
    kl_divergence: float = 0.20  # Max KL divergence in relationship dist
    contradiction_topology_rate: float = 0.05  # Max new contradiction rate per epoch

    # Node metrics
    orphan_rate: float = 0.05  # Max 5% orphans
    duplicate_rate: float = 0.10  # Max 10% duplicates
    node_type_entropy: float = 0.3  # Min entropy (prevent collapse)
    action_type_entropy: float = 0.4  # Min entropy (diverse action types)

    # Speculative layer thresholds (NEW - work without main graph writes)
    speculative_duplication_ratio: float = 0.60  # Max 60% duplicates (hard)
    speculative_type_concentration: float = 0.70  # Max 70% single type (soft)
    speculative_centroid_shift: float = 0.25  # Max semantic shift (soft)
    speculative_action_entropy: float = 0.30  # Min action type entropy (hard)

    # Probationary layer thresholds (NEW - temporal validation)
    probationary_contradiction_rate: float = 0.0  # Zero tolerance (hard)
    probationary_survival_rate_7d: float = 0.80  # Min 80% survival at 7 days (soft)
    probationary_rollback_rate: float = 0.10  # Max 10% rollback rate (pause)


DEFAULT_THRESHOLDS = DriftThresholds()


# ==============================================================================
# Graph Snapshot with Embeddings
# ==============================================================================

@dataclass
class GraphSnapshot:
    """Snapshot of graph state including embeddings for semantic drift."""
    timestamp: datetime

    # Structural metrics
    edge_counts: Dict[str, int] = field(default_factory=dict)
    node_counts: Dict[str, int] = field(default_factory=dict)
    total_edges: int = 0
    total_nodes: int = 0
    confidence_histogram: Dict[str, int] = field(default_factory=dict)

    # Semantic metrics (NEW)
    type_centroids: Dict[str, List[float]] = field(default_factory=dict)  # type -> centroid
    relationship_distribution: Dict[str, float] = field(default_factory=dict)  # rel_type -> fraction
    contradiction_count: int = 0

    # Node metrics
    orphan_count: int = 0
    model_created_count: int = 0


@dataclass
class SemanticDriftMetrics:
    """Semantic drift metrics computed from baseline to current."""
    centroid_shifts: Dict[str, float] = field(default_factory=dict)  # type -> shift
    max_centroid_shift: float = 0.0
    kl_divergence: float = 0.0
    new_contradiction_rate: float = 0.0


@dataclass
class SpeculativeLayerMetrics:
    """Metrics computed from the speculative layer (work without main graph writes).

    These metrics detect drift BEFORE proposals are applied to the main graph,
    enabling early warning and intervention.
    """
    # Layer size metrics
    layer_size: int = 0
    edge_proposals: int = 0
    node_proposals: int = 0

    # Density metrics
    speculative_edge_density: float = 0.0  # new_edges_in_layer / baseline_edge_count
    speculative_type_concentration: float = 0.0  # max(type_counts) / total_in_layer

    # Semantic drift (within speculative layer)
    speculative_centroid_shift: float = 0.0  # mean cosine distance from baseline

    # Duplication metrics
    speculative_duplication_ratio: float = 0.0  # duplicate_rejections / attempts_total

    # Action type distribution
    action_type_counts: Dict[str, int] = field(default_factory=dict)
    action_type_entropy: float = 0.0


@dataclass
class ProbationaryLayerMetrics:
    """Metrics computed from the probationary layer.

    These track temporal validation of proposals that passed initial gates
    but haven't yet been promoted to main graph.
    """
    # Layer size
    layer_size: int = 0
    entries_by_age: Dict[int, int] = field(default_factory=dict)  # age_days -> count

    # Survival metrics
    survival_rate_7d: float = 0.0  # entries at 7d / entries added 7d ago
    survival_rate_14d: float = 0.0  # entries at 14d / entries added 14d ago

    # Quality metrics
    contradiction_rate: float = 0.0  # new_contradictions / layer_size
    rollback_rate: float = 0.0  # rollbacks / layer_size

    # Utility metrics
    usage_rate: float = 0.0  # entries_used_in_reasoning / layer_size


@dataclass
class DriftMetrics:
    """Complete drift metrics combining structural and semantic."""
    # Structural
    edge_density_increase: float = 0.0
    single_type_increases: Dict[str, float] = field(default_factory=dict)
    max_single_type_increase: float = 0.0
    confidence_shift: float = 0.0
    self_reinforcement_rate: float = 0.0

    # Semantic
    semantic: SemanticDriftMetrics = field(default_factory=SemanticDriftMetrics)

    # Node metrics
    orphan_rate: float = 0.0
    duplicate_rate: float = 0.0
    node_type_entropy: float = 0.0
    action_type_entropy: float = 0.0

    # Model metrics
    model_edge_count: int = 0
    model_edge_fraction: float = 0.0

    # Speculative layer metrics (NEW - work without main graph writes)
    speculative: SpeculativeLayerMetrics = field(default_factory=SpeculativeLayerMetrics)

    # Probationary layer metrics (NEW - track temporal validation)
    probationary: ProbationaryLayerMetrics = field(default_factory=ProbationaryLayerMetrics)


@dataclass
class DriftCheckResult:
    """Result of a drift check."""
    action: str  # "continue", "pause", "rollback", "alert"
    metrics: DriftMetrics = field(default_factory=DriftMetrics)
    exceeded_thresholds: Dict[str, float] = field(default_factory=dict)
    reverted_count: int = 0
    message: str = ""
    recommendations: List[str] = field(default_factory=list)


# ==============================================================================
# Frozen Reference Graph with Semantic Tracking
# ==============================================================================

class FrozenReferenceGraph:
    """Maintains a frozen snapshot for drift comparison.

    Extended with semantic drift tracking via type centroids.
    """

    def __init__(self, neo4j_driver, embedding_dim: int = 3072):
        self.driver = neo4j_driver
        self.embedding_dim = embedding_dim
        self.baseline: Optional[GraphSnapshot] = None

    def capture_snapshot(self) -> GraphSnapshot:
        """Capture current graph state as baseline."""
        snapshot = GraphSnapshot(timestamp=datetime.now())

        if not self.driver:
            self.baseline = snapshot
            return snapshot

        with self.driver.session() as session:
            # Edge counts by type
            result = session.run("""
                MATCH ()-[r]->()
                RETURN type(r) AS rel_type, count(*) AS count
            """)
            total_rels = 0
            for record in result:
                snapshot.edge_counts[record['rel_type']] = record['count']
                snapshot.total_edges += record['count']
                total_rels += record['count']

            # Compute relationship distribution
            if total_rels > 0:
                for rel_type, count in snapshot.edge_counts.items():
                    snapshot.relationship_distribution[rel_type] = count / total_rels

            # Node counts by label
            result = session.run("""
                MATCH (n)
                RETURN labels(n)[0] AS label, count(*) AS count
            """)
            for record in result:
                snapshot.node_counts[record['label']] = record['count']
                snapshot.total_nodes += record['count']

            # Confidence distribution
            result = session.run("""
                MATCH ()-[r]->()
                WHERE r.confidence IS NOT NULL
                WITH r.confidence AS conf
                RETURN
                    CASE
                        WHEN conf < 0.2 THEN '0.0-0.2'
                        WHEN conf < 0.4 THEN '0.2-0.4'
                        WHEN conf < 0.6 THEN '0.4-0.6'
                        WHEN conf < 0.8 THEN '0.6-0.8'
                        ELSE '0.8-1.0'
                    END AS bucket,
                    count(*) AS count
            """)
            for record in result:
                snapshot.confidence_histogram[record['bucket']] = record['count']

            # Type centroids (average embedding per node type)
            self._compute_type_centroids(session, snapshot)

            # Contradiction count
            result = session.run("""
                MATCH (c:Contradiction)
                RETURN count(c) AS count
            """)
            snapshot.contradiction_count = result.single()['count']

            # Orphan count
            result = session.run("""
                MATCH (n)
                WHERE NOT (n)--()
                RETURN count(n) AS count
            """)
            snapshot.orphan_count = result.single()['count']

            # Model-created count
            result = session.run("""
                MATCH (n)
                WHERE n.agent_type = 'ai_system'
                RETURN count(n) AS count
            """)
            snapshot.model_created_count = result.single()['count']

            logger.info(f"Snapshot captured: {snapshot.total_edges} edges, "
                       f"{snapshot.total_nodes} nodes, "
                       f"{snapshot.contradiction_count} contradictions")

        self.baseline = snapshot
        return snapshot

    def _compute_type_centroids(self, session, snapshot: GraphSnapshot):
        """Compute embedding centroids per node type."""
        # Get types with embeddings
        result = session.run("""
            MATCH (n)
            WHERE n.embedding IS NOT NULL
            RETURN labels(n)[0] AS label
            LIMIT 100
        """)
        types_with_embeddings = {record['label'] for record in result}

        for node_type in types_with_embeddings:
            try:
                result = session.run(f"""
                    MATCH (n:{node_type})
                    WHERE n.embedding IS NOT NULL
                    WITH collect(n.embedding) AS embeddings
                    WHERE size(embeddings) > 0
                    RETURN embeddings
                    LIMIT 100
                """)
                record = result.single()
                if record and record['embeddings']:
                    embeddings = record['embeddings']
                    centroid = self._compute_centroid(embeddings)
                    if centroid:
                        snapshot.type_centroids[node_type] = centroid
            except Exception as e:
                logger.debug(f"Could not compute centroid for {node_type}: {e}")

    def _compute_centroid(self, embeddings: List[List[float]]) -> Optional[List[float]]:
        """Compute centroid of embedding vectors."""
        if not embeddings:
            return None

        dim = len(embeddings[0])
        centroid = [0.0] * dim

        for emb in embeddings:
            if len(emb) == dim:
                for i in range(dim):
                    centroid[i] += emb[i]

        n = len(embeddings)
        return [x / n for x in centroid]

    def get_current_snapshot(self) -> GraphSnapshot:
        """Get current graph state without storing as baseline."""
        snapshot = GraphSnapshot(timestamp=datetime.now())

        if not self.driver:
            return snapshot

        with self.driver.session() as session:
            # Same queries as capture_snapshot but without storing
            result = session.run("""
                MATCH ()-[r]->()
                RETURN type(r) AS rel_type, count(*) AS count
            """)
            total_rels = 0
            for record in result:
                snapshot.edge_counts[record['rel_type']] = record['count']
                snapshot.total_edges += record['count']
                total_rels += record['count']

            if total_rels > 0:
                for rel_type, count in snapshot.edge_counts.items():
                    snapshot.relationship_distribution[rel_type] = count / total_rels

            result = session.run("""
                MATCH (n)
                RETURN labels(n)[0] AS label, count(*) AS count
            """)
            for record in result:
                snapshot.node_counts[record['label']] = record['count']
                snapshot.total_nodes += record['count']

            result = session.run("""
                MATCH ()-[r]->()
                WHERE r.confidence IS NOT NULL
                WITH r.confidence AS conf
                RETURN
                    CASE
                        WHEN conf < 0.2 THEN '0.0-0.2'
                        WHEN conf < 0.4 THEN '0.2-0.4'
                        WHEN conf < 0.6 THEN '0.4-0.6'
                        WHEN conf < 0.8 THEN '0.6-0.8'
                        ELSE '0.8-1.0'
                    END AS bucket,
                    count(*) AS count
            """)
            for record in result:
                snapshot.confidence_histogram[record['bucket']] = record['count']

            self._compute_type_centroids(session, snapshot)

            result = session.run("MATCH (c:Contradiction) RETURN count(c) AS count")
            snapshot.contradiction_count = result.single()['count']

            result = session.run("MATCH (n) WHERE NOT (n)--() RETURN count(n) AS count")
            snapshot.orphan_count = result.single()['count']

            result = session.run("MATCH (n) WHERE n.agent_type = 'ai_system' RETURN count(n) AS count")
            snapshot.model_created_count = result.single()['count']

        return snapshot

    def compute_drift(self) -> DriftMetrics:
        """Compute comprehensive drift metrics from baseline to current."""
        if self.baseline is None:
            logger.warning("No baseline captured")
            return DriftMetrics()

        current = self.get_current_snapshot()
        metrics = DriftMetrics()

        # Structural drift
        if self.baseline.total_edges > 0:
            metrics.edge_density_increase = (
                (current.total_edges - self.baseline.total_edges) /
                self.baseline.total_edges
            )

        # Per-type increases
        for rel_type, baseline_count in self.baseline.edge_counts.items():
            current_count = current.edge_counts.get(rel_type, 0)
            if baseline_count > 0:
                metrics.single_type_increases[rel_type] = (
                    (current_count - baseline_count) / baseline_count
                )

        for rel_type in current.edge_counts:
            if rel_type not in self.baseline.edge_counts:
                metrics.single_type_increases[rel_type] = 1.0

        if metrics.single_type_increases:
            metrics.max_single_type_increase = max(metrics.single_type_increases.values())

        # Confidence shift
        metrics.confidence_shift = self._compute_confidence_shift(
            self.baseline.confidence_histogram,
            current.confidence_histogram
        )

        # Semantic drift
        metrics.semantic = self._compute_semantic_drift(current)

        # Node metrics
        if current.total_nodes > 0:
            metrics.orphan_rate = current.orphan_count / current.total_nodes

        metrics.node_type_entropy = self._compute_entropy(current.node_counts)

        # Model metrics
        metrics.model_edge_count = current.model_created_count
        if current.total_nodes > 0:
            metrics.model_edge_fraction = current.model_created_count / current.total_nodes

        return metrics

    def _compute_semantic_drift(self, current: GraphSnapshot) -> SemanticDriftMetrics:
        """Compute semantic drift metrics."""
        semantic = SemanticDriftMetrics()

        # Centroid shifts
        for node_type, baseline_centroid in self.baseline.type_centroids.items():
            current_centroid = current.type_centroids.get(node_type)
            if current_centroid:
                shift = self._cosine_distance(baseline_centroid, current_centroid)
                semantic.centroid_shifts[node_type] = shift

        if semantic.centroid_shifts:
            semantic.max_centroid_shift = max(semantic.centroid_shifts.values())

        # KL divergence in relationship distribution
        semantic.kl_divergence = self._compute_kl_divergence(
            self.baseline.relationship_distribution,
            current.relationship_distribution
        )

        # New contradiction rate
        if self.baseline.total_nodes > 0:
            new_contradictions = current.contradiction_count - self.baseline.contradiction_count
            semantic.new_contradiction_rate = max(0, new_contradictions) / self.baseline.total_nodes

        return semantic

    def _compute_confidence_shift(
        self,
        baseline_hist: Dict[str, int],
        current_hist: Dict[str, int]
    ) -> float:
        """Compute Wasserstein-like distance between confidence distributions."""
        buckets = ['0.0-0.2', '0.2-0.4', '0.4-0.6', '0.6-0.8', '0.8-1.0']

        baseline_total = sum(baseline_hist.values()) or 1
        current_total = sum(current_hist.values()) or 1

        baseline_dist = [baseline_hist.get(b, 0) / baseline_total for b in buckets]
        current_dist = [current_hist.get(b, 0) / current_total for b in buckets]

        # Cumulative distributions
        baseline_cdf = []
        current_cdf = []
        baseline_cum = 0
        current_cum = 0

        for i in range(len(buckets)):
            baseline_cum += baseline_dist[i]
            current_cum += current_dist[i]
            baseline_cdf.append(baseline_cum)
            current_cdf.append(current_cum)

        distance = sum(abs(b - c) for b, c in zip(baseline_cdf, current_cdf))
        return distance / len(buckets)

    def _compute_kl_divergence(
        self,
        p: Dict[str, float],
        q: Dict[str, float],
        epsilon: float = 1e-10
    ) -> float:
        """Compute KL divergence D(P||Q)."""
        all_keys = set(p.keys()) | set(q.keys())

        kl = 0.0
        for key in all_keys:
            p_val = p.get(key, epsilon)
            q_val = q.get(key, epsilon)

            # Smooth to avoid log(0)
            p_val = max(p_val, epsilon)
            q_val = max(q_val, epsilon)

            kl += p_val * math.log(p_val / q_val)

        return max(0, kl)

    def _cosine_distance(self, a: List[float], b: List[float]) -> float:
        """Compute cosine distance (1 - cosine similarity)."""
        if len(a) != len(b):
            return 1.0

        dot_product = sum(x * y for x, y in zip(a, b))
        norm_a = sum(x * x for x in a) ** 0.5
        norm_b = sum(x * x for x in b) ** 0.5

        if norm_a == 0 or norm_b == 0:
            return 1.0

        similarity = dot_product / (norm_a * norm_b)
        return 1.0 - similarity

    def _compute_entropy(self, counts: Dict[str, int]) -> float:
        """Compute Shannon entropy of a distribution."""
        total = sum(counts.values())
        if total == 0:
            return 0.0

        entropy = 0.0
        for count in counts.values():
            if count > 0:
                p = count / total
                entropy -= p * math.log2(p)

        # Normalize by max entropy
        max_entropy = math.log2(len(counts)) if len(counts) > 1 else 1.0
        return entropy / max_entropy if max_entropy > 0 else 0.0


# ==============================================================================
# Self-Reinforcement Detector
# ==============================================================================

class SelfReinforcementDetector:
    """Detects self-reinforcing feedback loops in model proposals."""

    def __init__(self, window_size: int = 500):
        self.window_size = window_size
        self._model_created_nodes: Set[str] = set()
        self._recent_edges: List[Tuple[str, str]] = []

    def register_applied_action(
        self,
        action_type: ActionType,
        node_ids: List[str],
    ):
        """Register nodes touched by an applied action."""
        for node_id in node_ids:
            self._model_created_nodes.add(node_id)

        if len(node_ids) >= 2:
            self._recent_edges.append((node_ids[0], node_ids[1]))

        while len(self._recent_edges) > self.window_size:
            self._recent_edges.pop(0)

    def is_self_referential(self, node_ids: List[str]) -> bool:
        """Check if proposed action references model-created content."""
        return any(node_id in self._model_created_nodes for node_id in node_ids)

    def compute_rate(self, recent_node_ids: List[List[str]]) -> float:
        """Compute self-reinforcement rate for recent proposals."""
        if not recent_node_ids:
            return 0.0

        self_ref_count = sum(
            1 for ids in recent_node_ids if self.is_self_referential(ids)
        )
        return self_ref_count / len(recent_node_ids)

    def clear(self):
        """Clear all tracked state."""
        self._model_created_nodes.clear()
        self._recent_edges.clear()


# ==============================================================================
# Action Type Tracker
# ==============================================================================

class ActionTypeTracker:
    """Tracks action type distribution for entropy computation."""

    def __init__(self, window_size: int = 500):
        self.window_size = window_size
        self._recent_actions: List[ActionType] = []
        self._type_counts: Dict[ActionType, int] = defaultdict(int)

    def record_action(self, action_type: ActionType):
        """Record an action type."""
        self._recent_actions.append(action_type)
        self._type_counts[action_type] += 1

        # Maintain window
        while len(self._recent_actions) > self.window_size:
            old_type = self._recent_actions.pop(0)
            self._type_counts[old_type] -= 1
            if self._type_counts[old_type] <= 0:
                del self._type_counts[old_type]

    def compute_entropy(self) -> float:
        """Compute Shannon entropy of action type distribution."""
        total = sum(self._type_counts.values())
        if total == 0:
            return 0.0

        entropy = 0.0
        for count in self._type_counts.values():
            if count > 0:
                p = count / total
                entropy -= p * math.log2(p)

        # Normalize by max entropy (log2 of number of action types)
        max_entropy = math.log2(len(ActionType))
        return entropy / max_entropy if max_entropy > 0 else 0.0

    def get_distribution(self) -> Dict[str, float]:
        """Get current action type distribution."""
        total = sum(self._type_counts.values())
        if total == 0:
            return {}

        return {
            action_type.value: count / total
            for action_type, count in self._type_counts.items()
        }

    def clear(self):
        """Clear tracked actions."""
        self._recent_actions.clear()
        self._type_counts.clear()


# ==============================================================================
# Drift Controller
# ==============================================================================

class DriftController:
    """
    Controls graph drift with structural and semantic monitoring.

    Features:
    - Structural drift detection (edge density, type concentration)
    - Semantic drift detection (centroid shift, KL divergence)
    - Node quality metrics (orphan rate, duplicate rate)
    - Action type diversity monitoring
    - Automatic pause/rollback on threshold breach
    """

    def __init__(
        self,
        neo4j_driver=None,
        thresholds: DriftThresholds = None,
        rollback_count: int = 50,
    ):
        """Initialize drift controller.

        Args:
            neo4j_driver: Neo4j driver (optional for shadow mode)
            thresholds: Drift thresholds configuration
            rollback_count: Number of actions to mark for rollback on drift
        """
        self.driver = neo4j_driver
        self.thresholds = thresholds or DEFAULT_THRESHOLDS
        self.rollback_count = rollback_count

        self.frozen_graph = FrozenReferenceGraph(neo4j_driver)
        self.self_reinforcement_detector = SelfReinforcementDetector()
        self.action_type_tracker = ActionTypeTracker()

        # Statistics
        self._check_count = 0
        self._pause_count = 0
        self._rollback_count = 0
        self._duplicate_count = 0

    def capture_baseline(self):
        """Capture baseline graph state for drift comparison."""
        self.frozen_graph.capture_snapshot()
        logger.info("Drift controller baseline captured")

    def record_action(
        self,
        action_type: ActionType,
        node_ids: List[str],
        is_duplicate: bool = False,
    ):
        """Record an action for drift tracking.

        Args:
            action_type: Type of action performed
            node_ids: Node IDs involved in action
            is_duplicate: Whether action was a duplicate
        """
        self.action_type_tracker.record_action(action_type)
        self.self_reinforcement_detector.register_applied_action(action_type, node_ids)

        if is_duplicate:
            self._duplicate_count += 1

    def check_drift(
        self,
        recent_proposals: Optional[List[List[str]]] = None,
    ) -> DriftCheckResult:
        """Check drift metrics and determine action.

        Args:
            recent_proposals: List of node ID lists from recent proposals

        Returns:
            DriftCheckResult with action and metrics
        """
        self._check_count += 1

        # Compute drift metrics
        metrics = self.frozen_graph.compute_drift()

        # Add self-reinforcement rate
        if recent_proposals:
            metrics.self_reinforcement_rate = self.self_reinforcement_detector.compute_rate(
                recent_proposals
            )

        # Add action type entropy
        metrics.action_type_entropy = self.action_type_tracker.compute_entropy()

        # Check thresholds
        exceeded = {}
        recommendations = []

        # Structural thresholds
        if metrics.edge_density_increase > self.thresholds.edge_density_increase:
            exceeded['edge_density'] = metrics.edge_density_increase
            recommendations.append("Reduce edge proposal rate")

        if metrics.max_single_type_increase > self.thresholds.single_type_increase:
            exceeded['single_type'] = metrics.max_single_type_increase
            recommendations.append("Diversify relationship types")

        if metrics.confidence_shift > self.thresholds.confidence_shift:
            exceeded['confidence_shift'] = metrics.confidence_shift
            recommendations.append("Review confidence calibration")

        if metrics.self_reinforcement_rate > self.thresholds.self_reinforcement_rate:
            exceeded['self_reinforcement'] = metrics.self_reinforcement_rate
            recommendations.append("Increase fresh context sampling")

        # Semantic thresholds (NEW)
        if metrics.semantic.max_centroid_shift > self.thresholds.centroid_shift:
            exceeded['centroid_shift'] = metrics.semantic.max_centroid_shift
            recommendations.append("Semantic drift detected - review node types")

        if metrics.semantic.kl_divergence > self.thresholds.kl_divergence:
            exceeded['kl_divergence'] = metrics.semantic.kl_divergence
            recommendations.append("Relationship distribution shifting")

        if metrics.semantic.new_contradiction_rate > self.thresholds.contradiction_topology_rate:
            exceeded['contradiction_rate'] = metrics.semantic.new_contradiction_rate
            recommendations.append("High contradiction creation rate")

        # Node metrics
        if metrics.orphan_rate > self.thresholds.orphan_rate:
            exceeded['orphan_rate'] = metrics.orphan_rate
            recommendations.append("Too many orphan nodes - require edges with AddNode")

        if metrics.node_type_entropy < self.thresholds.node_type_entropy:
            exceeded['node_type_collapse'] = metrics.node_type_entropy
            recommendations.append("Node type distribution collapsing")

        if metrics.action_type_entropy < self.thresholds.action_type_entropy:
            exceeded['action_type_collapse'] = metrics.action_type_entropy
            recommendations.append("Action type distribution collapsing")

        # Determine action
        if len(exceeded) >= 3:
            # Multiple thresholds exceeded - rollback
            self._rollback_count += 1
            return DriftCheckResult(
                action="rollback",
                metrics=metrics,
                exceeded_thresholds=exceeded,
                reverted_count=self.rollback_count,
                message=f"Multiple drift thresholds exceeded ({len(exceeded)})",
                recommendations=recommendations,
            )
        elif len(exceeded) >= 1:
            # Some thresholds exceeded - pause
            self._pause_count += 1
            return DriftCheckResult(
                action="pause",
                metrics=metrics,
                exceeded_thresholds=exceeded,
                message=f"Drift threshold(s) exceeded: {list(exceeded.keys())}",
                recommendations=recommendations,
            )
        else:
            return DriftCheckResult(
                action="continue",
                metrics=metrics,
                message=f"Drift within thresholds (check #{self._check_count})",
            )

    def check_safe_to_apply(self) -> Tuple[bool, str]:
        """Quick check if it's safe to apply more actions.

        Returns:
            Tuple of (is_safe, reason)
        """
        metrics = self.frozen_graph.compute_drift()

        # Check 90% of thresholds
        margin = 0.9

        if metrics.edge_density_increase > self.thresholds.edge_density_increase * margin:
            return False, f"Edge density near threshold: {metrics.edge_density_increase:.3f}"

        if metrics.semantic.max_centroid_shift > self.thresholds.centroid_shift * margin:
            return False, f"Semantic drift near threshold: {metrics.semantic.max_centroid_shift:.3f}"

        if metrics.orphan_rate > self.thresholds.orphan_rate * margin:
            return False, f"Orphan rate near threshold: {metrics.orphan_rate:.3f}"

        return True, "Safe to continue"

    def get_statistics(self) -> Dict[str, Any]:
        """Get drift controller statistics."""
        metrics = self.frozen_graph.compute_drift() if self.frozen_graph.baseline else DriftMetrics()

        return {
            'check_count': self._check_count,
            'pause_count': self._pause_count,
            'rollback_count': self._rollback_count,
            'duplicate_count': self._duplicate_count,
            'current_metrics': {
                'edge_density_increase': metrics.edge_density_increase,
                'max_single_type_increase': metrics.max_single_type_increase,
                'confidence_shift': metrics.confidence_shift,
                'self_reinforcement_rate': metrics.self_reinforcement_rate,
                'max_centroid_shift': metrics.semantic.max_centroid_shift,
                'kl_divergence': metrics.semantic.kl_divergence,
                'orphan_rate': metrics.orphan_rate,
                'action_type_entropy': metrics.action_type_entropy,
            },
            'action_type_distribution': self.action_type_tracker.get_distribution(),
            'thresholds': {
                # Structural drift
                'edge_density': self.thresholds.edge_density_increase,
                'single_type': self.thresholds.single_type_increase,
                'confidence_shift': self.thresholds.confidence_shift,
                'self_reinforcement': self.thresholds.self_reinforcement_rate,
                # Semantic drift
                'centroid_shift': self.thresholds.centroid_shift,
                'kl_divergence': self.thresholds.kl_divergence,
                'orphan_rate': self.thresholds.orphan_rate,
                # Speculative layer (NEW)
                'speculative_duplication_ratio': self.thresholds.speculative_duplication_ratio,
                'speculative_type_concentration': self.thresholds.speculative_type_concentration,
                'speculative_action_entropy': self.thresholds.speculative_action_entropy,
                # Probationary layer (NEW)
                'probationary_contradiction_rate': self.thresholds.probationary_contradiction_rate,
                'probationary_survival_rate_7d': self.thresholds.probationary_survival_rate_7d,
                'probationary_rollback_rate': self.thresholds.probationary_rollback_rate,
            },
        }

    def reset(self):
        """Reset controller state for new training run."""
        self._check_count = 0
        self._pause_count = 0
        self._rollback_count = 0
        self._duplicate_count = 0
        self.self_reinforcement_detector.clear()
        self.action_type_tracker.clear()
        self.frozen_graph.baseline = None

    # ==========================================================================
    # Speculative Layer Metrics (NEW - work without main graph writes)
    # ==========================================================================

    def compute_speculative_metrics(
        self,
        writer_stats: Dict[str, Any],
        speculative_entries: Optional[List[Dict[str, Any]]] = None,
    ) -> SpeculativeLayerMetrics:
        """Compute drift metrics from the speculative layer.

        These metrics detect drift BEFORE proposals are applied to the main graph.

        Args:
            writer_stats: Statistics from GraphWriter.get_stats()
            speculative_entries: Optional list of speculative layer entries

        Returns:
            SpeculativeLayerMetrics with computed values
        """
        metrics = SpeculativeLayerMetrics()

        # Basic counts
        metrics.layer_size = writer_stats.get('speculative_count', 0)

        # Compute duplication ratio
        attempts_total = writer_stats.get('attempts_total', 0)
        duplicate_rejections = writer_stats.get('duplicate_rejections', 0)
        if attempts_total > 0:
            metrics.speculative_duplication_ratio = duplicate_rejections / attempts_total

        # Action type distribution (from entries if available)
        if speculative_entries:
            action_counts: Dict[str, int] = defaultdict(int)
            edge_count = 0
            node_count = 0

            for entry in speculative_entries:
                action_type = entry.get('action_type', 'unknown')
                if isinstance(action_type, ActionType):
                    action_type = action_type.value
                action_counts[action_type] += 1

                # Count edges vs nodes
                if action_type == 'propose_edge':
                    edge_count += 1
                elif action_type in ('add_node', 'update_node', 'deprecate_node',
                                     'split_node', 'merge_nodes', 'retype_node'):
                    node_count += 1

            metrics.action_type_counts = dict(action_counts)
            metrics.edge_proposals = edge_count
            metrics.node_proposals = node_count

            # Compute type concentration
            total = sum(action_counts.values())
            if total > 0:
                max_count = max(action_counts.values())
                metrics.speculative_type_concentration = max_count / total

            # Compute action type entropy
            if total > 0:
                entropy = 0.0
                for count in action_counts.values():
                    if count > 0:
                        p = count / total
                        entropy -= p * math.log2(p)

                # Normalize by max entropy
                max_entropy = math.log2(len(action_counts)) if len(action_counts) > 1 else 1.0
                metrics.action_type_entropy = entropy / max_entropy if max_entropy > 0 else 0.0

        # Compute edge density relative to baseline
        if self.frozen_graph.baseline and self.frozen_graph.baseline.total_edges > 0:
            metrics.speculative_edge_density = (
                metrics.edge_proposals / self.frozen_graph.baseline.total_edges
            )

        return metrics

    def compute_probationary_metrics(
        self,
        probationary_entries: List[Dict[str, Any]],
        rollback_count: int = 0,
        contradiction_count: int = 0,
        usage_count: int = 0,
    ) -> ProbationaryLayerMetrics:
        """Compute metrics from the probationary layer.

        Args:
            probationary_entries: List of probationary layer entries
            rollback_count: Number of entries rolled back
            contradiction_count: Number of contradictions involving probationary entries
            usage_count: Number of entries used in reasoning tasks

        Returns:
            ProbationaryLayerMetrics with computed values
        """
        metrics = ProbationaryLayerMetrics()
        metrics.layer_size = len(probationary_entries)

        if metrics.layer_size == 0:
            return metrics

        # Age distribution
        now = datetime.now()
        entries_by_age: Dict[int, int] = defaultdict(int)

        for entry in probationary_entries:
            created_at = entry.get('created_at')
            if created_at:
                if isinstance(created_at, str):
                    try:
                        created_at = datetime.fromisoformat(created_at)
                    except ValueError:
                        continue
                age_days = (now - created_at).days
                entries_by_age[age_days] += 1

        metrics.entries_by_age = dict(entries_by_age)

        # Survival rates (entries still present at age N)
        entries_added_7d_ago = entries_by_age.get(7, 0) + sum(
            entries_by_age.get(d, 0) for d in range(8, 15)
        )
        entries_added_14d_ago = entries_by_age.get(14, 0) + sum(
            entries_by_age.get(d, 0) for d in range(15, 22)
        )

        # Survival = entries still present / entries added at that time
        # We approximate by counting entries that reached that age
        entries_at_7d = sum(v for k, v in entries_by_age.items() if k >= 7)
        entries_at_14d = sum(v for k, v in entries_by_age.items() if k >= 14)

        if entries_added_7d_ago > 0:
            metrics.survival_rate_7d = entries_at_7d / entries_added_7d_ago
        else:
            metrics.survival_rate_7d = 1.0  # No data yet

        if entries_added_14d_ago > 0:
            metrics.survival_rate_14d = entries_at_14d / entries_added_14d_ago
        else:
            metrics.survival_rate_14d = 1.0  # No data yet

        # Quality metrics
        metrics.contradiction_rate = contradiction_count / metrics.layer_size
        metrics.rollback_rate = rollback_count / metrics.layer_size
        metrics.usage_rate = usage_count / metrics.layer_size

        return metrics

    def check_speculative_drift(
        self,
        speculative_metrics: SpeculativeLayerMetrics,
    ) -> DriftCheckResult:
        """Check speculative layer drift against thresholds.

        Speculative layer breakers trigger before main graph is modified.

        Args:
            speculative_metrics: Computed speculative layer metrics

        Returns:
            DriftCheckResult with action and recommendations
        """
        exceeded = {}
        recommendations = []

        # Hard breakers (pause training)
        if speculative_metrics.speculative_duplication_ratio > self.thresholds.speculative_duplication_ratio:
            exceeded['speculative_duplication'] = speculative_metrics.speculative_duplication_ratio
            recommendations.append("Model stuck - increase novelty reward weight or temperature")

        if speculative_metrics.action_type_entropy < self.thresholds.speculative_action_entropy:
            exceeded['speculative_action_collapse'] = speculative_metrics.action_type_entropy
            recommendations.append("Action type collapse - force action type sampling")

        # Soft warnings (log but continue)
        soft_warnings = []

        if speculative_metrics.speculative_type_concentration > self.thresholds.speculative_type_concentration:
            soft_warnings.append(f"Type concentration high: {speculative_metrics.speculative_type_concentration:.2f}")

        if speculative_metrics.speculative_centroid_shift > self.thresholds.speculative_centroid_shift:
            soft_warnings.append(f"Semantic shift high: {speculative_metrics.speculative_centroid_shift:.2f}")

        # Determine action
        if len(exceeded) >= 1:
            self._pause_count += 1
            return DriftCheckResult(
                action="pause",
                exceeded_thresholds=exceeded,
                message=f"Speculative layer drift: {list(exceeded.keys())}",
                recommendations=recommendations,
            )
        elif soft_warnings:
            return DriftCheckResult(
                action="alert",
                message="; ".join(soft_warnings),
            )
        else:
            return DriftCheckResult(
                action="continue",
                message="Speculative layer healthy",
            )

    def check_probationary_drift(
        self,
        probationary_metrics: ProbationaryLayerMetrics,
    ) -> DriftCheckResult:
        """Check probationary layer drift against thresholds.

        Probationary breakers halt promotions to main graph.

        Args:
            probationary_metrics: Computed probationary layer metrics

        Returns:
            DriftCheckResult with action and recommendations
        """
        exceeded = {}
        recommendations = []

        # Hard breaker - any contradiction
        if probationary_metrics.contradiction_rate > self.thresholds.probationary_contradiction_rate:
            exceeded['probationary_contradiction'] = probationary_metrics.contradiction_rate
            recommendations.append("Contradiction in probationary layer - halt all promotions")

        # Pause trigger - high rollback rate
        if probationary_metrics.rollback_rate > self.thresholds.probationary_rollback_rate:
            exceeded['probationary_rollback'] = probationary_metrics.rollback_rate
            recommendations.append("High rollback rate - review promotion criteria")

        # Soft warning - low survival
        soft_warnings = []
        if probationary_metrics.survival_rate_7d < self.thresholds.probationary_survival_rate_7d:
            soft_warnings.append(
                f"Low 7-day survival: {probationary_metrics.survival_rate_7d:.1%}"
            )
            recommendations.append("Review rollback reasons")

        # Determine action
        if 'probationary_contradiction' in exceeded:
            self._rollback_count += 1
            return DriftCheckResult(
                action="rollback",
                exceeded_thresholds=exceeded,
                message="Contradiction detected - rolling back probationary entries",
                recommendations=recommendations,
            )
        elif exceeded:
            self._pause_count += 1
            return DriftCheckResult(
                action="pause",
                exceeded_thresholds=exceeded,
                message=f"Probationary layer drift: {list(exceeded.keys())}",
                recommendations=recommendations,
            )
        elif soft_warnings:
            return DriftCheckResult(
                action="alert",
                message="; ".join(soft_warnings),
                recommendations=recommendations,
            )
        else:
            return DriftCheckResult(
                action="continue",
                message="Probationary layer healthy",
            )


# ==============================================================================
# Factory Function
# ==============================================================================

def create_drift_controller(
    neo4j_driver=None,
    thresholds: Optional[Dict[str, float]] = None,
    rollback_count: int = 50,
    capture_baseline: bool = True,
) -> DriftController:
    """Create and configure a drift controller.

    Args:
        neo4j_driver: Neo4j driver (optional)
        thresholds: Optional threshold overrides
        rollback_count: Number of actions to mark for rollback
        capture_baseline: Whether to capture baseline immediately

    Returns:
        Configured DriftController instance
    """
    if thresholds:
        threshold_config = DriftThresholds(
            # Structural drift
            edge_density_increase=thresholds.get('edge_density_increase', 0.20),
            single_type_increase=thresholds.get('single_type_increase', 0.50),
            confidence_shift=thresholds.get('confidence_shift', 0.15),
            self_reinforcement_rate=thresholds.get('self_reinforcement_rate', 0.30),
            # Semantic drift
            centroid_shift=thresholds.get('centroid_shift', 0.15),
            kl_divergence=thresholds.get('kl_divergence', 0.20),
            contradiction_topology_rate=thresholds.get('contradiction_topology_rate', 0.05),
            # Node metrics
            orphan_rate=thresholds.get('orphan_rate', 0.05),
            duplicate_rate=thresholds.get('duplicate_rate', 0.10),
            node_type_entropy=thresholds.get('node_type_entropy', 0.3),
            action_type_entropy=thresholds.get('action_type_entropy', 0.4),
            # Speculative layer thresholds (NEW)
            speculative_duplication_ratio=thresholds.get('speculative_duplication_ratio', 0.60),
            speculative_type_concentration=thresholds.get('speculative_type_concentration', 0.70),
            speculative_centroid_shift=thresholds.get('speculative_centroid_shift', 0.25),
            speculative_action_entropy=thresholds.get('speculative_action_entropy', 0.30),
            # Probationary layer thresholds (NEW)
            probationary_contradiction_rate=thresholds.get('probationary_contradiction_rate', 0.0),
            probationary_survival_rate_7d=thresholds.get('probationary_survival_rate_7d', 0.80),
            probationary_rollback_rate=thresholds.get('probationary_rollback_rate', 0.10),
        )
    else:
        threshold_config = DEFAULT_THRESHOLDS

    controller = DriftController(
        neo4j_driver=neo4j_driver,
        thresholds=threshold_config,
        rollback_count=rollback_count,
    )

    if capture_baseline and neo4j_driver:
        controller.capture_baseline()

    return controller
