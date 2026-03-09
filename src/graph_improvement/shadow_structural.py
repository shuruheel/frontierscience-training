"""
Phase 7: Shadow Structural Evaluator

Evaluates structural properties of proposed graph changes without
committing them to the production graph.

Evaluations:
1. Cycle detection - would the action create cycles?
2. Connectivity analysis - would orphan nodes be created?
3. Type consistency - are type relationships maintained?
4. Density impact - how does this affect local graph density?
"""

import logging
from dataclasses import dataclass, field
from typing import Dict, Any, List, Optional, Set, Tuple
from collections import defaultdict

from src.graph_improvement.action_schema import (
    ActionType,
    BaseGraphAction,
    ProposeEdgeAction,
    AddNodeAction,
    DeprecateNodeAction,
)

logger = logging.getLogger(__name__)


@dataclass
class StructuralEvaluation:
    """Result of structural evaluation."""
    # Cycle analysis
    would_create_cycle: bool = False
    cycle_path: Optional[List[str]] = None

    # Connectivity analysis
    orphan_risk: float = 0.0  # 0=well connected, 1=completely isolated
    affected_components: int = 0

    # Type consistency
    type_violations: List[str] = field(default_factory=list)

    # Density metrics
    local_density_before: float = 0.0
    local_density_after: float = 0.0
    density_change: float = 0.0

    # Overall score
    structural_score: float = 1.0


class ShadowStructuralEvaluator:
    """Evaluates structural impact of graph actions.

    Maintains a shadow view of graph structure to evaluate
    proposed changes without modifying the production graph.
    """

    def __init__(self, neo4j_driver=None):
        self.driver = neo4j_driver

        # Shadow graph structure (in-memory)
        self._nodes: Dict[str, Dict[str, Any]] = {}  # id -> properties
        self._edges: Dict[str, Set[str]] = defaultdict(set)  # source -> targets
        self._reverse_edges: Dict[str, Set[str]] = defaultdict(set)  # target -> sources
        self._node_types: Dict[str, str] = {}  # id -> type

        # Type constraints (simplified)
        self._allowed_edges = {
            ('Claim', 'Evidence'): ['SUPPORTED_BY', 'SUPPORTS'],
            ('Evidence', 'Claim'): ['SUPPORTS', 'SUPPORTED_BY'],
            ('Claim', 'Claim'): ['SUPPORTS', 'REFUTES', 'RELATED_TO'],
            ('Hypothesis', 'Claim'): ['ADDRESSES', 'BASED_ON'],
            ('Argument', 'Claim'): ['HAS_PREMISE', 'HAS_CONCLUSION'],
        }

    def load_from_neo4j(self, limit: int = 10000):
        """Load graph structure from Neo4j."""
        if not self.driver:
            return

        try:
            with self.driver.session() as session:
                # Load nodes
                result = session.run(
                    """
                    MATCH (n)
                    WHERE n.id IS NOT NULL
                    RETURN n.id as id, labels(n) as labels, properties(n) as props
                    LIMIT $limit
                    """,
                    limit=limit
                )

                for record in result:
                    node_id = record['id']
                    self._nodes[node_id] = record['props']
                    if record['labels']:
                        self._node_types[node_id] = record['labels'][0]

                # Load edges
                result = session.run(
                    """
                    MATCH (s)-[r]->(t)
                    WHERE s.id IS NOT NULL AND t.id IS NOT NULL
                    RETURN s.id as source, t.id as target, type(r) as rel_type
                    LIMIT $limit
                    """,
                    limit=limit
                )

                for record in result:
                    source = record['source']
                    target = record['target']
                    self._edges[source].add(target)
                    self._reverse_edges[target].add(source)

            logger.info(
                f"Loaded shadow structure: {len(self._nodes)} nodes, "
                f"{sum(len(t) for t in self._edges.values())} edges"
            )

        except Exception as e:
            logger.warning(f"Error loading from Neo4j: {e}")

    def evaluate(
        self,
        action: BaseGraphAction,
        context: Optional[Dict[str, Any]] = None,
    ) -> StructuralEvaluation:
        """Evaluate structural impact of an action."""
        result = StructuralEvaluation()

        if action.action_type == ActionType.PROPOSE_EDGE.value:
            result = self._evaluate_edge(action)
        elif action.action_type == ActionType.ADD_NODE.value:
            result = self._evaluate_add_node(action)
        elif action.action_type == ActionType.DEPRECATE_NODE.value:
            result = self._evaluate_deprecate_node(action)
        else:
            # For other action types, return neutral evaluation
            result.structural_score = 0.8

        return result

    def _evaluate_edge(self, action) -> StructuralEvaluation:
        """Evaluate ProposeEdge action."""
        result = StructuralEvaluation()

        source = action.source_node_id
        target = action.target_node_id

        # Check for cycle
        would_create_cycle, cycle_path = self._would_create_cycle(source, target)
        result.would_create_cycle = would_create_cycle
        result.cycle_path = cycle_path

        if would_create_cycle:
            result.structural_score -= 0.4

        # Check type consistency
        source_type = self._node_types.get(source)
        target_type = self._node_types.get(target)

        if source_type and target_type:
            allowed = self._allowed_edges.get((source_type, target_type), [])
            rel_type = getattr(action, 'relationship_type', '')

            if allowed and rel_type not in allowed:
                result.type_violations.append(
                    f"{source_type}->{target_type} via {rel_type} not in {allowed}"
                )
                result.structural_score -= 0.2

        # Compute density change
        result.local_density_before = self._compute_local_density(source)
        # After adding edge
        self._edges[source].add(target)
        result.local_density_after = self._compute_local_density(source)
        self._edges[source].discard(target)  # Rollback

        result.density_change = result.local_density_after - result.local_density_before

        return result

    def _evaluate_add_node(self, action) -> StructuralEvaluation:
        """Evaluate AddNode action."""
        result = StructuralEvaluation()

        # Check orphan risk based on proposed edges
        proposed_edges = getattr(action, 'proposed_edges', []) or []

        if not proposed_edges:
            result.orphan_risk = 1.0
            result.structural_score -= 0.3
        elif len(proposed_edges) == 1:
            result.orphan_risk = 0.5
            result.structural_score -= 0.1
        else:
            result.orphan_risk = max(0.0, 0.3 - 0.1 * len(proposed_edges))

        return result

    def _evaluate_deprecate_node(self, action) -> StructuralEvaluation:
        """Evaluate DeprecateNode action."""
        result = StructuralEvaluation()

        node_id = action.node_id

        # Check how many edges would be affected
        outgoing = len(self._edges.get(node_id, set()))
        incoming = len(self._reverse_edges.get(node_id, set()))
        total_edges = outgoing + incoming

        result.affected_components = total_edges

        # If deprecating a highly connected node, check for replacement
        if total_edges > 5:
            replacement = getattr(action, 'replacement_id', None)
            if not replacement:
                result.structural_score -= 0.2

        return result

    def _would_create_cycle(self, source: str, target: str) -> Tuple[bool, Optional[List[str]]]:
        """Check if adding edge source->target would create a cycle.

        A cycle exists if target can reach source through existing edges.
        """
        # BFS from target to find if we can reach source
        visited = set()
        queue = [target]

        while queue:
            current = queue.pop(0)
            if current == source:
                # Found path from target to source, would create cycle
                return True, [target, '...', source]

            if current in visited:
                continue
            visited.add(current)

            # Add neighbors
            for neighbor in self._edges.get(current, set()):
                if neighbor not in visited:
                    queue.append(neighbor)

        return False, None

    def _compute_local_density(self, node_id: str, radius: int = 2) -> float:
        """Compute local graph density around a node."""
        # Get neighborhood
        neighbors = set([node_id])
        frontier = [node_id]

        for _ in range(radius):
            new_frontier = []
            for node in frontier:
                for n in self._edges.get(node, set()):
                    if n not in neighbors:
                        neighbors.add(n)
                        new_frontier.append(n)
                for n in self._reverse_edges.get(node, set()):
                    if n not in neighbors:
                        neighbors.add(n)
                        new_frontier.append(n)
            frontier = new_frontier

        if len(neighbors) <= 1:
            return 0.0

        # Count edges within neighborhood
        edge_count = 0
        for n in neighbors:
            for t in self._edges.get(n, set()):
                if t in neighbors:
                    edge_count += 1

        # Maximum possible edges
        max_edges = len(neighbors) * (len(neighbors) - 1)

        return edge_count / max_edges if max_edges > 0 else 0.0

    def apply_action(self, action: BaseGraphAction):
        """Apply action to shadow graph (for tracking)."""
        if action.action_type == ActionType.PROPOSE_EDGE.value:
            source = action.source_node_id
            target = action.target_node_id
            self._edges[source].add(target)
            self._reverse_edges[target].add(source)

        elif action.action_type == ActionType.ADD_NODE.value:
            # Generate ID for new node
            node_id = f"shadow_{len(self._nodes)}"
            self._nodes[node_id] = getattr(action, 'properties', {})
            self._node_types[node_id] = getattr(action, 'node_type', 'Unknown')

            # Add proposed edges
            for edge in getattr(action, 'proposed_edges', []) or []:
                target = edge.get('target_id')
                if target:
                    self._edges[node_id].add(target)
                    self._reverse_edges[target].add(node_id)

        elif action.action_type == ActionType.DEPRECATE_NODE.value:
            node_id = action.node_id
            # Remove edges
            self._edges.pop(node_id, None)
            for targets in self._reverse_edges.values():
                targets.discard(node_id)
            self._reverse_edges.pop(node_id, None)

    def get_stats(self) -> Dict[str, Any]:
        """Get shadow graph statistics."""
        return {
            'node_count': len(self._nodes),
            'edge_count': sum(len(t) for t in self._edges.values()),
            'type_distribution': dict(Counter(self._node_types.values())),
        }


def create_shadow_evaluator(neo4j_driver=None) -> ShadowStructuralEvaluator:
    """Factory function."""
    evaluator = ShadowStructuralEvaluator(neo4j_driver)
    if neo4j_driver:
        evaluator.load_from_neo4j()
    return evaluator


# Counter import
from collections import Counter


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)

    evaluator = ShadowStructuralEvaluator()

    # Add some test structure
    evaluator._nodes = {
        'claim_1': {'content': 'Test claim'},
        'evidence_1': {'content': 'Test evidence'},
        'claim_2': {'content': 'Another claim'},
    }
    evaluator._node_types = {
        'claim_1': 'Claim',
        'evidence_1': 'Evidence',
        'claim_2': 'Claim',
    }
    evaluator._edges = {
        'evidence_1': {'claim_1'},
        'claim_1': {'claim_2'},
    }
    evaluator._reverse_edges = {
        'claim_1': {'evidence_1'},
        'claim_2': {'claim_1'},
    }

    # Test edge evaluation
    from src.graph_improvement.action_schema import ProposeEdgeAction

    action = ProposeEdgeAction(
        source_node_id='claim_2',
        target_node_id='evidence_1',
        relationship_type='BASED_ON',
        justification='Test'
    )

    result = evaluator.evaluate(action)
    print(f"Would create cycle: {result.would_create_cycle}")
    print(f"Structural score: {result.structural_score:.2f}")
    print(f"Type violations: {result.type_violations}")
