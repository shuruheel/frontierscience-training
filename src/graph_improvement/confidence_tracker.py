"""
Phase 7: Confidence Trajectory Tracker

Tracks confidence changes over time for nodes in the graph.
Implements the monotonicity bias toward decreasing confidence
discussed in the implementation plan.

Key concepts:
1. Confidence should trend downward without new evidence
2. Confidence increases require explicit justification
3. Tracks temporal patterns for drift detection
"""

import logging
import time
from dataclasses import dataclass, field
from typing import Dict, Any, List, Optional, Tuple
from collections import defaultdict, deque
from datetime import datetime

logger = logging.getLogger(__name__)


@dataclass
class ConfidenceUpdate:
    """Record of a confidence change."""
    node_id: str
    old_confidence: float
    new_confidence: float
    change: float
    epoch: int
    timestamp: float
    has_evidence: bool
    justification: str = ""


@dataclass
class NodeConfidenceState:
    """Confidence state for a single node."""
    node_id: str
    current_confidence: float
    initial_confidence: float
    update_count: int = 0
    total_increase: float = 0.0
    total_decrease: float = 0.0
    last_update_epoch: int = 0
    history: List[ConfidenceUpdate] = field(default_factory=list)


class ConfidenceTrajectoryTracker:
    """Tracks confidence changes across training.

    Implements:
    1. Per-node confidence tracking
    2. Monotonicity bias scoring
    3. Unjustified increase detection
    4. Aggregate drift metrics
    """

    # Thresholds for violation detection
    INCREASE_WITHOUT_EVIDENCE_THRESHOLD = 0.1
    RAPID_INCREASE_THRESHOLD = 0.2  # Per epoch
    MAX_HISTORY_PER_NODE = 100

    def __init__(self):
        # Per-node state
        self._node_states: Dict[str, NodeConfidenceState] = {}

        # Aggregate tracking
        self._total_increases = 0
        self._total_decreases = 0
        self._unjustified_increases = 0
        self._violations: List[Dict[str, Any]] = []

        # Recent updates for monitoring
        self._recent_updates: deque = deque(maxlen=1000)

        # Current epoch
        self._current_epoch = 0

    def update_epoch(self, epoch: int):
        """Update current training epoch."""
        self._current_epoch = epoch

    def record_update(
        self,
        node_id: str,
        old_confidence: float,
        new_confidence: float,
        has_evidence: bool = False,
        justification: str = "",
    ) -> Dict[str, Any]:
        """Record a confidence update.

        Args:
            node_id: The node being updated
            old_confidence: Previous confidence value
            new_confidence: New confidence value
            has_evidence: Whether new evidence supports the change
            justification: Reason for the change

        Returns:
            Dict with analysis of the update
        """
        # Convert to float if string
        if isinstance(old_confidence, str):
            try:
                old_confidence = float(old_confidence)
            except (ValueError, TypeError):
                old_confidence = 0.5
        if isinstance(new_confidence, str):
            try:
                new_confidence = float(new_confidence)
            except (ValueError, TypeError):
                new_confidence = 0.5
        change = new_confidence - old_confidence

        # Create update record
        update = ConfidenceUpdate(
            node_id=node_id,
            old_confidence=old_confidence,
            new_confidence=new_confidence,
            change=change,
            epoch=self._current_epoch,
            timestamp=time.time(),
            has_evidence=has_evidence,
            justification=justification,
        )

        # Update or create node state
        if node_id not in self._node_states:
            self._node_states[node_id] = NodeConfidenceState(
                node_id=node_id,
                current_confidence=new_confidence,
                initial_confidence=old_confidence,
            )
        state = self._node_states[node_id]

        # Update state
        state.current_confidence = new_confidence
        state.update_count += 1
        state.last_update_epoch = self._current_epoch

        if change > 0:
            state.total_increase += change
            self._total_increases += 1
        elif change < 0:
            state.total_decrease += abs(change)
            self._total_decreases += 1

        # Keep limited history
        if len(state.history) < self.MAX_HISTORY_PER_NODE:
            state.history.append(update)

        # Track recent updates
        self._recent_updates.append(update)

        # Analyze update
        analysis = self._analyze_update(update, state)

        # Record violations
        if analysis.get('is_violation'):
            self._violations.append({
                'node_id': node_id,
                'update': update,
                'reason': analysis.get('violation_reason'),
                'epoch': self._current_epoch,
            })

        return analysis

    def _analyze_update(
        self,
        update: ConfidenceUpdate,
        state: NodeConfidenceState,
    ) -> Dict[str, Any]:
        """Analyze a confidence update for violations."""
        analysis = {
            'change': update.change,
            'is_increase': update.change > 0,
            'is_decrease': update.change < 0,
            'is_violation': False,
            'violation_reason': None,
            'monotonicity_score': 1.0,
        }

        # Check for unjustified increase
        if update.change > 0:
            if not update.has_evidence:
                if update.change > self.INCREASE_WITHOUT_EVIDENCE_THRESHOLD:
                    analysis['is_violation'] = True
                    analysis['violation_reason'] = 'increase_without_evidence'
                    analysis['monotonicity_score'] = 0.5
                    self._unjustified_increases += 1
                else:
                    analysis['monotonicity_score'] = 0.8

            # Check for rapid increase
            if update.change > self.RAPID_INCREASE_THRESHOLD:
                analysis['rapid_increase'] = True
                analysis['monotonicity_score'] *= 0.7

        # Check trajectory
        if len(state.history) >= 3:
            recent_changes = [u.change for u in state.history[-3:]]
            if all(c > 0 for c in recent_changes):
                analysis['upward_trend'] = True
                if not update.has_evidence:
                    analysis['monotonicity_score'] *= 0.8

        return analysis

    def get_node_state(self, node_id: str) -> Optional[NodeConfidenceState]:
        """Get confidence state for a node."""
        return self._node_states.get(node_id)

    def compute_monotonicity_score(self, node_id: str) -> float:
        """Compute monotonicity adherence score for a node.

        Returns:
            Score 0-1 where 1 = perfect monotonicity (only decreases)
        """
        state = self._node_states.get(node_id)
        if not state or state.update_count == 0:
            return 1.0

        # Ratio of justified vs unjustified increases
        unjustified_increases = sum(
            1 for u in state.history
            if u.change > 0 and not u.has_evidence
        )

        if state.update_count == 0:
            return 1.0

        violation_ratio = unjustified_increases / state.update_count
        return max(0.0, 1.0 - violation_ratio)

    def get_aggregate_metrics(self) -> Dict[str, Any]:
        """Get aggregate confidence tracking metrics."""
        total_updates = self._total_increases + self._total_decreases

        return {
            'total_updates': total_updates,
            'total_increases': self._total_increases,
            'total_decreases': self._total_decreases,
            'unjustified_increases': self._unjustified_increases,
            'increase_ratio': (
                self._total_increases / total_updates
                if total_updates > 0 else 0.0
            ),
            'unjustified_ratio': (
                self._unjustified_increases / self._total_increases
                if self._total_increases > 0 else 0.0
            ),
            'nodes_tracked': len(self._node_states),
            'violations_count': len(self._violations),
        }

    def get_recent_violations(self, limit: int = 10) -> List[Dict[str, Any]]:
        """Get recent violations."""
        return self._violations[-limit:]

    def get_node_trajectory(self, node_id: str) -> List[Tuple[int, float]]:
        """Get confidence trajectory for a node.

        Returns:
            List of (epoch, confidence) tuples
        """
        state = self._node_states.get(node_id)
        if not state:
            return []

        return [
            (u.epoch, u.new_confidence)
            for u in state.history
        ]

    def detect_confidence_drift(self, window_epochs: int = 10) -> Dict[str, Any]:
        """Detect systematic confidence drift across the graph.

        Args:
            window_epochs: Number of recent epochs to analyze

        Returns:
            Drift analysis results
        """
        if not self._recent_updates:
            return {'drift_detected': False}

        # Filter to recent epochs
        min_epoch = self._current_epoch - window_epochs
        recent = [
            u for u in self._recent_updates
            if u.epoch >= min_epoch
        ]

        if not recent:
            return {'drift_detected': False}

        # Compute statistics
        changes = [u.change for u in recent]
        increases = [c for c in changes if c > 0]
        decreases = [c for c in changes if c < 0]

        avg_change = sum(changes) / len(changes)
        increase_ratio = len(increases) / len(changes) if changes else 0

        # Detect upward drift
        drift_detected = avg_change > 0.05 and increase_ratio > 0.6

        return {
            'drift_detected': drift_detected,
            'average_change': avg_change,
            'increase_ratio': increase_ratio,
            'samples': len(recent),
            'severity': 'high' if avg_change > 0.1 else 'medium' if avg_change > 0.05 else 'low',
        }

    def reset(self):
        """Reset tracker state."""
        self._node_states.clear()
        self._total_increases = 0
        self._total_decreases = 0
        self._unjustified_increases = 0
        self._violations.clear()
        self._recent_updates.clear()


def create_confidence_tracker() -> ConfidenceTrajectoryTracker:
    """Factory function."""
    return ConfidenceTrajectoryTracker()


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)

    tracker = ConfidenceTrajectoryTracker()

    # Simulate some updates
    print("Simulating confidence updates...")

    # Valid decrease
    result = tracker.record_update(
        node_id="claim_1",
        old_confidence=0.8,
        new_confidence=0.75,
        has_evidence=False,
    )
    print(f"Decrease: {result}")

    # Valid increase with evidence
    result = tracker.record_update(
        node_id="claim_1",
        old_confidence=0.75,
        new_confidence=0.85,
        has_evidence=True,
        justification="New supporting evidence found",
    )
    print(f"Justified increase: {result}")

    # Invalid increase without evidence
    result = tracker.record_update(
        node_id="claim_2",
        old_confidence=0.6,
        new_confidence=0.8,
        has_evidence=False,
    )
    print(f"Unjustified increase: {result}")

    # Get metrics
    metrics = tracker.get_aggregate_metrics()
    print(f"\nAggregate metrics: {metrics}")

    # Get violations
    violations = tracker.get_recent_violations()
    print(f"\nViolations: {violations}")

    # Check drift
    drift = tracker.detect_confidence_drift()
    print(f"\nDrift detection: {drift}")
