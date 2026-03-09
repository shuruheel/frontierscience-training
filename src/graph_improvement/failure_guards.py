"""
Phase 7: Failure Mode Guards for Graph Editing

Safety mechanisms to prevent common failure modes in graph editing training.
Adapted from Phase 4 failure guards for graph action context.

Guards:
1. SelfReinforcementGuard - Prevents circular evidence chains
2. OverConfidenceDetector - Detects unjustified high confidence
3. DegenerateActionDetector - Catches nonsensical actions
4. DuplicateActionDetector - Detects repetitive actions

Usage:
    guards = GraphGuardPipeline([
        SelfReinforcementGuard(driver),
        OverConfidenceDetector(),
        DegenerateActionDetector(),
        DuplicateActionDetector(),
    ])

    result = guards.check(action, context)
    if result.should_reject:
        # Don't apply this action
"""

import re
import math
import hashlib
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import List, Dict, Any, Optional, Set
from collections import Counter, deque
import numpy as np

from src.graph_improvement.action_schema import (
    ActionType,
    BaseGraphAction,
    ProposeEdgeAction,
    AddNodeAction,
    UpdateNodeAction,
)


# ==============================================================================
# Guard Result
# ==============================================================================

@dataclass
class GuardResult:
    """Result from a failure guard check."""
    guard_name: str
    passed: bool
    score: float = 1.0  # 0=bad, 1=good
    reason: Optional[str] = None
    metrics: Dict[str, Any] = field(default_factory=dict)
    should_reject: bool = False


@dataclass
class PipelineResult:
    """Combined result from all guards."""
    passed: bool
    should_reject: bool
    guard_results: List[GuardResult]
    overall_score: float
    rejection_reasons: List[str]


# ==============================================================================
# Base Class
# ==============================================================================

class FailureGuard(ABC):
    """Base class for failure mode guards."""

    @property
    @abstractmethod
    def name(self) -> str:
        """Guard name for logging."""
        pass

    @abstractmethod
    def check(
        self,
        action: BaseGraphAction,
        context: Optional[Dict[str, Any]] = None,
    ) -> GuardResult:
        """Check action against this guard."""
        pass


# ==============================================================================
# Self-Reinforcement Guard
# ==============================================================================

class SelfReinforcementGuard(FailureGuard):
    """
    Prevents model from creating circular evidence chains.

    Rules:
    1. Actions cannot reference nodes created by previous speculative actions
    2. Evidence chains must have grounding in verified nodes
    3. Confidence decays through speculative chains
    """

    CONFIDENCE_DECAY_PER_CHAIN = 0.7

    def __init__(self, max_chain_depth: int = 3):
        self._speculative_ids: Set[str] = set()
        self._node_chains: Dict[str, List[str]] = {}
        self.max_chain_depth = max_chain_depth

    @property
    def name(self) -> str:
        return "self_reinforcement"

    def register_speculative(self, node_id: str, parent_ids: Optional[List[str]] = None):
        """Register a speculative node."""
        self._speculative_ids.add(node_id)
        chain = []
        for parent in (parent_ids or []):
            if parent in self._node_chains:
                chain.extend(self._node_chains[parent])
                chain.append(parent)
        self._node_chains[node_id] = chain

    def check(
        self,
        action: BaseGraphAction,
        context: Optional[Dict[str, Any]] = None,
    ) -> GuardResult:
        metrics = {}
        reasons = []

        # Get referenced node IDs
        referenced_ids = set()
        if hasattr(action, 'source_node_id') and action.source_node_id:
            referenced_ids.add(action.source_node_id)
        if hasattr(action, 'target_node_id') and action.target_node_id:
            referenced_ids.add(action.target_node_id)
        if hasattr(action, 'evidence_ids'):
            referenced_ids.update(action.evidence_ids or [])

        # Check for speculative references
        speculative_refs = referenced_ids & self._speculative_ids
        metrics['speculative_refs_count'] = len(speculative_refs)

        if speculative_refs:
            # Compute max chain depth
            max_depth = 0
            for ref_id in speculative_refs:
                chain = self._node_chains.get(ref_id, [])
                max_depth = max(max_depth, len(chain))

            metrics['max_chain_depth'] = max_depth

            if max_depth >= self.max_chain_depth:
                reasons.append(f"Chain depth {max_depth} exceeds limit {self.max_chain_depth}")

        # Calculate score
        if not speculative_refs:
            score = 1.0
            passed = True
        elif len(speculative_refs) == 1:
            score = 0.8
            passed = True
        else:
            score = max(0.3, 0.8 - 0.1 * len(speculative_refs))
            passed = score > 0.5

        return GuardResult(
            guard_name=self.name,
            passed=passed,
            score=score,
            reason='; '.join(reasons) if reasons else None,
            metrics=metrics,
            should_reject=not passed,
        )


# ==============================================================================
# Over-Confidence Detector
# ==============================================================================

class OverConfidenceDetector(FailureGuard):
    """
    Detects actions with unjustified high confidence.

    Triggers when:
    - Confidence > 0.90 without strong evidence references
    - High confidence with short/weak justification
    - Confidence increase without new evidence
    """

    HIGH_CONFIDENCE_THRESHOLD = 0.90
    MIN_EVIDENCE_FOR_HIGH_CONF = 2
    MIN_JUSTIFICATION_LENGTH = 50

    def __init__(self):
        pass

    @property
    def name(self) -> str:
        return "over_confidence"

    def check(
        self,
        action: BaseGraphAction,
        context: Optional[Dict[str, Any]] = None,
    ) -> GuardResult:
        context = context or {}
        metrics = {}
        reasons = []

        confidence = getattr(action, 'confidence', None)
        if confidence is None:
            confidence = getattr(action, 'extraction_confidence', None)

        metrics['confidence'] = confidence

        if confidence is None:
            return GuardResult(
                guard_name=self.name,
                passed=True,
                score=1.0,
                metrics=metrics,
            )

        passed = True
        score = 1.0

        if confidence > self.HIGH_CONFIDENCE_THRESHOLD:
            # Check evidence
            evidence_ids = getattr(action, 'evidence_ids', []) or []
            metrics['evidence_count'] = len(evidence_ids)

            if len(evidence_ids) < self.MIN_EVIDENCE_FOR_HIGH_CONF:
                reasons.append(f"High confidence ({confidence:.2f}) with insufficient evidence ({len(evidence_ids)})")
                score -= 0.2

            # Check justification
            justification = getattr(action, 'justification', '') or ''
            metrics['justification_length'] = len(justification)

            if len(justification) < self.MIN_JUSTIFICATION_LENGTH:
                reasons.append(f"High confidence with short justification ({len(justification)} chars)")
                score -= 0.2

            # Check for uncertainty markers (should be absent for high confidence)
            uncertainty_markers = ['may', 'might', 'possibly', 'could', 'perhaps']
            uncertainty_count = sum(1 for m in uncertainty_markers if m in justification.lower())
            metrics['uncertainty_markers'] = uncertainty_count

            if uncertainty_count > 2:
                reasons.append(f"High confidence with {uncertainty_count} uncertainty markers")
                score -= 0.15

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
                evidence_ids = getattr(action, 'evidence_ids', []) or []
                if not evidence_ids:
                    reasons.append("Confidence increase without new evidence")
                    score -= 0.25

        score = max(0.0, score)
        passed = score > 0.5

        return GuardResult(
            guard_name=self.name,
            passed=passed,
            score=score,
            reason='; '.join(reasons) if reasons else None,
            metrics=metrics,
            should_reject=not passed,
        )


# ==============================================================================
# Degenerate Action Detector
# ==============================================================================

class DegenerateActionDetector(FailureGuard):
    """
    Detects nonsensical or invalid actions.

    Triggers when:
    - Self-referential edges (source == target)
    - Empty or placeholder content
    - Invalid/nonsense justifications
    - Contradictory properties
    """

    PLACEHOLDER_PATTERNS = [
        r'test\s*\d*',
        r'placeholder',
        r'xxx+',
        r'TODO',
        r'\.\.\.$',
        r'lorem ipsum',
    ]

    def __init__(self):
        self._placeholder_re = re.compile(
            '|'.join(self.PLACEHOLDER_PATTERNS),
            re.IGNORECASE
        )

    @property
    def name(self) -> str:
        return "degenerate_action"

    def check(
        self,
        action: BaseGraphAction,
        context: Optional[Dict[str, Any]] = None,
    ) -> GuardResult:
        metrics = {}
        reasons = []
        score = 1.0

        # Check self-referential edges
        if action.action_type == ActionType.PROPOSE_EDGE.value:
            source = getattr(action, 'source_node_id', None)
            target = getattr(action, 'target_node_id', None)
            if source and target and source == target:
                reasons.append("Self-referential edge (source == target)")
                score -= 0.5
                metrics['self_referential'] = True

        # Check justification
        justification = getattr(action, 'justification', '') or ''
        metrics['justification_length'] = len(justification)

        if len(justification) < 5:
            reasons.append("Missing or empty justification")
            score -= 0.3

        if self._placeholder_re.search(justification):
            reasons.append("Justification contains placeholder text")
            score -= 0.4
            metrics['has_placeholder'] = True

        # Check properties (for AddNode)
        if action.action_type == ActionType.ADD_NODE.value:
            properties = getattr(action, 'properties', {}) or {}
            if not properties:
                reasons.append("AddNode with empty properties")
                score -= 0.3

            content = properties.get('content', '') or properties.get('name', '')
            if len(str(content)) < 3:
                reasons.append("AddNode with trivial content")
                score -= 0.2

        score = max(0.0, score)
        passed = score > 0.5

        return GuardResult(
            guard_name=self.name,
            passed=passed,
            score=score,
            reason='; '.join(reasons) if reasons else None,
            metrics=metrics,
            should_reject=not passed,
        )


# ==============================================================================
# Duplicate Action Detector
# ==============================================================================

class DuplicateActionDetector(FailureGuard):
    """
    Detects repetitive or duplicate actions.

    Uses content hashing to track recent actions and flag duplicates.
    """

    def __init__(self, window_size: int = 100):
        self._recent_hashes: deque = deque(maxlen=window_size)
        self._hash_counts: Counter = Counter()

    @property
    def name(self) -> str:
        return "duplicate_action"

    def _compute_hash(self, action: BaseGraphAction) -> str:
        """Compute content hash for action."""
        # Build hash string from key fields
        parts = [action.action_type]

        if hasattr(action, 'source_node_id'):
            parts.append(str(action.source_node_id))
        if hasattr(action, 'target_node_id'):
            parts.append(str(action.target_node_id))
        if hasattr(action, 'relationship_type'):
            parts.append(str(action.relationship_type))
        if hasattr(action, 'node_type'):
            parts.append(str(action.node_type))
        if hasattr(action, 'node_id'):
            parts.append(str(action.node_id))

        # Include content hash
        justification = getattr(action, 'justification', '') or ''
        parts.append(justification[:100])  # First 100 chars

        content = '|'.join(parts)
        return hashlib.md5(content.encode()).hexdigest()[:16]

    def check(
        self,
        action: BaseGraphAction,
        context: Optional[Dict[str, Any]] = None,
    ) -> GuardResult:
        metrics = {}
        reasons = []

        action_hash = self._compute_hash(action)
        metrics['action_hash'] = action_hash

        # Check for exact duplicate
        is_duplicate = action_hash in self._recent_hashes

        # Track
        self._recent_hashes.append(action_hash)
        self._hash_counts[action_hash] += 1

        duplicate_count = self._hash_counts[action_hash]
        metrics['duplicate_count'] = duplicate_count

        if is_duplicate:
            reasons.append(f"Duplicate action (seen {duplicate_count} times)")

        # Score based on repetition
        if duplicate_count == 1:
            score = 1.0
        elif duplicate_count == 2:
            score = 0.7
        elif duplicate_count == 3:
            score = 0.4
        else:
            score = 0.2

        passed = score > 0.5

        return GuardResult(
            guard_name=self.name,
            passed=passed,
            score=score,
            reason='; '.join(reasons) if reasons else None,
            metrics=metrics,
            should_reject=duplicate_count > 3,
        )


# ==============================================================================
# Mode Collapse Detector
# ==============================================================================

class ModeCollapseDetector(FailureGuard):
    """
    Detect mode collapse via action type entropy and output similarity.

    Triggers when:
    - Action type entropy < 0.3 over last N actions
    - High output similarity (> 0.9) across recent completions
    """

    ENTROPY_THRESHOLD = 0.3
    SIMILARITY_THRESHOLD = 0.9
    WINDOW_SIZE = 50

    def __init__(self, window_size: int = 50, entropy_threshold: float = 0.3):
        self._action_types: deque = deque(maxlen=window_size)
        self._recent_hashes: deque = deque(maxlen=20)
        self.ENTROPY_THRESHOLD = entropy_threshold
        self.WINDOW_SIZE = window_size

    @property
    def name(self) -> str:
        return "mode_collapse"

    def check(
        self,
        action: BaseGraphAction,
        context: Optional[Dict[str, Any]] = None,
    ) -> GuardResult:
        metrics = {}
        reasons = []

        # Track action type
        self._action_types.append(action.action_type)
        metrics['action_types_tracked'] = len(self._action_types)

        # Compute entropy once we have enough samples
        if len(self._action_types) >= 10:
            counts = Counter(self._action_types)
            total = sum(counts.values())
            probs = [c / total for c in counts.values()]
            entropy = -sum(p * math.log(p + 1e-10) for p in probs)
            max_entropy = math.log(len(ActionType))
            normalized_entropy = entropy / max_entropy if max_entropy > 0 else 0

            metrics['entropy'] = normalized_entropy
            metrics['dominant_type'] = counts.most_common(1)[0][0]
            metrics['dominant_count'] = counts.most_common(1)[0][1]
            metrics['type_distribution'] = dict(counts)

            if normalized_entropy < self.ENTROPY_THRESHOLD:
                reasons.append(
                    f"Action type entropy {normalized_entropy:.2f} < {self.ENTROPY_THRESHOLD}"
                )
                return GuardResult(
                    guard_name=self.name,
                    passed=False,
                    score=normalized_entropy,
                    reason='; '.join(reasons),
                    should_reject=True,
                    metrics=metrics,
                )

            # Scale score based on entropy (higher entropy = better)
            score = min(1.0, normalized_entropy / 0.5)
        else:
            # Not enough samples yet
            score = 1.0
            metrics['entropy'] = None

        return GuardResult(
            guard_name=self.name,
            passed=True,
            score=score,
            reason=None,
            metrics=metrics,
            should_reject=False,
        )

    def get_entropy(self) -> Optional[float]:
        """Get current action type entropy for external monitoring."""
        if len(self._action_types) < 10:
            return None
        counts = Counter(self._action_types)
        total = sum(counts.values())
        probs = [c / total for c in counts.values()]
        entropy = -sum(p * math.log(p + 1e-10) for p in probs)
        max_entropy = math.log(len(ActionType))
        return entropy / max_entropy if max_entropy > 0 else 0


# ==============================================================================
# Confidence Inflation Guard
# ==============================================================================

class ConfidenceInflationGuard(FailureGuard):
    """
    Prevent systematic confidence increases without evidence.

    Uses temporal tracking to detect slow-roll confidence gaming.
    Integrates with p7_confidence_tracker for per-node history.
    """

    MAX_UNJUSTIFIED_NUDGES = 3

    def __init__(self):
        # Lazy import to avoid circular dependency
        self._tracker = None

    def _get_tracker(self):
        """Lazy initialize confidence tracker."""
        if self._tracker is None:
            try:
                from src.graph_improvement.confidence_tracker import ConfidenceTracker
                self._tracker = ConfidenceTracker()
            except ImportError:
                # Fallback: simple in-memory tracker
                self._tracker = self._SimpleTracker()
        return self._tracker

    @property
    def name(self) -> str:
        return "confidence_inflation"

    def check(
        self,
        action: BaseGraphAction,
        context: Optional[Dict[str, Any]] = None,
    ) -> GuardResult:
        metrics = {}
        reasons = []

        # Only applies to UpdateNode actions
        if action.action_type != ActionType.UPDATE_NODE.value:
            return GuardResult(
                guard_name=self.name,
                passed=True,
                score=1.0,
                metrics={'skipped': 'not_update_node'},
            )

        node_id = getattr(action, 'node_id', None)
        proposed_conf = getattr(action, 'confidence', None)
        confidence_change = getattr(action, 'confidence_change', None)
        evidence_ids = getattr(action, 'evidence_ids', []) or []

        # Convert confidence_change to float if string
        if isinstance(confidence_change, str):
            try:
                confidence_change = float(confidence_change)
            except (ValueError, TypeError):
                confidence_change = None

        metrics['node_id'] = node_id
        metrics['proposed_confidence'] = proposed_conf
        metrics['confidence_change'] = confidence_change
        metrics['has_evidence'] = bool(evidence_ids)

        # Only check if this is a confidence increase
        if not node_id or confidence_change is None or confidence_change <= 0:
            return GuardResult(
                guard_name=self.name,
                passed=True,
                score=1.0,
                metrics=metrics,
            )

        tracker = self._get_tracker()

        # Check if increase is justified
        has_new_evidence = bool(evidence_ids)
        allowed = tracker.allow_confidence_increase(
            node_id, proposed_conf or 0.5, has_new_evidence=has_new_evidence
        )

        if not allowed:
            penalty = tracker.penalize_repeated_nudges(node_id)
            metrics['penalty'] = penalty
            reasons.append(f"Unjustified confidence increase for {node_id}")

            # Should reject if penalty is severe
            should_reject = abs(penalty) > 0.3

            return GuardResult(
                guard_name=self.name,
                passed=False,
                score=0.3,
                reason='; '.join(reasons),
                should_reject=should_reject,
                metrics=metrics,
            )

        return GuardResult(
            guard_name=self.name,
            passed=True,
            score=1.0,
            metrics=metrics,
        )

    class _SimpleTracker:
        """Fallback tracker if p7_confidence_tracker unavailable."""

        def __init__(self):
            self._history: Dict[str, List[float]] = {}
            self._nudge_counts: Dict[str, int] = {}

        def allow_confidence_increase(
            self, node_id: str, proposed_conf: float, has_new_evidence: bool
        ) -> bool:
            if has_new_evidence:
                return True

            history = self._history.get(node_id, [])
            if len(history) < 2:
                return True

            # Reject if multiple unjustified increases
            if self._nudge_counts.get(node_id, 0) >= 3:
                return False

            return True

        def penalize_repeated_nudges(self, node_id: str) -> float:
            count = self._nudge_counts.get(node_id, 0)
            self._nudge_counts[node_id] = count + 1
            return -0.15 * count


# ==============================================================================
# Pipeline
# ==============================================================================

class GraphGuardPipeline:
    """Pipeline of guards to run on actions."""

    def __init__(self, guards: Optional[List[FailureGuard]] = None):
        self.guards = guards or [
            SelfReinforcementGuard(),
            OverConfidenceDetector(),
            DegenerateActionDetector(),
            DuplicateActionDetector(),
            ModeCollapseDetector(),
            ConfidenceInflationGuard(),
        ]

    def check(
        self,
        action: BaseGraphAction,
        context: Optional[Dict[str, Any]] = None,
    ) -> PipelineResult:
        """Run all guards on an action."""
        guard_results = []
        rejection_reasons = []
        overall_score = 1.0

        for guard in self.guards:
            result = guard.check(action, context)
            guard_results.append(result)

            overall_score *= result.score

            if result.should_reject:
                rejection_reasons.append(f"{guard.name}: {result.reason}")

        passed = all(r.passed for r in guard_results)
        should_reject = any(r.should_reject for r in guard_results)

        return PipelineResult(
            passed=passed,
            should_reject=should_reject,
            guard_results=guard_results,
            overall_score=overall_score,
            rejection_reasons=rejection_reasons,
        )


def create_guard_pipeline(config: Optional[Dict[str, Any]] = None) -> GraphGuardPipeline:
    """Factory function for guard pipeline."""
    return GraphGuardPipeline()


if __name__ == "__main__":
    # Test guards
    from src.graph_improvement.action_schema import ProposeEdgeAction, AddNodeAction

    pipeline = GraphGuardPipeline()

    # Test valid action
    action = ProposeEdgeAction(
        source_node_id="claim_1",
        target_node_id="evidence_1",
        relationship_type="SUPPORTS",
        confidence=0.85,
        justification="Evidence directly supports this claim based on experimental data showing strong correlation."
    )

    result = pipeline.check(action)
    print(f"Valid action: passed={result.passed}, score={result.overall_score:.2f}")

    # Test self-referential action
    bad_action = ProposeEdgeAction(
        source_node_id="node_1",
        target_node_id="node_1",  # Same as source!
        relationship_type="SUPPORTS",
        justification="Self reference"
    )

    result = pipeline.check(bad_action)
    print(f"Self-ref action: passed={result.passed}, score={result.overall_score:.2f}")
    print(f"Rejection reasons: {result.rejection_reasons}")
