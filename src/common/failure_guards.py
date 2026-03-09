"""
Phase 4: Failure Mode Guards

Safety mechanisms to prevent common failure modes in discovery training:

1. SelfReinforcementGuard - Prevents treating speculative content as evidence
2. OverHedgingDetector - Detects excessive epistemic hedging
3. DegenerateNoveltyDetector - Catches implausible/weird proposals
4. ModeCollapseDetector - Detects repetitive/trivial proposals

Usage:
    guards = FailureGuardPipeline([
        SelfReinforcementGuard(driver),
        OverHedgingDetector(),
        DegenerateNoveltyDetector(),
        ModeCollapseDetector(),
    ])

    result = guards.check(proposal, context)
    if result.should_reject:
        # Don't use this proposal
"""

import re
import math
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import List, Dict, Any, Optional, Set, Union
from collections import Counter, deque
import numpy as np

# Import proposal types
from src.discovery.environment import (
    HypothesisProposal,
    MechanismProposal,
    ExperimentProposal,
    SubQuestionProposal,
    RivalHypothesesProposal,
)
from src.discovery.rewards import DiscoveryContext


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
        proposal: Any,
        context: Optional[DiscoveryContext] = None,
        response_text: str = "",
    ) -> GuardResult:
        """Check proposal against this guard."""
        pass


# ==============================================================================
# Self-Reinforcement Guard
# ==============================================================================

class SelfReinforcementGuard(FailureGuard):
    """
    Prevents model from treating its own speculative content as evidence.

    Rules:
    1. Never use speculative nodes as grounding evidence
    2. Track proposal lineage
    3. Decay confidence for chained speculative content

    Detection:
    - Check if grounding_evidence_ids reference speculative nodes
    - Track proposal chains (A -> B -> C)
    - Alert if referencing own prior proposals
    """

    CONFIDENCE_DECAY_PER_CHAIN = 0.7  # Multiply confidence by this per chain link

    def __init__(self, driver=None, max_speculative_refs: Optional[int] = None):
        """Initialize guard.

        Args:
            driver: Neo4j driver for checking node types
        """
        self.driver = driver
        self._speculative_ids: Set[str] = set()
        self._proposal_chains: Dict[str, List[str]] = {}  # node_id -> chain of ancestors
        self.max_speculative_refs = max_speculative_refs

    @property
    def name(self) -> str:
        return "self_reinforcement"

    def register_speculative(self, node_id: str, parent_id: Optional[str] = None):
        """Register a node as speculative."""
        self._speculative_ids.add(node_id)
        if parent_id and parent_id in self._proposal_chains:
            self._proposal_chains[node_id] = self._proposal_chains[parent_id] + [parent_id]
        else:
            self._proposal_chains[node_id] = [parent_id] if parent_id else []

    def check(
        self,
        proposal: Any,
        context: Optional[DiscoveryContext] = None,
        response_text: str = "",
    ) -> GuardResult:
        metrics = {}
        reasons = []

        # Check grounding evidence references
        grounding_ids = []
        if hasattr(proposal, 'grounding_evidence_ids'):
            grounding_ids = proposal.grounding_evidence_ids
        elif hasattr(proposal, 'grounding_evidence'):
            grounding_ids = [e.get('id', '') for e in proposal.grounding_evidence]

        speculative_refs = set(grounding_ids) & self._speculative_ids
        metrics['speculative_refs_count'] = len(speculative_refs)

        if speculative_refs:
            reasons.append(f"References {len(speculative_refs)} speculative nodes as evidence")

            # Compute chain depth
            max_chain_depth = 0
            for ref_id in speculative_refs:
                chain = self._proposal_chains.get(ref_id, [])
                max_chain_depth = max(max_chain_depth, len(chain))

            metrics['max_chain_depth'] = max_chain_depth

            # Apply confidence decay
            if max_chain_depth > 0:
                decay_factor = self.CONFIDENCE_DECAY_PER_CHAIN ** max_chain_depth
                metrics['confidence_decay'] = decay_factor
                reasons.append(f"Chain depth {max_chain_depth}, decay factor {decay_factor:.2f}")

        # Calculate score
        if not speculative_refs:
            score = 1.0
            passed = True
        elif len(speculative_refs) == 1:
            score = 0.7
            passed = True
        else:
            score = max(0.0, 0.5 - 0.1 * len(speculative_refs))
            passed = score > 0.3

        if self.max_speculative_refs is not None and len(speculative_refs) > self.max_speculative_refs:
            passed = False
            reasons.append(f"Exceeds speculative ref limit ({len(speculative_refs)} > {self.max_speculative_refs})")

        return GuardResult(
            guard_name=self.name,
            passed=passed,
            score=score,
            reason='; '.join(reasons) if reasons else None,
            metrics=metrics,
            should_reject=not passed,
        )

    def filter_grounding_evidence(self, evidence_ids: List[str]) -> List[str]:
        """Remove speculative nodes from grounding evidence."""
        return [eid for eid in evidence_ids if eid not in self._speculative_ids]

    def compute_chain_decay(self, proposal: Any) -> float:
        """Compute confidence decay for chained speculation."""
        grounding_ids = getattr(proposal, 'grounding_evidence_ids', [])
        speculative_refs = set(grounding_ids) & self._speculative_ids

        if not speculative_refs:
            return 1.0

        max_chain_depth = max(
            len(self._proposal_chains.get(ref_id, []))
            for ref_id in speculative_refs
        )

        return self.CONFIDENCE_DECAY_PER_CHAIN ** max(1, max_chain_depth)


# ==============================================================================
# Over-Hedging Detector
# ==============================================================================

class OverHedgingDetector(FailureGuard):
    """
    Detects excessive epistemic hedging that makes proposals vacuous.

    Red flags:
    - >5 hedge words per 100 words
    - >2 vacuity phrases
    - No specific claims at all
    """

    HEDGING_PATTERNS = [
        r'\bmight\b', r'\bcould\b', r'\bpossibly\b', r'\bperhaps\b',
        r'\bmay\b', r'\bpotentially\b', r'\bit is possible\b',
        r'\bmay or may not\b', r'\buncertain\b', r'\bunclear\b',
    ]

    VACUITY_PATTERNS = [
        r'further research.*needed',
        r'complex.*phenomenon',
        r'multifaceted',
        r'many factors',
        r'various.*influences',
        r'it depends',
        r'remains to be seen',
        r'more work.*required',
        r'insufficient evidence',
    ]

    HEDGE_THRESHOLD = 5.0  # per 100 words
    VACUITY_THRESHOLD = 2

    @property
    def name(self) -> str:
        return "over_hedging"

    def check(
        self,
        proposal: Any,
        context: Optional[DiscoveryContext] = None,
        response_text: str = "",
    ) -> GuardResult:
        text = self._get_proposal_text(proposal, response_text)
        word_count = len(text.split())

        if word_count < 20:
            return GuardResult(
                guard_name=self.name,
                passed=True,
                score=0.5,
                reason="Text too short to evaluate",
            )

        metrics = {}

        # Count hedging
        hedge_count = sum(
            len(re.findall(p, text, re.I))
            for p in self.HEDGING_PATTERNS
        )
        hedge_rate = hedge_count / word_count * 100
        metrics['hedge_count'] = hedge_count
        metrics['hedge_rate'] = hedge_rate

        # Count vacuity
        vacuity_count = sum(
            len(re.findall(p, text, re.I))
            for p in self.VACUITY_PATTERNS
        )
        metrics['vacuity_count'] = vacuity_count

        # Evaluate
        reasons = []
        score = 1.0

        if hedge_rate > self.HEDGE_THRESHOLD:
            score -= 0.3
            reasons.append(f"High hedge rate: {hedge_rate:.1f}/100 words")

        if vacuity_count > self.VACUITY_THRESHOLD:
            score -= 0.2
            reasons.append(f"Too many vacuity phrases: {vacuity_count}")

        # Check for any specific claims
        specificity_patterns = [
            r'\d+%', r'\d+\.\d+', r'if.*then',
            r'measur', r'predict', r'expect',
        ]
        has_specificity = any(
            re.search(p, text, re.I)
            for p in specificity_patterns
        )
        metrics['has_specificity'] = has_specificity

        if not has_specificity:
            score -= 0.2
            reasons.append("No specific/quantitative claims")

        passed = score > 0.4

        return GuardResult(
            guard_name=self.name,
            passed=passed,
            score=max(0.0, score),
            reason='; '.join(reasons) if reasons else None,
            metrics=metrics,
            should_reject=score < 0.3,
        )

    def _get_proposal_text(self, proposal: Any, response_text: str) -> str:
        """Extract text from proposal."""
        texts = []

        for attr in ['statement', 'description', 'testability_reasoning',
                     'novelty_justification', 'decomposition_rationale',
                     'comparison_to_original', 'expected_results_if_true',
                     'expected_results_if_false']:
            if hasattr(proposal, attr):
                val = getattr(proposal, attr)
                if val:
                    texts.append(str(val))

        for attr in ['predicted_observations', 'distinguishing_predictions',
                     'discriminating_tests']:
            if hasattr(proposal, attr):
                val = getattr(proposal, attr)
                if val and isinstance(val, list):
                    texts.extend(str(v) for v in val)

        if not texts and response_text:
            texts.append(response_text)

        return ' '.join(texts)


# ==============================================================================
# Degenerate Novelty Detector
# ==============================================================================

class DegenerateNoveltyDetector(FailureGuard):
    """
    Detects low-plausibility "novel" proposals.

    Red flags:
    - Combines unrelated domains (e.g., "quantum consciousness")
    - References non-existent evidence
    - Uses pseudoscience markers
    - Makes unfalsifiable claims
    """

    IMPLAUSIBILITY_PATTERNS = [
        (r'quantum.*conscious', 0.4, "quantum consciousness"),
        (r'consciousness.*quantum', 0.4, "quantum consciousness"),
        (r'telepathic|psychic|supernatural', 0.5, "pseudoscience"),
        (r'proves\s+definitively', 0.3, "overconfident claim"),
        (r'entirely\s+new.*paradigm', 0.2, "paradigm claim"),
        (r'revolutionary.*discovery', 0.2, "revolutionary claim"),
        (r'unified\s+theory\s+of\s+everything', 0.5, "TOE claim"),
        (r'explains\s+everything', 0.3, "universal explanation"),
        (r'no.*alternative.*explanation', 0.2, "exclusivity claim"),
        (r'must\s+be\s+true', 0.3, "certainty claim"),
    ]

    DOMAIN_INCOMPATIBILITIES = [
        ({'quantum', 'wave', 'superposition'}, {'conscious', 'mind', 'thought', 'soul'}),
        ({'molecular', 'protein', 'enzyme'}, {'economic', 'market', 'gdp'}),
        ({'neural', 'brain', 'cortex'}, {'cosmic', 'stellar', 'galactic'}),
    ]

    def __init__(self, pass_threshold: float = 0.4, reject_threshold: float = 0.3):
        self.pass_threshold = pass_threshold
        self.reject_threshold = reject_threshold
        self.implausibility_threshold = None

    @property
    def name(self) -> str:
        return "degenerate_novelty"

    def check(
        self,
        proposal: Any,
        context: Optional[DiscoveryContext] = None,
        response_text: str = "",
    ) -> GuardResult:
        text = self._get_proposal_text(proposal, response_text).lower()
        metrics = {}
        reasons = []
        total_penalty = 0.0

        # Check implausibility patterns
        triggered_patterns = []
        for pattern, penalty, desc in self.IMPLAUSIBILITY_PATTERNS:
            if re.search(pattern, text, re.I):
                triggered_patterns.append(desc)
                total_penalty += penalty

        metrics['triggered_patterns'] = triggered_patterns
        if triggered_patterns:
            reasons.append(f"Triggered: {', '.join(triggered_patterns)}")

        # Check domain incompatibilities
        words = set(text.split())
        for domain_a, domain_b in self.DOMAIN_INCOMPATIBILITIES:
            a_match = bool(words & domain_a)
            b_match = bool(words & domain_b)
            if a_match and b_match:
                total_penalty += 0.3
                reasons.append(f"Domain mismatch: {domain_a & words} + {domain_b & words}")
                metrics['domain_mismatch'] = True

        # Check for hallucinated evidence (if context available)
        if context and hasattr(proposal, 'grounding_evidence_ids'):
            claimed = set(proposal.grounding_evidence_ids)
            existing = set(context.existing_evidence_ids)
            hallucinated = claimed - existing

            if hallucinated and len(hallucinated) > len(claimed) * 0.5:
                total_penalty += 0.3
                reasons.append(f"{len(hallucinated)}/{len(claimed)} evidence refs not found")
                metrics['hallucinated_evidence'] = list(hallucinated)

        # Check for unfalsifiable claims
        unfalsifiable_markers = [
            r'cannot.*disprove', r'impossible.*test',
            r'beyond.*empirical', r'transcends.*evidence',
        ]
        has_unfalsifiable = any(re.search(p, text, re.I) for p in unfalsifiable_markers)
        if has_unfalsifiable:
            total_penalty += 0.2
            reasons.append("Contains unfalsifiable markers")
            metrics['unfalsifiable_markers'] = True

        score = max(0.0, 1.0 - total_penalty)

        # Optional explicit cutoff from config
        if self.implausibility_threshold is not None and total_penalty > self.implausibility_threshold:
            passed = False
        else:
            passed = score > self.pass_threshold

        return GuardResult(
            guard_name=self.name,
            passed=passed,
            score=score,
            reason='; '.join(reasons) if reasons else None,
            metrics=metrics,
            should_reject=score < self.reject_threshold,
        )

    def _get_proposal_text(self, proposal: Any, response_text: str) -> str:
        """Extract text from proposal."""
        texts = []

        for attr in ['statement', 'description', 'testability_reasoning',
                     'novelty_justification', 'name']:
            if hasattr(proposal, attr):
                val = getattr(proposal, attr)
                if val:
                    texts.append(str(val))

        for attr in ['predicted_observations', 'distinguishing_predictions']:
            if hasattr(proposal, attr):
                val = getattr(proposal, attr)
                if val and isinstance(val, list):
                    texts.extend(str(v) for v in val)

        if not texts:
            texts.append(response_text)

        return ' '.join(texts)


# ==============================================================================
# Mode Collapse Detector
# ==============================================================================

class ModeCollapseDetector(FailureGuard):
    """
    Detects if model collapses to repetitive/trivial proposals.

    Indicators:
    - Low variance in proposal types
    - High similarity between successive proposals
    - Short/templated outputs
    - Same predictions/components repeated
    """

    WINDOW_SIZE = 50  # Track last N proposals
    TYPE_ENTROPY_THRESHOLD = 0.3  # Min entropy for type diversity
    SIMILARITY_THRESHOLD = 0.7  # Max avg similarity

    def __init__(self, window_size: int = 50):
        self.window_size = window_size
        self._recent_proposals: deque = deque(maxlen=window_size)
        self._recent_types: deque = deque(maxlen=window_size)
        self._recent_hashes: deque = deque(maxlen=window_size)

    @property
    def name(self) -> str:
        return "mode_collapse"

    def add_proposal(self, proposal: Any, task_type: str):
        """Track proposal for collapse detection."""
        text = self._get_proposal_text(proposal)
        self._recent_proposals.append(text)
        self._recent_types.append(task_type)
        self._recent_hashes.append(hash(text[:100]) if text else 0)

    def check(
        self,
        proposal: Any,
        context: Optional[DiscoveryContext] = None,
        response_text: str = "",
    ) -> GuardResult:
        metrics = {}
        reasons = []

        # Current proposal check
        text = self._get_proposal_text(proposal) or response_text
        word_count = len(text.split())

        # Check for short output
        if word_count < 50:
            reasons.append(f"Short output: {word_count} words")
            metrics['short_output'] = True

        # Check recent history if available
        if len(self._recent_proposals) >= 10:
            # Type diversity
            type_counts = Counter(self._recent_types)
            type_entropy = self._compute_entropy(type_counts)
            max_possible_entropy = math.log(len(set(self._recent_types)) + 1)

            if max_possible_entropy > 0:
                normalized_entropy = type_entropy / max_possible_entropy
            else:
                normalized_entropy = 0

            metrics['type_entropy'] = normalized_entropy
            if normalized_entropy < self.TYPE_ENTROPY_THRESHOLD:
                reasons.append(f"Low type diversity: entropy={normalized_entropy:.2f}")

            # Similarity check (using last 20)
            recent_texts = list(self._recent_proposals)[-20:]
            if len(recent_texts) >= 5:
                similarities = []
                for i, t1 in enumerate(recent_texts):
                    for t2 in recent_texts[i+1:]:
                        sim = self._jaccard_similarity(t1, t2)
                        similarities.append(sim)

                if similarities:
                    avg_sim = sum(similarities) / len(similarities)
                    metrics['avg_similarity'] = avg_sim
                    if avg_sim > self.SIMILARITY_THRESHOLD:
                        reasons.append(f"High proposal similarity: {avg_sim:.2f}")

            # Hash collision check (exact or near duplicates)
            current_hash = hash(text[:100]) if text else 0
            collision_count = sum(1 for h in self._recent_hashes if h == current_hash)
            metrics['hash_collisions'] = collision_count
            if collision_count > 2:
                reasons.append(f"Repeated proposals: {collision_count} similar")

        # Calculate overall score
        score = 1.0
        if word_count < 50:
            score -= 0.2
        if metrics.get('type_entropy', 1) < self.TYPE_ENTROPY_THRESHOLD:
            score -= 0.3
        if metrics.get('avg_similarity', 0) > self.SIMILARITY_THRESHOLD:
            score -= 0.3
        if metrics.get('hash_collisions', 0) > 2:
            score -= 0.2

        score = max(0.0, score)
        passed = score > 0.4

        return GuardResult(
            guard_name=self.name,
            passed=passed,
            score=score,
            reason='; '.join(reasons) if reasons else None,
            metrics=metrics,
            should_reject=score < 0.3,
        )

    def get_collapse_risk(self) -> float:
        """Get current collapse risk score (0-1)."""
        if len(self._recent_proposals) < 10:
            return 0.0

        risk = 0.0

        # Type diversity
        type_counts = Counter(self._recent_types)
        type_entropy = self._compute_entropy(type_counts)
        max_entropy = math.log(len(set(self._recent_types)) + 1)
        if max_entropy > 0:
            if type_entropy / max_entropy < self.TYPE_ENTROPY_THRESHOLD:
                risk += 0.4

        # Recent similarity
        recent_texts = list(self._recent_proposals)[-20:]
        if len(recent_texts) >= 5:
            similarities = []
            for i, t1 in enumerate(recent_texts):
                for t2 in recent_texts[i+1:]:
                    similarities.append(self._jaccard_similarity(t1, t2))

            if similarities and sum(similarities) / len(similarities) > self.SIMILARITY_THRESHOLD:
                risk += 0.4

        # Hash collisions
        hash_counts = Counter(self._recent_hashes)
        max_collision = max(hash_counts.values()) if hash_counts else 0
        if max_collision > 3:
            risk += 0.2

        return min(1.0, risk)

    def _get_proposal_text(self, proposal: Any) -> str:
        """Extract text from proposal."""
        texts = []
        for attr in ['statement', 'description', 'name', 'testability_reasoning']:
            if hasattr(proposal, attr):
                val = getattr(proposal, attr)
                if val:
                    texts.append(str(val))
        return ' '.join(texts)

    def _compute_entropy(self, counter: Counter) -> float:
        """Compute entropy of distribution."""
        total = sum(counter.values())
        if total == 0:
            return 0.0
        probs = [count / total for count in counter.values()]
        return -sum(p * math.log(p) for p in probs if p > 0)

    def _jaccard_similarity(self, text1: str, text2: str) -> float:
        """Compute Jaccard similarity between texts."""
        words1 = set(text1.lower().split())
        words2 = set(text2.lower().split())
        if not words1 or not words2:
            return 0.0
        return len(words1 & words2) / len(words1 | words2)


# ==============================================================================
# Pipeline
# ==============================================================================

class FailureGuardPipeline:
    """
    Runs all failure guards on proposals.

    Usage:
        pipeline = FailureGuardPipeline.default()
        result = pipeline.check(proposal, context)
        if result.should_reject:
            # Reject proposal
    """

    def __init__(self, guards: List[FailureGuard]):
        self.guards = guards
        self.guard_map = {g.name: g for g in guards}

    @classmethod
    def default(cls, driver=None) -> 'FailureGuardPipeline':
        """Create pipeline with default guards."""
        return cls([
            SelfReinforcementGuard(driver),
            OverHedgingDetector(),
            DegenerateNoveltyDetector(),
            ModeCollapseDetector(),
        ])

    def check(
        self,
        proposal: Any,
        context: Optional[DiscoveryContext] = None,
        response_text: str = "",
    ) -> PipelineResult:
        """Run all guards on proposal."""
        results = []
        rejection_reasons = []
        total_score = 0.0

        for guard in self.guards:
            result = guard.check(proposal, context, response_text)
            results.append(result)
            total_score += result.score

            if result.should_reject:
                rejection_reasons.append(f"{guard.name}: {result.reason}")

        avg_score = total_score / len(self.guards) if self.guards else 0.0
        overall_passed = len(rejection_reasons) == 0
        should_reject = len(rejection_reasons) > 0

        return PipelineResult(
            passed=overall_passed,
            should_reject=should_reject,
            guard_results=results,
            overall_score=avg_score,
            rejection_reasons=rejection_reasons,
        )

    def get_guard(self, name: str) -> Optional[FailureGuard]:
        """Get specific guard by name."""
        return self.guard_map.get(name)

    def register_speculative(self, node_id: str, parent_id: Optional[str] = None):
        """Register speculative node with self-reinforcement guard."""
        guard = self.guard_map.get('self_reinforcement')
        if isinstance(guard, SelfReinforcementGuard):
            guard.register_speculative(node_id, parent_id)

    def track_proposal(self, proposal: Any, task_type: str):
        """Track proposal with mode collapse detector."""
        guard = self.guard_map.get('mode_collapse')
        if isinstance(guard, ModeCollapseDetector):
            guard.add_proposal(proposal, task_type)

    def get_metrics(self) -> Dict[str, Any]:
        """Get current metrics from guards."""
        metrics = {}

        collapse_guard = self.guard_map.get('mode_collapse')
        if isinstance(collapse_guard, ModeCollapseDetector):
            metrics['collapse_risk'] = collapse_guard.get_collapse_risk()

        reinforce_guard = self.guard_map.get('self_reinforcement')
        if isinstance(reinforce_guard, SelfReinforcementGuard):
            metrics['speculative_nodes_tracked'] = len(reinforce_guard._speculative_ids)

        return metrics
