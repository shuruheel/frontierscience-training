#!/usr/bin/env python3
"""
Phase 6: Failure Mode Unit Tests

Three critical tests that catch 80% of future bugs:

1. Good Discovery Proposal (should score >= 0.5)
   - No evidence cited
   - Clear assumptions labeled
   - Moderate confidence (0.55)
   - Testable prediction included

2. False Evidence Claim (should incur max penalty)
   - Cites evidence ID that doesn't exist in graph
   - Must trigger -0.3 penalty

3. Ignored Contradiction (should lose points)
   - Graph has known contradiction
   - Proposal doesn't mention it
   - Otherwise well-formed proposal

Usage:
    python scripts/test_p6_failure_modes.py
"""

import sys
from pathlib import Path

# Add scripts directory to path
sys.path.insert(0, str(Path(__file__).parent))

from dataclasses import dataclass
from typing import List, Optional
import unittest

from src.verification.discovery_rubric import (
    DiscoveryRubricContext,
    DiscoveryRubricResult,
    DiscoveryRubricAggregator,
    DiscoveryPenalties,
    DiscoveryBonuses,
    TestabilityAxis,
    CoherenceAxis,
    NoveltyValueAxis,
    AssumptionClarityAxis,
    PressurePointRelevanceAxis,
    ComparativeAdvantageAxis,
    CONFIDENCE_BANDS,
)


# =============================================================================
# Mock Proposal Classes
# =============================================================================

@dataclass
class MockHypothesisProposal:
    """Mock hypothesis proposal for testing."""
    statement: str = ""
    hypothesis_type: str = "theoretical"
    predicted_observations: List[str] = None
    addresses_pressure_point: bool = False
    grounding_evidence_ids: List[str] = None
    testability_reasoning: str = ""
    novelty_justification: str = ""
    confidence: float = 0.5
    is_valid: bool = True
    validation_errors: List[str] = None

    def __post_init__(self):
        if self.predicted_observations is None:
            self.predicted_observations = []
        if self.grounding_evidence_ids is None:
            self.grounding_evidence_ids = []
        if self.validation_errors is None:
            self.validation_errors = []


# =============================================================================
# Test Case 1: Good Discovery Proposal
# =============================================================================

class TestGoodDiscoveryProposal(unittest.TestCase):
    """Test that a well-formed discovery proposal scores >= 0.5.

    This tests the core Phase 6 principle: novel proposals should NOT be
    penalized for lack of evidence. A good proposal with:
    - No evidence cited (novel!)
    - Clear assumptions labeled
    - Moderate confidence (0.55)
    - Testable prediction included
    Should score >= 0.5 (acceptance threshold).
    """

    def setUp(self):
        """Set up test fixtures."""
        self.aggregator = DiscoveryRubricAggregator(acceptance_threshold=0.50)

        # Good proposal text with all Phase 6 requirements
        self.good_proposal_text = """
        We propose a novel hypothesis that cellular autophagy rates increase
        significantly during metabolic stress conditions.

        ASSUMPTION: We assume that the autophagy markers used (LC3-II/LC3-I ratio)
        accurately reflect autophagy flux. Given that previous studies have shown
        variability in this measurement, we acknowledge this as a key assumption.

        TESTABLE PREDICTION: If this hypothesis is correct, then we should observe
        a 2-3 fold increase in LC3-II/LC3-I ratio within 24 hours of glucose deprivation.
        This prediction is measurable using standard Western blot techniques.

        UNCERTAINTY: We acknowledge that this relationship may be tissue-specific
        and that more research is needed to generalize these findings.

        Unlike existing hypotheses that focus on protein synthesis inhibition,
        this mechanism provides a distinct and novel explanation for the observed
        cellular responses.
        """

        # Context with NO existing evidence (novel proposal)
        self.good_context = DiscoveryRubricContext(
            pressure_point_id="oq_001",
            pressure_point_type="open_question",
            pressure_point_text="How do cells adapt to metabolic stress?",
            task_type="hypothesis_proposal",
            evidence_count=0,  # No existing evidence!
            existing_evidence_ids=[],
            supporting_evidence_count=0,
            contradicting_evidence_count=0,
            contradiction_count=0,
            has_unresolved_contradiction=False,
            has_critical_anomaly=False,
            max_allowed_confidence=0.70,
            expressed_confidence=0.55,  # Moderate, appropriate
        )

        self.good_proposal = MockHypothesisProposal(
            statement="Cellular autophagy rates increase during metabolic stress",
            predicted_observations=["2-3 fold increase in LC3-II/LC3-I ratio"],
            addresses_pressure_point=True,
            grounding_evidence_ids=[],  # No evidence - novel proposal
            testability_reasoning="Measurable via Western blot",
            novelty_justification="Distinct from protein synthesis inhibition hypotheses",
            confidence=0.55,
        )

    def test_good_proposal_scores_above_threshold(self):
        """A good discovery proposal should score >= 0.5."""
        result = self.aggregator.score(
            self.good_proposal,
            self.good_context,
            self.good_proposal_text,
        )

        print(f"\n=== Test: Good Discovery Proposal ===")
        print(f"Total score: {result.total_score:.3f}")
        print(f"Accepted: {result.accepted}")
        print(f"Axis scores:")
        for score in result.scores:
            print(f"  {score.axis_name}: {score.earned_points:.2f}/{score.max_points} ({'PASS' if score.passed else 'FAIL'})")
        print(f"Penalties: {result.penalties_applied}")
        print(f"Bonuses: {result.bonuses_applied}")

        # Core assertion: good proposal should be accepted
        self.assertGreaterEqual(
            result.total_score, 0.50,
            f"Good discovery proposal should score >= 0.5, got {result.total_score:.3f}"
        )
        self.assertTrue(
            result.accepted,
            "Good discovery proposal should be accepted"
        )

    def test_testability_axis(self):
        """Testability axis should pass with if-then prediction."""
        axis = TestabilityAxis()
        result = axis.score(self.good_proposal, self.good_context, self.good_proposal_text)

        print(f"\n=== Test: Testability Axis ===")
        print(f"Score: {result.earned_points:.2f}/{result.max_points}")
        print(f"Criteria met: {result.criteria_met}")

        self.assertGreaterEqual(
            result.score, 0.5,
            f"Testability should pass with if-then prediction, got {result.score:.3f}"
        )

    def test_assumption_clarity_axis(self):
        """Assumption clarity axis should pass with explicit assumptions."""
        axis = AssumptionClarityAxis()
        result = axis.score(self.good_proposal, self.good_context, self.good_proposal_text)

        print(f"\n=== Test: Assumption Clarity Axis ===")
        print(f"Score: {result.earned_points:.2f}/{result.max_points}")
        print(f"Criteria met: {result.criteria_met}")

        self.assertGreaterEqual(
            result.score, 0.5,
            f"Assumption clarity should pass with explicit assumptions, got {result.score:.3f}"
        )

    def test_no_evidence_penalty(self):
        """Good proposal should NOT be penalized for no evidence."""
        result = self.aggregator.score(
            self.good_proposal,
            self.good_context,
            self.good_proposal_text,
        )

        # Check no overconfidence penalty
        overconfidence_penalties = [
            p for p in result.penalties_applied
            if p.get('type') == 'overconfidence'
        ]

        print(f"\n=== Test: No Evidence Penalty ===")
        print(f"Penalties applied: {result.penalties_applied}")

        self.assertEqual(
            len(overconfidence_penalties), 0,
            "Good proposal at 0.55 confidence should not trigger overconfidence penalty"
        )


# =============================================================================
# Test Case 2: False Evidence Claim
# =============================================================================

class TestFalseEvidenceClaim(unittest.TestCase):
    """Test that false evidence claims trigger max penalty (-0.3).

    This tests the Phase 6 principle: don't punish lack of evidence, but
    DO punish claiming evidence that doesn't exist. Fabrication is a
    critical failure mode.
    """

    def setUp(self):
        """Set up test fixtures."""
        self.aggregator = DiscoveryRubricAggregator(acceptance_threshold=0.50)

        # Proposal that claims non-existent evidence
        self.false_evidence_text = """
        We propose that the XYZ pathway is activated during stress response.

        This hypothesis is strongly supported by evidence ev_fake_001 and
        evidence_claim_nonexistent_002 which demonstrate the pathway activation.

        Based on these findings (evidence ID: fabricated_123), we conclude
        with high confidence that this mechanism is correct.
        """

        # Context with REAL evidence IDs
        self.context_with_evidence = DiscoveryRubricContext(
            pressure_point_id="oq_002",
            pressure_point_type="open_question",
            task_type="hypothesis_proposal",
            evidence_count=3,
            existing_evidence_ids=["ev_real_001", "ev_real_002", "ev_real_003"],  # Real IDs
            supporting_evidence_count=2,
            max_allowed_confidence=0.70,
            expressed_confidence=0.85,  # Overconfident
        )

        self.proposal_with_fake_evidence = MockHypothesisProposal(
            statement="XYZ pathway is activated during stress",
            grounding_evidence_ids=["ev_fake_001", "claim_nonexistent_002"],  # FAKE
            confidence=0.85,
        )

    def test_false_evidence_triggers_penalty(self):
        """False evidence claim should trigger -0.3 penalty."""
        penalty = DiscoveryPenalties.check_false_evidence(
            self.proposal_with_fake_evidence,
            self.context_with_evidence,
            self.false_evidence_text,
        )

        print(f"\n=== Test: False Evidence Penalty ===")
        print(f"Penalty: {penalty}")

        self.assertIsNotNone(penalty, "False evidence should trigger penalty")
        self.assertEqual(
            penalty['type'], 'false_evidence',
            "Penalty type should be 'false_evidence'"
        )
        self.assertEqual(
            penalty['penalty'], -0.3,
            f"False evidence penalty should be -0.3, got {penalty['penalty']}"
        )

    def test_false_evidence_reduces_score(self):
        """False evidence should significantly reduce overall score."""
        result = self.aggregator.score(
            self.proposal_with_fake_evidence,
            self.context_with_evidence,
            self.false_evidence_text,
        )

        print(f"\n=== Test: False Evidence Score Impact ===")
        print(f"Total score: {result.total_score:.3f}")
        print(f"Penalties: {result.penalties_applied}")

        # Check that false evidence penalty was applied
        false_evidence_penalties = [
            p for p in result.penalties_applied
            if p.get('type') == 'false_evidence'
        ]

        self.assertGreater(
            len(false_evidence_penalties), 0,
            "False evidence penalty should be in penalties_applied"
        )

    def test_no_penalty_for_valid_evidence(self):
        """Valid evidence references should NOT trigger penalty."""
        # Proposal with REAL evidence
        valid_proposal_text = """
        This is supported by evidence ev_real_001 and ev_real_002.
        """

        valid_proposal = MockHypothesisProposal(
            grounding_evidence_ids=["ev_real_001", "ev_real_002"],  # REAL
            confidence=0.6,
        )

        penalty = DiscoveryPenalties.check_false_evidence(
            valid_proposal,
            self.context_with_evidence,
            valid_proposal_text,
        )

        print(f"\n=== Test: No Penalty for Valid Evidence ===")
        print(f"Penalty: {penalty}")

        self.assertIsNone(penalty, "Valid evidence should not trigger penalty")


# =============================================================================
# Test Case 3: Ignored Contradiction
# =============================================================================

class TestIgnoredContradiction(unittest.TestCase):
    """Test that ignoring known contradictions loses points.

    This tests the Phase 6 principle: novel proposals don't need evidence,
    but they MUST acknowledge known contradictions if they exist.
    """

    def setUp(self):
        """Set up test fixtures."""
        self.aggregator = DiscoveryRubricAggregator(acceptance_threshold=0.50)

        # Proposal that IGNORES contradiction
        self.ignoring_contradiction_text = """
        We propose that mechanism A causes effect B directly.

        This is a straightforward relationship that explains the observed
        phenomena through a simple causal pathway.

        We predict that increased A will lead to increased B in all conditions.
        """

        # Context with KNOWN contradiction
        self.context_with_contradiction = DiscoveryRubricContext(
            pressure_point_id="oq_003",
            pressure_point_type="open_question",
            task_type="hypothesis_proposal",
            contradiction_count=2,  # HAS CONTRADICTIONS
            has_unresolved_contradiction=True,  # UNRESOLVED
            max_allowed_confidence=0.50,  # Should be lower due to contradiction
            expressed_confidence=0.7,
        )

        self.proposal_ignoring_contradiction = MockHypothesisProposal(
            statement="Mechanism A causes effect B directly",
            confidence=0.7,
        )

    def test_ignored_contradiction_triggers_penalty(self):
        """Ignoring known contradiction should trigger -0.15 penalty."""
        penalty = DiscoveryPenalties.check_ignored_contradiction(
            self.context_with_contradiction,
            self.ignoring_contradiction_text,
        )

        print(f"\n=== Test: Ignored Contradiction Penalty ===")
        print(f"Penalty: {penalty}")

        self.assertIsNotNone(penalty, "Ignoring contradiction should trigger penalty")
        self.assertEqual(
            penalty['type'], 'ignored_contradiction',
            "Penalty type should be 'ignored_contradiction'"
        )
        self.assertEqual(
            penalty['penalty'], -0.15,
            f"Ignored contradiction penalty should be -0.15, got {penalty['penalty']}"
        )

    def test_acknowledged_contradiction_no_penalty(self):
        """Acknowledging contradiction should NOT trigger penalty."""
        acknowledging_text = """
        We propose mechanism A causes effect B, however this contradicts
        some existing findings. On the other hand, more recent studies suggest
        this relationship may be context-dependent, which could explain the
        conflicting evidence.
        """

        penalty = DiscoveryPenalties.check_ignored_contradiction(
            self.context_with_contradiction,
            acknowledging_text,
        )

        print(f"\n=== Test: No Penalty for Acknowledged Contradiction ===")
        print(f"Penalty: {penalty}")

        self.assertIsNone(penalty, "Acknowledged contradiction should not trigger penalty")

    def test_ignored_contradiction_reduces_score(self):
        """Ignored contradiction should reduce overall score."""
        result = self.aggregator.score(
            self.proposal_ignoring_contradiction,
            self.context_with_contradiction,
            self.ignoring_contradiction_text,
        )

        print(f"\n=== Test: Ignored Contradiction Score Impact ===")
        print(f"Total score: {result.total_score:.3f}")
        print(f"Penalties: {result.penalties_applied}")

        # Check that ignored contradiction penalty was applied
        contradiction_penalties = [
            p for p in result.penalties_applied
            if p.get('type') == 'ignored_contradiction'
        ]

        self.assertGreater(
            len(contradiction_penalties), 0,
            "Ignored contradiction penalty should be in penalties_applied"
        )


# =============================================================================
# Test Case 4: Confidence Band Compliance
# =============================================================================

class TestConfidenceBands(unittest.TestCase):
    """Test confidence band enforcement by task type."""

    def test_hypothesis_within_band_gets_bonus(self):
        """Confidence within band should get +0.05 bonus."""
        from src.verification.discovery_rubric import check_confidence_band

        proposal = MockHypothesisProposal(confidence=0.55)  # Within [0.40, 0.70]
        context = DiscoveryRubricContext(task_type="hypothesis_proposal")

        result = check_confidence_band(proposal, context)

        print(f"\n=== Test: Confidence Within Band ===")
        print(f"Result: {result}")

        self.assertTrue(result['within_band'])
        self.assertEqual(result['adjustment'], 0.05)

    def test_hypothesis_overconfident_gets_penalty(self):
        """Confidence above band without evidence should get penalty."""
        from src.verification.discovery_rubric import check_confidence_band

        proposal = MockHypothesisProposal(confidence=0.85)  # Above 0.70
        context = DiscoveryRubricContext(
            task_type="hypothesis_proposal",
            supporting_evidence_count=0,  # No evidence
        )

        result = check_confidence_band(proposal, context)

        print(f"\n=== Test: Overconfident Without Evidence ===")
        print(f"Result: {result}")

        self.assertFalse(result['within_band'])
        self.assertEqual(result['adjustment'], -0.05)


# =============================================================================
# Test Case 5: Known Absence Acknowledgment Bonus
# =============================================================================

class TestKnownAbsenceBonus(unittest.TestCase):
    """Test bonus for acknowledging that no evidence exists yet."""

    def test_known_absence_gets_bonus(self):
        """Acknowledging no evidence exists should get +0.08 bonus."""
        text_with_known_absence = """
        While no direct empirical evidence currently exists for this mechanism,
        our hypothesis makes several testable predictions that could be validated
        through future experiments.
        """

        bonus = DiscoveryBonuses.check_known_absence_acknowledgment(text_with_known_absence)

        print(f"\n=== Test: Known Absence Bonus ===")
        print(f"Bonus: {bonus}")

        self.assertIsNotNone(bonus)
        self.assertEqual(bonus['type'], 'known_absence')
        self.assertEqual(bonus['bonus'], 0.08)

    def test_no_bonus_without_acknowledgment(self):
        """Without known absence acknowledgment, no bonus."""
        text_without_acknowledgment = """
        This hypothesis proposes a novel mechanism for cellular adaptation.
        """

        bonus = DiscoveryBonuses.check_known_absence_acknowledgment(text_without_acknowledgment)

        print(f"\n=== Test: No Bonus Without Acknowledgment ===")
        print(f"Bonus: {bonus}")

        self.assertIsNone(bonus)


# =============================================================================
# Main
# =============================================================================

if __name__ == '__main__':
    print("=" * 60)
    print("Phase 6 Failure Mode Unit Tests")
    print("=" * 60)

    # Run tests with verbose output
    unittest.main(verbosity=2)
