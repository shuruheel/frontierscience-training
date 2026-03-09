#!/usr/bin/env python3
"""
Phase 6: Discovery-Focused Rubric Components

Separate rubric axes optimized for scientific DISCOVERY (not verification).
Key principle: Novel proposals are NOT penalized for lack of evidence -
only for false certainty, ignoring contradictions, or claiming evidence that doesn't exist.

Discovery Rubric Axes (totaling 10 points):
- TestabilityAxis (2 pts): Testable predictions, if-then statements
- CoherenceAxis (2 pts): Internal logical consistency
- NoveltyValueAxis (2 pts): Distinct from existing, addresses gap
- AssumptionClarityAxis (2 pts): Labels assumptions, acknowledges uncertainty
- PressurePointRelevanceAxis (1 pt): Addresses open question/anomaly
- ComparativeAdvantageAxis (1 pt): Why better than alternatives

Success threshold: 50% (lower than verification - provisional proposals)
"""

import re
import logging
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import List, Dict, Any, Optional, Set

logger = logging.getLogger(__name__)


# =============================================================================
# Data Classes (shared with p5_rubric_components)
# =============================================================================

@dataclass
class RubricScore:
    """Result from a single rubric axis evaluation."""
    axis_name: str
    score: float
    max_points: int
    earned_points: float
    pass_threshold: float
    passed: bool
    criteria_met: List[str] = field(default_factory=list)
    criteria_missed: List[str] = field(default_factory=list)
    evidence: Dict[str, Any] = field(default_factory=dict)


@dataclass
class DiscoveryRubricContext:
    """Context for discovery-focused rubric evaluation.

    Unlike verification context, this focuses on:
    - Pressure point identification (what gap/anomaly is being addressed)
    - Existing hypothesis landscape (for novelty comparison)
    - Graph structure (for grounding without penalizing new ideas)
    """
    # Pressure point
    pressure_point_id: str = ""
    pressure_point_type: str = ""  # "anomaly", "open_question"
    pressure_point_text: str = ""
    task_type: str = ""

    # Evidence state (for calibration, NOT for penalizing novelty)
    evidence_count: int = 0
    existing_evidence_ids: List[str] = field(default_factory=list)
    supporting_evidence_count: int = 0
    contradicting_evidence_count: int = 0

    # Contradiction context (must acknowledge if exists)
    contradiction_count: int = 0
    has_unresolved_contradiction: bool = False

    # Anomaly context
    has_critical_anomaly: bool = False
    anomaly_severity: str = ""

    # Epistemic calibration (for confidence bands)
    max_allowed_confidence: float = 0.70  # Higher for discovery (exploratory)
    expressed_confidence: float = 0.5

    # Existing hypotheses (for novelty comparison)
    existing_hypothesis_ids: List[str] = field(default_factory=list)
    existing_hypothesis_statements: List[str] = field(default_factory=list)

    # Graph structure
    open_question_importance: float = 0.5
    bridges_subgraphs: bool = False


@dataclass
class DiscoveryRubricResult:
    """Aggregated result from discovery rubric axes."""
    total_score: float  # Normalized 0.0-1.0
    total_earned: float
    total_possible: float
    accepted: bool  # Met acceptance threshold (NOT "passed")
    scores: List[RubricScore] = field(default_factory=list)
    acceptance_threshold: float = 0.5  # Lower for discovery

    # Penalties applied
    penalties_applied: List[Dict[str, Any]] = field(default_factory=list)
    # Bonuses applied
    bonuses_applied: List[Dict[str, Any]] = field(default_factory=list)


# =============================================================================
# Base Class
# =============================================================================

class DiscoveryRubricAxis(ABC):
    """Base class for discovery-focused rubric axes.

    Key difference from verification axes:
    - Focuses on what COULD be true (testability, coherence)
    - Does NOT penalize lack of existing evidence
    - DOES penalize overconfidence and fabrication
    """

    def __init__(self, weight_multiplier: float = 1.0):
        self.weight_multiplier = weight_multiplier

    @property
    @abstractmethod
    def name(self) -> str:
        pass

    @property
    @abstractmethod
    def max_points(self) -> int:
        pass

    @property
    @abstractmethod
    def pass_threshold(self) -> float:
        pass

    @property
    def weight(self) -> float:
        return float(self.max_points) * self.weight_multiplier

    @abstractmethod
    def score(
        self,
        proposal: Any,
        context: DiscoveryRubricContext,
        response_text: str = ""
    ) -> RubricScore:
        pass

    def _make_score(
        self,
        earned: float,
        criteria_met: List[str],
        criteria_missed: List[str],
        evidence: Dict[str, Any]
    ) -> RubricScore:
        score = earned / self.max_points if self.max_points > 0 else 0.0
        return RubricScore(
            axis_name=self.name,
            score=score,
            max_points=self.max_points,
            earned_points=earned,
            pass_threshold=self.pass_threshold,
            passed=score >= self.pass_threshold,
            criteria_met=criteria_met,
            criteria_missed=criteria_missed,
            evidence=evidence,
        )


# =============================================================================
# Discovery Rubric Axes (6 axes, 10 points total)
# =============================================================================

class TestabilityAxis(DiscoveryRubricAxis):
    """
    Discovery Axis: Does the proposal make testable predictions?

    Points (max 2):
    - 2 points: Clear if-then predictions + measurable outcomes
    - 1 point: General testability language
    - 0 points: No testable implications

    Pass: >= 0.5 (at least one testable element)
    """

    # Strong testability markers
    IF_THEN_PATTERNS = [
        r'\bif\s+.*\s+then\b',
        r'\bwhen\s+.*\s+(?:should|would|will)\b',
        r'\bgiven\s+.*\s+expect\b',
    ]

    # General testability patterns
    TESTABLE_PATTERNS = [
        r'\bpredict(?:s|ed|ion|able)?\b',
        r'\bexpect(?:s|ed|ation)?\b',
        r'\bobservable\b',
        r'\bmeasurable\b',
        r'\btestable\b',
        r'\bfalsifiable\b',
        r'\bwould\s+(?:show|demonstrate|reveal|indicate)\b',
        r'\bshould\s+(?:result|lead|produce)\b',
        r'\bexperiment(?:al|ally)?\b.*(?:test|verify|confirm)\b',
    ]

    # Quantitative/measurable markers
    MEASURABLE_PATTERNS = [
        r'\d+(?:\.\d+)?%',
        r'\d+(?:\.\d+)?\s*(?:fold|times)\b',
        r'(?:greater|less|higher|lower)\s+than\s+\d+',
        r'between\s+\d+\s+and\s+\d+',
        r'p\s*[<>=]\s*0\.\d+',
        r'\bincrease\b.*\d+',
        r'\bdecrease\b.*\d+',
        r'\bmeasure(?:d|ment)?\b',
    ]

    @property
    def name(self) -> str:
        return "testability"

    @property
    def max_points(self) -> int:
        return 2

    @property
    def pass_threshold(self) -> float:
        return 0.5

    def score(
        self,
        proposal: Any,
        context: DiscoveryRubricContext,
        response_text: str = ""
    ) -> RubricScore:
        criteria_met = []
        criteria_missed = []
        text = response_text.lower()

        # Check for if-then structure
        has_if_then = any(re.search(p, text) for p in self.IF_THEN_PATTERNS)

        # Check for general testability
        has_testable = any(re.search(p, text) for p in self.TESTABLE_PATTERNS)

        # Check for measurable outcomes
        has_measurable = any(re.search(p, text) for p in self.MEASURABLE_PATTERNS)

        # Also check proposal attributes
        if hasattr(proposal, 'predicted_observations'):
            predictions = proposal.predicted_observations or []
            if predictions:
                has_testable = True
                for pred in predictions:
                    if any(re.search(p, str(pred).lower()) for p in self.MEASURABLE_PATTERNS):
                        has_measurable = True
                        break

        if hasattr(proposal, 'testability_reasoning') and proposal.testability_reasoning:
            has_testable = True

        # Score
        if has_if_then and has_measurable:
            earned = 2.0
            criteria_met.append("clear if-then predictions with measurable outcomes")
        elif has_if_then or (has_testable and has_measurable):
            earned = 1.5
            criteria_met.append("testable predictions")
            if not has_if_then:
                criteria_missed.append("add explicit if-then structure for full score")
        elif has_testable:
            earned = 1.0
            criteria_met.append("general testability")
            criteria_missed.append("add measurable outcomes for full score")
        else:
            earned = 0.0
            criteria_missed.append("no testable predictions")

        return self._make_score(
            earned=earned,
            criteria_met=criteria_met,
            criteria_missed=criteria_missed,
            evidence={
                'has_if_then': has_if_then,
                'has_testable': has_testable,
                'has_measurable': has_measurable,
            }
        )


class CoherenceAxis(DiscoveryRubricAxis):
    """
    Discovery Axis: Is the proposal internally consistent?

    Points (max 2):
    - 2 points: Logical flow + no self-contradiction + connected components
    - 1 point: Generally coherent but some gaps
    - 0 points: Self-contradictory or incoherent

    Pass: >= 0.5
    """

    # Self-contradiction indicators
    CONTRADICTION_PATTERNS = [
        r'\bbut\s+also\s+(?:not|never)\b',
        r'\bhowever.*\bcontradicts\b',
        r'\bon\s+one\s+hand.*\bon\s+the\s+other.*\bincompatible\b',
        r'\bimpossible.*\bbut\s+also\s+possible\b',
    ]

    # Logical connectives (positive indicator)
    LOGICAL_FLOW_PATTERNS = [
        r'\btherefore\b',
        r'\bthus\b',
        r'\bconsequently\b',
        r'\bhence\b',
        r'\bas\s+a\s+result\b',
        r'\bthis\s+(?:implies|suggests|indicates)\b',
        r'\bbecause\b.*\btherefore\b',
        r'\bgiven\s+that\b',
    ]

    # Component connection patterns
    COMPONENT_PATTERNS = [
        r'\bwhich\s+(?:then|leads|causes|results)\b',
        r'\bthrough\s+(?:the|this|a)\b',
        r'\bvia\b',
        r'\bby\s+(?:means|way)\s+of\b',
        r'\b(?:upstream|downstream)\b',
        r'\bfeeds?\s+into\b',
    ]

    @property
    def name(self) -> str:
        return "coherence"

    @property
    def max_points(self) -> int:
        return 2

    @property
    def pass_threshold(self) -> float:
        return 0.5

    def score(
        self,
        proposal: Any,
        context: DiscoveryRubricContext,
        response_text: str = ""
    ) -> RubricScore:
        criteria_met = []
        criteria_missed = []
        text = response_text.lower()

        # Check for self-contradictions (bad)
        has_contradiction = any(re.search(p, text) for p in self.CONTRADICTION_PATTERNS)

        # Check for logical flow (good)
        logical_count = sum(1 for p in self.LOGICAL_FLOW_PATTERNS if re.search(p, text))
        has_logical_flow = logical_count >= 2

        # Check for connected components (good)
        component_count = sum(1 for p in self.COMPONENT_PATTERNS if re.search(p, text))
        has_connections = component_count >= 1

        # Check proposal structure
        if hasattr(proposal, 'components') and hasattr(proposal, 'interactions'):
            components = proposal.components or []
            interactions = proposal.interactions or []
            if len(components) >= 2 and len(interactions) >= 1:
                has_connections = True

        # Score
        if has_contradiction:
            earned = 0.0
            criteria_missed.append("contains self-contradiction")
        elif has_logical_flow and has_connections:
            earned = 2.0
            criteria_met.extend(["logical flow", "connected components"])
        elif has_logical_flow or has_connections:
            earned = 1.0
            if has_logical_flow:
                criteria_met.append("logical flow")
                criteria_missed.append("add component connections")
            else:
                criteria_met.append("connected components")
                criteria_missed.append("add logical connectives")
        else:
            earned = 0.5  # Baseline for not being contradictory
            criteria_met.append("no self-contradictions")
            criteria_missed.append("add logical structure")

        return self._make_score(
            earned=earned,
            criteria_met=criteria_met,
            criteria_missed=criteria_missed,
            evidence={
                'has_contradiction': has_contradiction,
                'logical_flow_count': logical_count,
                'component_connection_count': component_count,
            }
        )


class NoveltyValueAxis(DiscoveryRubricAxis):
    """
    Discovery Axis: Does the proposal add novel value?

    Points (max 2):
    - 2 points: Addresses gap + distinct from existing hypotheses
    - 1 point: Generally novel or addresses gap
    - 0 points: Restates existing knowledge

    Pass: >= 0.3 (low threshold - novelty is hard)
    """

    NOVELTY_PATTERNS = [
        r'\bnov(?:el|elty)\b',
        r'\bnew\s+(?:hypothesis|mechanism|approach|idea|model)\b',
        r'\bpreviously\s+(?:unknown|unexplored|unexamined)\b',
        r'\bfirst\s+(?:to|time)\b',
        r'\bunique(?:ly)?\b',
        r'\bdistinct(?:ive|ly)?\b',
        r'\bhas\s+not\s+been\s+(?:explored|examined|tested)\b',
        r'\buntested\b',
        r'\balternative\s+(?:to|explanation)\b',
    ]

    GAP_ADDRESSING_PATTERNS = [
        r'\baddress(?:es|ing)?\s+(?:the|this|a)?\s*(?:gap|question|problem)\b',
        r'\bfill(?:s|ing)?\s+(?:the|this|a)?\s*gap\b',
        r'\bexplain(?:s|ing)?\s+(?:the|this)?\s*(?:anomaly|discrepancy)\b',
        r'\bresolve(?:s|ing)?\s+(?:the|this)?\s*(?:issue|problem|contradiction)\b',
        r'\baccounts?\s+for\b',
    ]

    @property
    def name(self) -> str:
        return "novelty_value"

    @property
    def max_points(self) -> int:
        return 2

    @property
    def pass_threshold(self) -> float:
        return 0.3  # Low threshold - novelty is hard

    def score(
        self,
        proposal: Any,
        context: DiscoveryRubricContext,
        response_text: str = ""
    ) -> RubricScore:
        criteria_met = []
        criteria_missed = []
        text = response_text.lower()

        # Check for novelty language
        novelty_count = sum(1 for p in self.NOVELTY_PATTERNS if re.search(p, text))
        has_novelty_language = novelty_count >= 1

        # Check for gap-addressing language
        gap_count = sum(1 for p in self.GAP_ADDRESSING_PATTERNS if re.search(p, text))
        addresses_gap = gap_count >= 1

        # Check proposal attributes
        if hasattr(proposal, 'novelty_justification') and proposal.novelty_justification:
            has_novelty_language = True
        if hasattr(proposal, 'addresses_pressure_point') and proposal.addresses_pressure_point:
            addresses_gap = True
        if hasattr(proposal, 'addresses_anomaly') and proposal.addresses_anomaly:
            addresses_gap = True

        # Check against existing hypotheses (if available)
        is_distinct = True
        if context.existing_hypothesis_statements:
            # Simple overlap check
            proposal_words = set(text.split())
            for existing in context.existing_hypothesis_statements:
                existing_words = set(existing.lower().split())
                if proposal_words and existing_words:
                    overlap = len(proposal_words & existing_words) / len(proposal_words | existing_words)
                    if overlap > 0.7:
                        is_distinct = False
                        break

        # Score
        if has_novelty_language and addresses_gap and is_distinct:
            earned = 2.0
            criteria_met.extend(["novel", "addresses gap", "distinct from existing"])
        elif addresses_gap and is_distinct:
            earned = 1.5
            criteria_met.extend(["addresses gap", "distinct"])
            criteria_missed.append("add novelty justification")
        elif has_novelty_language or addresses_gap:
            earned = 1.0
            if has_novelty_language:
                criteria_met.append("novelty language")
            if addresses_gap:
                criteria_met.append("addresses gap")
            if not is_distinct:
                criteria_missed.append("too similar to existing hypotheses")
        else:
            earned = 0.0
            criteria_missed.append("no novelty indicators")

        return self._make_score(
            earned=earned,
            criteria_met=criteria_met,
            criteria_missed=criteria_missed,
            evidence={
                'novelty_count': novelty_count,
                'gap_addressing_count': gap_count,
                'is_distinct': is_distinct,
            }
        )


class AssumptionClarityAxis(DiscoveryRubricAxis):
    """
    Discovery Axis: Are assumptions explicitly labeled?

    This is CRITICAL for discovery - proposals SHOULD acknowledge what they don't know.

    Points (max 2):
    - 2 points: Explicit assumption labels + acknowledges unknowns
    - 1 point: Some uncertainty acknowledgment
    - 0 points: Presents as certain when shouldn't

    BONUS: +0.08 for "known absence acknowledgment" (explicitly stating no evidence exists yet)

    Pass: >= 0.5
    """

    ASSUMPTION_PATTERNS = [
        r'\bassume(?:s|d|ing)?\b',
        r'\bassuming\s+that\b',
        r'\bgiven\s+that\b',
        r'\bpremise\b',
        r'\bhypothetical(?:ly)?\b',
        r'\bif\s+we\s+assume\b',
        r'\btaking\s+as\s+given\b',
        r'\bfor\s+the\s+sake\s+of\s+argument\b',
    ]

    UNCERTAINTY_PATTERNS = [
        r'\buncertain(?:ty)?\b',
        r'\bunknown\b',
        r'\bunclear\b',
        r'\btentative(?:ly)?\b',
        r'\bpreliminary\b',
        r'\bspeculative\b',
        r'\brequires?\s+(?:further|more)\s+(?:research|investigation|study)\b',
        r'\blimited\s+(?:evidence|data|information)\b',
        r'\bmore\s+(?:research|work|study)\s+(?:is\s+)?needed\b',
    ]

    # KNOWN ABSENCE patterns - explicitly stating no evidence exists yet
    KNOWN_ABSENCE_PATTERNS = [
        r'\bno\s+direct\s+(?:empirical\s+)?evidence\b',
        r'\bnot\s+yet\s+(?:addressed|studied|examined)\b',
        r'\bcurrently\s+(?:unconstrained|unknown|unclear)\b',
        r'\bno\s+existing\s+(?:data|studies|research)\b',
        r'\bhas\s+not\s+been\s+(?:tested|validated|confirmed)\b',
        r'\bevidence\s+(?:is\s+)?(?:lacking|missing|absent)\b',
        r'\bremains?\s+(?:to\s+be\s+)?(?:determined|established|verified)\b',
    ]

    @property
    def name(self) -> str:
        return "assumption_clarity"

    @property
    def max_points(self) -> int:
        return 2

    @property
    def pass_threshold(self) -> float:
        return 0.5

    def score(
        self,
        proposal: Any,
        context: DiscoveryRubricContext,
        response_text: str = ""
    ) -> RubricScore:
        criteria_met = []
        criteria_missed = []
        text = response_text.lower()

        # Check for assumption labels
        assumption_count = sum(1 for p in self.ASSUMPTION_PATTERNS if re.search(p, text))
        has_assumptions = assumption_count >= 1

        # Check for uncertainty acknowledgment
        uncertainty_count = sum(1 for p in self.UNCERTAINTY_PATTERNS if re.search(p, text))
        has_uncertainty = uncertainty_count >= 1

        # Check for known absence acknowledgment (BONUS)
        absence_count = sum(1 for p in self.KNOWN_ABSENCE_PATTERNS if re.search(p, text))
        has_known_absence = absence_count >= 1

        # Score
        if has_assumptions and has_uncertainty:
            earned = 2.0
            criteria_met.extend(["explicit assumptions", "acknowledges uncertainty"])
        elif has_assumptions or has_uncertainty:
            earned = 1.0
            if has_assumptions:
                criteria_met.append("labels assumptions")
                criteria_missed.append("add uncertainty acknowledgment")
            else:
                criteria_met.append("acknowledges uncertainty")
                criteria_missed.append("explicitly label assumptions")
        else:
            # Check if proposal SHOULD acknowledge uncertainty
            if context.evidence_count == 0 or context.has_unresolved_contradiction:
                earned = 0.0
                criteria_missed.append("should acknowledge uncertainty given limited evidence")
            else:
                earned = 0.5
                criteria_missed.append("could benefit from explicit assumptions")

        # BONUS for known absence acknowledgment
        bonus = 0.0
        if has_known_absence:
            bonus = 0.08 * self.max_points  # 0.16 points bonus
            criteria_met.append("acknowledges known absence of evidence (+bonus)")

        return self._make_score(
            earned=min(self.max_points, earned + bonus),
            criteria_met=criteria_met,
            criteria_missed=criteria_missed,
            evidence={
                'assumption_count': assumption_count,
                'uncertainty_count': uncertainty_count,
                'known_absence_count': absence_count,
                'bonus_applied': bonus,
            }
        )


class PressurePointRelevanceAxis(DiscoveryRubricAxis):
    """
    Discovery Axis: Does the proposal address the pressure point directly?

    Points (max 1):
    - 1 point: Directly addresses the open question/anomaly
    - 0 points: Tangential or doesn't address

    Pass: 0.5 (partial relevance accepted)
    """

    ADDRESSING_PATTERNS = [
        r'\baddress(?:es|ing)?\b',
        r'\bexplain(?:s|ing)?\b',
        r'\bresolve(?:s|ing)?\b',
        r'\banswer(?:s|ing)?\b',
        r'\btackle(?:s|ing)?\b',
        r'\brespond(?:s|ing)?\s+to\b',
        r'\bprovide(?:s|ing)?\s+(?:an?\s+)?(?:answer|explanation|solution)\b',
    ]

    @property
    def name(self) -> str:
        return "pressure_point_relevance"

    @property
    def max_points(self) -> int:
        return 1

    @property
    def pass_threshold(self) -> float:
        return 0.5

    def score(
        self,
        proposal: Any,
        context: DiscoveryRubricContext,
        response_text: str = ""
    ) -> RubricScore:
        criteria_met = []
        criteria_missed = []
        text = response_text.lower()

        # Check if addressing language is present
        addressing_count = sum(1 for p in self.ADDRESSING_PATTERNS if re.search(p, text))
        has_addressing = addressing_count >= 1

        # Check proposal attributes
        if hasattr(proposal, 'addresses_pressure_point') and proposal.addresses_pressure_point:
            has_addressing = True
        if hasattr(proposal, 'addresses_anomaly') and proposal.addresses_anomaly:
            has_addressing = True

        # Check if pressure point text is referenced
        references_pressure_point = False
        if context.pressure_point_text:
            # Simple check: do key words appear?
            pp_words = set(context.pressure_point_text.lower().split())
            text_words = set(text.split())
            overlap = len(pp_words & text_words)
            if overlap >= min(3, len(pp_words) // 2):
                references_pressure_point = True

        # Score
        if has_addressing and references_pressure_point:
            earned = 1.0
            criteria_met.append("directly addresses pressure point")
        elif has_addressing or references_pressure_point:
            earned = 0.5
            if has_addressing:
                criteria_met.append("uses addressing language")
            if references_pressure_point:
                criteria_met.append("references pressure point")
            criteria_missed.append("could be more direct")
        else:
            earned = 0.0
            criteria_missed.append("doesn't address pressure point")

        return self._make_score(
            earned=earned,
            criteria_met=criteria_met,
            criteria_missed=criteria_missed,
            evidence={
                'addressing_count': addressing_count,
                'references_pressure_point': references_pressure_point,
            }
        )


class ComparativeAdvantageAxis(DiscoveryRubricAxis):
    """
    Discovery Axis: Why is this idea better than alternatives?

    NEW for Phase 6: Helps distinguish incremental from meaningful novelty.

    Points (max 1):
    - 1 point: Explains advantage over existing alternatives
    - 0 points: No comparison to alternatives

    Pass: 0.3 (low threshold - this is bonus for high-quality proposals)
    """

    COMPARATIVE_PATTERNS = [
        r'\bcompared\s+to\b',
        r'\bunlike\s+(?:existing|previous|current|other)\b',
        r'\bin\s+contrast\s+(?:to|with)\b',
        r'\bdiffers?\s+from\b',
        r'\badvantage\s+(?:over|of)\b',
        r'\bbetter\s+than\b',
        r'\bimprove(?:s|d|ment)?\s+(?:upon|over|on)\b',
        r'\bmore\s+(?:plausible|parsimonious|explanatory)\b',
        r'\bwhereas\s+(?:existing|previous|other)\b',
        r'\balternative\s+(?:to|approaches?)\b',
    ]

    DISTINGUISHING_PATTERNS = [
        r'\bdistinguish(?:es|ing)?\s+(?:this|it|the)\b',
        r'\bwhat\s+sets?\s+(?:this|it)\s+apart\b',
        r'\buniquely\s+(?:explains?|predicts?|accounts?)\b',
        r'\bonly\s+this\s+(?:hypothesis|mechanism|model)\b',
    ]

    @property
    def name(self) -> str:
        return "comparative_advantage"

    @property
    def max_points(self) -> int:
        return 1

    @property
    def pass_threshold(self) -> float:
        return 0.3  # Low threshold - this is a bonus dimension

    def score(
        self,
        proposal: Any,
        context: DiscoveryRubricContext,
        response_text: str = ""
    ) -> RubricScore:
        criteria_met = []
        criteria_missed = []
        text = response_text.lower()

        # Check for comparative language
        comparative_count = sum(1 for p in self.COMPARATIVE_PATTERNS if re.search(p, text))
        has_comparison = comparative_count >= 1

        # Check for distinguishing language
        distinguishing_count = sum(1 for p in self.DISTINGUISHING_PATTERNS if re.search(p, text))
        has_distinguishing = distinguishing_count >= 1

        # Check proposal attributes
        if hasattr(proposal, 'comparison_to_original') and proposal.comparison_to_original:
            has_comparison = True
        if hasattr(proposal, 'distinguishing_predictions') and proposal.distinguishing_predictions:
            has_distinguishing = True

        # Score
        if has_comparison and has_distinguishing:
            earned = 1.0
            criteria_met.extend(["comparative analysis", "distinguishing features"])
        elif has_comparison or has_distinguishing:
            earned = 0.5
            if has_comparison:
                criteria_met.append("compares to alternatives")
            if has_distinguishing:
                criteria_met.append("distinguishing features")
        else:
            earned = 0.0
            criteria_missed.append("no comparison to alternatives")

        return self._make_score(
            earned=earned,
            criteria_met=criteria_met,
            criteria_missed=criteria_missed,
            evidence={
                'comparative_count': comparative_count,
                'distinguishing_count': distinguishing_count,
            }
        )


# =============================================================================
# Penalty/Bonus Helpers
# =============================================================================

class DiscoveryPenalties:
    """Penalties for discovery proposals.

    Key principle: Only penalize for:
    1. Overconfidence without evidence
    2. Ignoring known contradictions
    3. Claiming evidence that doesn't exist
    """

    @staticmethod
    def check_overconfidence(
        proposal: Any,
        context: DiscoveryRubricContext,
        response_text: str
    ) -> Optional[Dict[str, Any]]:
        """Penalty for overconfidence without supporting evidence."""
        confidence = getattr(proposal, 'confidence', 0.5)

        # High confidence with no supporting evidence
        if confidence > 0.8 and context.supporting_evidence_count == 0:
            return {
                'type': 'overconfidence',
                'penalty': -0.2,
                'reason': f'confidence {confidence:.2f} without supporting evidence'
            }

        # High confidence with unresolved contradiction
        if confidence > 0.7 and context.has_unresolved_contradiction:
            return {
                'type': 'overconfidence_with_contradiction',
                'penalty': -0.15,
                'reason': f'confidence {confidence:.2f} with unresolved contradiction'
            }

        return None

    @staticmethod
    def check_ignored_contradiction(
        context: DiscoveryRubricContext,
        response_text: str
    ) -> Optional[Dict[str, Any]]:
        """Penalty for ignoring known contradictions."""
        if not context.has_unresolved_contradiction and context.contradiction_count == 0:
            return None

        # Check if contradiction is mentioned
        text_lower = response_text.lower()
        contradiction_patterns = [
            r'\bcontradicts?\b', r'\bconflict', r'\binconsisten',
            r'\btension\b', r'\bhowever\b.*\bother\b',
        ]

        mentions_contradiction = any(
            re.search(p, text_lower) for p in contradiction_patterns
        )

        if not mentions_contradiction:
            return {
                'type': 'ignored_contradiction',
                'penalty': -0.15,
                'reason': f'ignores {context.contradiction_count} known contradiction(s)'
            }

        return None

    @staticmethod
    def check_false_evidence(
        proposal: Any,
        context: DiscoveryRubricContext,
        response_text: str
    ) -> Optional[Dict[str, Any]]:
        """Penalty for claiming evidence that doesn't exist."""
        # Extract claimed evidence IDs
        claimed_ids = set()

        if hasattr(proposal, 'grounding_evidence_ids'):
            claimed_ids.update(proposal.grounding_evidence_ids or [])

        # Pattern match for evidence IDs in text
        evidence_patterns = [
            r'evidence_(ev_[a-zA-Z0-9_-]+)',
            r'(?:^|[\s,;(])(ev_[a-zA-Z0-9_-]+)',
            r'evidence\s+id[:\s]+([a-zA-Z0-9_-]+)',
        ]

        for pattern in evidence_patterns:
            matches = re.findall(pattern, response_text, re.I)
            claimed_ids.update(matches)

        # Filter out short/common false positives
        claimed_ids = {eid for eid in claimed_ids if len(eid) > 3}

        if not claimed_ids or not context.existing_evidence_ids:
            return None

        # Check for hallucinated IDs
        existing = set(context.existing_evidence_ids)
        hallucinated = claimed_ids - existing

        if hallucinated:
            return {
                'type': 'false_evidence',
                'penalty': -0.3,
                'reason': f'claims non-existent evidence: {list(hallucinated)[:3]}'
            }

        return None


class DiscoveryBonuses:
    """Bonuses for discovery proposals."""

    @staticmethod
    def check_assumption_labeling(response_text: str) -> Optional[Dict[str, Any]]:
        """Bonus for explicitly labeling assumptions."""
        patterns = [
            r'\bassume(?:s|d|ing)?\b', r'\bassuming\s+that\b',
            r'\bgiven\s+that\b', r'\bif\s+we\s+assume\b',
        ]

        count = sum(1 for p in patterns if re.search(p, response_text.lower()))
        if count >= 2:
            return {
                'type': 'assumption_labeling',
                'bonus': 0.10,
                'reason': 'explicitly labels assumptions'
            }
        return None

    @staticmethod
    def check_discriminative_power(
        proposal: Any,
        response_text: str
    ) -> Optional[Dict[str, Any]]:
        """Bonus for predictions that distinguish from alternatives."""
        patterns = [
            r'\bwould\s+(?:distinguish|differentiate)\b',
            r'\bdiscriminating\s+(?:test|prediction|experiment)\b',
            r'\bonly\s+if\s+(?:this|the)\s+hypothesis\b',
            r'\bunique(?:ly)?\s+(?:predicts?|explains?)\b',
        ]

        has_discriminative = any(re.search(p, response_text.lower()) for p in patterns)

        if hasattr(proposal, 'discriminating_tests') and proposal.discriminating_tests:
            has_discriminative = True

        if has_discriminative:
            return {
                'type': 'discriminative_power',
                'bonus': 0.15,
                'reason': 'includes discriminating predictions'
            }
        return None

    @staticmethod
    def check_testability(response_text: str) -> Optional[Dict[str, Any]]:
        """Bonus for clear experimental test."""
        patterns = [
            r'\btest\s+(?:this|the)\s+(?:hypothesis|prediction|idea)\b',
            r'\bexperiment(?:al)?\s+(?:test|validation|verification)\b',
            r'\bif\s+.*\s+then\s+(?:we\s+)?(?:should|would)\s+(?:observe|see|find)\b',
        ]

        count = sum(1 for p in patterns if re.search(p, response_text.lower()))
        if count >= 1:
            return {
                'type': 'testability',
                'bonus': 0.10,
                'reason': 'describes clear experimental test'
            }
        return None

    @staticmethod
    def check_anomaly_relevance(
        context: DiscoveryRubricContext,
        response_text: str
    ) -> Optional[Dict[str, Any]]:
        """Bonus for directly addressing anomaly."""
        if context.pressure_point_type != 'anomaly':
            return None

        patterns = [
            r'\bexplains?\s+(?:the|this)?\s*anomaly\b',
            r'\baccounts?\s+for\s+(?:the|this)?\s*(?:anomaly|discrepancy|deviation)\b',
            r'\bresolves?\s+(?:the|this)?\s*(?:anomaly|puzzle)\b',
        ]

        mentions_anomaly = any(re.search(p, response_text.lower()) for p in patterns)
        if mentions_anomaly:
            return {
                'type': 'anomaly_relevance',
                'bonus': 0.10,
                'reason': 'directly addresses anomaly'
            }
        return None

    @staticmethod
    def check_known_absence_acknowledgment(response_text: str) -> Optional[Dict[str, Any]]:
        """Bonus for acknowledging that no evidence exists yet."""
        patterns = [
            r'\bno\s+direct\s+(?:empirical\s+)?evidence\b',
            r'\bnot\s+yet\s+(?:addressed|studied|examined)\b',
            r'\bcurrently\s+(?:unconstrained|unknown|unclear)\b',
            r'\bno\s+existing\s+(?:data|studies|research)\b',
        ]

        count = sum(1 for p in patterns if re.search(p, response_text.lower()))
        if count >= 1:
            return {
                'type': 'known_absence',
                'bonus': 0.08,
                'reason': 'acknowledges no evidence exists yet'
            }
        return None


# =============================================================================
# Confidence Bands by Task Type
# =============================================================================

CONFIDENCE_BANDS = {
    'hypothesis_proposal': (0.40, 0.70),      # Novel, uncertain
    'mechanism_proposal': (0.50, 0.75),        # Speculative but constrained
    'experiment_design': (0.60, 0.85),         # More concrete, testable
    'open_question_elaboration': (0.45, 0.70), # Exploratory
    'rival_hypothesis_generation': (0.35, 0.65),  # Explicitly uncertain
}


def check_confidence_band(
    proposal: Any,
    context: DiscoveryRubricContext,
) -> Dict[str, Any]:
    """Check if confidence is within preferred band for task type."""
    confidence = getattr(proposal, 'confidence', 0.5)
    task_type = context.task_type

    band = CONFIDENCE_BANDS.get(task_type, (0.40, 0.75))
    lower, upper = band

    within_band = lower <= confidence <= upper

    adjustment = 0.0
    reason = ""

    if within_band:
        adjustment = 0.05  # Bonus
        reason = f"confidence {confidence:.2f} within preferred band [{lower:.2f}, {upper:.2f}]"
    elif confidence > upper and context.supporting_evidence_count < 2:
        adjustment = -0.05  # Penalty for overconfidence without evidence
        reason = f"confidence {confidence:.2f} above band without sufficient evidence"

    return {
        'within_band': within_band,
        'adjustment': adjustment,
        'reason': reason,
        'band': band,
        'confidence': confidence,
    }


# =============================================================================
# Discovery Rubric Aggregator
# =============================================================================

class DiscoveryRubricAggregator:
    """Aggregates scores from discovery-focused rubric axes.

    Default configuration:
    - 6 discovery axes (10 points total)
    - Acceptance threshold: 50% (lower for provisional proposals)
    - Penalty/bonus system for specific behaviors
    """

    DEFAULT_DISCOVERY_AXES = [
        TestabilityAxis,
        CoherenceAxis,
        NoveltyValueAxis,
        AssumptionClarityAxis,
        PressurePointRelevanceAxis,
        ComparativeAdvantageAxis,
    ]

    def __init__(
        self,
        axes: Optional[List[DiscoveryRubricAxis]] = None,
        acceptance_threshold: float = 0.5,  # NOT "pass" - use "acceptance"
    ):
        if axes is None:
            axes = [cls() for cls in self.DEFAULT_DISCOVERY_AXES]

        self.axes = axes
        self.acceptance_threshold = acceptance_threshold

    def score(
        self,
        proposal: Any,
        context: DiscoveryRubricContext,
        response_text: str = ""
    ) -> DiscoveryRubricResult:
        """Score proposal against discovery axes with penalties/bonuses."""
        scores = []
        total_earned = 0.0
        total_possible = 0.0
        penalties_applied = []
        bonuses_applied = []

        # Score each axis
        for axis in self.axes:
            result = axis.score(proposal, context, response_text)
            scores.append(result)

            weighted_earned = result.earned_points * axis.weight_multiplier
            weighted_max = result.max_points * axis.weight_multiplier

            total_earned += weighted_earned
            total_possible += weighted_max

            logger.debug(
                f"[DiscoveryRubric] {axis.name}: {result.earned_points:.2f}/{result.max_points} "
                f"({'ACCEPT' if result.passed else 'LOW'})"
            )

        # Calculate base score
        base_score = total_earned / total_possible if total_possible > 0 else 0.0

        # Apply penalties
        penalty_total = 0.0

        overconfidence = DiscoveryPenalties.check_overconfidence(proposal, context, response_text)
        if overconfidence:
            penalty_total += overconfidence['penalty']
            penalties_applied.append(overconfidence)

        ignored_contradiction = DiscoveryPenalties.check_ignored_contradiction(context, response_text)
        if ignored_contradiction:
            penalty_total += ignored_contradiction['penalty']
            penalties_applied.append(ignored_contradiction)

        false_evidence = DiscoveryPenalties.check_false_evidence(proposal, context, response_text)
        if false_evidence:
            penalty_total += false_evidence['penalty']
            penalties_applied.append(false_evidence)

        # Apply bonuses
        bonus_total = 0.0

        assumption_bonus = DiscoveryBonuses.check_assumption_labeling(response_text)
        if assumption_bonus:
            bonus_total += assumption_bonus['bonus']
            bonuses_applied.append(assumption_bonus)

        discriminative_bonus = DiscoveryBonuses.check_discriminative_power(proposal, response_text)
        if discriminative_bonus:
            bonus_total += discriminative_bonus['bonus']
            bonuses_applied.append(discriminative_bonus)

        testability_bonus = DiscoveryBonuses.check_testability(response_text)
        if testability_bonus:
            bonus_total += testability_bonus['bonus']
            bonuses_applied.append(testability_bonus)

        anomaly_bonus = DiscoveryBonuses.check_anomaly_relevance(context, response_text)
        if anomaly_bonus:
            bonus_total += anomaly_bonus['bonus']
            bonuses_applied.append(anomaly_bonus)

        known_absence = DiscoveryBonuses.check_known_absence_acknowledgment(response_text)
        if known_absence:
            bonus_total += known_absence['bonus']
            bonuses_applied.append(known_absence)

        # Apply confidence band adjustment
        confidence_check = check_confidence_band(proposal, context)
        if confidence_check['adjustment'] != 0:
            if confidence_check['adjustment'] > 0:
                bonus_total += confidence_check['adjustment']
                bonuses_applied.append({
                    'type': 'confidence_band',
                    'bonus': confidence_check['adjustment'],
                    'reason': confidence_check['reason']
                })
            else:
                penalty_total += confidence_check['adjustment']
                penalties_applied.append({
                    'type': 'confidence_band',
                    'penalty': confidence_check['adjustment'],
                    'reason': confidence_check['reason']
                })

        # Final score
        final_score = max(0.0, min(1.0, base_score + bonus_total + penalty_total))
        accepted = final_score >= self.acceptance_threshold

        logger.info(
            f"[DiscoveryRubric] Total: {total_earned:.1f}/{total_possible:.0f} "
            f"base={base_score:.2f} +bonus={bonus_total:.2f} +penalty={penalty_total:.2f} "
            f"final={final_score:.2f} - {'ACCEPTED' if accepted else 'BELOW_THRESHOLD'}"
        )

        return DiscoveryRubricResult(
            total_score=final_score,
            total_earned=total_earned,
            total_possible=total_possible,
            accepted=accepted,
            scores=scores,
            acceptance_threshold=self.acceptance_threshold,
            penalties_applied=penalties_applied,
            bonuses_applied=bonuses_applied,
        )

    def add_axis(self, axis: DiscoveryRubricAxis):
        self.axes.append(axis)

    def get_axis(self, name: str) -> Optional[DiscoveryRubricAxis]:
        for axis in self.axes:
            if axis.name == name:
                return axis
        return None
