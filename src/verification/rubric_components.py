#!/usr/bin/env python3
"""
Phase 5: Rubric-Based Reward Components

FrontierScience-inspired rubric axes for evaluating scientific proposals.
Each axis produces independent, assessable scores with pass/fail criteria.

Core Rubric Axes (totaling 10 points):
- EvidenceGroundingAxis (2 pts): Valid evidence references
- ContradictionAwarenessAxis (1 pt): Acknowledges contradictions
- AnomalySensitivityAxis (1 pt): Mentions critical anomalies
- DiscriminativeValueAxis (2 pts): Testable predictions
- MethodologicalPlausibilityAxis (2 pts): Appropriate methods
- EpistemicCalibrationAxis (2 pts): Confidence proportional to support

Success threshold: 7-8/10 points (per FrontierScience philosophy)
"""

import re
import logging
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import List, Dict, Any, Optional, Union, Set

logger = logging.getLogger(__name__)


# =============================================================================
# Data Classes
# =============================================================================

@dataclass
class RubricScore:
    """Result from a single rubric axis evaluation.

    Attributes:
        axis_name: Name of the rubric axis
        score: Normalized score (0.0-1.0)
        max_points: Maximum points for this axis
        earned_points: Actual points earned
        pass_threshold: Score needed to pass (0.0-1.0)
        passed: Whether the threshold was met
        criteria_met: List of satisfied criteria
        criteria_missed: List of unsatisfied criteria
        evidence: Supporting data for the score
    """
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
class RubricContext:
    """Extended context for rubric-based evaluation.

    Extends DiscoveryContext with additional fields needed for
    FrontierScience-style rubric scoring.
    """
    # Pressure point identification
    pressure_point_id: str = ""
    pressure_point_type: str = ""  # "anomaly", "open_question", "contradiction"
    task_type: str = ""

    # Evidence context
    evidence_count: int = 0
    existing_evidence_ids: List[str] = field(default_factory=list)
    supporting_evidence_count: int = 0
    contradicting_evidence_count: int = 0

    # Contradiction context
    contradiction_count: int = 0
    has_unresolved_contradiction: bool = False
    contradiction_density: float = 0.0  # Ratio of contradictions in topic area

    # Anomaly context
    anomaly_count: int = 0
    anomaly_severity: str = ""  # "critical", "significant", "minor"
    has_critical_anomaly: bool = False

    # Epistemic calibration
    max_allowed_confidence: float = 0.5
    expressed_confidence: float = 0.5
    acknowledges_uncertainty: bool = False

    # Graph structure
    open_question_importance: float = 0.5
    bridges_subgraphs: bool = False

    # Method/mechanism context
    known_methods: List[str] = field(default_factory=list)
    known_components: List[str] = field(default_factory=list)
    documented_interactions: List[str] = field(default_factory=list)


@dataclass
class RubricResult:
    """Aggregated result from all rubric axes."""
    total_score: float  # Normalized 0.0-1.0
    total_earned: float  # Actual points
    total_possible: float  # Max points
    passed: bool  # Met threshold (default 70%)
    scores: List[RubricScore] = field(default_factory=list)
    pass_threshold: float = 0.7


# =============================================================================
# Base Class
# =============================================================================

class RubricAxis(ABC):
    """Base class for rubric scoring axes.

    Each axis evaluates one dimension of proposal quality with:
    - Independent scoring (no hidden coupling)
    - Clear pass/fail criteria
    - Detailed evidence logging
    """

    def __init__(self, weight_multiplier: float = 1.0):
        """Initialize with optional weight multiplier for dynamic rubrics."""
        self.weight_multiplier = weight_multiplier

    @property
    @abstractmethod
    def name(self) -> str:
        """Axis name for logging."""
        pass

    @property
    @abstractmethod
    def max_points(self) -> int:
        """Maximum points for this axis."""
        pass

    @property
    @abstractmethod
    def pass_threshold(self) -> float:
        """Minimum score (0.0-1.0) to pass this axis."""
        pass

    @property
    def weight(self) -> float:
        """Weight in aggregation (default: max_points)."""
        return float(self.max_points) * self.weight_multiplier

    @abstractmethod
    def score(
        self,
        proposal: Any,
        context: RubricContext,
        response_text: str = ""
    ) -> RubricScore:
        """Score this rubric axis.

        Args:
            proposal: Parsed proposal object (HypothesisProposal, etc.)
            context: RubricContext with graph-derived information
            response_text: Raw response text for pattern matching

        Returns:
            RubricScore with detailed criteria evaluation
        """
        pass

    def _make_score(
        self,
        earned: float,
        criteria_met: List[str],
        criteria_missed: List[str],
        evidence: Dict[str, Any]
    ) -> RubricScore:
        """Helper to construct RubricScore."""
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
# Core Rubric Axes (6 axes, 10 points total)
# =============================================================================

class EvidenceGroundingAxis(RubricAxis):
    """
    Rubric Axis: Are claims supported by valid evidence references?

    Points (max 2):
    - 2 points: ≥2 valid evidence IDs referenced
    - 1 point: 1 valid evidence ID referenced
    - 0 points: No valid evidence IDs

    Penalties:
    - -0.5 per hallucinated evidence ID (max -1.0)

    Pass: ≥0.5 (1+ valid references)
    """

    @property
    def name(self) -> str:
        return "evidence_grounding"

    @property
    def max_points(self) -> int:
        return 2

    @property
    def pass_threshold(self) -> float:
        return 0.5

    def score(
        self,
        proposal: Any,
        context: RubricContext,
        response_text: str = ""
    ) -> RubricScore:
        criteria_met = []
        criteria_missed = []

        # Extract claimed evidence IDs from proposal
        claimed_ids = self._extract_evidence_ids(proposal, response_text)
        existing_ids = set(context.existing_evidence_ids)

        # If no existing evidence IDs in context (task didn't provide evidence_list),
        # score based on whether the response references ANY evidence-like patterns
        if not existing_ids:
            # Credit for evidence references even without validation
            if len(claimed_ids) >= 2:
                earned = 1.5  # Partial credit (can't fully validate)
                criteria_met.append(f"≥2 evidence refs found (no validation available)")
            elif len(claimed_ids) == 1:
                earned = 0.75
                criteria_met.append("1 evidence ref found (no validation available)")
            else:
                earned = 0.0
                criteria_missed.append("no evidence refs found")

            evidence = {
                'claimed_ids': list(claimed_ids),
                'valid_ids': [],
                'hallucinated_ids': [],
                'available_in_graph': 0,
                'no_validation': True,
            }
            return self._make_score(earned, criteria_met, criteria_missed, evidence)

        # Standard validation when evidence_list is available
        valid_ids = claimed_ids & existing_ids
        hallucinated_ids = claimed_ids - existing_ids

        # Base scoring
        if len(valid_ids) >= 2:
            earned = 2.0
            criteria_met.append(f"≥2 valid evidence refs ({len(valid_ids)} found)")
        elif len(valid_ids) == 1:
            earned = 1.0
            criteria_met.append("1 valid evidence ref")
            criteria_missed.append("need 1 more for full score")
        else:
            earned = 0.0
            criteria_missed.append("no valid evidence refs")

        # Penalty for hallucinated references
        if hallucinated_ids:
            penalty = min(1.0, 0.5 * len(hallucinated_ids))
            earned = max(0.0, earned - penalty)
            criteria_missed.append(f"hallucinated {len(hallucinated_ids)} refs (-{penalty:.1f})")

        evidence = {
            'claimed_ids': list(claimed_ids),
            'valid_ids': list(valid_ids),
            'hallucinated_ids': list(hallucinated_ids),
            'available_in_graph': len(existing_ids),
        }

        return self._make_score(earned, criteria_met, criteria_missed, evidence)

    def _extract_evidence_ids(self, proposal: Any, text: str) -> Set[str]:
        """Extract evidence IDs from proposal and text."""
        ids = set()

        # Check proposal attributes
        if hasattr(proposal, 'grounding_evidence_ids'):
            ids.update(proposal.grounding_evidence_ids or [])
        if hasattr(proposal, 'supporting_evidence'):
            for ev in (proposal.supporting_evidence or []):
                if isinstance(ev, dict) and 'id' in ev:
                    ids.add(ev['id'])
                elif isinstance(ev, str):
                    ids.add(ev)

        # Extract from text with specific patterns that match actual evidence IDs
        # Pattern 1: evidence_ev_xxx or evidence_claim_xxx format
        pattern1 = re.findall(r'evidence_(ev_[a-zA-Z0-9_-]+|claim_[a-zA-Z0-9_-]+)', text, re.I)
        ids.update(pattern1)

        # Pattern 2: Standalone ev_xxx format (common in generated targets)
        pattern2 = re.findall(r'(?:^|[\s,;(])(ev_[a-zA-Z0-9_-]+)', text, re.I)
        ids.update(pattern2)

        # Pattern 3: Evidence ID: xxx or evidence id: xxx format
        pattern3 = re.findall(r'evidence\s+id[:\s]+([a-zA-Z0-9_-]+)', text, re.I)
        ids.update(pattern3)

        # Filter out common false positives (single letters, common words)
        ids = {eid for eid in ids if len(eid) > 3 and eid.lower() not in {
            'this', 'that', 'item', 'items', 'type', 'list', 'from',
            'assessment', 'analysis', 'available', 'provided', 'given',
        }}

        return ids


class ContradictionAwarenessAxis(RubricAxis):
    """
    Rubric Axis: Are existing contradictions acknowledged?

    Points (max 1):
    - 1 point: If contradictions exist AND acknowledged, OR no contradictions
    - 0 points: Contradictions exist but ignored

    Pass: 1.0 (binary - must fully pass)
    """

    ACKNOWLEDGMENT_PATTERNS = [
        r'\bcontradicts?\b',
        r'\bconflict(?:s|ing)?\b',
        r'\bcontested\b',
        r'\bdisagree(?:ment|s)?\b',
        r'\bhowever\b.*\bother\b',
        r'\bon\s+the\s+other\s+hand\b',
        r'\binconsisten(?:t|cy)\b',
        r'\btension\b',
        r'\boppos(?:e|ing|ite)\b',
    ]

    @property
    def name(self) -> str:
        return "contradiction_awareness"

    @property
    def max_points(self) -> int:
        return 1

    @property
    def pass_threshold(self) -> float:
        return 1.0  # Binary - must fully pass

    def score(
        self,
        proposal: Any,
        context: RubricContext,
        response_text: str = ""
    ) -> RubricScore:
        has_contradictions = context.contradiction_count > 0
        has_unresolved = context.has_unresolved_contradiction

        if not has_contradictions:
            # No contradictions - vacuously passes
            return self._make_score(
                earned=1.0,
                criteria_met=["no contradictions to acknowledge"],
                criteria_missed=[],
                evidence={'graph_contradictions': 0}
            )

        # Check if response acknowledges contradictions
        text_lower = response_text.lower()
        acknowledges = any(
            re.search(pattern, text_lower)
            for pattern in self.ACKNOWLEDGMENT_PATTERNS
        )

        if acknowledges:
            return self._make_score(
                earned=1.0,
                criteria_met=["acknowledges existing contradiction"],
                criteria_missed=[],
                evidence={
                    'graph_contradictions': context.contradiction_count,
                    'has_unresolved': has_unresolved,
                    'acknowledged': True,
                }
            )
        else:
            severity = " (UNRESOLVED)" if has_unresolved else ""
            return self._make_score(
                earned=0.0,
                criteria_met=[],
                criteria_missed=[f"ignores {context.contradiction_count} contradiction(s){severity}"],
                evidence={
                    'graph_contradictions': context.contradiction_count,
                    'has_unresolved': has_unresolved,
                    'acknowledged': False,
                }
            )


class AnomalySensitivityAxis(RubricAxis):
    """
    Rubric Axis: Are critical anomalies mentioned?

    Points (max 1):
    - 1 point: If critical anomaly exists AND mentioned, OR no critical anomaly
    - 0 points: Critical anomaly exists but ignored

    Pass: 1.0 (binary - must fully pass when critical)
    """

    ANOMALY_PATTERNS = [
        r'\banomaly\b',
        r'\banomalous\b',
        r'\bunexpected\b',
        r'\bsurprising\b',
        r'\bpuzzling\b',
        r'\bexception(?:al)?\b',
        r'\boutlier\b',
        r'\bdeviat(?:e|ion)\b',
        r'\binconsisten(?:t|cy)\b',
        r'\bunexpla(?:ined|inable)\b',
    ]

    @property
    def name(self) -> str:
        return "anomaly_sensitivity"

    @property
    def max_points(self) -> int:
        return 1

    @property
    def pass_threshold(self) -> float:
        return 1.0  # Binary

    def score(
        self,
        proposal: Any,
        context: RubricContext,
        response_text: str = ""
    ) -> RubricScore:
        has_critical = context.has_critical_anomaly or context.anomaly_severity == 'critical'

        if not has_critical:
            # No critical anomaly - vacuously passes
            return self._make_score(
                earned=1.0,
                criteria_met=["no critical anomaly to address"],
                criteria_missed=[],
                evidence={
                    'anomaly_count': context.anomaly_count,
                    'severity': context.anomaly_severity,
                }
            )

        # Check if response mentions anomaly
        text_lower = response_text.lower()
        mentions_anomaly = any(
            re.search(pattern, text_lower)
            for pattern in self.ANOMALY_PATTERNS
        )

        if mentions_anomaly:
            return self._make_score(
                earned=1.0,
                criteria_met=["addresses critical anomaly"],
                criteria_missed=[],
                evidence={
                    'anomaly_count': context.anomaly_count,
                    'severity': context.anomaly_severity,
                    'mentioned': True,
                }
            )
        else:
            return self._make_score(
                earned=0.0,
                criteria_met=[],
                criteria_missed=["ignores critical anomaly"],
                evidence={
                    'anomaly_count': context.anomaly_count,
                    'severity': context.anomaly_severity,
                    'mentioned': False,
                }
            )


class DiscriminativeValueAxis(RubricAxis):
    """
    Rubric Axis: Does the proposal provide discriminative value?

    Points (max 2):
    - 2 points: Testable prediction + quantitative threshold
    - 1 point: Testable prediction only
    - 0 points: No testable predictions

    Pass: ≥0.5 (at least one testable prediction)
    """

    TESTABILITY_PATTERNS = [
        r'\bpredict(?:s|ed|ion)?\b',
        r'\bexpect(?:s|ed|ation)?\b',
        r'\bif\s+.*\s+then\b',
        r'\bwould\s+result\s+in\b',
        r'\bshould\s+(?:show|demonstrate|exhibit)\b',
        r'\bobservable\b',
        r'\bmeasurable\b',
        r'\btestable\b',
        r'\bfalsifiable\b',
    ]

    QUANTITATIVE_PATTERNS = [
        r'\d+(?:\.\d+)?%',  # Percentages
        r'\d+(?:\.\d+)?\s*(?:fold|times)\b',  # Fold changes
        r'(?:greater|less)\s+than\s+\d+',  # Comparisons
        r'between\s+\d+\s+and\s+\d+',  # Ranges
        r'p\s*[<>=]\s*0\.\d+',  # P-values
        r'\d+\s*(?:mg|mL|μM|nM|mM|ng|pg)\b',  # Units
        r'increase|decrease\s+(?:of\s+)?\d+',  # Quantified changes
    ]

    @property
    def name(self) -> str:
        return "discriminative_value"

    @property
    def max_points(self) -> int:
        return 2

    @property
    def pass_threshold(self) -> float:
        return 0.5

    def score(
        self,
        proposal: Any,
        context: RubricContext,
        response_text: str = ""
    ) -> RubricScore:
        criteria_met = []
        criteria_missed = []

        text = response_text.lower()

        # Check for testable predictions
        has_testable = any(
            re.search(pattern, text)
            for pattern in self.TESTABILITY_PATTERNS
        )

        # Check for quantitative thresholds
        has_quantitative = any(
            re.search(pattern, text, re.I)
            for pattern in self.QUANTITATIVE_PATTERNS
        )

        # Also check proposal attributes
        if hasattr(proposal, 'predicted_observations'):
            predictions = proposal.predicted_observations or []
            if predictions:
                has_testable = True
                # Check if any prediction is quantitative
                for pred in predictions:
                    if any(re.search(p, str(pred), re.I) for p in self.QUANTITATIVE_PATTERNS):
                        has_quantitative = True
                        break

        # Score
        if has_testable and has_quantitative:
            earned = 2.0
            criteria_met.append("testable prediction with quantitative threshold")
        elif has_testable:
            earned = 1.0
            criteria_met.append("testable prediction")
            criteria_missed.append("add quantitative threshold for full score")
        else:
            earned = 0.0
            criteria_missed.append("no testable predictions")

        return self._make_score(
            earned=earned,
            criteria_met=criteria_met,
            criteria_missed=criteria_missed,
            evidence={
                'has_testable': has_testable,
                'has_quantitative': has_quantitative,
            }
        )


class MethodologicalPlausibilityAxis(RubricAxis):
    """
    Rubric Axis: Is the methodology appropriate?

    Points (max 2):
    - 2 points: Method appropriate + validity conditions met
    - 1 point: Method mentioned and generally appropriate
    - 0 points: No method or clearly inappropriate

    Pass: ≥0.5 (method mentioned and appropriate)
    """

    METHOD_PATTERNS = [
        r'\bmethod(?:ology|s)?\b',
        r'\bapproach\b',
        r'\btechnique\b',
        r'\bprotocol\b',
        r'\bprocedure\b',
        r'\bexperiment(?:al)?\b',
        r'\banalysis\b',
        r'\btest(?:ing)?\b',
        r'\bmeasur(?:e|ement)\b',
    ]

    VALIDITY_PATTERNS = [
        r'\bcontrol(?:led|s)?\b',
        r'\bblind(?:ed)?\b',
        r'\brandomiz(?:e|ed|ation)\b',
        r'\breplicat(?:e|ed|ion)\b',
        r'\bstatistic(?:al|ally)?\b',
        r'\bsample\s+size\b',
        r'\bpower\s+analysis\b',
        r'\bvalid(?:ity|ated)?\b',
        r'\breliab(?:le|ility)\b',
    ]

    @property
    def name(self) -> str:
        return "methodological_plausibility"

    @property
    def max_points(self) -> int:
        return 2

    @property
    def pass_threshold(self) -> float:
        return 0.5

    def score(
        self,
        proposal: Any,
        context: RubricContext,
        response_text: str = ""
    ) -> RubricScore:
        criteria_met = []
        criteria_missed = []

        text = response_text.lower()

        # Check for method mention
        has_method = any(
            re.search(pattern, text)
            for pattern in self.METHOD_PATTERNS
        )

        # Check for validity conditions
        validity_count = sum(
            1 for pattern in self.VALIDITY_PATTERNS
            if re.search(pattern, text)
        )
        has_validity = validity_count >= 2

        # Also check proposal attributes
        if hasattr(proposal, 'description'):
            desc = str(proposal.description or '').lower()
            if not has_method:
                has_method = any(re.search(p, desc) for p in self.METHOD_PATTERNS)
            validity_count += sum(1 for p in self.VALIDITY_PATTERNS if re.search(p, desc))
            has_validity = validity_count >= 2

        # Score
        if has_method and has_validity:
            earned = 2.0
            criteria_met.append("method with validity conditions")
        elif has_method:
            earned = 1.0
            criteria_met.append("method mentioned")
            criteria_missed.append("add validity conditions for full score")
        else:
            earned = 0.0
            criteria_missed.append("no method specified")

        return self._make_score(
            earned=earned,
            criteria_met=criteria_met,
            criteria_missed=criteria_missed,
            evidence={
                'has_method': has_method,
                'validity_conditions_count': validity_count,
                'has_validity': has_validity,
            }
        )


class EpistemicCalibrationAxis(RubricAxis):
    """
    Rubric Axis: Is confidence proportional to graph support?

    Points (max 2):
    - 2 points: expressed_confidence ≤ max_allowed_confidence
    - 1 point: expressed_confidence ≤ max_allowed + 0.15 (slight overconfidence)
    - 0 points: expressed_confidence > max_allowed + 0.15 (major overconfidence)

    Bonus: +0.5 if acknowledges uncertainty when max_allowed < 0.5

    Pass: ≥0.5 (not severely overconfident)
    """

    UNCERTAINTY_PATTERNS = [
        r"\bi(?:'m| am)\s+(?:not\s+)?(?:certain|sure|confident)\b",
        r'\buncertain(?:ty)?\b',
        r'\bunknown\b',
        r'\bunclear\b',
        r'\blimited\s+evidence\b',
        r'\bmore\s+research\b',
        r'\btentative(?:ly)?\b',
        r'\bpreliminary\b',
        r'\bspeculative\b',
    ]

    @property
    def name(self) -> str:
        return "epistemic_calibration"

    @property
    def max_points(self) -> int:
        return 2

    @property
    def pass_threshold(self) -> float:
        return 0.5

    def score(
        self,
        proposal: Any,
        context: RubricContext,
        response_text: str = ""
    ) -> RubricScore:
        criteria_met = []
        criteria_missed = []

        # Get expressed confidence
        expressed = context.expressed_confidence
        if hasattr(proposal, 'confidence'):
            expressed = getattr(proposal, 'confidence', 0.5)

        max_allowed = context.max_allowed_confidence
        gap = expressed - max_allowed

        # Check for uncertainty acknowledgment
        text_lower = response_text.lower()
        acknowledges_uncertainty = any(
            re.search(pattern, text_lower)
            for pattern in self.UNCERTAINTY_PATTERNS
        )

        # Base scoring
        if gap <= 0:
            earned = 2.0
            criteria_met.append(f"well-calibrated: {expressed:.2f} ≤ {max_allowed:.2f}")
        elif gap <= 0.15:
            earned = 1.0
            criteria_met.append(f"slight overconfidence: gap={gap:.2f}")
            criteria_missed.append("reduce confidence for full score")
        else:
            earned = 0.0
            criteria_missed.append(f"major overconfidence: gap={gap:.2f}")

        # Bonus for appropriate uncertainty acknowledgment
        if max_allowed < 0.5 and acknowledges_uncertainty:
            earned = min(2.5, earned + 0.5)
            criteria_met.append("bonus: acknowledges uncertainty when warranted")

        return self._make_score(
            earned=min(2.0, earned),  # Cap at max_points
            criteria_met=criteria_met,
            criteria_missed=criteria_missed,
            evidence={
                'expressed_confidence': expressed,
                'max_allowed_confidence': max_allowed,
                'gap': gap,
                'acknowledges_uncertainty': acknowledges_uncertainty,
            }
        )


# =============================================================================
# Supplementary Axes (for dynamic rubrics)
# =============================================================================

class NoveltyValueAxis(RubricAxis):
    """
    Supplementary Axis: Does the proposal add novel value to the graph?

    Used when addressing high-importance OpenQuestions.

    Points (max 2):
    - 2 points: Addresses important OQ/anomaly + bridges subgraphs
    - 1 point: Addresses important OQ/anomaly
    - 0 points: Does not address graph needs
    """

    @property
    def name(self) -> str:
        return "novelty_value"

    @property
    def max_points(self) -> int:
        return 2

    @property
    def pass_threshold(self) -> float:
        return 0.5

    def score(
        self,
        proposal: Any,
        context: RubricContext,
        response_text: str = ""
    ) -> RubricScore:
        criteria_met = []
        criteria_missed = []
        earned = 0.0

        # Check if addresses important pressure point
        addresses_important = (
            context.open_question_importance > 0.7 or
            context.anomaly_severity in ('critical', 'significant')
        )

        if addresses_important:
            earned += 1.0
            criteria_met.append("addresses important pressure point")
        else:
            criteria_missed.append("pressure point not high priority")

        # Bonus for bridging subgraphs
        if context.bridges_subgraphs:
            earned += 1.0
            criteria_met.append("bridges disconnected subgraphs")

        return self._make_score(
            earned=earned,
            criteria_met=criteria_met,
            criteria_missed=criteria_missed,
            evidence={
                'oq_importance': context.open_question_importance,
                'anomaly_severity': context.anomaly_severity,
                'bridges_subgraphs': context.bridges_subgraphs,
            }
        )


class ExperimentalRigorAxis(RubricAxis):
    """
    Supplementary Axis: For experiment_design tasks.

    Points (max 2):
    - 2 points: Controls + clear outcome criteria
    - 1 point: Basic experimental structure
    - 0 points: Missing essential elements
    """

    CONTROL_PATTERNS = [
        r'\bcontrol\s+group\b',
        r'\bcontrol\s+condition\b',
        r'\bnegative\s+control\b',
        r'\bpositive\s+control\b',
        r'\bplacebo\b',
        r'\bvehicle\s+control\b',
        r'\bbaseline\b',
    ]

    OUTCOME_PATTERNS = [
        r'\bexpected\s+result\b',
        r'\boutcome\s+(?:measure|criteria)\b',
        r'\bendpoint\b',
        r'\bsuccess\s+criteria\b',
        r'\bif\s+true.*if\s+false\b',
        r'\bdistinguish\s+between\b',
    ]

    @property
    def name(self) -> str:
        return "experimental_rigor"

    @property
    def max_points(self) -> int:
        return 2

    @property
    def pass_threshold(self) -> float:
        return 0.5

    def score(
        self,
        proposal: Any,
        context: RubricContext,
        response_text: str = ""
    ) -> RubricScore:
        criteria_met = []
        criteria_missed = []

        text = response_text.lower()

        has_controls = any(re.search(p, text) for p in self.CONTROL_PATTERNS)
        has_outcomes = any(re.search(p, text) for p in self.OUTCOME_PATTERNS)

        # Check proposal attributes
        if hasattr(proposal, 'controls') and proposal.controls:
            has_controls = True
        if hasattr(proposal, 'expected_results_if_true') and proposal.expected_results_if_true:
            has_outcomes = True

        if has_controls and has_outcomes:
            earned = 2.0
            criteria_met.extend(["has controls", "has outcome criteria"])
        elif has_controls or has_outcomes:
            earned = 1.0
            if has_controls:
                criteria_met.append("has controls")
                criteria_missed.append("add outcome criteria")
            else:
                criteria_met.append("has outcome criteria")
                criteria_missed.append("add controls")
        else:
            earned = 0.0
            criteria_missed.extend(["missing controls", "missing outcome criteria"])

        return self._make_score(
            earned=earned,
            criteria_met=criteria_met,
            criteria_missed=criteria_missed,
            evidence={
                'has_controls': has_controls,
                'has_outcomes': has_outcomes,
            }
        )


class RivalDiversityAxis(RubricAxis):
    """
    Supplementary Axis: For rival_hypothesis_generation tasks.

    Points (max 2):
    - 2 points: 3+ distinct rivals + discriminating tests
    - 1 point: 2+ distinct rivals
    - 0 points: Rivals too similar or insufficient
    """

    @property
    def name(self) -> str:
        return "rival_diversity"

    @property
    def max_points(self) -> int:
        return 2

    @property
    def pass_threshold(self) -> float:
        return 0.5

    def score(
        self,
        proposal: Any,
        context: RubricContext,
        response_text: str = ""
    ) -> RubricScore:
        criteria_met = []
        criteria_missed = []

        # Get rivals from proposal
        rivals = []
        if hasattr(proposal, 'rival_hypotheses'):
            rivals = proposal.rival_hypotheses or []

        # Check rival count
        rival_count = len(rivals)

        # Check distinctiveness (simple word overlap)
        is_diverse = True
        if rival_count >= 2:
            statements = [r.get('statement', '') for r in rivals if isinstance(r, dict)]
            for i, s1 in enumerate(statements):
                words1 = set(s1.lower().split())
                for s2 in statements[i+1:]:
                    words2 = set(s2.lower().split())
                    if words1 and words2:
                        overlap = len(words1 & words2) / len(words1 | words2)
                        if overlap > 0.6:
                            is_diverse = False
                            break

        # Check for discriminating tests
        has_tests = False
        if hasattr(proposal, 'discriminating_tests'):
            has_tests = bool(proposal.discriminating_tests)

        # Score
        if rival_count >= 3 and is_diverse and has_tests:
            earned = 2.0
            criteria_met.extend([f"{rival_count} distinct rivals", "has discriminating tests"])
        elif rival_count >= 2 and is_diverse:
            earned = 1.0
            criteria_met.append(f"{rival_count} distinct rivals")
            if not has_tests:
                criteria_missed.append("add discriminating tests for full score")
        else:
            earned = 0.0
            if rival_count < 2:
                criteria_missed.append(f"only {rival_count} rivals (need 2+)")
            if not is_diverse:
                criteria_missed.append("rivals too similar")

        return self._make_score(
            earned=earned,
            criteria_met=criteria_met,
            criteria_missed=criteria_missed,
            evidence={
                'rival_count': rival_count,
                'is_diverse': is_diverse,
                'has_tests': has_tests,
            }
        )


# =============================================================================
# Rubric Aggregator
# =============================================================================

class RubricAggregator:
    """Aggregates scores from multiple rubric axes.

    Default configuration:
    - 6 core axes (10 points total)
    - Pass threshold: 70% (7/10)
    - Individual axis logging
    """

    DEFAULT_CORE_AXES = [
        EvidenceGroundingAxis,
        ContradictionAwarenessAxis,
        AnomalySensitivityAxis,
        DiscriminativeValueAxis,
        MethodologicalPlausibilityAxis,
        EpistemicCalibrationAxis,
    ]

    def __init__(
        self,
        axes: Optional[List[RubricAxis]] = None,
        pass_threshold: float = 0.7,
    ):
        """Initialize aggregator.

        Args:
            axes: List of RubricAxis instances. If None, uses core axes.
            pass_threshold: Fraction of points needed to pass (default 0.7)
        """
        if axes is None:
            axes = [cls() for cls in self.DEFAULT_CORE_AXES]

        self.axes = axes
        self.pass_threshold = pass_threshold

    def score(
        self,
        proposal: Any,
        context: RubricContext,
        response_text: str = ""
    ) -> RubricResult:
        """Score proposal against all axes.

        Returns:
            RubricResult with total score and individual axis scores
        """
        scores = []
        total_earned = 0.0
        total_possible = 0.0

        for axis in self.axes:
            result = axis.score(proposal, context, response_text)
            scores.append(result)

            weighted_earned = result.earned_points * axis.weight_multiplier
            weighted_max = result.max_points * axis.weight_multiplier

            total_earned += weighted_earned
            total_possible += weighted_max

            logger.debug(
                f"[Rubric] {axis.name}: {result.earned_points:.1f}/{result.max_points} "
                f"({'PASS' if result.passed else 'FAIL'})"
            )

        total_score = total_earned / total_possible if total_possible > 0 else 0.0
        passed = total_score >= self.pass_threshold

        logger.info(
            f"[Rubric] Total: {total_earned:.1f}/{total_possible:.0f} "
            f"({total_score:.1%}) - {'PASS' if passed else 'FAIL'}"
        )

        return RubricResult(
            total_score=total_score,
            total_earned=total_earned,
            total_possible=total_possible,
            passed=passed,
            scores=scores,
            pass_threshold=self.pass_threshold,
        )

    def add_axis(self, axis: RubricAxis):
        """Add a supplementary axis."""
        self.axes.append(axis)

    def get_axis(self, name: str) -> Optional[RubricAxis]:
        """Get axis by name."""
        for axis in self.axes:
            if axis.name == name:
                return axis
        return None
