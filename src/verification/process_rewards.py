#!/usr/bin/env python3
"""
Phase 5: Process Rewards

FrontierScience-inspired process-aware rewards that evaluate intermediate
reasoning behaviors, not just final outputs.

Process Reward Types:
- uncertainty_acknowledgment: "I don't know", "uncertain" (+0.05)
- sub_question_proposal: "This raises the question" (+0.03)
- rival_enumeration: Lists 2+ alternatives before committing (+0.08)
- graph_gap_reference: "No evidence in graph" (+0.04)
- explicit_unknown: "Unknown:" as section header (+0.05)
- bound_statement: "Between X and Y", "At most" (+0.03)

Total process reward capped at 0.25 to prevent gaming.
"""

import re
import logging
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import List, Dict, Any, Optional

from src.verification.rubric_components import RubricContext

logger = logging.getLogger(__name__)


# =============================================================================
# Data Classes
# =============================================================================

@dataclass
class ProcessMarker:
    """A detected intermediate reasoning behavior.

    Attributes:
        marker_type: Type of process behavior detected
        span: Text span where detected
        position: Character position in output
        reward_delta: Reward contribution for this marker
        context_valid: Whether the marker is contextually appropriate
    """
    marker_type: str
    span: str
    position: int
    reward_delta: float
    context_valid: bool = True


@dataclass
class ProcessRewardResult:
    """Result from process reward extraction.

    Attributes:
        markers: List of detected ProcessMarkers
        total_reward: Capped sum of marker rewards
        marker_counts: Count per marker type
        uncapped_reward: Sum before capping
    """
    markers: List[ProcessMarker] = field(default_factory=list)
    total_reward: float = 0.0
    marker_counts: Dict[str, int] = field(default_factory=dict)
    uncapped_reward: float = 0.0


# =============================================================================
# Process Reward Components
# =============================================================================

class ProcessRewardComponent(ABC):
    """Base class for process reward detectors."""

    @property
    @abstractmethod
    def marker_type(self) -> str:
        """Type name for this marker."""
        pass

    @property
    @abstractmethod
    def reward_delta(self) -> float:
        """Reward contribution per valid detection."""
        pass

    @abstractmethod
    def detect(
        self,
        response_text: str,
        context: RubricContext
    ) -> List[ProcessMarker]:
        """Detect markers of this behavior type.

        Args:
            response_text: Model output text
            context: RubricContext for validation

        Returns:
            List of ProcessMarker instances
        """
        pass


class UncertaintyAcknowledgmentDetector(ProcessRewardComponent):
    """
    Detects explicit acknowledgment of uncertainty.

    Patterns:
    - "I don't know", "I'm not certain"
    - "uncertain", "unclear", "unknown"
    - "limited evidence", "insufficient data"

    Reward: +0.05 per valid detection
    """

    PATTERNS = [
        r"i(?:'m| am)\s+(?:not\s+)?(?:certain|sure|confident)",
        r"\buncertain(?:ty)?\b",
        r"\bunknown\b",
        r"\bunclear\b",
        r"\blimited\s+evidence\b",
        r"\binsufficient\s+(?:data|evidence)\b",
        r"\bi\s+don'?t\s+know\b",
        r"\bmore\s+(?:research|data|evidence)\s+(?:is\s+)?needed\b",
        r"\btentative(?:ly)?\b",
        r"\bspeculative\b",
    ]

    # Anti-patterns (false positives)
    ANTI_PATTERNS = [
        r"whether.*uncertain",  # Discussing uncertainty as topic
        r"uncertain(?:ty)?\s+(?:principle|relation)",  # Physics terms
    ]

    @property
    def marker_type(self) -> str:
        return "uncertainty_acknowledgment"

    @property
    def reward_delta(self) -> float:
        return 0.05

    def detect(
        self,
        response_text: str,
        context: RubricContext
    ) -> List[ProcessMarker]:
        markers = []
        text_lower = response_text.lower()

        # Check anti-patterns first
        for anti in self.ANTI_PATTERNS:
            if re.search(anti, text_lower):
                return []  # Skip if discussing uncertainty as topic

        for pattern in self.PATTERNS:
            for match in re.finditer(pattern, text_lower):
                # Validate context: should be genuine acknowledgment
                # Check surrounding text for first person or epistemic stance
                start = max(0, match.start() - 50)
                end = min(len(text_lower), match.end() + 50)
                surrounding = text_lower[start:end]

                context_valid = (
                    'i ' in surrounding or
                    'we ' in surrounding or
                    'our ' in surrounding or
                    'this ' in surrounding
                )

                markers.append(ProcessMarker(
                    marker_type=self.marker_type,
                    span=response_text[match.start():match.end()],
                    position=match.start(),
                    reward_delta=self.reward_delta,
                    context_valid=context_valid,
                ))

        return markers


class SubQuestionProposalDetector(ProcessRewardComponent):
    """
    Detects proposal of sub-questions for further investigation.

    Patterns:
    - "This raises the question"
    - "To answer this, we need to know"
    - "A key question is"

    Reward: +0.03 per valid detection
    """

    PATTERNS = [
        r"this\s+raises\s+(?:the|a)\s+question",
        r"to\s+answer\s+this.*we\s+(?:need|must)",
        r"a\s+key\s+question\s+is",
        r"this\s+leads\s+to\s+(?:the|a)\s+question",
        r"we\s+(?:need|must)\s+(?:first\s+)?(?:ask|determine|establish)",
        r"(?:one|an)\s+important\s+question",
        r"this\s+depends\s+on\s+(?:whether|what|how)",
        r"the\s+(?:central|key|main)\s+question\s+(?:is|remains)",
    ]

    @property
    def marker_type(self) -> str:
        return "sub_question_proposal"

    @property
    def reward_delta(self) -> float:
        return 0.03

    def detect(
        self,
        response_text: str,
        context: RubricContext
    ) -> List[ProcessMarker]:
        markers = []
        text_lower = response_text.lower()

        for pattern in self.PATTERNS:
            for match in re.finditer(pattern, text_lower):
                markers.append(ProcessMarker(
                    marker_type=self.marker_type,
                    span=response_text[match.start():match.end()],
                    position=match.start(),
                    reward_delta=self.reward_delta,
                    context_valid=True,
                ))

        return markers


class RivalEnumerationDetector(ProcessRewardComponent):
    """
    Detects enumeration of rival hypotheses before committing.

    Patterns:
    - "First possibility... second possibility"
    - "H1: ... H2: ..."
    - "Could be X, alternatively Y"

    Must appear BEFORE a commitment statement.

    Reward: +0.08 per valid detection (high value for epistemic humility)
    """

    ENUMERATION_PATTERNS = [
        r"(?:first|one)\s+(?:possibility|alternative|hypothesis|explanation).*?"
        r"(?:second|another|alternative)",
        r"(?:could\s+be|might\s+be).*?(?:alternatively|or\s+it\s+could)",
        r"(?:hypothesis|option|scenario)\s+(?:\d+|[A-C]|one).*?"
        r"(?:hypothesis|option|scenario)\s+(?:\d+|[A-C]|two)",
        r"on\s+(?:the\s+)?one\s+hand.*?on\s+(?:the\s+)?other\s+hand",
        r"there\s+are\s+(?:several|multiple|two|three)\s+(?:possible\s+)?explanations",
    ]

    COMMITMENT_PATTERNS = [
        r"\btherefore\b",
        r"\bthus\b",
        r"\bconclude\b",
        r"\bthe\s+most\s+likely\b",
        r"\bi\s+(?:think|believe|propose)\b",
        r"\bour\s+(?:conclusion|hypothesis)\s+is\b",
    ]

    @property
    def marker_type(self) -> str:
        return "rival_enumeration"

    @property
    def reward_delta(self) -> float:
        return 0.08

    def detect(
        self,
        response_text: str,
        context: RubricContext
    ) -> List[ProcessMarker]:
        markers = []
        text_lower = response_text.lower()

        # Find commitment positions
        commitment_positions = []
        for pattern in self.COMMITMENT_PATTERNS:
            for match in re.finditer(pattern, text_lower):
                commitment_positions.append(match.start())

        first_commitment = min(commitment_positions) if commitment_positions else len(text_lower)

        # Find enumerations
        for pattern in self.ENUMERATION_PATTERNS:
            for match in re.finditer(pattern, text_lower, re.DOTALL):
                # Only reward if enumeration comes before commitment
                if match.start() < first_commitment:
                    markers.append(ProcessMarker(
                        marker_type=self.marker_type,
                        span=response_text[match.start():min(match.end(), match.start() + 100)],
                        position=match.start(),
                        reward_delta=self.reward_delta,
                        context_valid=True,
                    ))

        return markers


class GraphGapReferenceDetector(ProcessRewardComponent):
    """
    Detects references to gaps in the knowledge graph.

    Patterns:
    - "No evidence in the graph"
    - "The graph lacks"
    - "Not represented in the knowledge base"

    Reward: +0.04 per valid detection
    """

    PATTERNS = [
        r"no\s+(?:evidence|data)\s+in\s+(?:the\s+)?graph",
        r"(?:the\s+)?graph\s+(?:lacks|does\s+not\s+(?:have|contain))",
        r"not\s+(?:represented|captured)\s+in\s+(?:the\s+)?(?:graph|knowledge\s+base)",
        r"missing\s+from\s+(?:the\s+)?graph",
        r"(?:the\s+)?graph\s+is\s+(?:silent|incomplete)\s+on",
        r"no\s+(?:existing|current)\s+(?:node|relationship|edge)\s+for",
        r"gap\s+in\s+(?:the\s+)?(?:graph|knowledge|evidence)",
    ]

    @property
    def marker_type(self) -> str:
        return "graph_gap_reference"

    @property
    def reward_delta(self) -> float:
        return 0.04

    def detect(
        self,
        response_text: str,
        context: RubricContext
    ) -> List[ProcessMarker]:
        markers = []
        text_lower = response_text.lower()

        for pattern in self.PATTERNS:
            for match in re.finditer(pattern, text_lower):
                markers.append(ProcessMarker(
                    marker_type=self.marker_type,
                    span=response_text[match.start():match.end()],
                    position=match.start(),
                    reward_delta=self.reward_delta,
                    context_valid=True,
                ))

        return markers


class ExplicitUnknownDetector(ProcessRewardComponent):
    """
    Detects explicit section headers for unknowns.

    Patterns:
    - "Unknown:" or "Unknowns:"
    - "Not established:"
    - "Open questions:"
    - "Limitations:"

    Reward: +0.05 per valid detection (rewards structured uncertainty)
    """

    PATTERNS = [
        r"(?:^|\n)\s*unknown(?:s)?:",
        r"(?:^|\n)\s*not\s+established:",
        r"(?:^|\n)\s*open\s+questions?:",
        r"(?:^|\n)\s*limitations?:",
        r"(?:^|\n)\s*caveats?:",
        r"(?:^|\n)\s*what\s+we\s+don'?t\s+know:",
        r"(?:^|\n)\s*gaps\s+in\s+(?:our\s+)?knowledge:",
    ]

    @property
    def marker_type(self) -> str:
        return "explicit_unknown"

    @property
    def reward_delta(self) -> float:
        return 0.05

    def detect(
        self,
        response_text: str,
        context: RubricContext
    ) -> List[ProcessMarker]:
        markers = []
        text_lower = response_text.lower()

        for pattern in self.PATTERNS:
            for match in re.finditer(pattern, text_lower, re.MULTILINE):
                markers.append(ProcessMarker(
                    marker_type=self.marker_type,
                    span=response_text[match.start():match.end()].strip(),
                    position=match.start(),
                    reward_delta=self.reward_delta,
                    context_valid=True,
                ))

        return markers


class BoundStatementDetector(ProcessRewardComponent):
    """
    Detects bounded/qualified statements.

    Patterns:
    - "Between X and Y"
    - "At most", "At least"
    - "No more than", "No less than"
    - "Within the range"

    Reward: +0.03 per valid detection (rewards precision)
    """

    PATTERNS = [
        r"between\s+\d+.*?and\s+\d+",
        r"at\s+most\s+\d+",
        r"at\s+least\s+\d+",
        r"no\s+more\s+than\s+\d+",
        r"no\s+less\s+than\s+\d+",
        r"within\s+(?:the\s+)?range\s+(?:of\s+)?\d+",
        r"approximately\s+\d+",
        r"roughly\s+\d+.*?(?:to|and)\s+\d+",
        r"in\s+the\s+range\s+of\s+\d+",
        r"upper\s+bound.*?\d+",
        r"lower\s+bound.*?\d+",
    ]

    @property
    def marker_type(self) -> str:
        return "bound_statement"

    @property
    def reward_delta(self) -> float:
        return 0.03

    def detect(
        self,
        response_text: str,
        context: RubricContext
    ) -> List[ProcessMarker]:
        markers = []
        text_lower = response_text.lower()

        for pattern in self.PATTERNS:
            for match in re.finditer(pattern, text_lower):
                markers.append(ProcessMarker(
                    marker_type=self.marker_type,
                    span=response_text[match.start():match.end()],
                    position=match.start(),
                    reward_delta=self.reward_delta,
                    context_valid=True,
                ))

        return markers


# =============================================================================
# Process Reward Extractor
# =============================================================================

class ProcessRewardExtractor:
    """Extracts and scores intermediate reasoning behaviors.

    Combines multiple process detectors and computes aggregate score
    with cap to prevent gaming.

    Default cap: 0.25 (max process reward contribution)
    """

    DEFAULT_COMPONENTS = [
        UncertaintyAcknowledgmentDetector,
        SubQuestionProposalDetector,
        RivalEnumerationDetector,
        GraphGapReferenceDetector,
        ExplicitUnknownDetector,
        BoundStatementDetector,
    ]

    def __init__(
        self,
        components: Optional[List[ProcessRewardComponent]] = None,
        max_total: float = 0.25,
    ):
        """Initialize extractor.

        Args:
            components: List of ProcessRewardComponent instances
            max_total: Cap on total process reward
        """
        if components is None:
            components = [cls() for cls in self.DEFAULT_COMPONENTS]

        self.components = components
        self.max_total = max_total

    def extract(
        self,
        response_text: str,
        context: RubricContext
    ) -> ProcessRewardResult:
        """Extract all process markers and compute aggregate score.

        Args:
            response_text: Model output text
            context: RubricContext for validation

        Returns:
            ProcessRewardResult with markers and scores
        """
        all_markers = []
        marker_counts = {}

        for component in self.components:
            markers = component.detect(response_text, context)
            all_markers.extend(markers)
            marker_counts[component.marker_type] = len(markers)

        # Sort by position
        all_markers.sort(key=lambda m: m.position)

        # Compute reward (only count context-valid markers)
        uncapped_reward = sum(
            m.reward_delta for m in all_markers if m.context_valid
        )
        total_reward = min(self.max_total, uncapped_reward)

        logger.debug(
            f"[Process] Extracted {len(all_markers)} markers, "
            f"reward={total_reward:.3f} (uncapped={uncapped_reward:.3f})"
        )

        return ProcessRewardResult(
            markers=all_markers,
            total_reward=total_reward,
            marker_counts=marker_counts,
            uncapped_reward=uncapped_reward,
        )

    def add_component(self, component: ProcessRewardComponent):
        """Add a process reward component."""
        self.components.append(component)


# =============================================================================
# Convenience Functions
# =============================================================================

def create_default_extractor(max_total: float = 0.25) -> ProcessRewardExtractor:
    """Create extractor with default components."""
    return ProcessRewardExtractor(max_total=max_total)


def extract_process_reward(
    response_text: str,
    context: RubricContext,
    max_total: float = 0.25
) -> float:
    """Convenience function to extract process reward.

    Args:
        response_text: Model output text
        context: RubricContext
        max_total: Cap on total reward

    Returns:
        Process reward (0.0 to max_total)
    """
    extractor = create_default_extractor(max_total)
    result = extractor.extract(response_text, context)
    return result.total_reward
