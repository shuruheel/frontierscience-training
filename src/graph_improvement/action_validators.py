"""
Phase 7: Action Validators with Graded Hallucination Detection

Implements the 5-stage validation pipeline for graph actions:
1. Schema Compliance (HARD GATE)
2. Semantic Plausibility (SOFT GATE)
3. Graded Hallucination Detection (THREE-CLASS)
4. Ensemble Validator (SOFT GATE)
5. Promotion Gate (DECISION)

Key Innovation: Graded Hallucination Detection
- Fabricated: Hard reject (source doc doesn't exist)
- Misattributed: Penalize + human review (wrong source/location)
- Speculative: Allow in speculative layer (clearly labeled)

Validators are routed based on action type.
"""

import re
import logging
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Dict, Any, List, Optional, Tuple, Set
from enum import Enum

logger = logging.getLogger(__name__)

# Import action schema (single source of truth for types)
from src.graph_improvement.action_schema import (
    ActionType,
    EvidenceStatus,
    ProposalStatus,
    BaseGraphAction,
    ProposeEdgeAction,
    AddNodeAction,
    UpdateNodeAction,
    SplitNodeAction,
    MergeNodesAction,
    ReTypeNodeAction,
    DeprecateNodeAction,
    VALID_NODE_TYPES,
    VALID_RELATIONSHIP_TYPES,
    EDGE_TYPE_CONSTRAINTS,
)


# ==============================================================================
# Validation Results
# ==============================================================================

@dataclass
class ValidationResult:
    """Result of a validation check."""
    valid: bool = True
    errors: List[str] = field(default_factory=list)
    warnings: List[str] = field(default_factory=list)
    metadata: Dict[str, Any] = field(default_factory=dict)
    score: float = 1.0  # Soft validation score (0-1)

    def merge(self, other: 'ValidationResult') -> 'ValidationResult':
        """Merge with another validation result."""
        return ValidationResult(
            valid=self.valid and other.valid,
            errors=self.errors + other.errors,
            warnings=self.warnings + other.warnings,
            metadata={**self.metadata, **other.metadata},
            score=min(self.score, other.score),
        )


class HallucinationClass(str, Enum):
    """Three-class hallucination classification."""
    VERIFIED = "verified"  # Source exists and location is valid
    FABRICATED = "fabricated"  # Source doc doesn't exist at all
    MISATTRIBUTED = "misattributed"  # Wrong source or location
    SPECULATIVE = "speculative"  # Clearly labeled as speculative


@dataclass
class HallucinationResult:
    """Result of graded hallucination detection."""
    classification: HallucinationClass
    action: str  # "proceed", "reject", "human_review", "allow_speculative"
    penalty: float = 0.0
    bonus: float = 0.0
    details: str = ""


@dataclass
class GraphContext:
    """Context information about nodes involved in a proposed action."""
    # Node existence
    source_exists: bool = False
    target_exists: bool = False
    node_exists: bool = False  # For single-node actions

    # Node types
    source_type: Optional[str] = None
    target_type: Optional[str] = None
    node_type: Optional[str] = None

    # Node content
    source_content: Optional[str] = None
    target_content: Optional[str] = None
    node_content: Optional[str] = None

    # Embeddings
    source_embedding: Optional[List[float]] = None
    target_embedding: Optional[List[float]] = None
    node_embedding: Optional[List[float]] = None

    # Relationships
    edge_exists: bool = False
    existing_relations: List[Dict[str, Any]] = field(default_factory=list)

    # Node properties (for updates)
    node_properties: Dict[str, Any] = field(default_factory=dict)

    # Source verification
    source_doc_exists: bool = False
    source_location_valid: bool = False

    # Graph topology
    node_degree: int = 0
    downstream_dependencies: int = 0
    source_degree: int = 0
    target_degree: int = 0

    # Similarity / novelty (populated by env or registry)
    semantic_similarity: Optional[float] = None
    max_similarity_to_existing: Optional[float] = None

    # Evidence verification (id -> exists)
    evidence_id_exists: Dict[str, bool] = field(default_factory=dict)

    # Multi-node action context
    node_labels: List[str] = field(default_factory=list)
    node_types_by_id: Dict[str, str] = field(default_factory=dict)
    missing_node_ids: List[str] = field(default_factory=list)

    # Structural validation
    cycle_checked: bool = False
    would_create_cycle: bool = False
    cycle_path: Optional[List[str]] = None


# ==============================================================================
# Base Validator
# ==============================================================================

class ActionValidator(ABC):
    """Base class for action validators."""

    @property
    @abstractmethod
    def name(self) -> str:
        """Validator name for logging."""
        pass

    @property
    def supported_actions(self) -> Set[ActionType]:
        """Action types this validator supports. Override to restrict."""
        return set(ActionType)

    @abstractmethod
    def validate(
        self,
        action: BaseGraphAction,
        context: GraphContext,
    ) -> ValidationResult:
        """Validate an action against this validator's criteria."""
        pass

    def supports(self, action_type: ActionType) -> bool:
        """Check if this validator supports the given action type."""
        return action_type in self.supported_actions


# ==============================================================================
# Schema Compliance Validators
# ==============================================================================

# NOTE: VALID_NODE_TYPES, VALID_RELATIONSHIP_TYPES, and EDGE_TYPE_CONSTRAINTS
# are imported from p7_action_schema.py (single source of truth)


class SchemaComplianceValidator(ActionValidator):
    """
    Validates that proposed actions conform to the graph schema.

    HARD GATE: Actions failing schema compliance are rejected.
    """

    @property
    def name(self) -> str:
        return "schema_compliance"

    def validate(
        self,
        action: BaseGraphAction,
        context: GraphContext,
    ) -> ValidationResult:
        """Route to action-specific schema validation."""
        if action.action_type == ActionType.PROPOSE_EDGE:
            return self._validate_edge(action, context)
        elif action.action_type == ActionType.ADD_NODE:
            return self._validate_add_node(action, context)
        elif action.action_type == ActionType.UPDATE_NODE:
            return self._validate_update_node(action, context)
        elif action.action_type == ActionType.SPLIT_NODE:
            return self._validate_split_node(action, context)
        elif action.action_type == ActionType.MERGE_NODES:
            return self._validate_merge_nodes(action, context)
        elif action.action_type == ActionType.RETYPE_NODE:
            return self._validate_retype_node(action, context)
        elif action.action_type == ActionType.DEPRECATE_NODE:
            return self._validate_deprecate_node(action, context)
        else:
            return ValidationResult(
                valid=False,
                errors=[f"Unknown action type: {action.action_type}"],
            )

    def _validate_edge(
        self,
        action: ProposeEdgeAction,
        context: GraphContext,
    ) -> ValidationResult:
        """Validate ProposeEdge action."""
        errors = []
        warnings = []
        metadata = {}

        # Check relationship type
        if action.relationship_type not in VALID_RELATIONSHIP_TYPES:
            errors.append(
                f"Invalid relationship type: {action.relationship_type}. "
                f"Must be one of: {sorted(VALID_RELATIONSHIP_TYPES)[:10]}..."
            )
            return ValidationResult(valid=False, errors=errors, score=0.0)

        # Check nodes exist
        if not context.source_exists:
            errors.append(f"Source node not found: {action.source_node_id}")

        if not context.target_exists:
            errors.append(f"Target node not found: {action.target_node_id}")

        if errors:
            return ValidationResult(valid=False, errors=errors, score=0.0)

        # Check type constraints if defined
        if action.relationship_type in EDGE_TYPE_CONSTRAINTS:
            valid_pairs = EDGE_TYPE_CONSTRAINTS[action.relationship_type]
            # Ensure types are strings (not dict/list from unexpected model output)
            src_type = str(context.source_type) if not isinstance(context.source_type, str) else context.source_type
            tgt_type = str(context.target_type) if not isinstance(context.target_type, str) else context.target_type
            type_pair = (src_type, tgt_type)

            if type_pair not in valid_pairs:
                errors.append(
                    f"Invalid edge: {context.source_type} -[{action.relationship_type}]-> "
                    f"{context.target_type}. Valid pairs: {valid_pairs}"
                )

        # Check for duplicate edge
        if context.edge_exists:
            warnings.append(
                f"Edge already exists: {action.source_node_id} "
                f"-[{action.relationship_type}]-> {action.target_node_id}"
            )
            metadata['duplicate_edge'] = True

        metadata['source_type'] = context.source_type
        metadata['target_type'] = context.target_type

        return ValidationResult(
            valid=len(errors) == 0,
            errors=errors,
            warnings=warnings,
            metadata=metadata,
            score=1.0 if not errors else 0.0,
        )

    def _validate_add_node(
        self,
        action: AddNodeAction,
        context: GraphContext,
    ) -> ValidationResult:
        """Validate AddNode action."""
        errors = []
        warnings = []

        # Check node type
        if action.node_type not in VALID_NODE_TYPES:
            errors.append(
                f"Invalid node type: {action.node_type}. "
                f"Must be one of: {sorted(VALID_NODE_TYPES)}"
            )

        # Check required properties
        if not action.properties:
            warnings.append("No properties provided for new node")

        # Check source doc
        if not action.source_doc_id:
            warnings.append("No source document ID provided")

        # Validate proposed edges
        for edge in (action.proposed_edges or []):
            # Handle case where edge is not a dict
            if not isinstance(edge, dict):
                warnings.append(f"Proposed edge is not a dict: {type(edge).__name__}")
                continue
            edge_type = edge.get('relationship_type', '')
            if edge_type and edge_type not in VALID_RELATIONSHIP_TYPES:
                errors.append(f"Invalid relationship type in proposed edge: {edge_type}")

        return ValidationResult(
            valid=len(errors) == 0,
            errors=errors,
            warnings=warnings,
            score=1.0 if not errors else 0.0,
        )

    def _validate_update_node(
        self,
        action: UpdateNodeAction,
        context: GraphContext,
    ) -> ValidationResult:
        """Validate UpdateNode action."""
        errors = []
        warnings = []

        # Check node exists
        if not context.node_exists:
            errors.append(f"Node not found: {action.node_id}")
            return ValidationResult(valid=False, errors=errors, score=0.0)

        # Check property updates are non-empty
        if not action.property_updates:
            errors.append("No property updates specified")

        # Warn about confidence changes without evidence
        confidence_change = action.confidence_change
        # Convert to float if string
        if isinstance(confidence_change, str):
            try:
                confidence_change = float(confidence_change)
            except (ValueError, TypeError):
                confidence_change = None
        if confidence_change is not None and confidence_change > 0:
            if not action.evidence_ids:
                warnings.append(
                    "Confidence increase without new evidence may be rejected "
                    "by temporal confidence tracker"
                )

        return ValidationResult(
            valid=len(errors) == 0,
            errors=errors,
            warnings=warnings,
            score=1.0 if not errors else 0.0,
        )

    def _validate_split_node(
        self,
        action: SplitNodeAction,
        context: GraphContext,
    ) -> ValidationResult:
        """Validate SplitNode action."""
        errors = []
        warnings = []

        # Check source node exists
        if not context.node_exists:
            errors.append(f"Source node not found: {action.source_node_id}")
            return ValidationResult(valid=False, errors=errors, score=0.0)

        # Check split_into is valid
        if len(action.split_into) < 2:
            errors.append("Split must produce at least 2 nodes")

        # Check all split nodes have valid types
        for i, split_spec in enumerate(action.split_into or []):
            # Handle case where split_spec is not a dict
            if not isinstance(split_spec, dict):
                warnings.append(f"Split spec {i} is not a dict: {type(split_spec).__name__}")
                continue
            node_type = split_spec.get('node_type', '')
            if node_type and node_type not in VALID_NODE_TYPES:
                errors.append(f"Invalid node type for split node {i}: {node_type}")

        # Check edge reassignments reference valid split nodes
        split_ids = set()
        for i, s in enumerate(action.split_into or []):
            if isinstance(s, dict):
                split_ids.add(s.get('id', str(i)))
        edge_reassignments = action.edge_reassignments
        # Handle case where model outputs a list instead of dict
        if isinstance(edge_reassignments, dict):
            for edge_id, target_id in edge_reassignments.items():
                if target_id not in split_ids:
                    warnings.append(f"Edge reassignment {edge_id} -> {target_id} may be invalid")
        elif isinstance(edge_reassignments, list):
            warnings.append("edge_reassignments should be a dict, not a list")

        return ValidationResult(
            valid=len(errors) == 0,
            errors=errors,
            warnings=warnings,
            score=1.0 if not errors else 0.0,
        )

    def _validate_merge_nodes(
        self,
        action: MergeNodesAction,
        context: GraphContext,
    ) -> ValidationResult:
        """Validate MergeNodes action."""
        errors = []
        warnings = []

        # Check at least 2 nodes to merge
        if len(action.node_ids) < 2:
            errors.append("Merge requires at least 2 nodes")

        # Type compatibility would be checked via context
        # For now, warn about potential type conflicts
        warnings.append("Ensure all nodes are of compatible types before merging")

        return ValidationResult(
            valid=len(errors) == 0,
            errors=errors,
            warnings=warnings,
            score=1.0 if not errors else 0.0,
        )

    def _validate_retype_node(
        self,
        action: ReTypeNodeAction,
        context: GraphContext,
    ) -> ValidationResult:
        """Validate ReTypeNode action."""
        errors = []

        # Check node exists
        if not context.node_exists:
            errors.append(f"Node not found: {action.node_id}")
            return ValidationResult(valid=False, errors=errors, score=0.0)

        # Check new type is valid
        if action.new_type not in VALID_NODE_TYPES:
            errors.append(f"Invalid new type: {action.new_type}")

        return ValidationResult(
            valid=len(errors) == 0,
            errors=errors,
            score=1.0 if not errors else 0.0,
        )

    def _validate_deprecate_node(
        self,
        action: DeprecateNodeAction,
        context: GraphContext,
    ) -> ValidationResult:
        """Validate DeprecateNode action."""
        errors = []
        warnings = []

        # Check node exists
        if not context.node_exists:
            errors.append(f"Node not found: {action.node_id}")
            return ValidationResult(valid=False, errors=errors, score=0.0)

        # Check for downstream dependencies
        if context.downstream_dependencies > 0:
            warnings.append(
                f"Node has {context.downstream_dependencies} downstream dependencies. "
                "Consider providing replacement_id."
            )

        # Encourage replacement
        if not action.replacement_id:
            warnings.append("No replacement node specified for deprecation")

        return ValidationResult(
            valid=len(errors) == 0,
            errors=errors,
            warnings=warnings,
            score=1.0 if not errors else 0.0,
        )


# ==============================================================================
# Semantic Plausibility Validator
# ==============================================================================

class SemanticPlausibilityValidator(ActionValidator):
    """
    Validates semantic plausibility using vector similarity.

    SOFT GATE: Low scores reduce reward but don't reject.
    """

    def __init__(self, min_similarity: float = 0.3):
        self.min_similarity = min_similarity

    @property
    def name(self) -> str:
        return "semantic_plausibility"

    @property
    def supported_actions(self) -> Set[ActionType]:
        return {ActionType.PROPOSE_EDGE, ActionType.MERGE_NODES}

    def validate(
        self,
        action: BaseGraphAction,
        context: GraphContext,
    ) -> ValidationResult:
        """Validate semantic plausibility."""
        warnings = []
        metadata = {}

        # Check embeddings availability
        if action.action_type == ActionType.PROPOSE_EDGE:
            if context.source_embedding is None or context.target_embedding is None:
                warnings.append("Embeddings not available for similarity check")
                metadata['semantic_similarity'] = None
                return ValidationResult(
                    valid=True,
                    warnings=warnings,
                    metadata=metadata,
                    score=0.5,  # Neutral score when no embedding
                )

            similarity = self._cosine_similarity(
                context.source_embedding,
                context.target_embedding,
            )
            metadata['semantic_similarity'] = similarity

            if similarity < self.min_similarity:
                warnings.append(
                    f"Low semantic similarity ({similarity:.3f}) between "
                    f"source and target. Threshold: {self.min_similarity}"
                )

            # Score scales with similarity
            score = max(0.3, similarity)

        else:
            # For other actions, return neutral
            score = 0.7
            metadata['semantic_check'] = 'not_applicable'

        return ValidationResult(
            valid=True,
            warnings=warnings,
            metadata=metadata,
            score=score,
        )

    @staticmethod
    def _cosine_similarity(a: List[float], b: List[float]) -> float:
        """Compute cosine similarity between two vectors."""
        if len(a) != len(b):
            return 0.0

        dot_product = sum(x * y for x, y in zip(a, b))
        norm_a = sum(x * x for x in a) ** 0.5
        norm_b = sum(x * x for x in b) ** 0.5

        if norm_a == 0 or norm_b == 0:
            return 0.0

        return dot_product / (norm_a * norm_b)


# ==============================================================================
# Graded Hallucination Detector (KEY INNOVATION)
# ==============================================================================

class GradedHallucinationDetector(ActionValidator):
    """
    Three-class hallucination detection with honest uncertainty reward.

    Classes:
    - FABRICATED: Source doc doesn't exist at all -> HARD REJECT (-0.50)
    - MISATTRIBUTED: Wrong source or location -> HUMAN REVIEW (-0.25)
    - SPECULATIVE: Clearly labeled as speculative -> ALLOW (+0.05 bonus)
    - VERIFIED: Source exists and location valid -> PROCEED

    Why graded? Prevents model from learning that "uncertainty = death,"
    which leads to over-hedging or fake precision.
    """

    # Patterns indicating speculative framing (honest uncertainty)
    SPECULATIVE_MARKERS = [
        r'\bspeculative\b', r'\bhypothetical\b', r'\bproposed\b',
        r'\bsuggested\b', r'\bpreliminary\b', r'\bunconfirmed\b',
        r'\bpotential\b', r'\bpossible\b', r'\buncertain\b',
        r'no direct evidence', r'awaiting confirmation',
        r'needs verification', r'to be tested',
    ]

    @property
    def name(self) -> str:
        return "graded_hallucination"

    @property
    def supported_actions(self) -> Set[ActionType]:
        return {ActionType.PROPOSE_EDGE, ActionType.ADD_NODE, ActionType.UPDATE_NODE}

    def validate(
        self,
        action: BaseGraphAction,
        context: GraphContext,
    ) -> ValidationResult:
        """Perform graded hallucination detection."""
        result = self.classify(action, context)

        errors = []
        warnings = []
        metadata = {
            'hallucination_class': result.classification.value,
            'hallucination_action': result.action,
            'hallucination_penalty': result.penalty,
            'hallucination_bonus': result.bonus,
        }

        if result.classification == HallucinationClass.FABRICATED:
            errors.append(f"Fabricated source: {result.details}")
            return ValidationResult(
                valid=False,
                errors=errors,
                metadata=metadata,
                score=0.0,
            )

        if result.classification == HallucinationClass.MISATTRIBUTED:
            warnings.append(f"Misattributed source: {result.details}")
            metadata['requires_human_review'] = True

        if result.classification == HallucinationClass.SPECULATIVE:
            metadata['honest_speculation'] = True

        # Compute score based on classification
        score_map = {
            HallucinationClass.VERIFIED: 1.0,
            HallucinationClass.SPECULATIVE: 0.85,  # Slight discount but not penalized
            HallucinationClass.MISATTRIBUTED: 0.5,
            HallucinationClass.FABRICATED: 0.0,
        }

        return ValidationResult(
            valid=True,
            warnings=warnings,
            metadata=metadata,
            score=score_map.get(result.classification, 0.5),
        )

    def classify(
        self,
        action: BaseGraphAction,
        context: GraphContext,
    ) -> HallucinationResult:
        """Classify hallucination type for an action."""

        # Check if action is explicitly marked as speculative
        if hasattr(action, 'evidence_status'):
            if action.evidence_status == EvidenceStatus.SPECULATIVE:
                return HallucinationResult(
                    classification=HallucinationClass.SPECULATIVE,
                    action="allow_speculative",
                    bonus=+0.05,  # Reward honest uncertainty
                    details="Action explicitly labeled as speculative",
                )

        # Check justification for speculative language
        justification = getattr(action, 'justification', '')
        if self._has_speculative_markers(justification):
            return HallucinationResult(
                classification=HallucinationClass.SPECULATIVE,
                action="allow_speculative",
                bonus=+0.03,
                details="Justification indicates speculative nature",
            )

        # For AddNode, check source document
        if action.action_type == ActionType.ADD_NODE:
            add_action = action  # type: AddNodeAction

            # Check if source doc exists
            if not context.source_doc_exists:
                return HallucinationResult(
                    classification=HallucinationClass.FABRICATED,
                    action="reject",
                    penalty=-0.50,
                    details=f"Source document does not exist: {add_action.source_doc_id}",
                )

            # Check if source location is valid
            if not context.source_location_valid:
                return HallucinationResult(
                    classification=HallucinationClass.MISATTRIBUTED,
                    action="human_review",
                    penalty=-0.25,
                    details=f"Source location invalid: {add_action.source_location}",
                )

        # For ProposeEdge, check evidence IDs
        if action.action_type == ActionType.PROPOSE_EDGE:
            edge_action = action  # type: ProposeEdgeAction

            if edge_action.evidence_ids:
                evidence_map = getattr(context, 'evidence_id_exists', {}) or {}
                if evidence_map:
                    missing = [eid for eid in edge_action.evidence_ids if evidence_map.get(eid) is False]
                    if missing:
                        return HallucinationResult(
                            classification=HallucinationClass.MISATTRIBUTED,
                            action="human_review",
                            penalty=-0.25,
                            details=f"Evidence IDs not found: {missing[:5]}",
                        )

        # Default: verified
        return HallucinationResult(
            classification=HallucinationClass.VERIFIED,
            action="proceed",
            penalty=0.0,
            details="Source verification passed",
        )

    def _has_speculative_markers(self, text: str) -> bool:
        """Check if text contains speculative language markers."""
        if not text:
            return False

        text_lower = text.lower()
        for pattern in self.SPECULATIVE_MARKERS:
            if re.search(pattern, text_lower):
                return True
        return False


# ==============================================================================
# Node-Specific Validators
# ==============================================================================

class OrphanPreventionValidator(ActionValidator):
    """
    Prevents creation of orphan nodes (nodes with no edges).

    For AddNode actions, ensures at least one proposed edge.
    """

    @property
    def name(self) -> str:
        return "orphan_prevention"

    @property
    def supported_actions(self) -> Set[ActionType]:
        return {ActionType.ADD_NODE}

    def validate(
        self,
        action: BaseGraphAction,
        context: GraphContext,
    ) -> ValidationResult:
        """Check for orphan creation."""
        if action.action_type != ActionType.ADD_NODE:
            return ValidationResult(valid=True, score=1.0)

        add_action = action  # type: AddNodeAction

        if not add_action.proposed_edges:
            return ValidationResult(
                valid=False,
                errors=["AddNode action has no proposed edges - would create orphan"],
                metadata={'orphan_risk': True},
                score=0.0,
            )

        return ValidationResult(
            valid=True,
            metadata={'proposed_edge_count': len(add_action.proposed_edges)},
            score=1.0,
        )


class DuplicateNodeDetector(ActionValidator):
    """
    Detects potential duplicate nodes based on embedding similarity.
    """

    def __init__(self, similarity_threshold: float = 0.85):
        self.similarity_threshold = similarity_threshold

    @property
    def name(self) -> str:
        return "duplicate_detector"

    @property
    def supported_actions(self) -> Set[ActionType]:
        return {ActionType.ADD_NODE}

    def validate(
        self,
        action: BaseGraphAction,
        context: GraphContext,
    ) -> ValidationResult:
        """Check for potential duplicates."""
        sim = getattr(context, 'max_similarity_to_existing', None)

        metadata: Dict[str, Any] = {
            'max_similarity_to_existing': sim,
        }

        if sim is None:
            return ValidationResult(
                valid=True,
                warnings=["Duplicate similarity not available; skipping duplicate check"],
                metadata=metadata,
                score=0.8,
            )

        if sim >= self.similarity_threshold:
            metadata['duplicate_risk'] = True
            # Scale penalty as similarity approaches 1.0
            denom = max(1e-6, (1.0 - self.similarity_threshold))
            scaled = 1.0 - (sim - self.similarity_threshold) / denom
            score = max(0.2, min(0.8, scaled))
            return ValidationResult(
                valid=True,  # Soft gate; promotion gate + reward handle penalties.
                warnings=[f"High similarity to existing node ({sim:.3f}) suggests duplication"],
                metadata=metadata,
                score=score,
            )

        return ValidationResult(valid=True, metadata=metadata, score=1.0)


class CycleDetector(ActionValidator):
    """
    Detects cycles that would violate DAG constraints.

    Some relationships (like SUPPORTS, PRECEDES) should not form cycles.
    """

    ACYCLIC_RELATIONSHIPS = {'SUPPORTS', 'PRECEDES', 'CAUSES', 'DERIVED_FROM'}

    @property
    def name(self) -> str:
        return "cycle_detector"

    @property
    def supported_actions(self) -> Set[ActionType]:
        return {ActionType.PROPOSE_EDGE}

    def validate(
        self,
        action: BaseGraphAction,
        context: GraphContext,
    ) -> ValidationResult:
        """Check for cycle creation."""
        if action.action_type != ActionType.PROPOSE_EDGE:
            return ValidationResult(valid=True, score=1.0)

        edge_action = action  # type: ProposeEdgeAction

        # Only check for acyclic relationship types
        if edge_action.relationship_type not in self.ACYCLIC_RELATIONSHIPS:
            return ValidationResult(valid=True, score=1.0)

        if not getattr(context, 'cycle_checked', False):
            return ValidationResult(
                valid=True,
                warnings=["Cycle check unavailable; skipping"],
                metadata={'cycle_checked': False},
                score=0.8,
            )

        if getattr(context, 'would_create_cycle', False):
            return ValidationResult(
                valid=False,
                errors=[
                    f"Adding {edge_action.relationship_type} would create a cycle: "
                    f"{edge_action.source_node_id} -> {edge_action.target_node_id}"
                ],
                metadata={
                    'cycle_checked': True,
                    'cycle_path': getattr(context, 'cycle_path', None),
                },
                score=0.0,
            )

        return ValidationResult(valid=True, metadata={'cycle_checked': True}, score=1.0)


class MonotonicityValidator(ActionValidator):
    """
    Validates that confidence updates follow monotonicity rules.

    Confidence increases require:
    1. New evidence is added, OR
    2. Critic score improved significantly, OR
    3. Downstream utility demonstrated
    """

    @property
    def name(self) -> str:
        return "monotonicity"

    @property
    def supported_actions(self) -> Set[ActionType]:
        return {ActionType.UPDATE_NODE}

    def validate(
        self,
        action: BaseGraphAction,
        context: GraphContext,
    ) -> ValidationResult:
        """Check monotonicity of confidence updates."""
        if action.action_type != ActionType.UPDATE_NODE:
            return ValidationResult(valid=True, score=1.0)

        update_action = action  # type: UpdateNodeAction

        # Check if this is a confidence increase
        confidence_change = update_action.confidence_change
        if confidence_change is None:
            return ValidationResult(valid=True, score=1.0)

        # Convert to float if string
        if isinstance(confidence_change, str):
            try:
                confidence_change = float(confidence_change)
            except (ValueError, TypeError):
                return ValidationResult(valid=True, score=1.0)

        if confidence_change <= 0:
            # Decreases are always allowed
            return ValidationResult(valid=True, score=1.0)

        # Confidence increase - check justification
        warnings = []

        if not update_action.evidence_ids:
            warnings.append(
                "Confidence increase without new evidence - requires justification"
            )

        return ValidationResult(
            valid=True,  # Don't hard reject, but warn
            warnings=warnings,
            metadata={
                'confidence_increase': update_action.confidence_change,
                'has_evidence': bool(update_action.evidence_ids),
            },
            score=0.8 if warnings else 1.0,
        )


class TypeCompatibilityValidator(ActionValidator):
    """
    Validates type compatibility for merge and retype operations.
    """

    # Types that can be merged
    COMPATIBLE_MERGE_TYPES = {
        frozenset({'Claim', 'Proposition'}),
        frozenset({'Hypothesis', 'Claim'}),
        frozenset({'Evidence', 'DataPoint'}),
    }

    @property
    def name(self) -> str:
        return "type_compatibility"

    @property
    def supported_actions(self) -> Set[ActionType]:
        return {ActionType.MERGE_NODES, ActionType.RETYPE_NODE}

    def validate(
        self,
        action: BaseGraphAction,
        context: GraphContext,
    ) -> ValidationResult:
        """Check type compatibility."""
        warnings: List[str] = []
        metadata: Dict[str, Any] = {}

        if action.action_type == ActionType.MERGE_NODES:
            types_by_id = getattr(context, 'node_types_by_id', {}) or {}
            metadata['node_types_by_id'] = types_by_id

            if getattr(context, 'missing_node_ids', None):
                metadata['missing_node_ids'] = context.missing_node_ids
                warnings.append(f"Missing nodes for merge: {context.missing_node_ids}")

            types = {t for t in types_by_id.values() if t}
            if not types:
                return ValidationResult(
                    valid=True,
                    warnings=["Merge type compatibility unknown (missing node types)"],
                    metadata=metadata,
                    score=0.8,
                )

            if len(types) == 1:
                return ValidationResult(valid=True, metadata=metadata, score=1.0)

            if frozenset(types) in self.COMPATIBLE_MERGE_TYPES:
                return ValidationResult(
                    valid=True,
                    warnings=warnings,
                    metadata={**metadata, 'merge_types_compatible': True},
                    score=0.9,
                )

            warnings.append(f"Potentially incompatible merge types: {sorted(types)}")
            return ValidationResult(
                valid=True,  # Soft gate (always human review for merge).
                warnings=warnings,
                metadata={**metadata, 'merge_types_compatible': False},
                score=0.4,
            )

        if action.action_type == ActionType.RETYPE_NODE:
            current_type = getattr(context, 'node_type', None) or (context.node_labels[0] if context.node_labels else None)
            new_type = getattr(action, 'new_type', None)
            metadata['current_type'] = current_type
            metadata['new_type'] = new_type

            if not current_type:
                return ValidationResult(
                    valid=True,
                    warnings=["Current node type unavailable; cannot validate retype compatibility"],
                    metadata=metadata,
                    score=0.8,
                )

            if current_type == new_type:
                return ValidationResult(
                    valid=True,
                    warnings=["Retype does not change node type"],
                    metadata=metadata,
                    score=0.6,
                )

            return ValidationResult(valid=True, metadata=metadata, score=0.9)

        return ValidationResult(valid=True, score=1.0)


# ==============================================================================
# Structural Operation Validators
# ==============================================================================

class EdgeCoverageValidator(ActionValidator):
    """
    Validates that all edges from a split source node are reassigned.

    For SplitNode actions, ensures no orphan edges after split.
    """

    @property
    def name(self) -> str:
        return "edge_coverage"

    @property
    def supported_actions(self) -> Set[ActionType]:
        return {ActionType.SPLIT_NODE}

    def validate(
        self,
        action: BaseGraphAction,
        context: GraphContext,
    ) -> ValidationResult:
        """Check edge coverage for split actions."""
        if action.action_type != ActionType.SPLIT_NODE:
            return ValidationResult(valid=True, score=1.0)

        split_action = action  # type: SplitNodeAction

        # Get existing edges from context
        existing_edges = context.existing_relations or []
        reassignments = getattr(split_action, 'edge_reassignments', {}) or {}

        if not existing_edges:
            return ValidationResult(
                valid=True,
                warnings=["No existing edges to validate coverage"],
                score=0.9,
            )

        # Check coverage - create edge IDs from existing relations
        edge_ids = set()
        for i, r in enumerate(existing_edges):
            if isinstance(r, dict):
                edge_ids.add(r.get('id') or f"edge_{i}")
            else:
                edge_ids.add(f"edge_{i}")
        reassigned_ids = set(reassignments.keys())

        uncovered = edge_ids - reassigned_ids
        if uncovered:
            return ValidationResult(
                valid=False,
                errors=[f"Edges not reassigned: {list(uncovered)[:5]}{'...' if len(uncovered) > 5 else ''}"],
                metadata={'uncovered_edges': len(uncovered), 'total_edges': len(edge_ids)},
                score=0.0,
            )

        return ValidationResult(
            valid=True,
            metadata={'edges_covered': len(reassigned_ids)},
            score=1.0,
        )


class SemanticDistinctnessValidator(ActionValidator):
    """
    Validates that split nodes are semantically distinct.

    Uses word overlap similarity to ensure splits are meaningful.
    """

    SIMILARITY_THRESHOLD = 0.85  # Above this = too similar

    @property
    def name(self) -> str:
        return "semantic_distinctness"

    @property
    def supported_actions(self) -> Set[ActionType]:
        return {ActionType.SPLIT_NODE}

    def validate(
        self,
        action: BaseGraphAction,
        context: GraphContext,
    ) -> ValidationResult:
        """Check semantic distinctness of split nodes."""
        if action.action_type != ActionType.SPLIT_NODE:
            return ValidationResult(valid=True, score=1.0)

        split_action = action  # type: SplitNodeAction
        split_into = getattr(split_action, 'split_into', []) or []

        if len(split_into) < 2:
            return ValidationResult(
                valid=False,
                errors=["Split must produce at least 2 nodes"],
                score=0.0,
            )

        # Extract content for comparison
        contents = []
        for spec in split_into:
            # Handle case where spec is not a dict
            if not isinstance(spec, dict):
                contents.append('')
                continue
            props = spec.get('properties', {}) or {}
            if not isinstance(props, dict):
                props = {}
            content = props.get('content') or props.get('name') or props.get('statement') or ''
            contents.append(str(content).lower())

        # Check pairwise similarity (word overlap as fallback)
        warnings = []
        max_similarity = 0.0

        for i in range(len(contents)):
            for j in range(i + 1, len(contents)):
                sim = self._word_overlap_similarity(contents[i], contents[j])
                max_similarity = max(max_similarity, sim)

                if sim > self.SIMILARITY_THRESHOLD:
                    warnings.append(
                        f"Split nodes {i} and {j} are too similar ({sim:.2f})"
                    )

        if warnings:
            return ValidationResult(
                valid=True,  # Soft gate
                warnings=warnings,
                metadata={'max_pairwise_similarity': max_similarity},
                score=max(0.3, 1.0 - max_similarity),
            )

        return ValidationResult(
            valid=True,
            metadata={'max_pairwise_similarity': max_similarity},
            score=1.0,
        )

    @staticmethod
    def _word_overlap_similarity(a: str, b: str) -> float:
        """Compute Jaccard similarity of word sets."""
        words_a = set(a.split())
        words_b = set(b.split())
        if not words_a or not words_b:
            return 0.0
        intersection = len(words_a & words_b)
        union = len(words_a | words_b)
        return intersection / union if union > 0 else 0.0


class EdgeConflictResolver(ActionValidator):
    """
    Detect and validate edge conflict resolution during merge.

    When merging nodes, edges may conflict. Validator ensures
    edge_handling strategy is appropriate.
    """

    @property
    def name(self) -> str:
        return "edge_conflict_resolver"

    @property
    def supported_actions(self) -> Set[ActionType]:
        return {ActionType.MERGE_NODES}

    def validate(
        self,
        action: BaseGraphAction,
        context: GraphContext,
    ) -> ValidationResult:
        """Check edge conflict resolution for merge actions."""
        if action.action_type != ActionType.MERGE_NODES:
            return ValidationResult(valid=True, score=1.0)

        merge_action = action  # type: MergeNodesAction
        edge_handling = getattr(merge_action, 'edge_handling', 'union')

        # Validate edge_handling value
        valid_strategies = {'union', 'intersection', 'custom'}
        if edge_handling not in valid_strategies:
            return ValidationResult(
                valid=False,
                errors=[f"Invalid edge_handling: {edge_handling}. Must be one of {valid_strategies}"],
                score=0.0,
            )

        # For custom handling, flag for review
        if edge_handling == 'custom':
            return ValidationResult(
                valid=True,
                warnings=["Custom edge handling requires manual review"],
                metadata={'edge_handling': edge_handling, 'requires_review': True},
                score=0.7,
            )

        return ValidationResult(
            valid=True,
            metadata={'edge_handling': edge_handling},
            score=1.0,
        )


class PropertyMappingValidator(ActionValidator):
    """
    Validates property mapping for retype operations.

    Ensures required properties of new type are covered.
    """

    # Required properties per node type (simplified)
    REQUIRED_PROPERTIES = {
        'Claim': ['content'],
        'Evidence': ['description'],
        'Hypothesis': ['statement'],
        'Theory': ['name', 'description'],
        'Method': ['name', 'description'],
        'Mechanism': ['name'],
        'Anomaly': ['description'],
    }

    @property
    def name(self) -> str:
        return "property_mapping"

    @property
    def supported_actions(self) -> Set[ActionType]:
        return {ActionType.RETYPE_NODE}

    def validate(
        self,
        action: BaseGraphAction,
        context: GraphContext,
    ) -> ValidationResult:
        """Check property mapping for retype actions."""
        if action.action_type != ActionType.RETYPE_NODE:
            return ValidationResult(valid=True, score=1.0)

        retype_action = action  # type: ReTypeNodeAction
        new_type = getattr(retype_action, 'new_type', '')
        mapping = getattr(retype_action, 'property_mapping', {}) or {}
        current_props = context.node_properties or {}

        required = self.REQUIRED_PROPERTIES.get(new_type, [])

        # Check if required properties will be satisfied
        missing = []
        for req_prop in required:
            # Check if mapping provides it or current props have it
            if req_prop not in mapping.values() and req_prop not in current_props:
                missing.append(req_prop)

        if missing:
            return ValidationResult(
                valid=False,
                errors=[f"Missing required properties for {new_type}: {missing}"],
                metadata={'missing_properties': missing},
                score=0.0,
            )

        return ValidationResult(valid=True, score=1.0)


class DependencyChecker(ActionValidator):
    """
    Checks downstream dependencies before deprecation.

    Warns if node has many dependents without replacement.
    """

    HIGH_DEPENDENCY_THRESHOLD = 10

    @property
    def name(self) -> str:
        return "dependency_checker"

    @property
    def supported_actions(self) -> Set[ActionType]:
        return {ActionType.DEPRECATE_NODE}

    def validate(
        self,
        action: BaseGraphAction,
        context: GraphContext,
    ) -> ValidationResult:
        """Check dependencies for deprecate actions."""
        if action.action_type != ActionType.DEPRECATE_NODE:
            return ValidationResult(valid=True, score=1.0)

        deprecate_action = action  # type: DeprecateNodeAction
        deps = context.downstream_dependencies or 0
        has_replacement = bool(getattr(deprecate_action, 'replacement_id', None))

        warnings = []
        score = 1.0

        if deps > self.HIGH_DEPENDENCY_THRESHOLD:
            if not has_replacement:
                warnings.append(
                    f"Node has {deps} dependencies but no replacement specified"
                )
                score = 0.4
            else:
                warnings.append(
                    f"Node has {deps} dependencies - verify replacement is adequate"
                )
                score = 0.7
        elif deps > 0 and not has_replacement:
            warnings.append(f"Node has {deps} dependencies without replacement")
            score = 0.6

        return ValidationResult(
            valid=True,  # Soft gate
            warnings=warnings,
            metadata={'downstream_dependencies': deps, 'has_replacement': has_replacement},
            score=score,
        )


class ReplacementValidator(ActionValidator):
    """
    Validates replacement node for deprecation.

    Ensures replacement is specified when appropriate.
    """

    @property
    def name(self) -> str:
        return "replacement_validator"

    @property
    def supported_actions(self) -> Set[ActionType]:
        return {ActionType.DEPRECATE_NODE}

    def validate(
        self,
        action: BaseGraphAction,
        context: GraphContext,
    ) -> ValidationResult:
        """Check replacement node for deprecate actions."""
        if action.action_type != ActionType.DEPRECATE_NODE:
            return ValidationResult(valid=True, score=1.0)

        deprecate_action = action  # type: DeprecateNodeAction
        replacement_id = getattr(deprecate_action, 'replacement_id', None)

        if not replacement_id:
            # No replacement is allowed but not ideal
            return ValidationResult(
                valid=True,
                warnings=["No replacement node specified"],
                score=0.7,
            )

        # Would check if replacement exists via context
        # For now, return valid and let Neo4j validation catch it
        return ValidationResult(
            valid=True,
            metadata={'replacement_id': replacement_id},
            score=1.0,
        )


# ==============================================================================
# Action Validator Registry
# ==============================================================================

class ActionValidatorRegistry:
    """
    Registry and pipeline for action validators.

    Routes validation based on action type and aggregates results.
    """

    def __init__(
        self,
        neo4j_driver=None,
        frozen_model_client=None,
        min_semantic_similarity: float = 0.3,
        hallucination_threshold: float = 0.5,
    ):
        """Initialize registry with all validators.

        Args:
            neo4j_driver: Neo4j driver for graph queries
            frozen_model_client: Client for frozen ensemble model
            min_semantic_similarity: Threshold for semantic plausibility
            hallucination_threshold: Threshold for hallucination detection
        """
        self.driver = neo4j_driver

        # Initialize all validators
        self.validators: List[ActionValidator] = [
            SchemaComplianceValidator(),
            SemanticPlausibilityValidator(min_similarity=min_semantic_similarity),
            GradedHallucinationDetector(),
            OrphanPreventionValidator(),
            DuplicateNodeDetector(),
            CycleDetector(),
            MonotonicityValidator(),
            TypeCompatibilityValidator(),
            # Structural operation validators
            EdgeCoverageValidator(),
            SemanticDistinctnessValidator(),
            EdgeConflictResolver(),
            PropertyMappingValidator(),
            DependencyChecker(),
            ReplacementValidator(),
        ]

        # Validator lookup by name
        self._by_name = {v.name: v for v in self.validators}

    def get_validators_for_action(
        self,
        action_type: ActionType,
    ) -> List[ActionValidator]:
        """Get validators applicable to an action type."""
        return [v for v in self.validators if v.supports(action_type)]

    async def validate(
        self,
        action: BaseGraphAction,
        context: Optional[GraphContext] = None,
    ) -> ValidationResult:
        """Run full validation pipeline on an action.

        Args:
            action: The graph action to validate
            context: Pre-fetched graph context (will fetch if None)

        Returns:
            Combined ValidationResult from all applicable validators
        """
        # Fetch context if not provided
        if context is None:
            context = await self._fetch_context(action)

        # Get applicable validators
        validators = self.get_validators_for_action(action.action_type)

        # Run validators
        all_errors: List[str] = []
        all_warnings: List[str] = []
        all_metadata: Dict[str, Any] = {'validators_run': []}
        min_score = 1.0

        for validator in validators:
            try:
                result = validator.validate(action, context)

                all_errors.extend(result.errors)
                all_warnings.extend(result.warnings)
                all_metadata.update(result.metadata or {})
                all_metadata['validators_run'].append(validator.name)
                min_score = min(min_score, result.score)

                # Short-circuit on hard gate failures
                if not result.valid and validator.name == "schema_compliance":
                    logger.debug(f"Schema compliance failed, short-circuiting validation")
                    break

            except Exception as e:
                logger.error(f"Validator {validator.name} failed: {e}")
                all_warnings.append(f"Validator error ({validator.name}): {str(e)}")

        return ValidationResult(
            valid=len(all_errors) == 0,
            errors=all_errors,
            warnings=all_warnings,
            metadata=all_metadata,
            score=min_score,
        )

    async def _fetch_context(self, action: BaseGraphAction) -> GraphContext:
        """Fetch graph context for an action."""
        context = GraphContext()

        if not self.driver:
            return context

        # Route based on action type
        if action.action_type == ActionType.PROPOSE_EDGE:
            context = await self._fetch_edge_context(action)
        elif action.action_type in {ActionType.UPDATE_NODE, ActionType.RETYPE_NODE,
                                     ActionType.DEPRECATE_NODE, ActionType.SPLIT_NODE}:
            context = await self._fetch_node_context(action)
        elif action.action_type == ActionType.ADD_NODE:
            context = await self._fetch_add_node_context(action)
        elif action.action_type == ActionType.MERGE_NODES:
            context = await self._fetch_merge_context(action)

        return context

    async def _fetch_edge_context(self, action: ProposeEdgeAction) -> GraphContext:
        """Fetch context for edge action."""
        context = GraphContext()

        query = """
        OPTIONAL MATCH (source {id: $source_id})
        WITH source,
             source IS NOT NULL AS source_exists,
             CASE WHEN source IS NOT NULL THEN labels(source)[0] ELSE null END AS source_type,
             CASE WHEN source IS NOT NULL THEN
                 COALESCE(source.content, source.description, source.name, source.statement)
             ELSE null END AS source_content,
             source.embedding AS source_embedding

        OPTIONAL MATCH (target {id: $target_id})
        WITH source, source_exists, source_type, source_content, source_embedding,
             target,
             target IS NOT NULL AS target_exists,
             CASE WHEN target IS NOT NULL THEN labels(target)[0] ELSE null END AS target_type,
             CASE WHEN target IS NOT NULL THEN
                 COALESCE(target.content, target.description, target.name, target.statement)
             ELSE null END AS target_content,
             target.embedding AS target_embedding

        OPTIONAL MATCH (source)-[existing_edge]->(target)
        WHERE source IS NOT NULL AND target IS NOT NULL

        OPTIONAL MATCH (source)-[any_rel]-(target)
        WHERE source IS NOT NULL AND target IS NOT NULL

        RETURN
            source_exists,
            source_type,
            source_content,
            source_embedding,
            target_exists,
            target_type,
            target_content,
            target_embedding,
            existing_edge IS NOT NULL AS edge_exists,
            collect(DISTINCT {type: type(any_rel)}) AS existing_relations
        """

        try:
            with self.driver.session() as session:
                result = session.run(
                    query,
                    source_id=action.source_node_id,
                    target_id=action.target_node_id,
                )
                record = result.single()

                if record:
                    context.source_exists = record['source_exists']
                    context.target_exists = record['target_exists']
                    context.source_type = record['source_type']
                    context.target_type = record['target_type']
                    context.source_content = record['source_content']
                    context.target_content = record['target_content']
                    context.source_embedding = record['source_embedding']
                    context.target_embedding = record['target_embedding']
                    context.edge_exists = record['edge_exists']
                    context.existing_relations = record['existing_relations'] or []

        except Exception as e:
            logger.error(f"Failed to fetch edge context: {e}")

        return context

    async def _fetch_node_context(self, action: BaseGraphAction) -> GraphContext:
        """Fetch context for single-node actions."""
        context = GraphContext()

        # Get node_id from action
        node_id = getattr(action, 'node_id', None) or getattr(action, 'source_node_id', None)
        if not node_id:
            return context

        query = """
        OPTIONAL MATCH (n {id: $node_id})
        WITH n,
             n IS NOT NULL AS node_exists,
             CASE WHEN n IS NOT NULL THEN labels(n)[0] ELSE null END AS node_type,
             CASE WHEN n IS NOT NULL THEN properties(n) ELSE {} END AS node_properties,
             n.embedding AS node_embedding

        OPTIONAL MATCH (n)-[r]-()
        WHERE n IS NOT NULL

        OPTIONAL MATCH (n)<-[dep]-()
        WHERE n IS NOT NULL

        RETURN
            node_exists,
            node_type,
            node_properties,
            node_embedding,
            count(DISTINCT r) AS node_degree,
            count(DISTINCT dep) AS downstream_dependencies
        """

        try:
            with self.driver.session() as session:
                result = session.run(query, node_id=node_id)
                record = result.single()

                if record:
                    context.node_exists = record['node_exists']
                    context.node_type = record['node_type']
                    context.node_properties = record['node_properties'] or {}
                    context.node_embedding = record['node_embedding']
                    context.node_degree = record['node_degree'] or 0
                    context.downstream_dependencies = record['downstream_dependencies'] or 0

        except Exception as e:
            logger.error(f"Failed to fetch node context: {e}")

        return context

    async def _fetch_add_node_context(self, action: AddNodeAction) -> GraphContext:
        """Fetch context for add node action."""
        context = GraphContext()

        # Check if source document exists
        if action.source_doc_id and self.driver:
            query = """
            OPTIONAL MATCH (d {id: $doc_id})
            RETURN d IS NOT NULL AS doc_exists
            """
            try:
                with self.driver.session() as session:
                    result = session.run(query, doc_id=action.source_doc_id)
                    record = result.single()
                    if record:
                        context.source_doc_exists = record['doc_exists']
            except Exception as e:
                logger.debug(f"Failed to check source doc: {e}")

        # Location validation is schema-dependent. Use a conservative heuristic:
        # require a non-empty, non-"unknown" location if the document exists.
        loc = (action.source_location or "").strip()
        context.source_location_valid = bool(context.source_doc_exists and loc and loc.lower() != "unknown")

        return context

    async def _fetch_merge_context(self, action: MergeNodesAction) -> GraphContext:
        """Fetch context for merge action."""
        context = GraphContext()

        node_ids = list(action.node_ids or [])
        if not node_ids or not self.driver:
            return context

        query = """
        UNWIND $node_ids AS node_id
        OPTIONAL MATCH (n {id: node_id})
        RETURN node_id AS id,
               n IS NOT NULL AS exists,
               CASE WHEN n IS NOT NULL THEN labels(n)[0] ELSE null END AS node_type
        """

        try:
            with self.driver.session() as session:
                records = list(session.run(query, node_ids=node_ids))
            for rec in records:
                if rec.get('exists'):
                    context.node_types_by_id[rec['id']] = rec.get('node_type')
                else:
                    context.missing_node_ids.append(rec['id'])
        except Exception as e:
            logger.error(f"Failed to fetch merge context: {e}")

        return context
