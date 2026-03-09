"""
Phase 7: Graph Self-Improvement via RL - Action Schema

This module defines the 7 action types for graph modifications:
1. ProposeEdgeAction - Propose a new relationship between existing nodes
2. AddNodeAction - Propose a new node to add to the graph
3. UpdateNodeAction - Propose property updates to an existing node
4. SplitNodeAction - Propose splitting one node into multiple nodes
5. MergeNodesAction - Propose merging multiple nodes into one
6. ReTypeNodeAction - Propose changing a node's type
7. DeprecateNodeAction - Propose marking a node as deprecated

Key innovations:
- evidence_status enum for graded hallucination detection
- All actions include provenance and justification requirements
- Each action type has specific validators defined
"""

import json
import hashlib
from dataclasses import dataclass, field, asdict
from typing import Dict, Any, List, Optional, Union
from enum import Enum
from datetime import datetime, timezone


# =============================================================================
# Enums
# =============================================================================

class ActionType(str, Enum):
    """The 7 supported graph action types."""
    PROPOSE_EDGE = "propose_edge"
    ADD_NODE = "add_node"
    UPDATE_NODE = "update_node"
    SPLIT_NODE = "split_node"
    MERGE_NODES = "merge_nodes"
    RETYPE_NODE = "retype_node"
    DEPRECATE_NODE = "deprecate_node"


class EvidenceStatus(str, Enum):
    """
    Evidence status for graded hallucination detection.

    KEY INNOVATION: Three-class hallucination instead of binary.
    - verified: Source exists and location is valid
    - partial: Source exists but location uncertain
    - speculative: Explicitly labeled as speculative (rewarded for honesty)
    """
    VERIFIED = "verified"
    PARTIAL = "partial"
    SPECULATIVE = "speculative"


class ProposalStatus(str, Enum):
    """Status of a graph modification proposal."""
    PENDING = "pending"           # In speculative layer
    VALIDATED = "validated"       # Passed gating, ready for probationary
    UNDER_REVIEW = "under_review" # In human review queue
    PROBATIONARY = "probationary" # In probationary layer
    APPROVED = "approved"         # Human approved (for nodes)
    PROMOTED = "promoted"         # Moved to main graph
    REJECTED = "rejected"         # Failed validation or human rejected
    ROLLED_BACK = "rolled_back"   # Was promoted but rolled back


class EdgeHandling(str, Enum):
    """How to handle edges when merging nodes."""
    UNION = "union"               # Keep all edges from both nodes
    INTERSECTION = "intersection" # Keep only common edges
    CUSTOM = "custom"             # Custom edge_reassignments provided


# =============================================================================
# Relationship Type Constraints (from Phase 3, extended)
# =============================================================================

# Valid relationship types (from graph_schema_json.py - 35 total)
VALID_RELATIONSHIP_TYPES = [
    # Evidential
    "SUPPORTS", "REFUTES", "JUSTIFIES",
    # Structural
    "HAS_PREMISE", "HAS_CONCLUSION", "HAS_WARRANT", "HAS_CHAIN_STEP", "PART_OF",
    # Logical/Inferential
    "REBUTS", "ASSUMES", "CONTRADICTS", "ANOMALOUS_TO",
    # Methodological
    "USES_METHOD", "TESTS", "PRODUCES", "ADDRESSES",
    # Meta-Relationships
    "EXTENDS", "SUPERSEDES", "ANALOGOUS_TO", "INSTANTIATES", "TRANSFERS_TO",
    "PROPOSED_BY", "AUTHORED_BY", "CITED_BY", "EXTRACTED_FROM",
    "DEFINES", "EVALUATES", "OUTPERFORMS", "FAILS_ON",
    "PROPAGATES_UNCERTAINTY_TO", "SENSITIVE_TO", "ROBUST_ACROSS",
    "BELIEVED_BY", "CONSENSUS_IN", "HAS_COMPONENT",
]

# Valid node types (from graph_schema_json.py - 28 total)
VALID_NODE_TYPES = [
    # Core Epistemic
    "Claim", "Evidence", "Warrant", "Argument", "Hypothesis", "Theory", "Paradigm",
    # Specialized Analytical
    "Anomaly", "Method", "Experiment", "Question", "Assumption", "Definition",
    "Concept", "Analogy", "Pattern", "Mechanism", "Model", "ModelEvaluation",
    # Higher-Order & Meta
    "Agent", "Document", "OpenQuestion", "NegativeResult", "Contradiction",
    "Rebuttal", "ReasoningStrategy", "InferenceChain", "SensitivityNode",
]

# Extended edge type constraints (source_type, target_type) pairs
EDGE_TYPE_CONSTRAINTS: Dict[str, List[tuple]] = {
    'SUPPORTS': [
        # Canonical evidential directions (P3)
        ('Evidence', 'Claim'),
        ('Claim', 'Claim'),
        ('Evidence', 'Theory'),
        ('Claim', 'Theory'),
        # Extended node types observed in the KG / Phase 7 extraction
        ('Evidence', 'Hypothesis'),
        ('Claim', 'Hypothesis'),
        ('Evidence', 'Mechanism'),
        ('Evidence', 'Anomaly'),
        ('Evidence', 'Method'),
        ('Evidence', 'Evidence'),
        ('Claim', 'Mechanism'),
        ('Claim', 'Method'),
        ('Claim', 'Anomaly'),
        ('Claim', 'Evidence'),
        ('Mechanism', 'Claim'),
        ('Mechanism', 'Hypothesis'),
        ('Method', 'Claim'),
        ('Theory', 'Claim'),
        ('Theory', 'Hypothesis'),
        ('Hypothesis', 'Theory'),
        ('Anomaly', 'Claim'),
        ('Hypothesis', 'Claim'),
    ],
    'REFUTES': [
        ('Evidence', 'Claim'),
        ('Claim', 'Claim'),
        ('Evidence', 'Theory'),
        ('Evidence', 'Hypothesis'),
        ('NegativeResult', 'Hypothesis'),
        # Extended node types observed in the KG / Phase 7 extraction
        ('Evidence', 'Method'),
        ('Claim', 'Theory'),
        ('Claim', 'Hypothesis'),
        ('Claim', 'Mechanism'),
        ('Claim', 'Method'),
        ('Anomaly', 'Claim'),
        ('Anomaly', 'Hypothesis'),
        ('Anomaly', 'Theory'),
        ('Theory', 'Claim'),
    ],
    'CONTRADICTS': [
        ('Claim', 'Claim'),
        ('Theory', 'Theory'),
        # Extended node types observed in the KG / Phase 7 extraction
        ('Claim', 'Theory'),
        ('Claim', 'Hypothesis'),
        ('Hypothesis', 'Theory'),
        ('Claim', 'Method'),
        ('Claim', 'Evidence'),
        ('Anomaly', 'Claim'),
        ('Evidence', 'Claim'),
        ('Hypothesis', 'Evidence'),
        ('Hypothesis', 'Hypothesis'),
        ('Evidence', 'Evidence'),
        ('Method', 'Method'),
        ('Theory', 'Claim'),
    ],
    'ANOMALOUS_TO': [
        ('Anomaly', 'Claim'),
        ('Anomaly', 'Theory'),
        # Extended node types observed in the KG / Phase 7 extraction
        ('Anomaly', 'Hypothesis'),
        ('Anomaly', 'Method'),
        ('Evidence', 'Claim'),
        ('Claim', 'Theory'),
    ],
    'HAS_COMPONENT': [('Mechanism', 'Concept'), ('Mechanism', 'Entity')],
    'TESTS': [
        ('Experiment', 'Hypothesis'),
        ('Method', 'Hypothesis'),
        # Extended node types observed in the KG / Phase 7 extraction
        ('Evidence', 'Hypothesis'),
        ('Evidence', 'Claim'),
        ('Method', 'Claim'),
        ('Claim', 'Hypothesis'),
        ('Hypothesis', 'Evidence'),
        ('Evidence', 'Theory'),
    ],
    'USES_METHOD': [
        ('Experiment', 'Method'),
        # Extended node types observed in the KG / Phase 7 extraction
        ('Claim', 'Method'),
        ('Evidence', 'Method'),
        ('Hypothesis', 'Method'),
        ('Theory', 'Method'),
        ('Method', 'Method'),
        ('Method', 'Theory'),
        ('Method', 'Mechanism'),
        ('Mechanism', 'Method'),
    ],
    'ADDRESSES': [
        ('Hypothesis', 'OpenQuestion'),
        ('Experiment', 'OpenQuestion'),
        # Extended node types observed in the KG / Phase 7 extraction
        ('Hypothesis', 'Anomaly'),
        ('Claim', 'Anomaly'),
        ('Theory', 'Anomaly'),
        ('Theory', 'Claim'),
        ('Method', 'Claim'),
        ('Theory', 'Hypothesis'),
        ('Claim', 'Claim'),
    ],
    'EXTENDS': [('Theory', 'Theory'), ('Hypothesis', 'Hypothesis')],
    'SUPERSEDES': [('Theory', 'Theory'), ('Method', 'Method')],
}


# =============================================================================
# Base Action Class
# =============================================================================

@dataclass
class BaseGraphAction:
    """Base class for all graph actions with common fields."""
    action_type: str
    justification: str
    confidence: float = 0.5
    evidence_status: str = EvidenceStatus.VERIFIED.value
    evidence_ids: List[str] = field(default_factory=list)

    # Metadata (set during processing)
    entry_id: Optional[str] = None
    created_at: Optional[str] = None
    status: ProposalStatus = ProposalStatus.PENDING  # Renamed from proposal_status
    validator_scores: Dict[str, float] = field(default_factory=dict)

    # Scoring fields (populated by gating pipeline)
    validation_score: float = 0.0
    semantic_score: float = 0.0
    novelty_score: float = 0.0
    critic_score: float = 0.0

    # Training metadata (populated during RL)
    proposed_by_model: str = ""
    proposed_at_epoch: int = 0

    def __post_init__(self):
        """Validate and normalize common fields."""
        self.confidence = max(0.0, min(1.0, self.confidence))
        if not self.created_at:
            self.created_at = datetime.now(timezone.utc).isoformat()

    def compute_hash(self) -> str:
        """Compute SHA256 hash for deduplication. Override in subclasses."""
        raise NotImplementedError

    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary for serialization."""
        return asdict(self)

    def get_inverse_action(self) -> Optional['BaseGraphAction']:
        """Return the inverse action for rollback. Override in subclasses."""
        raise NotImplementedError


# =============================================================================
# Action Type 1: ProposeEdgeAction
# =============================================================================

@dataclass
class ProposeEdgeAction(BaseGraphAction):
    """
    Propose a new relationship between two existing nodes.

    Validators: SchemaCompliance, NodeExistence, RelationshipSemantic,
                DuplicateEdge, Cycle
    """
    action_type: str = ActionType.PROPOSE_EDGE.value
    source_node_id: str = ""
    target_node_id: str = ""
    relationship_type: str = ""
    relationship_properties: Dict[str, Any] = field(default_factory=dict)
    justification: str = ""

    def __post_init__(self):
        super().__post_init__()
        if self.relationship_type:
            self.relationship_type = self.relationship_type.upper()

    def is_valid_relationship_type(self) -> bool:
        return self.relationship_type in VALID_RELATIONSHIP_TYPES

    def get_allowed_type_pairs(self) -> List[tuple]:
        return EDGE_TYPE_CONSTRAINTS.get(self.relationship_type, [])

    def compute_hash(self) -> str:
        content = f"edge|{self.source_node_id}|{self.target_node_id}|{self.relationship_type}"
        return hashlib.sha256(content.encode()).hexdigest()[:16]

    def to_cypher_create(self) -> str:
        props = self.relationship_properties.copy()
        props['created_by'] = 'model_phase7'
        props['confidence'] = self.confidence
        props['entry_id'] = self.entry_id
        props_str = ", ".join(f"{k}: ${k}" for k in props.keys())
        return f"""
        MATCH (source {{id: $source_id}})
        MATCH (target {{id: $target_id}})
        CREATE (source)-[r:{self.relationship_type} {{{props_str}}}]->(target)
        RETURN r
        """

    def get_inverse_action(self) -> 'DeleteEdgeAction':
        return DeleteEdgeAction(
            source_node_id=self.source_node_id,
            target_node_id=self.target_node_id,
            relationship_type=self.relationship_type,
            justification=f"Rollback of entry {self.entry_id}"
        )


# =============================================================================
# Action Type 2: AddNodeAction
# =============================================================================

@dataclass
class AddNodeAction(BaseGraphAction):
    """
    Propose a new node to add to the graph.

    Validators: SchemaCompliance, Provenance, DuplicateNode, OrphanPrevention

    IMPORTANT: Always requires human review before promotion to main graph.
    """
    action_type: str = ActionType.ADD_NODE.value
    node_type: str = ""
    properties: Dict[str, Any] = field(default_factory=dict)
    source_doc_id: str = ""
    source_location: str = ""
    extraction_confidence: float = 0.5
    proposed_edges: List[Dict[str, Any]] = field(default_factory=list)
    justification: str = ""

    # Created node ID (set after creation)
    created_node_id: Optional[str] = None

    def __post_init__(self):
        super().__post_init__()
        self.extraction_confidence = max(0.0, min(1.0, self.extraction_confidence))

    def is_valid_node_type(self) -> bool:
        return self.node_type in VALID_NODE_TYPES

    def compute_hash(self) -> str:
        # Hash based on type + key properties
        key_content = json.dumps(self.properties, sort_keys=True)
        content = f"node|{self.node_type}|{key_content[:200]}"
        return hashlib.sha256(content.encode()).hexdigest()[:16]

    def get_inverse_action(self) -> 'DeprecateNodeAction':
        return DeprecateNodeAction(
            node_id=self.created_node_id or "",
            justification=f"Rollback of entry {self.entry_id}",
            replacement_id=None
        )


# =============================================================================
# Action Type 3: UpdateNodeAction
# =============================================================================

@dataclass
class UpdateNodeAction(BaseGraphAction):
    """
    Propose property updates to an existing node.

    Validators: NodeExistence, PropertySchema, Monotonicity

    Note: Confidence changes trigger human review (via MonotonicityValidator).
    """
    action_type: str = ActionType.UPDATE_NODE.value
    node_id: str = ""
    property_updates: Dict[str, Any] = field(default_factory=dict)
    justification: str = ""

    # Previous values for rollback
    previous_values: Dict[str, Any] = field(default_factory=dict)

    # Confidence change tracking (for MonotonicityValidator)
    confidence_change: Optional[float] = None

    def compute_hash(self) -> str:
        updates_str = json.dumps(self.property_updates, sort_keys=True)
        content = f"update|{self.node_id}|{updates_str[:200]}"
        return hashlib.sha256(content.encode()).hexdigest()[:16]

    def get_inverse_action(self) -> 'UpdateNodeAction':
        return UpdateNodeAction(
            node_id=self.node_id,
            property_updates=self.previous_values,
            justification=f"Rollback of entry {self.entry_id}",
            evidence_ids=[]
        )


# =============================================================================
# Action Type 4: SplitNodeAction
# =============================================================================

@dataclass
class SplitNodeAction(BaseGraphAction):
    """
    Propose splitting one node into multiple nodes.

    Validators: NodeExistence, EdgeCoverage, SemanticDistinctness

    IMPORTANT: Always requires human review.
    """
    action_type: str = ActionType.SPLIT_NODE.value
    source_node_id: str = ""
    split_into: List[Dict[str, Any]] = field(default_factory=list)
    edge_reassignments: Dict[str, str] = field(default_factory=dict)
    justification: str = ""

    # Created node IDs (set after split)
    created_node_ids: List[str] = field(default_factory=list)

    def compute_hash(self) -> str:
        split_str = json.dumps(self.split_into, sort_keys=True)
        content = f"split|{self.source_node_id}|{split_str[:200]}"
        return hashlib.sha256(content.encode()).hexdigest()[:16]

    def validate_edge_coverage(self) -> bool:
        """Check if all original edges are reassigned."""
        # This is validated at runtime against actual graph
        return True

    def get_inverse_action(self) -> 'MergeNodesAction':
        return MergeNodesAction(
            node_ids=self.created_node_ids,
            merged_properties={},  # Would need original properties
            edge_handling=EdgeHandling.UNION.value,
            justification=f"Rollback of split {self.entry_id}"
        )


# =============================================================================
# Action Type 5: MergeNodesAction
# =============================================================================

@dataclass
class MergeNodesAction(BaseGraphAction):
    """
    Propose merging multiple nodes into one.

    Validators: NodeExistence, TypeCompatibility, EdgeConflictResolver

    IMPORTANT: Always requires human review.
    """
    action_type: str = ActionType.MERGE_NODES.value
    node_ids: List[str] = field(default_factory=list)
    merged_properties: Dict[str, Any] = field(default_factory=dict)
    edge_handling: str = EdgeHandling.UNION.value
    justification: str = ""

    # Created merged node ID
    created_node_id: Optional[str] = None
    # Original node data for rollback
    original_nodes: List[Dict[str, Any]] = field(default_factory=list)

    def compute_hash(self) -> str:
        ids_sorted = sorted(self.node_ids)
        content = f"merge|{'|'.join(ids_sorted)}"
        return hashlib.sha256(content.encode()).hexdigest()[:16]

    def get_inverse_action(self) -> 'SplitNodeAction':
        return SplitNodeAction(
            source_node_id=self.created_node_id or "",
            split_into=self.original_nodes,
            edge_reassignments={},  # Would need original reassignments
            justification=f"Rollback of merge {self.entry_id}"
        )


# =============================================================================
# Action Type 6: ReTypeNodeAction
# =============================================================================

@dataclass
class ReTypeNodeAction(BaseGraphAction):
    """
    Propose changing a node's type.

    Validators: NodeExistence, TypeCompatibility, PropertyMapping

    IMPORTANT: Always requires human review.
    """
    action_type: str = ActionType.RETYPE_NODE.value
    node_id: str = ""
    new_type: str = ""
    property_mapping: Dict[str, str] = field(default_factory=dict)
    justification: str = ""

    # Original type for rollback
    original_type: Optional[str] = None

    def __post_init__(self):
        super().__post_init__()

    def is_valid_new_type(self) -> bool:
        return self.new_type in VALID_NODE_TYPES

    def compute_hash(self) -> str:
        content = f"retype|{self.node_id}|{self.new_type}"
        return hashlib.sha256(content.encode()).hexdigest()[:16]

    def get_inverse_action(self) -> 'ReTypeNodeAction':
        # Invert the property mapping
        inverse_mapping = {v: k for k, v in self.property_mapping.items()}
        return ReTypeNodeAction(
            node_id=self.node_id,
            new_type=self.original_type or "",
            property_mapping=inverse_mapping,
            justification=f"Rollback of retype {self.entry_id}"
        )


# =============================================================================
# Action Type 7: DeprecateNodeAction
# =============================================================================

@dataclass
class DeprecateNodeAction(BaseGraphAction):
    """
    Propose marking a node as deprecated (soft delete).

    Validators: NodeExistence, DependencyChecker, ReplacementValidator

    IMPORTANT: Always requires human review.
    """
    action_type: str = ActionType.DEPRECATE_NODE.value
    node_id: str = ""
    replacement_id: Optional[str] = None
    justification: str = ""

    # Original state for rollback
    original_deprecated: bool = False

    def compute_hash(self) -> str:
        content = f"deprecate|{self.node_id}|{self.replacement_id or 'none'}"
        return hashlib.sha256(content.encode()).hexdigest()[:16]

    def get_inverse_action(self) -> 'UndeprecateNodeAction':
        return UndeprecateNodeAction(
            node_id=self.node_id,
            justification=f"Rollback of deprecation {self.entry_id}"
        )


# =============================================================================
# Helper Actions (for rollback)
# =============================================================================

@dataclass
class DeleteEdgeAction(BaseGraphAction):
    """Delete an edge (used for rollback of ProposeEdgeAction)."""
    action_type: str = "delete_edge"
    source_node_id: str = ""
    target_node_id: str = ""
    relationship_type: str = ""
    justification: str = ""

    def compute_hash(self) -> str:
        content = f"delete_edge|{self.source_node_id}|{self.target_node_id}|{self.relationship_type}"
        return hashlib.sha256(content.encode()).hexdigest()[:16]


@dataclass
class UndeprecateNodeAction(BaseGraphAction):
    """Undeprecate a node (used for rollback of DeprecateNodeAction)."""
    action_type: str = "undeprecate_node"
    node_id: str = ""
    justification: str = ""

    def compute_hash(self) -> str:
        content = f"undeprecate|{self.node_id}"
        return hashlib.sha256(content.encode()).hexdigest()[:16]


# =============================================================================
# Union Type for All Actions
# =============================================================================

GraphAction = Union[
    ProposeEdgeAction,
    AddNodeAction,
    UpdateNodeAction,
    SplitNodeAction,
    MergeNodesAction,
    ReTypeNodeAction,
    DeprecateNodeAction,
    DeleteEdgeAction,
    UndeprecateNodeAction,
]


# =============================================================================
# Action Factory
# =============================================================================

def create_action_from_dict(action_dict: Dict[str, Any]) -> Optional[GraphAction]:
    """
    Create an action instance from a dictionary.

    Args:
        action_dict: Dictionary with action_type and corresponding fields

    Returns:
        GraphAction instance or None if invalid
    """
    action_type = action_dict.get('action_type', '')

    try:
        if action_type == ActionType.PROPOSE_EDGE.value:
            return ProposeEdgeAction(
                source_node_id=action_dict.get('source_node_id', ''),
                target_node_id=action_dict.get('target_node_id', ''),
                relationship_type=action_dict.get('relationship_type', ''),
                relationship_properties=action_dict.get('relationship_properties', {}),
                justification=action_dict.get('justification', ''),
                confidence=float(action_dict.get('confidence', 0.5)),
                evidence_ids=action_dict.get('evidence_ids', []),
                evidence_status=action_dict.get('evidence_status', EvidenceStatus.VERIFIED.value),
            )

        elif action_type == ActionType.ADD_NODE.value:
            return AddNodeAction(
                node_type=action_dict.get('node_type', ''),
                properties=action_dict.get('properties', {}),
                source_doc_id=action_dict.get('source_doc_id', ''),
                source_location=action_dict.get('source_location', ''),
                extraction_confidence=float(action_dict.get('extraction_confidence', 0.5)),
                proposed_edges=action_dict.get('proposed_edges', []),
                justification=action_dict.get('justification', ''),
                confidence=float(action_dict.get('confidence', 0.5)),
                evidence_ids=action_dict.get('evidence_ids', []),
                evidence_status=action_dict.get('evidence_status', EvidenceStatus.VERIFIED.value),
            )

        elif action_type == ActionType.UPDATE_NODE.value:
            return UpdateNodeAction(
                node_id=action_dict.get('node_id', ''),
                property_updates=action_dict.get('property_updates', {}),
                justification=action_dict.get('justification', ''),
                confidence=float(action_dict.get('confidence', 0.5)),
                evidence_ids=action_dict.get('evidence_ids', []),
                confidence_change=action_dict.get('confidence_change'),
            )

        elif action_type == ActionType.SPLIT_NODE.value:
            return SplitNodeAction(
                source_node_id=action_dict.get('source_node_id', ''),
                split_into=action_dict.get('split_into', []),
                edge_reassignments=action_dict.get('edge_reassignments', {}),
                justification=action_dict.get('justification', ''),
                confidence=float(action_dict.get('confidence', 0.5)),
            )

        elif action_type == ActionType.MERGE_NODES.value:
            return MergeNodesAction(
                node_ids=action_dict.get('node_ids', []),
                merged_properties=action_dict.get('merged_properties', {}),
                edge_handling=action_dict.get('edge_handling', EdgeHandling.UNION.value),
                justification=action_dict.get('justification', ''),
                confidence=float(action_dict.get('confidence', 0.5)),
            )

        elif action_type == ActionType.RETYPE_NODE.value:
            return ReTypeNodeAction(
                node_id=action_dict.get('node_id', ''),
                new_type=action_dict.get('new_type', ''),
                property_mapping=action_dict.get('property_mapping', {}),
                justification=action_dict.get('justification', ''),
                confidence=float(action_dict.get('confidence', 0.5)),
            )

        elif action_type == ActionType.DEPRECATE_NODE.value:
            return DeprecateNodeAction(
                node_id=action_dict.get('node_id', ''),
                replacement_id=action_dict.get('replacement_id'),
                justification=action_dict.get('justification', ''),
                confidence=float(action_dict.get('confidence', 0.5)),
            )

        else:
            return None

    except (TypeError, ValueError, KeyError):
        return None


# =============================================================================
# Validation Helpers
# =============================================================================

def get_required_fields(action_type: str) -> List[str]:
    """Get required fields for an action type."""
    required = {
        ActionType.PROPOSE_EDGE.value: ['source_node_id', 'target_node_id', 'relationship_type', 'justification'],
        ActionType.ADD_NODE.value: ['node_type', 'properties', 'source_doc_id', 'justification'],
        ActionType.UPDATE_NODE.value: ['node_id', 'property_updates', 'justification'],
        ActionType.SPLIT_NODE.value: ['source_node_id', 'split_into', 'justification'],
        ActionType.MERGE_NODES.value: ['node_ids', 'merged_properties', 'justification'],
        ActionType.RETYPE_NODE.value: ['node_id', 'new_type', 'justification'],
        ActionType.DEPRECATE_NODE.value: ['node_id', 'justification'],
    }
    return required.get(action_type, [])


def requires_human_review(action_type: str) -> bool:
    """Check if an action type always requires human review."""
    always_human = {
        ActionType.ADD_NODE.value,
        ActionType.SPLIT_NODE.value,
        ActionType.MERGE_NODES.value,
        ActionType.RETYPE_NODE.value,
        ActionType.DEPRECATE_NODE.value,
    }
    return action_type in always_human


def get_validators_for_action(action_type: str) -> List[str]:
    """Get validator names for an action type."""
    validators = {
        ActionType.PROPOSE_EDGE.value: [
            'SchemaCompliance', 'NodeExistence', 'RelationshipSemantic',
            'DuplicateEdge', 'Cycle'
        ],
        ActionType.ADD_NODE.value: [
            'SchemaCompliance', 'Provenance', 'DuplicateNode', 'OrphanPrevention'
        ],
        ActionType.UPDATE_NODE.value: [
            'NodeExistence', 'PropertySchema', 'Monotonicity'
        ],
        ActionType.SPLIT_NODE.value: [
            'NodeExistence', 'EdgeCoverage', 'SemanticDistinctness'
        ],
        ActionType.MERGE_NODES.value: [
            'NodeExistence', 'TypeCompatibility', 'EdgeConflictResolver'
        ],
        ActionType.RETYPE_NODE.value: [
            'NodeExistence', 'TypeCompatibility', 'PropertyMapping'
        ],
        ActionType.DEPRECATE_NODE.value: [
            'NodeExistence', 'DependencyChecker', 'ReplacementValidator'
        ],
    }
    return validators.get(action_type, [])
