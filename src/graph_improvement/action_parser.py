"""
Phase 7: Graph Action Parser

Parses model outputs into structured graph actions.
Supports all 7 action types with XML+JSON format validation.

Expected model output format:
<graph_action>
{
  "action_type": "propose_edge|add_node|update_node|split_node|merge_nodes|retype_node|deprecate_node",
  ... action-specific fields ...
}
</graph_action>

Features:
- Lenient parsing with error recovery
- Multi-action extraction (multiple <graph_action> blocks)
- Validation of required fields per action type
- Confidence normalization and bounds checking
"""

import json
import re
import logging
from dataclasses import dataclass
from typing import List, Optional, Dict, Any, Tuple

logger = logging.getLogger(__name__)

# Import action schema
from src.graph_improvement.action_schema import (
    ActionType,
    EvidenceStatus,
    EdgeHandling,
    BaseGraphAction,
    ProposeEdgeAction,
    AddNodeAction,
    UpdateNodeAction,
    SplitNodeAction,
    MergeNodesAction,
    ReTypeNodeAction,
    DeprecateNodeAction,
    create_action_from_dict,
)


# ==============================================================================
# Parsing Patterns
# ==============================================================================

# Main graph action pattern
GRAPH_ACTION_PATTERN = re.compile(
    r'<graph_action>\s*(.*?)\s*</graph_action>',
    re.DOTALL | re.IGNORECASE
)

# Alternative patterns for robustness
GRAPH_ACTION_ALT_PATTERNS = [
    re.compile(r'<graph[-_]action>\s*(.*?)\s*</graph[-_]action>', re.DOTALL | re.IGNORECASE),
    re.compile(r'```json\s*\{[^}]*"action_type"[^}]*\}```', re.DOTALL),
]

# JSON extraction pattern (for when tags are missing)
JSON_OBJECT_PATTERN = re.compile(
    r'\{[^{}]*"action_type"\s*:\s*"[^"]+?"[^{}]*\}',
    re.DOTALL
)


@dataclass
class ParseResult:
    """Result of parsing a model response."""
    success: bool
    actions: List[BaseGraphAction]
    errors: List[str]
    raw_json: List[Dict[str, Any]]  # Raw parsed JSON for debugging


# ==============================================================================
# Required Fields Per Action Type
# ==============================================================================

REQUIRED_FIELDS = {
    ActionType.PROPOSE_EDGE: ['source_node_id', 'target_node_id', 'relationship_type'],
    ActionType.ADD_NODE: ['node_type', 'properties'],
    ActionType.UPDATE_NODE: ['node_id', 'property_updates'],
    ActionType.SPLIT_NODE: ['source_node_id', 'split_into'],
    ActionType.MERGE_NODES: ['node_ids', 'merged_properties'],
    ActionType.RETYPE_NODE: ['node_id', 'new_type'],
    ActionType.DEPRECATE_NODE: ['node_id'],
}

# Recommended fields (warnings if missing)
RECOMMENDED_FIELDS = {
    ActionType.PROPOSE_EDGE: ['justification', 'confidence'],
    ActionType.ADD_NODE: ['source_doc_id', 'justification', 'proposed_edges'],
    ActionType.UPDATE_NODE: ['justification', 'evidence_ids'],
    ActionType.SPLIT_NODE: ['justification', 'edge_reassignments'],
    ActionType.MERGE_NODES: ['justification', 'edge_handling'],
    ActionType.RETYPE_NODE: ['justification', 'property_mapping'],
    ActionType.DEPRECATE_NODE: ['justification', 'replacement_id'],
}


# ==============================================================================
# Graph Action Parser
# ==============================================================================

class GraphActionParser:
    """
    Parses model outputs into structured graph actions.

    Supports lenient parsing with error recovery and multi-action extraction.
    """

    def __init__(
        self,
        strict_mode: bool = False,
        allow_multi_action: bool = True,
        default_confidence: float = 0.5,
    ):
        """Initialize parser.

        Args:
            strict_mode: If True, fail on any validation error
            allow_multi_action: If True, extract multiple actions from response
            default_confidence: Default confidence when not specified
        """
        self.strict_mode = strict_mode
        self.allow_multi_action = allow_multi_action
        self.default_confidence = default_confidence

    def parse(self, response_text: str) -> ParseResult:
        """Parse model response into graph actions.

        Args:
            response_text: Full model response text

        Returns:
            ParseResult with extracted actions and any errors
        """
        if not response_text:
            return ParseResult(
                success=False,
                actions=[],
                errors=["Empty response text"],
                raw_json=[],
            )

        # Extract JSON blocks
        json_blocks = self._extract_json_blocks(response_text)

        if not json_blocks:
            return ParseResult(
                success=False,
                actions=[],
                errors=["No graph_action tags found in response"],
                raw_json=[],
            )

        # Parse each JSON block
        actions = []
        errors = []
        raw_json = []

        for i, json_str in enumerate(json_blocks):
            if not self.allow_multi_action and i > 0:
                errors.append(f"Multiple actions found but allow_multi_action=False")
                break

            result = self._parse_single_action(json_str)
            raw_json.append(result.get('raw', {}))

            if result.get('error'):
                errors.append(result['error'])
                if self.strict_mode:
                    continue
            elif result.get('action'):
                actions.append(result['action'])

        return ParseResult(
            success=len(actions) > 0,
            actions=actions,
            errors=errors,
            raw_json=raw_json,
        )

    def _extract_json_blocks(self, text: str) -> List[str]:
        """Extract JSON blocks from response text."""
        blocks = []

        # Try main pattern first
        matches = GRAPH_ACTION_PATTERN.findall(text)
        if matches:
            blocks.extend(matches)
            return blocks

        # Try alternative patterns
        for pattern in GRAPH_ACTION_ALT_PATTERNS:
            matches = pattern.findall(text)
            if matches:
                blocks.extend(matches)

        if blocks:
            return blocks

        # Last resort: look for JSON objects with action_type
        json_matches = JSON_OBJECT_PATTERN.findall(text)
        if json_matches:
            blocks.extend(json_matches)

        return blocks

    def _parse_single_action(self, json_str: str) -> Dict[str, Any]:
        """Parse a single JSON string into an action.

        Returns:
            Dict with 'action', 'error', and 'raw' keys
        """
        result = {'action': None, 'error': None, 'raw': {}}

        # Clean up JSON string
        json_str = json_str.strip()

        # Handle markdown code blocks
        if json_str.startswith('```'):
            json_str = re.sub(r'^```\w*\s*', '', json_str)
            json_str = re.sub(r'\s*```$', '', json_str)

        # Try to parse JSON
        try:
            data = json.loads(json_str)
            result['raw'] = data
        except json.JSONDecodeError as e:
            # Try to fix common JSON issues
            fixed_json = self._fix_json(json_str)
            if fixed_json:
                try:
                    data = json.loads(fixed_json)
                    result['raw'] = data
                except json.JSONDecodeError:
                    result['error'] = f"JSON parse error: {str(e)}"
                    return result
            else:
                result['error'] = f"JSON parse error: {str(e)}"
                return result

        # Get action type
        action_type_str = data.get('action_type', '')
        if not action_type_str:
            result['error'] = "Missing action_type field"
            return result

        # Map to ActionType enum
        try:
            action_type = ActionType(action_type_str)
        except ValueError:
            result['error'] = f"Invalid action_type: {action_type_str}"
            return result

        # Validate required fields
        validation_errors = self._validate_required_fields(data, action_type)
        if validation_errors and self.strict_mode:
            result['error'] = f"Missing required fields: {validation_errors}"
            return result

        # Create action object
        try:
            action = self._create_action(data, action_type)
            result['action'] = action
        except Exception as e:
            result['error'] = f"Action creation failed: {str(e)}"

        return result

    def _fix_json(self, json_str: str) -> Optional[str]:
        """Attempt to fix common JSON issues."""
        # Remove trailing commas
        json_str = re.sub(r',\s*}', '}', json_str)
        json_str = re.sub(r',\s*]', ']', json_str)

        # Fix single quotes
        json_str = json_str.replace("'", '"')

        # Fix unquoted keys
        json_str = re.sub(r'(\w+):', r'"\1":', json_str)

        # Try to extract just the JSON object
        match = re.search(r'\{.*\}', json_str, re.DOTALL)
        if match:
            return match.group(0)

        return json_str

    def _validate_required_fields(
        self,
        data: Dict[str, Any],
        action_type: ActionType,
    ) -> List[str]:
        """Validate that required fields are present."""
        required = REQUIRED_FIELDS.get(action_type, [])
        missing = []

        for field in required:
            if field not in data or data[field] is None:
                missing.append(field)
            elif isinstance(data[field], str) and not data[field].strip():
                missing.append(field)
            elif isinstance(data[field], (list, dict)) and len(data[field]) == 0:
                # Empty lists/dicts may be ok for some fields
                if field in ['properties', 'property_updates', 'split_into',
                            'node_ids', 'merged_properties']:
                    missing.append(field)

        return missing

    def _create_action(
        self,
        data: Dict[str, Any],
        action_type: ActionType,
    ) -> BaseGraphAction:
        """Create action object from parsed data."""

        if action_type == ActionType.PROPOSE_EDGE:
            return ProposeEdgeAction(
                source_node_id=data.get('source_node_id', ''),
                target_node_id=data.get('target_node_id', ''),
                relationship_type=data.get('relationship_type', ''),
                confidence=self._normalize_confidence(data.get('confidence')),
                justification=data.get('justification', ''),
                evidence_ids=data.get('evidence_ids', []),
                evidence_status=self._parse_evidence_status(data.get('evidence_status')),
            )

        elif action_type == ActionType.ADD_NODE:
            return AddNodeAction(
                node_type=data.get('node_type', ''),
                properties=data.get('properties', {}),
                source_doc_id=data.get('source_doc_id', ''),
                source_location=data.get('source_location', ''),
                extraction_confidence=self._normalize_confidence(
                    data.get('extraction_confidence', data.get('confidence'))
                ),
                proposed_edges=data.get('proposed_edges', []),
                justification=data.get('justification', ''),
            )

        elif action_type == ActionType.UPDATE_NODE:
            return UpdateNodeAction(
                node_id=data.get('node_id', ''),
                property_updates=data.get('property_updates', {}),
                justification=data.get('justification', ''),
                evidence_ids=data.get('evidence_ids', []),
                confidence_change=data.get('confidence_change'),
            )

        elif action_type == ActionType.SPLIT_NODE:
            return SplitNodeAction(
                source_node_id=data.get('source_node_id', ''),
                split_into=data.get('split_into', []),
                edge_reassignments=data.get('edge_reassignments', {}),
                justification=data.get('justification', ''),
            )

        elif action_type == ActionType.MERGE_NODES:
            return MergeNodesAction(
                node_ids=data.get('node_ids', []),
                merged_properties=data.get('merged_properties', {}),
                edge_handling=self._parse_edge_handling(data.get('edge_handling')),
                justification=data.get('justification', ''),
            )

        elif action_type == ActionType.RETYPE_NODE:
            return ReTypeNodeAction(
                node_id=data.get('node_id', ''),
                new_type=data.get('new_type', ''),
                property_mapping=data.get('property_mapping', {}),
                justification=data.get('justification', ''),
            )

        elif action_type == ActionType.DEPRECATE_NODE:
            return DeprecateNodeAction(
                node_id=data.get('node_id', ''),
                replacement_id=data.get('replacement_id'),
                justification=data.get('justification', ''),
            )

        else:
            raise ValueError(f"Unknown action type: {action_type}")

    def _normalize_confidence(self, value: Any) -> float:
        """Normalize confidence value to [0, 1]."""
        if value is None:
            return self.default_confidence

        try:
            conf = float(value)
            return max(0.0, min(1.0, conf))
        except (TypeError, ValueError):
            return self.default_confidence

    def _parse_evidence_status(self, value: Any) -> EvidenceStatus:
        """Parse evidence status from string."""
        if value is None:
            return EvidenceStatus.VERIFIED

        try:
            return EvidenceStatus(value.lower())
        except (ValueError, AttributeError):
            return EvidenceStatus.VERIFIED

    def _parse_edge_handling(self, value: Any) -> EdgeHandling:
        """Parse edge handling mode from string."""
        if value is None:
            return EdgeHandling.UNION

        try:
            return EdgeHandling(value.lower())
        except (ValueError, AttributeError):
            return EdgeHandling.UNION

    def get_warnings(self, action: BaseGraphAction) -> List[str]:
        """Get warnings for an action (missing recommended fields)."""
        warnings = []

        recommended = RECOMMENDED_FIELDS.get(action.action_type, [])
        for field in recommended:
            value = getattr(action, field, None)
            if value is None or (isinstance(value, str) and not value.strip()):
                warnings.append(f"Missing recommended field: {field}")

        return warnings


# ==============================================================================
# Convenience Functions
# ==============================================================================

def parse_graph_action(response_text: str) -> Optional[BaseGraphAction]:
    """
    Extract and parse a single graph action from model response.

    Args:
        response_text: Full model response that may contain <graph_action> tags

    Returns:
        BaseGraphAction if valid action found, None otherwise
    """
    parser = GraphActionParser(strict_mode=False, allow_multi_action=False)
    result = parser.parse(response_text)

    if result.success and result.actions:
        return result.actions[0]
    return None


def parse_all_graph_actions(response_text: str) -> List[BaseGraphAction]:
    """
    Extract and parse all graph actions from model response.

    Args:
        response_text: Full model response that may contain multiple <graph_action> tags

    Returns:
        List of BaseGraphAction objects
    """
    parser = GraphActionParser(strict_mode=False, allow_multi_action=True)
    result = parser.parse(response_text)
    return result.actions


def validate_action_structure(action: BaseGraphAction) -> Tuple[bool, List[str], List[str]]:
    """
    Validate basic structure of an action.

    Args:
        action: The action to validate

    Returns:
        Tuple of (is_valid, errors, warnings)
    """
    errors = []
    warnings = []

    # Check action-type specific requirements
    if action.action_type == ActionType.PROPOSE_EDGE:
        edge = action  # type: ProposeEdgeAction
        if not edge.source_node_id:
            errors.append("Missing source_node_id")
        if not edge.target_node_id:
            errors.append("Missing target_node_id")
        if not edge.relationship_type:
            errors.append("Missing relationship_type")
        if edge.source_node_id == edge.target_node_id:
            errors.append("Self-loop: source and target are the same")
        if not edge.justification:
            warnings.append("Missing justification")

    elif action.action_type == ActionType.ADD_NODE:
        node = action  # type: AddNodeAction
        if not node.node_type:
            errors.append("Missing node_type")
        if not node.properties:
            warnings.append("No properties specified")
        if not node.source_doc_id:
            warnings.append("Missing source_doc_id")
        if not node.proposed_edges:
            warnings.append("No proposed edges - may create orphan")

    elif action.action_type == ActionType.UPDATE_NODE:
        update = action  # type: UpdateNodeAction
        if not update.node_id:
            errors.append("Missing node_id")
        if not update.property_updates:
            errors.append("No property updates specified")

    elif action.action_type == ActionType.SPLIT_NODE:
        split = action  # type: SplitNodeAction
        if not split.source_node_id:
            errors.append("Missing source_node_id")
        if len(split.split_into) < 2:
            errors.append("Split must produce at least 2 nodes")

    elif action.action_type == ActionType.MERGE_NODES:
        merge = action  # type: MergeNodesAction
        if len(merge.node_ids) < 2:
            errors.append("Merge requires at least 2 nodes")

    elif action.action_type == ActionType.RETYPE_NODE:
        retype = action  # type: ReTypeNodeAction
        if not retype.node_id:
            errors.append("Missing node_id")
        if not retype.new_type:
            errors.append("Missing new_type")

    elif action.action_type == ActionType.DEPRECATE_NODE:
        deprecate = action  # type: DeprecateNodeAction
        if not deprecate.node_id:
            errors.append("Missing node_id")
        if not deprecate.replacement_id:
            warnings.append("No replacement node specified")

    # Common checks
    if not action.justification:
        warnings.append("Missing justification - may receive lower reward")

    return len(errors) == 0, errors, warnings


def format_action_for_prompt(action_type: str, context: Dict[str, Any]) -> str:
    """
    Format a prompt for generating a specific action type.

    Args:
        action_type: The type of action to generate
        context: Context information for the prompt

    Returns:
        Formatted prompt string
    """
    if action_type == "propose_edge":
        return f"""Evaluate whether the following relationship should be added:

Source Node ({context.get('source_type', 'Unknown')}): {context.get('source_content', '')}
Target Node ({context.get('target_type', 'Unknown')}): {context.get('target_content', '')}
Proposed Relationship: {context.get('relationship_type', 'RELATED_TO')}

If this relationship is valid, output your proposal:

<graph_action>
{{
  "action_type": "propose_edge",
  "source_node_id": "{context.get('source_id', '[source_id]')}",
  "target_node_id": "{context.get('target_id', '[target_id]')}",
  "relationship_type": "{context.get('relationship_type', 'RELATED_TO')}",
  "confidence": 0.5,
  "justification": "[your explanation]",
  "evidence_ids": [],
  "evidence_status": "verified"
}}
</graph_action>

If invalid, explain why without using <graph_action> tags."""

    elif action_type == "add_node":
        return f"""Based on the following source, propose a new node:

Source Document: {context.get('source_doc', '')}
Location: {context.get('source_location', '')}
Content: {context.get('content', '')}

If a node should be created, output your proposal:

<graph_action>
{{
  "action_type": "add_node",
  "node_type": "[Claim|Evidence|Hypothesis|...]",
  "properties": {{
    "content": "[extracted content]",
    "description": "[description]"
  }},
  "source_doc_id": "{context.get('source_doc_id', '')}",
  "source_location": "{context.get('source_location', '')}",
  "extraction_confidence": 0.7,
  "proposed_edges": [
    {{
      "target_id": "[existing_node_id]",
      "relationship_type": "SUPPORTS",
      "direction": "outgoing"
    }}
  ],
  "justification": "[your explanation]"
}}
</graph_action>"""

    elif action_type == "update_node":
        return f"""Evaluate whether this node should be updated:

Node ID: {context.get('node_id', '')}
Current Properties: {json.dumps(context.get('current_properties', {}), indent=2)}
New Evidence: {context.get('new_evidence', '')}

If the node should be updated, output your proposal:

<graph_action>
{{
  "action_type": "update_node",
  "node_id": "{context.get('node_id', '')}",
  "property_updates": {{
    "[property]": "[new_value]"
  }},
  "justification": "[your explanation]",
  "evidence_ids": ["[evidence_id]"],
  "confidence_change": 0.1
}}
</graph_action>"""

    else:
        return f"""Generate a {action_type} action based on the provided context.

Context: {json.dumps(context, indent=2)}

Output your action in <graph_action> tags with appropriate fields."""


# ==============================================================================
# Action Format Examples (for prompting)
# ==============================================================================

ACTION_EXAMPLES = {
    ActionType.PROPOSE_EDGE: """<graph_action>
{
  "action_type": "propose_edge",
  "source_node_id": "evidence_mri_study_456",
  "target_node_id": "claim_neural_plasticity_123",
  "relationship_type": "SUPPORTS",
  "confidence": 0.85,
  "justification": "The MRI study provides direct imaging evidence supporting the claim about neural plasticity.",
  "evidence_ids": ["study_ref_789"],
  "evidence_status": "verified"
}
</graph_action>""",

    ActionType.ADD_NODE: """<graph_action>
{
  "action_type": "add_node",
  "node_type": "Hypothesis",
  "properties": {
    "statement": "Synaptic pruning efficiency decreases with age",
    "hypothesis_type": "mechanistic",
    "testability_score": 0.8
  },
  "source_doc_id": "book_neuroscience_101",
  "source_location": "Chapter 5, page 142",
  "extraction_confidence": 0.75,
  "proposed_edges": [
    {
      "target_id": "openquestion_aging_cognition",
      "relationship_type": "ADDRESSES",
      "direction": "outgoing"
    }
  ],
  "justification": "This hypothesis directly addresses the open question about cognitive aging."
}
</graph_action>""",

    ActionType.UPDATE_NODE: """<graph_action>
{
  "action_type": "update_node",
  "node_id": "claim_dopamine_reward_567",
  "property_updates": {
    "certainty_degree": "well-established",
    "supporting_evidence_count": 15
  },
  "justification": "Recent meta-analysis provides strong support for this claim.",
  "evidence_ids": ["meta_analysis_2024"],
  "confidence_change": 0.15
}
</graph_action>""",

    ActionType.SPLIT_NODE: """<graph_action>
{
  "action_type": "split_node",
  "source_node_id": "claim_memory_consolidation_mixed",
  "split_into": [
    {
      "id": "claim_declarative_memory",
      "node_type": "Claim",
      "properties": {"content": "Declarative memory consolidation requires hippocampal replay"}
    },
    {
      "id": "claim_procedural_memory",
      "node_type": "Claim",
      "properties": {"content": "Procedural memory consolidation occurs in motor cortex"}
    }
  ],
  "edge_reassignments": {
    "evidence_sleep_study": "claim_declarative_memory",
    "evidence_motor_learning": "claim_procedural_memory"
  },
  "justification": "The original claim conflated two distinct memory systems with different mechanisms."
}
</graph_action>""",

    ActionType.MERGE_NODES: """<graph_action>
{
  "action_type": "merge_nodes",
  "node_ids": ["claim_neuroplasticity_v1", "claim_brain_plasticity_v2"],
  "merged_properties": {
    "content": "The brain exhibits plasticity throughout life, with capacity varying by region and age",
    "certainty_degree": "well-established"
  },
  "edge_handling": "union",
  "justification": "These claims describe the same phenomenon and should be unified."
}
</graph_action>""",

    ActionType.RETYPE_NODE: """<graph_action>
{
  "action_type": "retype_node",
  "node_id": "claim_speculative_mechanism_123",
  "new_type": "Hypothesis",
  "property_mapping": {
    "content": "statement",
    "certainty_degree": "hypothesis_type"
  },
  "justification": "This node describes an untested proposal rather than an established claim."
}
</graph_action>""",

    ActionType.DEPRECATE_NODE: """<graph_action>
{
  "action_type": "deprecate_node",
  "node_id": "claim_outdated_theory_456",
  "replacement_id": "claim_updated_theory_789",
  "justification": "This claim has been superseded by more recent research findings."
}
</graph_action>""",
}


def get_action_example(action_type: ActionType) -> str:
    """Get example format for an action type."""
    return ACTION_EXAMPLES.get(action_type, "")
