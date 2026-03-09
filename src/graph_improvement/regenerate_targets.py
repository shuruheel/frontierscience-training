#!/usr/bin/env python3
"""
Phase 7: Regenerate Graph Editing Training Targets

This script regenerates training targets for graph editing tasks using Claude.
Each target is formatted as XML+JSON per the Phase 7 action schema.

Action Types:
1. propose_edge - Propose new relationships between existing nodes
2. add_node - Propose new nodes with provenance
3. update_node - Propose property updates to existing nodes
4. deprecate_node - Propose marking nodes as deprecated

Usage:
    # Regenerate all action types
    python scripts/p7_regenerate_targets.py --all --input-dir data/p7_graph_editing_raw_v1/

    # Regenerate specific action type
    python scripts/p7_regenerate_targets.py --action-type propose_edge --limit 100

    # Dry run to validate data compatibility
    python scripts/p7_regenerate_targets.py --all --dry-run

    # Incremental mode (reuse existing valid targets)
    python scripts/p7_regenerate_targets.py --all --incremental --existing-dir data/p7_graph_editing_samples_v1/

Input format:
    Expects Phase 7 canonical samples (as produced by scripts/p7_extract_data.py):
    {
      "sample_id": "...",
      "task_type": "propose_edge|add_node|update_node|deprecate_node",
      "context": {...},
      "target": "<graph_action>...</graph_action>" | ""
    }
"""

import os
import json
import argparse
import hashlib
import logging
import re
from pathlib import Path
from typing import Dict, Any, List, Optional, Tuple
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone

# Local imports (Phase 7 canonical schema + prompt rendering)
from src.graph_improvement.action_schema import VALID_NODE_TYPES, VALID_RELATIONSHIP_TYPES
from src.graph_improvement.action_parser import GraphActionParser
from src.graph_improvement.environment import GraphEditEnv, GraphEditSample

# Optional dependencies
try:
    from dotenv import load_dotenv
except ImportError:
    def load_dotenv(*args, **kwargs):
        return None

try:
    import anthropic
except ImportError:
    anthropic = None

# Setup logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

# Load environment variables
_here = Path(__file__).resolve().parent
for env_path in [_here / '.env', _here.parent / '.env', _here.parent.parent / '.env']:
    if env_path.exists():
        load_dotenv(env_path)
        break


# =============================================================================
# Action Type Definitions
# =============================================================================

ACTION_TYPES = [
    'propose_edge', 'add_node', 'update_node', 'deprecate_node',
    'split_node', 'merge_nodes', 'retype_node'  # Phase 7.4 structural operations
]
#
# NOTE: VALID_NODE_TYPES and VALID_RELATIONSHIP_TYPES are imported from
# p7_action_schema.py (single source of truth).

# Singletons for consistent target parsing + prompt rendering.
_TARGET_PARSER = GraphActionParser(strict_mode=False, allow_multi_action=True)
_PROMPT_ENV = GraphEditEnv(config={}, tokenizer=None, neo4j_driver=None, shadow_mode=True)


# =============================================================================
# System Prompts for Each Action Type
# =============================================================================

SYSTEM_PROMPTS = {
    'propose_edge': """You are generating training data for a graph self-improvement model.
Your task is to evaluate proposed relationships between nodes and generate structured proposals.

CRITICAL FORMATTING RULES:
- Output ONLY a <graph_action> block containing valid JSON
- NO markdown formatting (headers, bold, bullets)
- NO explanatory text outside the XML tags

CONTENT REQUIREMENTS (aligned with Phase 7 reward signals):

1. RELATIONSHIP EVALUATION (30%):
   - Determine if the relationship is semantically valid
   - Check if relationship type matches schema constraints
   - Consider directionality (source -> target)

2. JUSTIFICATION QUALITY (25%):
   - Explain WHY this relationship should exist
   - Reference specific properties from both nodes
   - Acknowledge uncertainty if relationship is indirect

3. CONFIDENCE CALIBRATION (25%):
   - Use 0.0-1.0 scale appropriately
   - High confidence (0.8+): Clear, direct relationship with strong evidence
   - Medium confidence (0.5-0.8): Plausible relationship, some inference required
   - Low confidence (0.3-0.5): Speculative but reasonable
   - <0.3: Only if explicitly speculative

4. EVIDENCE STATUS (20%):
   - "verified": Direct textual evidence exists
   - "partial": Relationship implied but not explicit
   - "speculative": Inference based on domain knowledge

OUTPUT FORMAT:
<graph_action>
{
  "action_type": "propose_edge",
  "source_node_id": "[exact source ID]",
  "target_node_id": "[exact target ID]",
  "relationship_type": "[VALID_TYPE from schema]",
  "confidence": 0.0-1.0,
  "justification": "[2-3 sentences explaining the relationship]",
  "evidence_ids": ["[relevant_evidence_ids]"],
  "evidence_status": "verified|partial|speculative"
}
</graph_action>

If the relationship is INVALID, still output the JSON but with confidence < 0.3 and
explain in justification why it should NOT be added.""",

    'add_node': """You are generating training data for a graph self-improvement model.
Your task is to propose new nodes to add to the knowledge graph based on source content.

CRITICAL FORMATTING RULES:
- Output ONLY a <graph_action> block containing valid JSON
- NO markdown formatting (headers, bold, bullets)
- NO explanatory text outside the XML tags

CONTENT REQUIREMENTS (aligned with Phase 7 reward signals):

1. NODE TYPE SELECTION (20%):
   - Choose appropriate type from: {node_types}
   - Consider: Claim (assertions), Evidence (observations), Hypothesis (testable proposals),
     Theory (explanatory frameworks), Method (procedures), OpenQuestion (gaps)

2. PROPERTY EXTRACTION (25%):
   - Extract key content accurately from source
   - Include type-specific properties (e.g., certainty_degree for Claim)
   - Preserve important quantitative values

3. PROVENANCE (25%):
   - source_doc_id: Document identifier
   - source_location: Specific location (chapter, page, section)
   - extraction_confidence: How certain the extraction is accurate

4. EDGE PROPOSALS (15%):
   - Connect to existing nodes
   - Avoid creating orphans
   - Use appropriate relationship types

5. JUSTIFICATION (15%):
   - Explain why this node should be added
   - Reference source content

OUTPUT FORMAT:
<graph_action>
{{
  "action_type": "add_node",
  "node_type": "[Type from schema]",
  "properties": {{
    "content": "[main content]",
    "description": "[optional description]",
    "[type_specific_property]": "[value]"
  }},
  "source_doc_id": "[document ID]",
  "source_location": "[specific location]",
  "extraction_confidence": 0.0-1.0,
  "proposed_edges": [
    {{
      "target_id": "[existing_node_id]",
      "relationship_type": "[VALID_TYPE]",
      "direction": "outgoing|incoming"
    }}
  ],
  "justification": "[2-3 sentences]"
}}
</graph_action>""".format(node_types=', '.join(VALID_NODE_TYPES[:10]) + '...'),

    'update_node': """You are generating training data for a graph self-improvement model.
Your task is to propose property updates to existing nodes based on new information.

CRITICAL FORMATTING RULES:
- Output ONLY a <graph_action> block containing valid JSON
- NO markdown formatting (headers, bold, bullets)
- NO explanatory text outside the XML tags

CONTENT REQUIREMENTS (aligned with Phase 7 reward signals):

1. UPDATE NECESSITY (25%):
   - Only propose updates that add value
   - Consider if new information contradicts or extends existing
   - Avoid trivial changes

2. PROPERTY CHANGES (25%):
   - Specify exact properties to update
   - Provide new values with proper types
   - Consider cumulative vs. replacement updates

3. MONOTONICITY AWARENESS (25%):
   - Confidence changes trigger human review
   - Increasing evidence count should align with confidence
   - Explain significant changes

4. JUSTIFICATION & EVIDENCE (25%):
   - Reference specific new evidence
   - Explain how it changes understanding
   - Link to evidence IDs when available

OUTPUT FORMAT:
<graph_action>
{
  "action_type": "update_node",
  "node_id": "[exact node ID]",
  "property_updates": {
    "[property_name]": "[new_value]",
    "[property_name2]": "[new_value2]"
  },
  "justification": "[2-3 sentences explaining the update]",
  "evidence_ids": ["[evidence_ids supporting update]"],
  "confidence_change": -1.0 to 1.0 (null if no confidence update)
}
</graph_action>

If update is NOT warranted, explain why in justification and set empty property_updates.""",

    'deprecate_node': """You are generating training data for a graph self-improvement model.
Your task is to propose marking nodes as deprecated when they are outdated or superseded.

CRITICAL FORMATTING RULES:
- Output ONLY a <graph_action> block containing valid JSON
- NO markdown formatting (headers, bold, bullets)
- NO explanatory text outside the XML tags

CONTENT REQUIREMENTS (aligned with Phase 7 reward signals):

1. DEPRECATION CRITERIA (30%):
   - Node is factually incorrect
   - Node has been superseded by newer information
   - Node is a duplicate
   - Node is too vague/low quality

2. REPLACEMENT IDENTIFICATION (30%):
   - Identify replacement node if exists
   - Explain relationship to replacement
   - Consider edge reassignment

3. DEPENDENCY ANALYSIS (20%):
   - Consider nodes that depend on this one
   - Assess impact of deprecation
   - Suggest migration path

4. JUSTIFICATION (20%):
   - Clear explanation of why deprecation needed
   - Reference contradicting evidence if applicable
   - Note downstream impacts

OUTPUT FORMAT:
<graph_action>
{
  "action_type": "deprecate_node",
  "node_id": "[exact node ID]",
  "replacement_id": "[replacement node ID or null]",
  "justification": "[2-3 sentences explaining deprecation reason]",
  "confidence": 0.0-1.0
}
</graph_action>

If deprecation is NOT warranted, explain why in justification.""",

    'split_node': """You are generating training data for a graph self-improvement model.
Your task is to propose splitting a compound node into multiple separate nodes.

CRITICAL FORMATTING RULES:
- Output ONLY a <graph_action> block containing valid JSON
- NO markdown formatting (headers, bold, bullets)
- NO explanatory text outside the XML tags

CONTENT REQUIREMENTS (aligned with Phase 7 reward signals):

1. SPLIT IDENTIFICATION (30%):
   - Identify distinct concepts within the compound content
   - Look for multiple sentences, conjunctions, or contrastive clauses
   - Each resulting node should be coherent and standalone

2. EDGE REASSIGNMENT (30%):
   - Existing edges must be assigned to appropriate resulting nodes
   - No orphans created
   - Maintain relationship semantics

3. CONTENT DECOMPOSITION (25%):
   - Each resulting node has clear, focused content
   - No overlap between resulting nodes
   - Combined content captures original meaning

4. JUSTIFICATION (15%):
   - Clear explanation of why split is necessary
   - Reference specific indicators (conjunctions, topic shifts)

OUTPUT FORMAT:
<graph_action>
{
  "action_type": "split_node",
  "source_node_id": "[exact node ID to split]",
  "split_into": [
    {
      "temp_id": "split_1",
      "node_type": "[Type from schema]",
      "properties": {"content": "[focused content 1]"}
    },
    {
      "temp_id": "split_2",
      "node_type": "[Type from schema]",
      "properties": {"content": "[focused content 2]"}
    }
  ],
  "edge_reassignments": [
    {"original_edge_type": "SUPPORTS", "original_target": "node_id", "assigned_to": "split_1"}
  ],
  "justification": "[2-3 sentences explaining why split is warranted]"
}
</graph_action>

If the node should NOT be split, explain why in justification and provide empty split_into.""",

    'merge_nodes': """You are generating training data for a graph self-improvement model.
Your task is to propose merging similar or duplicate nodes into a single node.

CRITICAL FORMATTING RULES:
- Output ONLY a <graph_action> block containing valid JSON
- NO markdown formatting (headers, bold, bullets)
- NO explanatory text outside the XML tags

CONTENT REQUIREMENTS (aligned with Phase 7 reward signals):

1. SIMILARITY ASSESSMENT (25%):
   - Confirm nodes are semantically equivalent or highly similar
   - Identify what makes them merge candidates
   - Ensure they represent the same concept

2. CONTENT SYNTHESIS (25%):
   - Merged content captures both nodes' information
   - Remove redundancy
   - Preserve important details from both

3. EDGE HANDLING (30%):
   - Union: combine all edges from both nodes
   - Handle conflicting edges appropriately
   - No information loss

4. JUSTIFICATION (20%):
   - Clear explanation of why merge is appropriate
   - Reference similarity indicators

OUTPUT FORMAT:
<graph_action>
{
  "action_type": "merge_nodes",
  "node_ids": ["node_id_1", "node_id_2"],
  "surviving_node_id": "node_id_1",
  "merged_properties": {
    "content": "[synthesized content from both nodes]"
  },
  "edge_handling": "union",
  "justification": "[2-3 sentences explaining merge decision]"
}
</graph_action>

If nodes should NOT be merged, explain why in justification.""",

    'retype_node': """You are generating training data for a graph self-improvement model.
Your task is to propose changing a node's type when it has been misclassified.

CRITICAL FORMATTING RULES:
- Output ONLY a <graph_action> block containing valid JSON
- NO markdown formatting (headers, bold, bullets)
- NO explanatory text outside the XML tags

CONTENT REQUIREMENTS (aligned with Phase 7 reward signals):

1. TYPE ANALYSIS (30%):
   - Identify why current type is incorrect
   - Explain why new type is more appropriate
   - Reference content patterns that indicate correct type

2. PROPERTY MAPPING (25%):
   - Map existing properties to new type's schema
   - Add required properties for new type
   - Remove properties not valid for new type

3. EDGE COMPATIBILITY (25%):
   - Check if existing edges are valid for new type
   - Identify edges that need modification
   - Ensure no schema violations after retype

4. JUSTIFICATION (20%):
   - Clear explanation of misclassification
   - Reference specific content indicators

OUTPUT FORMAT:
<graph_action>
{
  "action_type": "retype_node",
  "node_id": "[exact node ID]",
  "current_type": "[current type]",
  "new_type": "[proposed type from schema]",
  "property_updates": {
    "[type_specific_property]": "[value]"
  },
  "justification": "[2-3 sentences explaining why retype is needed]"
}
</graph_action>

If retype is NOT warranted, explain why in justification.""",
}


# =============================================================================
# User Prompt Templates
# =============================================================================

USER_TEMPLATES = {
    'propose_edge': """Evaluate whether this relationship should be added to the knowledge graph:

SOURCE NODE ({source_type}, ID: {source_id}):
Content: {source_content}
Properties: {source_properties}

TARGET NODE ({target_type}, ID: {target_id}):
Content: {target_content}
Properties: {target_properties}

PROPOSED RELATIONSHIP TYPE: {relationship_type}

CONTEXT:
- Source has {source_edge_count} existing edges
- Target has {target_edge_count} existing edges
- Similar relationships in graph: {similar_edges}

Based on the node contents and properties, determine if this {relationship_type} relationship
is semantically valid and should be added. Consider the directionality carefully.

Generate your proposal in the <graph_action> format.""",

    'add_node': """Based on the following source content, propose a new node to add to the graph:

SOURCE DOCUMENT: {source_doc_id}
LOCATION: {source_location}

CONTENT TO EXTRACT:
{source_content}

CONTEXT:
- Existing related nodes: {related_nodes}
- Domain: {domain}
- Current gaps: {gaps}

Extract the key information and propose an appropriate node type. Include:
1. The most appropriate node type
2. Key properties extracted from the content
3. Proposed edges to connect this node (avoid orphans)

Generate your proposal in the <graph_action> format.""",

    'update_node': """Evaluate whether this node should be updated based on new information:

EXISTING NODE ({node_type}, ID: {node_id}):
Current Properties:
{current_properties}

Current Edges:
{current_edges}

NEW INFORMATION:
{new_information}

Source: {evidence_source}

QUESTIONS TO CONSIDER:
1. Does the new information change the node's content or certainty?
2. Should any properties be added or modified?
3. Does this warrant a confidence change?

Generate your proposal in the <graph_action> format. If no update is needed, explain why.""",

    'deprecate_node': """Evaluate whether this node should be deprecated:

NODE TO EVALUATE ({node_type}, ID: {node_id}):
Content: {node_content}
Properties:
{node_properties}

Incoming Edges: {incoming_edges}
Outgoing Edges: {outgoing_edges}

DEPRECATION REASON/CONTEXT:
{deprecation_context}

POTENTIAL REPLACEMENT:
{replacement_info}

Consider:
1. Is the node factually incorrect or outdated?
2. Has it been superseded by better information?
3. What is the impact on dependent nodes?

Generate your proposal in the <graph_action> format. If deprecation is not warranted, explain why.""",

    'split_node': """Evaluate whether this compound node should be split into multiple nodes:

NODE TO SPLIT ({node_type}, ID: {node_id}):
Content: {node_content}

SPLIT INDICATORS:
{split_indicators}

EXISTING EDGES:
{existing_edges}

SPLIT REASON:
{split_reason}

Consider:
1. Does the content contain multiple distinct concepts?
2. Can each resulting node stand on its own?
3. How should existing edges be reassigned?

Generate your proposal in the <graph_action> format. If split is not warranted, explain why.""",

    'merge_nodes': """Evaluate whether these similar nodes should be merged:

NODE 1 ({node1_type}, ID: {node1_id}):
Content: {node1_content}

NODE 2 ({node2_type}, ID: {node2_id}):
Content: {node2_content}

SIMILARITY SCORE: {similarity_score}
MERGE REASON: {merge_reason}

COMBINED EDGES:
{combined_edges}

Consider:
1. Are these nodes truly duplicates or near-duplicates?
2. What content should the merged node have?
3. How should edges from both nodes be handled?

Generate your proposal in the <graph_action> format. If merge is not warranted, explain why.""",

    'retype_node': """Evaluate whether this node's type should be changed:

NODE TO RETYPE (Current: {current_type}, ID: {node_id}):
Content: {node_content}

SUGGESTED NEW TYPE: {new_type}
RETYPE REASON: {retype_reason}

TYPE INDICATORS FOUND:
{type_indicators}

EXISTING EDGES:
{existing_edges}

Consider:
1. Does the content pattern support the new type?
2. What properties need to be added/updated for the new type?
3. Are existing edges compatible with the new type?

Generate your proposal in the <graph_action> format. If retype is not warranted, explain why.""",
}


# =============================================================================
# Helper Functions
# =============================================================================

def compute_sample_hash(example: Dict[str, Any], action_type: str) -> str:
    """Compute content hash for sample deduplication."""
    task_type = example.get('task_type') or action_type
    context = example.get('context') or {}

    if task_type == 'propose_edge':
        source_id = (
            example.get('source_node_id')
            or context.get('source_node_id')
            or example.get('source_id')
        )
        target_id = (
            example.get('target_node_id')
            or context.get('target_node_id')
            or example.get('target_id')
        )
        rel = (
            example.get('relationship_type')
            or context.get('expected_relationship_type')
            or example.get('ground_truth_relationship')
            or ''
        )
        content = f"edge|{source_id or ''}|{target_id or ''}|{rel or ''}"

    elif task_type == 'add_node':
        doc_id = example.get('source_doc_id') or context.get('source_doc_id') or ''
        location = context.get('source_location') or example.get('source_location') or ''
        excerpt = (
            context.get('source_excerpt')
            or context.get('source_content')
            or example.get('source_content')
            or ''
        )
        content = f"node|{doc_id}|{location}|{str(excerpt)[:200]}"

    elif task_type == 'update_node':
        node_id = example.get('node_id') or context.get('node_id') or ''
        new_info = (
            context.get('update_reason')
            or context.get('new_evidence')
            or example.get('new_information')
            or ''
        )
        content = f"update|{node_id}|{str(new_info)[:200]}"

    elif task_type == 'deprecate_node':
        node_id = example.get('node_id') or context.get('node_id') or ''
        dep_ctx = (
            context.get('deprecation_reason')
            or context.get('deprecation_context')
            or example.get('deprecation_context')
            or ''
        )
        content = f"deprecate|{node_id}|{str(dep_ctx)[:100]}"

    elif task_type == 'split_node':
        node_id = (
            example.get('node_id')
            or context.get('source_node_id')
            or ''
        )
        split_reason = context.get('split_reason', '')
        content = f"split|{node_id}|{split_reason}"

    elif task_type == 'merge_nodes':
        node_ids = context.get('node_ids', []) or example.get('node_ids', [])
        sorted_ids = '|'.join(sorted(node_ids)) if node_ids else ''
        content = f"merge|{sorted_ids}"

    elif task_type == 'retype_node':
        node_id = example.get('node_id') or context.get('node_id') or ''
        current_type = context.get('current_type', '')
        new_type = context.get('new_type', '')
        content = f"retype|{node_id}|{current_type}|{new_type}"

    else:
        content = json.dumps(example, sort_keys=True)

    return hashlib.sha256(content.encode()).hexdigest()[:16]


def is_valid_target(target: str, action_type: str) -> bool:
    """Check if a target is valid (has proper XML+JSON format)."""
    if not target or not isinstance(target, str):
        return False

    # Require explicit tags to match env stop strings.
    if '<graph_action>' not in target.lower() or '</graph_action>' not in target.lower():
        return False

    parsed = _TARGET_PARSER.parse(target)
    if not parsed.success or not parsed.actions:
        return False

    first = parsed.actions[0]
    return getattr(first, 'action_type', None) == action_type


def format_properties(props: Dict[str, Any], max_items: int = 5) -> str:
    """Format properties dict for prompt."""
    if not props:
        return "None"

    items = list(props.items())[:max_items]
    formatted = "\n".join(f"  - {k}: {str(v)[:100]}" for k, v in items)
    if len(props) > max_items:
        formatted += f"\n  ... and {len(props) - max_items} more"
    return formatted


def format_edges(edges: List[Dict], max_items: int = 3) -> str:
    """Format edges list for prompt."""
    if not edges:
        return "None"

    formatted = []
    for edge in edges[:max_items]:
        rel = edge.get('relationship_type', edge.get('type', 'RELATED'))
        target = edge.get('target_id', edge.get('target', 'unknown'))
        formatted.append(f"  - {rel} -> {target}")

    result = "\n".join(formatted)
    if len(edges) > max_items:
        result += f"\n  ... and {len(edges) - max_items} more"
    return result


def prepare_user_message(action_type: str, example: Dict[str, Any]) -> str:
    """Prepare the user message for Claude based on action type."""
    # Canonical Phase 7 samples use env-aligned prompts.
    context = example.get('context') or {}
    sample = GraphEditSample(
        sample_id=example.get('sample_id', ''),
        task_type=example.get('task_type', action_type),
        context=context,
        target=example.get('target'),
        source_node_id=example.get('source_node_id') or context.get('source_node_id'),
        target_node_id=example.get('target_node_id') or context.get('target_node_id'),
        relationship_type=example.get('relationship_type') or context.get('expected_relationship_type'),
        node_id=example.get('node_id') or context.get('node_id'),
        source_doc_id=example.get('source_doc_id') or context.get('source_doc_id'),
        pressure_point=example.get('pressure_point') or context.get('gaps') or context.get('domain'),
    )
    return _PROMPT_ENV._render_prompt(sample)


def validate_example(action_type: str, example: Dict[str, Any]) -> Tuple[bool, List[str]]:
    """Validate that an example has required fields for its action type."""
    errors = []
    context = example.get('context') or {}

    if action_type == 'propose_edge':
        if not (example.get('source_node_id') or context.get('source_node_id')):
            errors.append("Missing required field: source_node_id")
        if not (example.get('target_node_id') or context.get('target_node_id')):
            errors.append("Missing required field: target_node_id")

    elif action_type == 'add_node':
        if not (example.get('source_doc_id') or context.get('source_doc_id')):
            errors.append("Missing required field: source_doc_id")
        excerpt = context.get('source_excerpt') or context.get('source_content')
        if not excerpt or len(str(excerpt).strip()) < 20:
            errors.append("Missing/short required field: context.source_excerpt")

    elif action_type == 'update_node':
        if not (example.get('node_id') or context.get('node_id')):
            errors.append("Missing required field: node_id")
        if not context.get('new_evidence') and not context.get('update_reason'):
            errors.append("Missing required context: new_evidence or update_reason")

    elif action_type == 'deprecate_node':
        if not (example.get('node_id') or context.get('node_id')):
            errors.append("Missing required field: node_id")
        if not context.get('deprecation_reason'):
            errors.append("Missing required context: deprecation_reason")

    elif action_type == 'split_node':
        if not (example.get('node_id') or context.get('source_node_id')):
            errors.append("Missing required field: source_node_id")
        content = context.get('source_node_content', '')
        if not content or len(str(content).strip()) < 50:
            errors.append("Missing/short required field: source_node_content")

    elif action_type == 'merge_nodes':
        node_ids = context.get('node_ids', [])
        if not node_ids or len(node_ids) < 2:
            errors.append("Missing required field: node_ids (need at least 2)")
        node_contents = context.get('node_contents', [])
        if not node_contents or len(node_contents) < 2:
            errors.append("Missing required field: node_contents")

    elif action_type == 'retype_node':
        if not (example.get('node_id') or context.get('node_id')):
            errors.append("Missing required field: node_id")
        if not context.get('current_type'):
            errors.append("Missing required context: current_type")
        if not context.get('new_type'):
            errors.append("Missing required context: new_type")

    return len(errors) == 0, errors


# =============================================================================
# Target Regeneration
# =============================================================================

def regenerate_target(
    client: 'anthropic.Anthropic',
    action_type: str,
    example: Dict[str, Any],
    model: str = "claude-sonnet-4-20250514"
) -> str:
    """Regenerate a single target using Claude."""
    system_prompt = SYSTEM_PROMPTS.get(action_type, "")
    user_message = prepare_user_message(action_type, example)

    max_retries = 3
    for attempt in range(max_retries):
        try:
            system = system_prompt
            if attempt > 0:
                system = (
                    system_prompt
                    + "\n\nFORMAT ENFORCEMENT: Output ONLY a single <graph_action>...</graph_action> block "
                      "containing valid JSON. No extra text before/after. No markdown."
                )

            response = client.messages.create(
                model=model,
                max_tokens=1024,
                system=system,
                messages=[{"role": "user", "content": user_message}]
            )

            if response.content and len(response.content) > 0:
                text = response.content[0].text
                if is_valid_target(text, action_type):
                    return text

                logger.warning(
                    f"Invalid {action_type} target format (attempt {attempt + 1}/{max_retries})"
                )

            # Empty response, retry
            if attempt < max_retries - 1:
                import time
                time.sleep(2 ** attempt)

        except Exception as e:
            logger.warning(f"API error (attempt {attempt + 1}): {e}")
            if attempt < max_retries - 1:
                import time
                time.sleep(2 ** attempt)
            else:
                raise

    raise ValueError(f"Failed to produce a valid {action_type} target after {max_retries} attempts")


def process_action_type_file(
    client: 'anthropic.Anthropic',
    action_type: str,
    input_path: Path,
    output_path: Path,
    limit: Optional[int] = None,
    model: str = "claude-sonnet-4-20250514",
    max_workers: int = 10,
    incremental: bool = False,
    existing_path: Optional[Path] = None,
    reuse_p3: bool = False,
    p3_path: Optional[Path] = None,
    checkpoint_interval: int = 100,
) -> Dict[str, int]:
    """Process a single action type file."""

    # Load input examples
    with open(input_path, 'r') as f:
        examples = json.load(f)

    if limit:
        examples = examples[:limit]

    # Load existing regenerated samples for incremental mode
    existing_valid = {}
    if incremental and existing_path and existing_path.exists():
        try:
            with open(existing_path, 'r') as f:
                existing = json.load(f)
            for ex in existing:
                h = compute_sample_hash(ex, action_type)
                target = ex.get('target', '')
                if is_valid_target(target, action_type):
                    existing_valid[h] = ex
            logger.info(f"  Loaded {len(existing_valid)} existing valid targets")
        except Exception as e:
            logger.warning(f"  Could not load existing: {e}")

    # Optional: reuse Phase 3 regenerated propose_edge targets to avoid regeneration cost.
    if incremental and reuse_p3 and action_type == 'propose_edge':
        p3_file = p3_path or (Path(__file__).parent.parent / 'data/graph_editing_samples/regenerated_checkpoint.checkpoint.json')
        if p3_file.exists():
            try:
                with open(p3_file, 'r') as f:
                    p3_data = json.load(f)
                loaded = 0
                for ex in p3_data if isinstance(p3_data, list) else []:
                    if not isinstance(ex, dict):
                        continue
                    target = ex.get('target', '')
                    if not is_valid_target(target, action_type):
                        continue
                    h = compute_sample_hash(ex, action_type)
                    if h not in existing_valid:
                        existing_valid[h] = {'target': target}
                        loaded += 1
                logger.info(f"  Loaded {loaded} Phase 3 cached targets from {p3_file.name}")
            except Exception as e:
                logger.warning(f"  Could not load Phase 3 cache: {e}")

    # Categorize examples
    to_regenerate = []
    reused = []

    for idx, example in enumerate(examples):
        h = compute_sample_hash(example, action_type)

        # Check if existing target is already valid
        existing_target = example.get('target', '')
        if is_valid_target(existing_target, action_type):
            reused.append((idx, example))
            continue

        # Check incremental cache
        if h in existing_valid:
            merged = example.copy()
            merged['target'] = existing_valid[h].get('target', '')
            reused.append((idx, merged))
            continue

        # Validate example has required fields
        is_valid, errors = validate_example(action_type, example)
        if not is_valid:
            logger.warning(f"  Example {idx} invalid: {errors}")
            continue

        to_regenerate.append((idx, example))

    logger.info(f"  {action_type}: {len(examples)} total, {len(reused)} reused, {len(to_regenerate)} to regenerate")

    # Prepare result storage
    results = [None] * len(examples)
    successes = len(reused)
    failures = 0
    regenerated = 0

    # Add reused examples
    for idx, ex in reused:
        results[idx] = ex

    def process_single(idx_example: Tuple[int, Dict]) -> Tuple[int, Dict, bool]:
        """Process a single example."""
        idx, example = idx_example
        try:
            target = regenerate_target(client, action_type, example, model)
            updated = example.copy()
            updated['target'] = target
            updated['regenerated_at'] = datetime.now(timezone.utc).isoformat()
            return (idx, updated, True)
        except Exception as e:
            logger.error(f"    Error regenerating {idx}: {e}")
            return (idx, example, False)

    # Process in parallel
    if to_regenerate:
        completed = 0
        with ThreadPoolExecutor(max_workers=max_workers) as executor:
            futures = {executor.submit(process_single, item): item[0] for item in to_regenerate}

            for future in as_completed(futures):
                idx, updated, success = future.result()
                results[idx] = updated
                completed += 1

                if success:
                    successes += 1
                    regenerated += 1
                else:
                    failures += 1

                if completed % 20 == 0 or completed == len(to_regenerate):
                    logger.info(f"    Progress: {completed}/{len(to_regenerate)} ({regenerated} ok, {failures} err)")

                # Checkpoint
                if checkpoint_interval > 0 and completed % checkpoint_interval == 0:
                    checkpoint_results = [r for r in results if r is not None]
                    checkpoint_path = output_path.parent / f"{action_type}_checkpoint.json"
                    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
                    with open(checkpoint_path, 'w') as f:
                        json.dump(checkpoint_results, f, indent=2)
                    logger.info(f"    Checkpoint saved: {len(checkpoint_results)} examples")

    # Filter out None results
    final_results = [r for r in results if r is not None]

    # Save results
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, 'w') as f:
        json.dump(final_results, f, indent=2)

    logger.info(f"  Done: {successes} successes ({len(reused)} reused, {regenerated} regenerated), {failures} failures")

    return {
        'total': len(examples),
        'successes': successes,
        'failures': failures,
        'reused': len(reused),
        'regenerated': regenerated,
    }


def validate_action_file(action_type: str, input_path: Path, limit: Optional[int] = None) -> Dict[str, Any]:
    """Validate an action type file without calling API."""
    results = {
        'action_type': action_type,
        'file': str(input_path),
        'file_exists': input_path.exists(),
        'total_examples': 0,
        'valid_inputs': 0,
        'valid_targets': 0,
        'errors': [],
        'sample_prompts': [],
    }

    if not input_path.exists():
        results['errors'].append(f"File not found: {input_path}")
        return results

    try:
        with open(input_path, 'r') as f:
            examples = json.load(f)
    except json.JSONDecodeError as e:
        results['errors'].append(f"JSON decode error: {e}")
        return results

    if limit:
        examples = examples[:limit]

    results['total_examples'] = len(examples)

    for idx, example in enumerate(examples):
        # Validate input
        is_valid, errors = validate_example(action_type, example)
        if is_valid:
            results['valid_inputs'] += 1
        elif len(results['errors']) < 10:
            results['errors'].append(f"Example {idx}: {errors}")

        # Check existing target
        target = example.get('target', '')
        if is_valid_target(target, action_type):
            results['valid_targets'] += 1

        # Sample prompt
        if len(results['sample_prompts']) < 2 and is_valid:
            try:
                prompt = prepare_user_message(action_type, example)
                results['sample_prompts'].append({
                    'index': idx,
                    'prompt_preview': prompt[:500] + '...' if len(prompt) > 500 else prompt
                })
            except Exception as e:
                results['errors'].append(f"Example {idx}: prompt error: {e}")

    return results


# =============================================================================
# Main
# =============================================================================

def main():
    parser = argparse.ArgumentParser(
        description='Regenerate Phase 7 graph editing training targets',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Regenerate all action types
  python scripts/p7_regenerate_targets.py --all --input-dir data/p7_graph_editing_raw_v1/

  # Regenerate specific action type
  python scripts/p7_regenerate_targets.py --action-type propose_edge --limit 50

  # Dry run (validate without API calls)
  python scripts/p7_regenerate_targets.py --all --dry-run

  # Incremental mode (reuse existing + Phase 3 cached propose_edge targets)
  python scripts/p7_regenerate_targets.py --all --incremental --reuse-p3
        """
    )

    parser.add_argument('--action-type', type=str, choices=ACTION_TYPES,
                       help='Specific action type to regenerate')
    parser.add_argument('--all', action='store_true',
                       help='Regenerate all action types')
    parser.add_argument('--limit', type=int, default=None,
                       help='Limit examples per action type')
    parser.add_argument('--model', type=str, default='claude-sonnet-4-20250514',
                       help='Claude model to use')
    parser.add_argument('--input-dir', type=str, default='data/p7_graph_editing_raw_v1',
                       help='Input directory with raw samples')
    parser.add_argument('--output-dir', type=str, default='data/p7_graph_editing_samples_v1',
                       help='Output directory for regenerated samples')
    parser.add_argument('--workers', type=int, default=10,
                       help='Number of concurrent workers')
    parser.add_argument('--incremental', action='store_true',
                       help='Reuse existing valid targets')
    parser.add_argument('--existing-dir', type=str, default=None,
                       help='Path to existing regenerated data (for incremental)')
    parser.add_argument('--reuse-p3', action='store_true',
                       help='Reuse Phase 3 propose_edge targets when possible (reduces Claude calls)')
    parser.add_argument('--p3-path', type=str, default=None,
                       help='Optional path to Phase 3 regenerated_checkpoint.checkpoint.json')
    parser.add_argument('--checkpoint-interval', type=int, default=100,
                       help='Save checkpoint every N examples')
    parser.add_argument('--dry-run', action='store_true',
                       help='Validate without API calls')

    args = parser.parse_args()

    if not args.action_type and not args.all:
        parser.error('Must specify --action-type or --all')

    if args.incremental and not args.existing_dir and not args.reuse_p3:
        parser.error('--incremental requires --existing-dir and/or --reuse-p3')

    input_dir = Path(args.input_dir)
    output_dir = Path(args.output_dir)
    existing_dir = Path(args.existing_dir) if args.existing_dir else None
    p3_path = Path(args.p3_path) if args.p3_path else None

    action_types = ACTION_TYPES if args.all else [args.action_type]

    # Dry run mode
    if args.dry_run:
        print("=" * 70)
        print("DRY-RUN MODE: Validating data compatibility")
        print("=" * 70)
        print(f"  Input directory: {input_dir}")
        print(f"  Action types: {action_types}")
        print()

        total_examples = 0
        total_valid_inputs = 0
        total_valid_targets = 0

        for action_type in action_types:
            input_path = input_dir / f"{action_type}.json"
            print(f"\n--- Validating: {action_type} ---")

            validation = validate_action_file(action_type, input_path, args.limit)

            if not validation['file_exists']:
                print(f"  [SKIP] File not found")
                continue

            total_examples += validation['total_examples']
            total_valid_inputs += validation['valid_inputs']
            total_valid_targets += validation['valid_targets']

            invalid = validation['total_examples'] - validation['valid_inputs']
            status = "OK" if invalid == 0 else "WARNINGS"

            print(f"  [{status}] {validation['total_examples']} examples")
            print(f"  Valid inputs: {validation['valid_inputs']}")
            print(f"  Already valid targets: {validation['valid_targets']}")
            print(f"  Need regeneration: {validation['valid_inputs'] - validation['valid_targets']}")

            if validation['errors']:
                print(f"  Errors:")
                for err in validation['errors'][:5]:
                    print(f"    - {err}")

            if validation['sample_prompts']:
                print(f"\n  Sample prompt (example {validation['sample_prompts'][0]['index']}):")
                print("  " + "-" * 50)
                for line in validation['sample_prompts'][0]['prompt_preview'].split('\n')[:8]:
                    print(f"  | {line[:75]}")
                print("  " + "-" * 50)

        print("\n" + "=" * 70)
        print("DRY-RUN SUMMARY")
        print("=" * 70)
        print(f"  Total examples: {total_examples}")
        print(f"  Valid inputs: {total_valid_inputs}")
        print(f"  Already valid targets: {total_valid_targets}")
        print(f"  Need regeneration: {total_valid_inputs - total_valid_targets}")
        print("=" * 70)
        return

    # Normal mode - regenerate
    api_key = os.getenv('ANTHROPIC_API_KEY')
    if not api_key:
        raise ValueError("ANTHROPIC_API_KEY environment variable not set")

    if anthropic is None:
        raise ImportError("anthropic package not installed. Run: pip install anthropic")

    client = anthropic.Anthropic(api_key=api_key)

    print(f"Regenerating Phase 7 graph editing targets")
    print(f"  Action types: {action_types}")
    print(f"  Model: {args.model}")
    print(f"  Input: {input_dir}")
    print(f"  Output: {output_dir}")
    if args.incremental:
        print(f"  Incremental mode: ON (reusing from {existing_dir})")

    total_stats = {'total': 0, 'successes': 0, 'failures': 0, 'reused': 0, 'regenerated': 0}

    for action_type in action_types:
        input_path = input_dir / f"{action_type}.json"
        output_path = output_dir / f"{action_type}.json"
        existing_path = existing_dir / f"{action_type}.json" if existing_dir else None

        if not input_path.exists():
            print(f"\n  Skipping {action_type}: {input_path} not found")
            continue

        print(f"\n--- Processing: {action_type} ---")

        stats = process_action_type_file(
            client, action_type, input_path, output_path,
            limit=args.limit,
            model=args.model,
            max_workers=args.workers,
            incremental=args.incremental,
            existing_path=existing_path,
            reuse_p3=args.reuse_p3,
            p3_path=p3_path,
            checkpoint_interval=args.checkpoint_interval,
        )

        for key in total_stats:
            total_stats[key] += stats.get(key, 0)

    print(f"\n{'=' * 60}")
    print(f"TOTAL: {total_stats['successes']} successes, {total_stats['failures']} failures")
    print(f"  Reused: {total_stats['reused']}, Regenerated: {total_stats['regenerated']}")
    if total_stats['total'] > 0:
        reuse_pct = (total_stats['reused'] / total_stats['total']) * 100
        print(f"  Reuse rate: {reuse_pct:.1f}%")
    print(f"Output saved to: {output_dir}")
    print("=" * 60)


if __name__ == '__main__':
    main()
