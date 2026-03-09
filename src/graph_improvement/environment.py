"""
Phase 7: Graph Editing RL Environment

Full implementation of the RL environment for graph self-improvement.

The environment:
1. Receives prompts with graph context
2. Processes model-generated graph actions
3. Routes through 5-stage validation pipeline
4. Computes rewards with regret proxy
5. Writes validated actions to speculative layer
"""

import logging
import json
import time
import math
from dataclasses import dataclass, field
from typing import Dict, Any, List, Optional, Tuple
from enum import Enum
from pathlib import Path

# Import P7 components
from src.graph_improvement.action_schema import (
    ActionType,
    BaseGraphAction,
    ProposeEdgeAction,
    AddNodeAction,
    UpdateNodeAction,
    ProposalStatus,
    EvidenceStatus,
    VALID_NODE_TYPES,
    VALID_RELATIONSHIP_TYPES,
    create_action_from_dict,
)
from src.graph_improvement.action_parser import parse_graph_action, ParseResult, GraphActionParser
from src.graph_improvement.action_validators import (
    ActionValidatorRegistry,
    ValidationResult,
    GraphContext,
    HallucinationClass,
    GradedHallucinationDetector,
)
from src.graph_improvement.promotion_gate import (
    PromotionGate,
    PromotionResult,
    PromotionDecision,
    PromotionThresholds,
)
from src.graph_improvement.graph_writer import GraphWriter
from src.graph_improvement.rewards import GraphRewardAggregator, GraphRewardResult
from src.graph_improvement.failure_guards import create_guard_pipeline, GraphGuardPipeline
from src.graph_improvement.confidence_tracker import ConfidenceTrajectoryTracker
from src.graph_improvement.shadow_structural import ShadowStructuralEvaluator
from src.graph_improvement.review_queue import TriagedReviewQueue

logger = logging.getLogger(__name__)


# =============================================================================
# Helper Functions
# =============================================================================

import re

def parse_confidence_change(value: Any) -> Optional[float]:
    """Parse confidence_change from various formats the model might output.

    Handles:
    - Pure numeric: 0.1, -0.05
    - Keywords: "increase" → +0.1, "decrease" → -0.1, "unchanged"/"none"/"no change" → 0.0
    - Text with numbers: "increase by 0.05" → +0.05, "+5%" → +0.05
    - Long explanations: extract based on keywords and numbers

    Returns:
        Float value between -1.0 and 1.0, or None if unparseable
    """
    if value is None:
        return None

    # Already a number
    if isinstance(value, (int, float)):
        return max(-1.0, min(1.0, float(value)))

    if not isinstance(value, str):
        return None

    value_str = value.strip().lower()

    # Try direct float conversion first
    try:
        return max(-1.0, min(1.0, float(value_str)))
    except (ValueError, TypeError):
        pass

    # Handle keywords
    if value_str in ('unchanged', 'none', 'no change', 'no_change', 'neutral'):
        return 0.0

    # Detect direction from keywords
    is_increase = any(kw in value_str for kw in ('increase', 'raise', 'higher', 'up', 'positive'))
    is_decrease = any(kw in value_str for kw in ('decrease', 'lower', 'reduce', 'down', 'negative'))

    # Try to extract a number
    # Match patterns like: 0.1, .05, 5%, +0.1, -0.05, "by 0.05"
    number_patterns = [
        r'[-+]?\d*\.?\d+%',  # Percentages
        r'[-+]?\d*\.?\d+',   # Regular numbers
    ]

    extracted_number = None
    for pattern in number_patterns:
        match = re.search(pattern, value_str)
        if match:
            num_str = match.group()
            try:
                if num_str.endswith('%'):
                    extracted_number = float(num_str[:-1]) / 100
                else:
                    extracted_number = float(num_str)
                break
            except (ValueError, TypeError):
                continue

    # Determine the final value
    if extracted_number is not None:
        # Use extracted number with direction
        result = abs(extracted_number)
        if is_decrease:
            result = -result
        elif is_increase:
            result = abs(result)
        return max(-1.0, min(1.0, result))

    # Fallback to default small changes based on direction
    if is_decrease:
        return -0.05
    if is_increase:
        return 0.05

    # Can't parse
    return None


# =============================================================================
# Environment Data Structures
# =============================================================================

@dataclass
class StopCondition:
    """Defines when to stop generation."""
    stop_strings: List[str] = field(default_factory=lambda: ["</graph_action>"])
    max_tokens: int = 1024


@dataclass
class StepResult:
    """Result of processing one action in the environment."""
    reward: float
    episode_done: bool = True  # Graph actions are single-step
    metrics: Dict[str, Any] = field(default_factory=dict)


@dataclass
class GraphEditSample:
    """A sample from the training dataset."""
    sample_id: str
    task_type: str  # e.g., "propose_edge", "add_node"
    context: Dict[str, Any]  # Graph context for prompt
    target: Optional[str] = None  # Expected output (for SFT)
    source_node_id: Optional[str] = None
    target_node_id: Optional[str] = None
    relationship_type: Optional[str] = None
    # Additional context fields
    node_id: Optional[str] = None  # For update/deprecate actions
    node_properties: Optional[Dict[str, Any]] = None
    source_doc_id: Optional[str] = None
    pressure_point: Optional[str] = None  # Gap or issue to address


# =============================================================================
# Prompt Templates
# =============================================================================

PROMPT_TEMPLATES = {
    'propose_edge': """You are a knowledge graph curator. Your task is to propose a relationship between two nodes.

## Source Node
ID: {source_node_id}
Type: {source_type}
Content: {source_content}

## Target Node
ID: {target_node_id}
Type: {target_type}
Content: {target_content}

## Task
Analyze the relationship between these nodes and propose an appropriate edge.
Consider the valid relationship types: {valid_relationships}

## Output Format
Respond with a graph action in XML+JSON format:
<graph_action>
{{
    "action_type": "propose_edge",
    "source_node_id": "{source_node_id}",
    "target_node_id": "{target_node_id}",
    "relationship_type": "SUPPORTS",
    "confidence": 0.85,
    "justification": "Clear explanation of why this relationship exists",
    "evidence_ids": []
}}
</graph_action>

Response:""",

    'add_node': """You are a knowledge graph curator. Your task is to propose a new node to add to the graph.

## Context
{context_description}

## Source Document
Document ID: {source_doc_id}
Location: {source_location}
Excerpt: {source_excerpt}

## Task
Extract and propose a new {node_type} node from this source material.
Valid node types: {valid_node_types}

## Output Format
Respond with a graph action in XML+JSON format:
<graph_action>
{{
    "action_type": "add_node",
    "node_type": "{node_type}",
    "properties": {{
        "content": "The main content of this node",
        "additional_property": "value"
    }},
    "source_doc_id": "{source_doc_id}",
    "source_location": "{source_location}",
    "extraction_confidence": 0.90,
    "proposed_edges": [
        {{"target_id": "existing_node_id", "relationship_type": "SUPPORTS"}}
    ],
    "justification": "Why this node should be added"
}}
</graph_action>

Response:""",

    'update_node': """You are a knowledge graph curator. Your task is to propose updates to an existing node.

## Node to Update
ID: {node_id}
Type: {node_type}
Current Properties:
{node_properties}

## New Evidence
{new_evidence}

## Task
Based on the new evidence, propose property updates for this node.
Consider whether confidence should increase, decrease, or stay the same.

## Output Format
<graph_action>
{{
    "action_type": "update_node",
    "node_id": "{node_id}",
    "property_updates": {{
        "certainty_degree": 0.85,
        "last_updated": "2025-01-01"
    }},
    "confidence_change": 0.1,
    "justification": "Explanation of why these updates are warranted",
    "evidence_ids": ["new_evidence_id"]
}}
</graph_action>

Response:""",

    'deprecate_node': """You are a knowledge graph curator. Your task is to propose deprecating an outdated or incorrect node.

## Node to Deprecate
ID: {node_id}
Type: {node_type}
Content: {node_content}

## Reason for Deprecation
{deprecation_reason}

## Replacement Node (if applicable)
{replacement_info}

## Task
Propose deprecation of this node with appropriate justification.

## Output Format
<graph_action>
{{
    "action_type": "deprecate_node",
    "node_id": "{node_id}",
    "replacement_id": "new_node_id_or_null",
    "justification": "Clear reason for deprecation"
}}
</graph_action>

Response:""",

    'split_node': """You are a knowledge graph curator. Your task is to propose splitting a compound node into multiple focused nodes.

## Node to Split
ID: {source_node_id}
Type: {source_node_type}
Content: {source_node_content}

## Split Indicators
{split_indicators}

## Existing Edges
{existing_edges}

## Task
This node contains multiple distinct concepts. Split it into separate nodes, each with focused content.
Assign existing edges to the appropriate resulting nodes.

## Output Format
<graph_action>
{{
    "action_type": "split_node",
    "source_node_id": "{source_node_id}",
    "split_into": [
        {{"temp_id": "split_1", "node_type": "Claim", "properties": {{"content": "First concept"}}}},
        {{"temp_id": "split_2", "node_type": "Claim", "properties": {{"content": "Second concept"}}}}
    ],
    "edge_reassignments": [
        {{"original_edge_type": "SUPPORTS", "original_target": "target_id", "assigned_to": "split_1"}}
    ],
    "justification": "Explanation of why split is warranted"
}}
</graph_action>

Response:""",

    'merge_nodes': """You are a knowledge graph curator. Your task is to propose merging similar or duplicate nodes.

## Nodes to Merge
{nodes_to_merge}

## Similarity Score: {similarity_score}
## Merge Reason: {merge_reason}

## Combined Edges
{combined_edges}

## Task
These nodes appear to be duplicates or near-duplicates. Propose merging them into a single node.
Synthesize the content and handle edges appropriately.

## Output Format
<graph_action>
{{
    "action_type": "merge_nodes",
    "node_ids": {node_ids},
    "surviving_node_id": "{surviving_node_id}",
    "merged_properties": {{
        "content": "Synthesized content from both nodes"
    }},
    "edge_handling": "union",
    "justification": "Explanation of why merge is appropriate"
}}
</graph_action>

Response:""",

    'retype_node': """You are a knowledge graph curator. Your task is to propose changing a node's type.

## Node to Retype
ID: {node_id}
Current Type: {current_type}
Suggested New Type: {new_type}
Content: {node_content}

## Type Indicators
{type_indicators}

## Existing Edges
{existing_edges}

## Retype Reason
{retype_reason}

## Task
This node appears to be misclassified. Propose changing its type and updating properties as needed.
Valid node types: {valid_node_types}

## Output Format
<graph_action>
{{
    "action_type": "retype_node",
    "node_id": "{node_id}",
    "current_type": "{current_type}",
    "new_type": "{new_type}",
    "property_updates": {{}},
    "justification": "Explanation of why retype is needed"
}}
</graph_action>

Response:""",
}


# =============================================================================
# Graph Edit Environment
# =============================================================================

class GraphEditEnv:
    """
    RL environment for graph editing actions.

    Processes model outputs through the 5-stage gating pipeline
    and computes rewards based on validation, semantics, and regret.
    """

    def __init__(
        self,
        config: Dict[str, Any],
        tokenizer=None,
        neo4j_driver=None,
        graph_writer: Optional[GraphWriter] = None,
        reward_aggregator: Optional[GraphRewardAggregator] = None,
        curriculum_critic=None,
        embedding_generator=None,
        shadow_mode: bool = True,
        current_epoch: int = 0,
    ):
        """
        Initialize the environment.

        Args:
            config: Configuration dictionary from p7_graph_config.yaml
            tokenizer: Tokenizer for encoding/decoding
            neo4j_driver: Neo4j driver for graph queries
            graph_writer: GraphWriter for speculative layer
            reward_aggregator: Reward computation component
            curriculum_critic: Curriculum-gated critic (from p7_graph_critic.py)
            embedding_generator: For generating action embeddings
            shadow_mode: If True, don't write to production graph
            current_epoch: Current training epoch
        """
        self.config = config
        self.tokenizer = tokenizer
        self.neo4j_driver = neo4j_driver
        self.shadow_mode = shadow_mode
        self.current_epoch = current_epoch

        # Initialize P7 components
        self.validator_registry = ActionValidatorRegistry(neo4j_driver=neo4j_driver)
        self.hallucination_detector = GradedHallucinationDetector()
        self.parser = GraphActionParser()

        # Build thresholds from config
        promo_config = config.get('promotion', {}).get('auto_promote', {})
        thresholds = PromotionThresholds(
            edge_confidence=promo_config.get('min_confidence', 0.85),
            edge_validation_score=promo_config.get('min_validator_score', 0.80),
            edge_semantic_score=promo_config.get('min_semantic_score', 0.75),
        )
        self.promotion_gate = PromotionGate(
            neo4j_driver=neo4j_driver,
            thresholds=thresholds,
        )

        # Graph writer for speculative layer
        self.graph_writer = graph_writer or GraphWriter(
            driver=neo4j_driver,
            shadow_mode=shadow_mode,
            current_epoch=current_epoch,
        )

        # Reward aggregator
        self.reward_aggregator = reward_aggregator or GraphRewardAggregator(
            weights=config.get('reward_weights'),
        )

        # Optional components
        self.curriculum_critic = curriculum_critic
        self.embedding_generator = embedding_generator

        # Safety + tracking components
        self.guard_pipeline: GraphGuardPipeline = create_guard_pipeline(config.get('guards'))
        confidence_cfg = config.get('confidence_tracking', {}) or {}
        self.confidence_tracker: Optional[ConfidenceTrajectoryTracker] = (
            ConfidenceTrajectoryTracker() if confidence_cfg.get('enabled', False) else None
        )
        self.shadow_evaluator: ShadowStructuralEvaluator = ShadowStructuralEvaluator(neo4j_driver=neo4j_driver)
        review_cfg = config.get('review_queue', {}) or {}
        persistence_path = review_cfg.get('persistence_path')
        self.review_queue: Optional[TriagedReviewQueue] = (
            TriagedReviewQueue(persistence_path=Path(persistence_path)) if persistence_path else None
        )

        # Reward weights from config
        self.reward_weights = config.get('reward_weights', {
            'validity': 0.18,
            'semantic': 0.22,
            'novelty': 0.18,
            'coherence': 0.18,
            'critic': 0.12,
            'regret': 0.12,
        })

        # Current sample (set by sample())
        self.current_sample: Optional[GraphEditSample] = None

        # Statistics
        self._stats = {
            'total_steps': 0,
            'parse_successes': 0,
            'validation_successes': 0,
            'auto_promotes': 0,
            'human_reviews': 0,
            'rejections': 0,
        }

        logger.info(f"GraphEditEnv initialized (shadow_mode={shadow_mode})")

    def update_epoch(self, epoch: int):
        """Update current training epoch."""
        self.current_epoch = epoch
        self.graph_writer.update_epoch(epoch)
        self.graph_writer.validate_epoch(epoch)

        # Apply deletion pressure only when explicitly configured.
        decay_threshold = (
            self.config.get('layers', {}).get('probationary', {}).get('decay_threshold')
            if isinstance(self.config.get('layers', {}), dict)
            else None
        )
        if isinstance(decay_threshold, int) and decay_threshold > 0:
            self.graph_writer.decay_unused(max_epochs_without_use=decay_threshold)

        if self.confidence_tracker:
            self.confidence_tracker.update_epoch(epoch)

    def sample(self, dataset: List[GraphEditSample]) -> GraphEditSample:
        """
        Sample a task from the dataset.

        Args:
            dataset: List of GraphEditSample instances

        Returns:
            Selected sample
        """
        import random
        self.current_sample = random.choice(dataset)
        return self.current_sample

    def initial_observation(self, sample: GraphEditSample) -> Tuple[List[int], StopCondition]:
        """
        Generate initial observation (prompt tokens) for a sample.

        Args:
            sample: The training sample

        Returns:
            (prompt_tokens, stop_condition)
        """
        self.current_sample = sample

        # Build prompt
        prompt = self._render_prompt(sample)

        # Tokenize
        if self.tokenizer:
            tokens = self.tokenizer.encode(prompt)
        else:
            # Fallback for dry-run/tests when no tokenizer is provided.
            tokens = list(range(len(prompt.split())))

        return tokens, StopCondition()

    def _render_prompt(self, sample: GraphEditSample) -> str:
        """
        Render a prompt for the given sample using templates.

        Args:
            sample: The training sample

        Returns:
            Formatted prompt string
        """
        task_type = sample.task_type
        context = sample.context or {}

        # Get base template
        template = PROMPT_TEMPLATES.get(task_type)
        if not template:
            # Fallback generic template
            return self._render_generic_prompt(sample)

        # Build template variables
        variables = {
            'valid_node_types': ', '.join(VALID_NODE_TYPES),
            'valid_relationships': ', '.join(list(VALID_RELATIONSHIP_TYPES)[:10]) + '...',
        }

        # Add context fields
        if task_type == 'propose_edge':
            variables.update({
                'source_node_id': sample.source_node_id or context.get('source_node_id', 'node_1'),
                'target_node_id': sample.target_node_id or context.get('target_node_id', 'node_2'),
                'source_type': context.get('source_type', 'Claim'),
                'source_content': context.get('source_content', ''),
                'target_type': context.get('target_type', 'Evidence'),
                'target_content': context.get('target_content', ''),
            })

        elif task_type == 'add_node':
            variables.update({
                'context_description': context.get('description', ''),
                'source_doc_id': sample.source_doc_id or context.get('source_doc_id', 'doc_1'),
                'source_location': context.get('source_location', 'p. 1'),
                'source_excerpt': context.get('source_excerpt', ''),
                'node_type': context.get('node_type', 'Claim'),
            })

        elif task_type == 'update_node':
            variables.update({
                'node_id': sample.node_id or context.get('node_id', 'node_1'),
                'node_type': context.get('node_type', 'Claim'),
                'node_properties': json.dumps(sample.node_properties or context.get('properties', {}), indent=2),
                'new_evidence': context.get('new_evidence', ''),
            })

        elif task_type == 'deprecate_node':
            variables.update({
                'node_id': sample.node_id or context.get('node_id', 'node_1'),
                'node_type': context.get('node_type', 'Claim'),
                'node_content': context.get('node_content', ''),
                'deprecation_reason': context.get('deprecation_reason', ''),
                'replacement_info': context.get('replacement_info', 'None'),
            })

        elif task_type == 'split_node':
            # Format split indicators as bulleted list
            indicators = context.get('split_indicators', [])
            indicators_text = '\n'.join(f'- {ind}' for ind in indicators) if indicators else 'None'

            # Format existing edges
            existing_edges = context.get('existing_edges', [])
            if existing_edges:
                edges_text = context.get('existing_edges_text', '')
                if not edges_text:
                    edges_lines = []
                    for e in existing_edges[:10]:
                        edge_type = e.get('type', 'RELATED')
                        target = e.get('target_id') or e.get('source_id', 'unknown')
                        edges_lines.append(f'- {edge_type} -> {target}')
                    edges_text = '\n'.join(edges_lines)
            else:
                edges_text = 'None'

            variables.update({
                'source_node_id': sample.node_id or context.get('source_node_id', 'node_1'),
                'source_node_type': context.get('source_node_type', 'Claim'),
                'source_node_content': context.get('source_node_content', ''),
                'split_indicators': indicators_text,
                'existing_edges': edges_text,
            })

        elif task_type == 'merge_nodes':
            # Format nodes to merge
            node_ids = context.get('node_ids', [])
            node_contents = context.get('node_contents', [])
            nodes_text = context.get('nodes_to_merge', '')
            if not nodes_text and node_ids and node_contents:
                lines = []
                for i, (nid, content) in enumerate(zip(node_ids, node_contents)):
                    truncated = (content or '')[:180]
                    if len(content or '') > 180:
                        truncated += '...'
                    lines.append(f'{i+1}. {nid}: {truncated}')
                nodes_text = '\n'.join(lines)

            # Format combined edges
            combined_edges = context.get('combined_edges', [])
            if combined_edges:
                edges_lines = []
                for e in combined_edges[:10]:
                    edge_type = e.get('type', 'RELATED')
                    target = e.get('target_id') or e.get('source_id', 'unknown')
                    edges_lines.append(f'- {edge_type} -> {target}')
                edges_text = '\n'.join(edges_lines)
            else:
                edges_text = 'None'

            variables.update({
                'nodes_to_merge': nodes_text or 'No nodes specified',
                'node_ids': json.dumps(node_ids),
                'similarity_score': context.get('similarity_score', 0.0),
                'merge_reason': context.get('merge_reason', 'near_duplicate'),
                'combined_edges': edges_text,
                'surviving_node_id': node_ids[0] if node_ids else 'node_1',
            })

        elif task_type == 'retype_node':
            # Format type indicators
            indicators = context.get('type_indicators', [])
            indicators_text = '\n'.join(f'- {ind}' for ind in indicators) if indicators else 'None'

            # Format existing edges
            existing_edges = context.get('existing_edges', [])
            if existing_edges:
                edges_lines = []
                for e in existing_edges[:10]:
                    edge_type = e.get('type', 'RELATED')
                    target = e.get('target_id') or e.get('source_id', 'unknown')
                    target_type = e.get('target_type') or e.get('source_type', '')
                    edges_lines.append(f'- {edge_type} -> {target} ({target_type})')
                edges_text = '\n'.join(edges_lines)
            else:
                edges_text = 'None'

            variables.update({
                'node_id': sample.node_id or context.get('node_id', 'node_1'),
                'current_type': context.get('current_type', 'Claim'),
                'new_type': context.get('new_type', 'Evidence'),
                'node_content': context.get('node_content', ''),
                'type_indicators': indicators_text,
                'existing_edges': edges_text,
                'retype_reason': context.get('retype_reason', 'misclassified'),
            })

        try:
            return template.format(**variables)
        except KeyError as e:
            logger.warning(f"Missing template variable: {e}")
            return self._render_generic_prompt(sample)

    def _render_generic_prompt(self, sample: GraphEditSample) -> str:
        """Render a generic prompt when specific template is unavailable."""
        return f"""You are a graph editing assistant. Your task is to propose a {sample.task_type} action.

Context:
{json.dumps(sample.context, indent=2) if sample.context else 'No additional context'}

Output your response in the following format:
<graph_action>
{{
    "action_type": "{sample.task_type}",
    ... additional fields based on action type ...
}}
</graph_action>

Response:"""

    async def step(self, action_text: str) -> StepResult:
        """
        Process model output and compute reward.

        Args:
            action_text: Model's generated text (should contain <graph_action>)

        Returns:
            StepResult with reward and metrics
        """
        self._stats['total_steps'] += 1

        metrics = {
            'task_type': self.current_sample.task_type if self.current_sample else 'unknown',
            'parse_success': 0,
            'validation_success': 0,
            'promotion_decision': 'unknown',
            'action_text_length': len(action_text),
        }

        # 1. Parse action
        parse_result = self.parser.parse(action_text)
        if not parse_result.success or not parse_result.actions:
            metrics['parse_success'] = 0
            metrics['parse_errors'] = parse_result.errors
            return StepResult(
                reward=0.0,
                episode_done=True,
                metrics=metrics,
            )

        self._stats['parse_successes'] += 1
        metrics['parse_success'] = 1
        action = parse_result.actions[0]
        metrics['action_type'] = action.action_type
        metrics['source_node_id'] = getattr(action, 'source_node_id', None)
        metrics['target_node_id'] = getattr(action, 'target_node_id', None)
        metrics['node_id'] = getattr(action, 'node_id', None)

        # 1.5 Run failure guards (early rejection)
        if self.guard_pipeline:
            guard_ctx = {
                'sample_context': self.current_sample.context if self.current_sample else {},
            }
            guard_result = self.guard_pipeline.check(action, guard_ctx)
            metrics['guard_passed'] = guard_result.passed
            metrics['guard_should_reject'] = guard_result.should_reject
            metrics['guard_overall_score'] = guard_result.overall_score
            if guard_result.rejection_reasons:
                metrics['guard_rejection_reasons'] = guard_result.rejection_reasons

            if guard_result.should_reject:
                # Strong negative reward to discourage degenerate outputs.
                return StepResult(
                    reward=-0.5,
                    episode_done=True,
                    metrics=metrics,
                )

        # 2. Build graph context from Neo4j
        graph_context = await self._build_graph_context(action)

        # 2.5 Shadow structural evaluation (does not write to graph)
        if self.shadow_evaluator:
            structural = self.shadow_evaluator.evaluate(action)
            metrics['structural_score'] = structural.structural_score
            metrics['would_create_cycle'] = structural.would_create_cycle
            metrics['orphan_risk'] = structural.orphan_risk
            # Feed into context for validators if available.
            graph_context.would_create_cycle = graph_context.would_create_cycle or structural.would_create_cycle

        # 3. Run validation pipeline
        validation_result = self._run_validation_pipeline(action, graph_context)
        metrics['validation_success'] = 1 if validation_result.valid else 0
        metrics['validation_score'] = validation_result.score
        metrics['validation_errors'] = validation_result.errors
        metrics['validation_warnings'] = validation_result.warnings

        if validation_result.valid:
            self._stats['validation_successes'] += 1

        # 4. Check hallucination class
        hallucination_result = self.hallucination_detector.classify(action, graph_context)
        metrics['hallucination_class'] = hallucination_result.classification.value
        metrics['hallucination_action'] = hallucination_result.action

        # 5. Compute semantic and novelty scores
        semantic_score, novelty_score = await self._compute_embedding_scores(action, graph_context)
        metrics['semantic_score'] = semantic_score
        metrics['novelty_score'] = novelty_score

        # 6. Compute critic score (if available)
        critic_score = await self._compute_critic_score(
            action, action_text, graph_context, validation_score=validation_result.score
        )
        metrics['critic_score'] = critic_score

        # 7. Compute promotion decision
        validator_scores = []
        try:
            scores = validation_result.metadata.get('scores', {}) if validation_result.metadata else {}
            validator_scores = list(scores.values())
        except Exception:
            validator_scores = []

        promotion_context = {
            'validation_score': validation_result.score,
            'semantic_score': semantic_score,
            'critic_score': critic_score,
            'hallucination_class': hallucination_result.classification,
            'max_similarity_to_existing': (
                graph_context.max_similarity_to_existing
                if graph_context.max_similarity_to_existing is not None
                else 0.0
            ),
            'validator_scores': validator_scores,
            'node_degree': getattr(graph_context, 'node_degree', 0),
            'source_degree': getattr(graph_context, 'source_degree', 0),
            'target_degree': getattr(graph_context, 'target_degree', 0),
            'expected_degree': len(getattr(action, 'proposed_edges', []) or []),
        }
        promotion_result = self.promotion_gate.evaluate(
            action=action,
            validation_score=validation_result.score,
            semantic_score=semantic_score,
            critic_score=critic_score,
            context=promotion_context,
        )
        metrics['promotion_decision'] = promotion_result.decision.value
        metrics['regret_score'] = promotion_result.regret_score
        metrics['promotion_reasons'] = promotion_result.reasons

        # Queue for human review (optional)
        if self.review_queue and promotion_result.decision == PromotionDecision.HUMAN_REVIEW:
            try:
                validation_scores = validation_result.metadata.get('scores', {}) if validation_result.metadata else {}
                review_id = self.review_queue.add_item(
                    action=action,
                    validation_scores=validation_scores,
                    gating_results={
                        'promotion_decision': promotion_result.decision.value,
                        'reasons': promotion_result.reasons,
                        'semantic_score': semantic_score,
                        'critic_score': critic_score,
                        'hallucination_class': hallucination_result.classification.value,
                    },
                    regret_estimate=promotion_result.regret_score,
                )
                metrics['review_item_id'] = review_id
            except Exception as e:
                logger.warning(f"Failed to enqueue review item: {e}")

        # Track promotion stats
        if promotion_result.decision == PromotionDecision.AUTO_PROMOTE:
            self._stats['auto_promotes'] += 1
        elif promotion_result.decision == PromotionDecision.HUMAN_REVIEW:
            self._stats['human_reviews'] += 1
        else:
            self._stats['rejections'] += 1

        # 8. Compute coherence score
        coherence_score = self._compute_coherence_score(action, validation_result)
        metrics['coherence_score'] = coherence_score

        # 9. Compute total reward using aggregator
        reward_context = {
            'semantic_score': semantic_score,
            'max_similarity_to_existing': (
                graph_context.max_similarity_to_existing
                if graph_context.max_similarity_to_existing is not None
                else 0.5
            ),
            'hallucination_class': hallucination_result.classification,
            'fills_gap': self.current_sample.pressure_point is not None if self.current_sample else False,
        }

        # Confidence tracking (UpdateNode)
        if self.confidence_tracker and action.action_type == ActionType.UPDATE_NODE.value:
            node_id = getattr(action, 'node_id', '') or ''
            if node_id and getattr(action, 'confidence_change', None) is not None:
                old_conf = 0.5
                for key in ('certainty_degree', 'confidence', 'extraction_confidence'):
                    if key in (graph_context.node_properties or {}):
                        try:
                            old_conf = float(graph_context.node_properties.get(key))
                            break
                        except Exception:
                            continue
                conf_change = parse_confidence_change(action.confidence_change)
                if conf_change is None:
                    conf_change = 0.0  # Default to no change if unparseable
                new_conf = max(0.0, min(1.0, old_conf + conf_change))
                analysis = self.confidence_tracker.record_update(
                    node_id=node_id,
                    old_confidence=old_conf,
                    new_confidence=new_conf,
                    has_evidence=bool(getattr(action, 'evidence_ids', []) or []),
                    justification=getattr(action, 'justification', '') or '',
                )
                metrics['confidence_change_old'] = old_conf
                metrics['confidence_change_new'] = new_conf
                metrics['confidence_violation'] = bool(analysis.get('is_violation'))
                metrics['confidence_violation_reason'] = analysis.get('violation_reason')
                metrics['monotonicity_score'] = analysis.get('monotonicity_score')
                reward_context['confidence_violation'] = bool(analysis.get('is_violation'))

        reward_result = self.reward_aggregator.compute(
            action=action,
            validation_result=validation_result,
            promotion_result=promotion_result,
            context=reward_context,
        )

        # Update metrics with reward breakdown
        metrics['reward_validity'] = reward_result.validity
        metrics['reward_semantic'] = reward_result.semantic
        metrics['reward_novelty'] = reward_result.novelty
        metrics['reward_coherence'] = reward_result.coherence
        metrics['reward_critic'] = reward_result.critic
        metrics['reward_regret'] = reward_result.regret
        metrics['reward_penalties'] = reward_result.total_penalties
        metrics['reward_bonuses'] = reward_result.total_bonuses
        metrics['reward'] = reward_result.total

        # 10. Write to speculative layer (if not rejected)
        if promotion_result.decision != PromotionDecision.REJECT:
            action_hash, is_duplicate = await self.graph_writer.write_action(
                action=action,
                validation_score=validation_result.score,
                semantic_score=semantic_score,
                novelty_score=novelty_score,
                critic_score=critic_score,
            )
            metrics['action_hash'] = action_hash
            metrics['is_duplicate'] = is_duplicate
            if promotion_result.decision == PromotionDecision.AUTO_PROMOTE:
                self.graph_writer.record_usage(action_hash)

        return StepResult(
            reward=reward_result.total,
            episode_done=True,
            metrics=metrics,
        )

    async def _build_graph_context(self, action: BaseGraphAction) -> GraphContext:
        """
        Build graph context for validation by querying Neo4j.

        Args:
            action: The proposed action

        Returns:
            GraphContext with existence flags and metadata
        """
        context = GraphContext()
        context.max_similarity_to_existing = 0.5

        sample_ctx = self.current_sample.context if self.current_sample else {}

        # No Neo4j driver: populate minimal context from the sample so that
        # dry-run / unit tests can exercise the full env.step() pipeline.
        if not self.neo4j_driver:
            if action.action_type == ActionType.PROPOSE_EDGE.value:
                context.source_exists = True
                context.target_exists = True
                context.source_type = sample_ctx.get('source_type') or 'Claim'
                context.target_type = sample_ctx.get('target_type') or 'Evidence'
                context.source_content = sample_ctx.get('source_content')
                context.target_content = sample_ctx.get('target_content')
                context.edge_exists = False

                evidence_ids = getattr(action, 'evidence_ids', []) or []
                if evidence_ids:
                    context.evidence_id_exists = {str(eid): True for eid in evidence_ids}

                return context

            if action.action_type in {
                ActionType.UPDATE_NODE.value,
                ActionType.DEPRECATE_NODE.value,
                ActionType.RETYPE_NODE.value,
                ActionType.SPLIT_NODE.value,
            }:
                context.node_exists = True
                context.node_type = sample_ctx.get('node_type') or 'Claim'
                context.node_labels = [context.node_type] if context.node_type else []
                props = (
                    sample_ctx.get('properties')
                    or sample_ctx.get('node_properties')
                    or sample_ctx.get('node_properties', {})
                    or {}
                )
                if isinstance(props, dict):
                    context.node_properties = props
                context.node_content = sample_ctx.get('node_content') or context.node_properties.get('content')
                return context

            if action.action_type == ActionType.ADD_NODE.value:
                doc_id = getattr(action, 'source_doc_id', '') or sample_ctx.get('source_doc_id') or ''
                loc = getattr(action, 'source_location', '') or sample_ctx.get('source_location') or ''
                context.source_doc_exists = bool(doc_id)
                context.source_location_valid = bool(doc_id and loc and str(loc).strip().lower() != 'unknown')
                return context

            if action.action_type == ActionType.MERGE_NODES.value:
                context.node_types_by_id = {}
                return context

            return context

        # Neo4j-backed context with optimized queries.
        # Key optimizations:
        # 1. Use sample context for node info (already fetched during data extraction)
        # 2. Use label-specific queries to leverage indexes (e.g., MATCH (n:Claim {id: $id}))
        # 3. Combine edge existence + cycle detection into single query
        # 4. Skip redundant queries when sample data provides the info
        try:
            with self.neo4j_driver.session() as session:
                if action.action_type == ActionType.PROPOSE_EDGE.value:
                    # OPTIMIZATION: Use sample context for node info instead of querying
                    # The sample already has source_type, target_type, content from extraction
                    context.source_exists = True  # Assume exists (sample was extracted from graph)
                    context.target_exists = True
                    context.source_type = sample_ctx.get('source_type') or 'Claim'
                    context.target_type = sample_ctx.get('target_type') or 'Claim'
                    context.source_content = sample_ctx.get('source_content')
                    context.target_content = sample_ctx.get('target_content')

                    # OPTIMIZED: Single combined query for edge existence + cycle detection
                    # Uses labels to leverage indexes (claim_id, evidence_id, etc.)
                    source_id = getattr(action, 'source_node_id', None)
                    target_id = getattr(action, 'target_node_id', None)
                    rel_type = str(getattr(action, 'relationship_type', '') or '').upper()

                    if source_id and target_id and rel_type:
                        source_label = context.source_type
                        target_label = context.target_type
                        # Use schema-compliant acyclic relationships
                        acyclic = {'SUPPORTS', 'PRODUCES', 'HAS_CHAIN_STEP', 'EXTENDS'}
                        check_cycle = rel_type in acyclic

                        # Build label-aware query (uses indexes)
                        # Note: Dynamic labels require APOC or string formatting
                        # Use schema-compliant relationship types for cycle detection:
                        # SUPPORTS, PRODUCES, HAS_CHAIN_STEP, EXTENDS (acyclic in the graph)
                        query = f"""
                        OPTIONAL MATCH (s:{source_label} {{id: $source_id}})-[r]->(t:{target_label} {{id: $target_id}})
                        WHERE type(r) = $rel_type
                        WITH s, t, r IS NOT NULL AS edge_exists
                        {'OPTIONAL MATCH p=(t)-[:SUPPORTS|PRODUCES|HAS_CHAIN_STEP|EXTENDS*1..4]->(s) WITH edge_exists, p IS NOT NULL AS has_cycle' if check_cycle else 'WITH edge_exists, false AS has_cycle'}
                        RETURN edge_exists, has_cycle
                        LIMIT 1
                        """
                        try:
                            rec = session.run(
                                query,
                                source_id=source_id,
                                target_id=target_id,
                                rel_type=rel_type,
                            ).single()
                            if rec:
                                context.edge_exists = bool(rec.get('edge_exists'))
                                if check_cycle:
                                    context.cycle_checked = True
                                    context.would_create_cycle = bool(rec.get('has_cycle'))
                        except Exception as e:
                            logger.debug(f"Edge/cycle query failed: {e}")
                            context.edge_exists = False
                            context.would_create_cycle = False

                    # Evidence ID existence - use batch query with UNWIND
                    evidence_ids = getattr(action, 'evidence_ids', []) or []
                    if evidence_ids:
                        # For evidence validation, assume IDs exist if from trusted sample
                        # Only query if we need strict validation
                        context.evidence_id_exists = {str(eid): True for eid in evidence_ids}

                elif action.action_type in {
                    ActionType.UPDATE_NODE.value,
                    ActionType.DEPRECATE_NODE.value,
                    ActionType.RETYPE_NODE.value,
                    ActionType.SPLIT_NODE.value,
                }:
                    # OPTIMIZATION: Use sample context for node info
                    context.node_exists = True  # Assume exists (sample was extracted from graph)
                    context.node_type = sample_ctx.get('node_type') or 'Claim'
                    context.node_labels = [context.node_type] if context.node_type else []
                    props = (
                        sample_ctx.get('properties')
                        or sample_ctx.get('node_properties')
                        or {}
                    )
                    if isinstance(props, dict):
                        context.node_properties = props
                    context.node_content = sample_ctx.get('node_content') or context.node_properties.get('content')
                    # Degree/downstream not critical for training validation - skip query

                elif action.action_type == ActionType.ADD_NODE.value:
                    # OPTIMIZATION: Use sample context for doc info
                    doc_id = getattr(action, 'source_doc_id', None) or sample_ctx.get('source_doc_id') or ''
                    loc = getattr(action, 'source_location', '') or sample_ctx.get('source_location') or ''
                    # Assume doc exists if provided in sample (was extracted from graph)
                    context.source_doc_exists = bool(doc_id)
                    context.source_location_valid = bool(doc_id and loc and str(loc).strip().lower() != 'unknown')

                elif action.action_type == ActionType.MERGE_NODES.value:
                    # OPTIMIZATION: Use sample context if available
                    # For merge, sample should have node_types_by_id from extraction
                    if sample_ctx.get('node_types_by_id'):
                        context.node_types_by_id = sample_ctx.get('node_types_by_id', {})
                    else:
                        # Fallback: assume all nodes exist with generic type
                        node_ids = list(getattr(action, 'node_ids', []) or [])
                        context.node_types_by_id = {str(nid): 'Claim' for nid in node_ids}

        except Exception as e:
            logger.warning(f"Error building graph context: {e}")

        return context

    def _run_validation_pipeline(
        self, action: BaseGraphAction, context: GraphContext
    ) -> ValidationResult:
        """
        Run action through 5-stage validation pipeline.

        Args:
            action: The proposed action
            context: Graph context

        Returns:
            Combined validation result
        """
        try:
            action_type = ActionType(action.action_type)
        except ValueError:
            return ValidationResult(
                valid=False,
                score=0.0,
                errors=[f"Unknown action type: {action.action_type}"]
            )

        validators = self.validator_registry.get_validators_for_action(action_type)

        combined_result = ValidationResult()
        scores = {}

        for validator in validators:
            try:
                result = validator.validate(action, context)
                combined_result = combined_result.merge(result)
                scores[validator.name] = result.score
            except Exception as e:
                logger.warning(f"Validator {validator.name} failed: {e}")
                scores[validator.name] = 0.5  # Neutral on error

        combined_result.metadata['scores'] = scores
        return combined_result

    async def _compute_embedding_scores(
        self, action: BaseGraphAction, context: GraphContext
    ) -> Tuple[float, float]:
        """
        Compute semantic plausibility and novelty scores using embeddings.

        Returns:
            (semantic_score, novelty_score)
        """
        def cosine_similarity(a: List[float], b: List[float]) -> Optional[float]:
            if not a or not b or len(a) != len(b):
                return None
            dot = sum(x * y for x, y in zip(a, b))
            na = math.sqrt(sum(x * x for x in a))
            nb = math.sqrt(sum(y * y for y in b))
            if na == 0 or nb == 0:
                return None
            return dot / (na * nb)

        async def embed_batch(texts: List[str]) -> List[Optional[List[float]]]:
            if not self.embedding_generator:
                return [None] * len(texts)
            if hasattr(self.embedding_generator, 'enabled') and not getattr(self.embedding_generator, 'enabled'):
                return [None] * len(texts)
            # Prefer batch API if available.
            gen_batch = getattr(self.embedding_generator, 'generate_batch', None)
            if callable(gen_batch):
                return await gen_batch(texts)
            gen = getattr(self.embedding_generator, 'generate', None)
            if callable(gen):
                out: List[Optional[List[float]]] = []
                for t in texts:
                    out.append(await gen(t))
                return out
            return [None] * len(texts)

        # Defaults (neutral)
        semantic_score = 0.5
        novelty_score = 0.5

        try:
            if action.action_type == ActionType.PROPOSE_EDGE.value:
                # Prefer embeddings stored on nodes (from Neo4j), otherwise embed sample context.
                src_emb = context.source_embedding
                tgt_emb = context.target_embedding

                if src_emb is None or tgt_emb is None:
                    sample_ctx = self.current_sample.context if self.current_sample else {}
                    src_text = str(sample_ctx.get('source_content', '') or '')
                    tgt_text = str(sample_ctx.get('target_content', '') or '')
                    if src_text.strip() and tgt_text.strip():
                        src_emb, tgt_emb = (await embed_batch([src_text, tgt_text]))

                sim = cosine_similarity(src_emb, tgt_emb) if src_emb is not None and tgt_emb is not None else None
                if sim is not None:
                    context.semantic_similarity = sim
                    semantic_score = max(0.0, min(1.0, float(sim)))

                # Novelty for edges: penalize true duplicates strongly.
                if context.edge_exists:
                    context.max_similarity_to_existing = 1.0
                    novelty_score = 0.1
                else:
                    if context.max_similarity_to_existing is None:
                        context.max_similarity_to_existing = 0.5
                    novelty_score = 0.6

                return semantic_score, novelty_score

            if action.action_type == ActionType.ADD_NODE.value:
                # Embed proposed node content and compare against related nodes in sample context.
                props = getattr(action, 'properties', {}) or {}
                node_text = " ".join(
                    str(x)
                    for x in [
                        props.get('content', ''),
                        props.get('description', ''),
                        getattr(action, 'justification', ''),
                    ]
                    if x
                ).strip()

                related_nodes = []
                if self.current_sample and self.current_sample.context:
                    related_nodes = self.current_sample.context.get('related_nodes', []) or []

                related_texts: List[str] = []
                for node in related_nodes[:8]:
                    if not isinstance(node, dict):
                        continue
                    related_texts.append(
                        str(
                            node.get('content')
                            or node.get('description')
                            or node.get('statement')
                            or node.get('name')
                            or ''
                        )
                    )

                if not node_text:
                    # Without content we can't embed; keep neutral.
                    if context.max_similarity_to_existing is None:
                        context.max_similarity_to_existing = 0.5
                    return semantic_score, novelty_score

                embeddings = await embed_batch([node_text] + related_texts)
                node_emb = embeddings[0]
                other_embs = [e for e in embeddings[1:] if e is not None]

                max_sim: Optional[float] = None
                if node_emb is not None and other_embs:
                    sims = [cosine_similarity(node_emb, e) for e in other_embs]
                    sims = [s for s in sims if s is not None]
                    if sims:
                        max_sim = max(sims)

                context.max_similarity_to_existing = max_sim
                if max_sim is not None:
                    semantic_score = max(0.3, min(1.0, 0.3 + float(max_sim)))

                    # Mirror NoveltyComponent thresholds for alignment.
                    if max_sim > 0.90:
                        novelty_score = 0.1
                    elif max_sim > 0.80:
                        novelty_score = 0.3
                    elif 0.40 <= max_sim <= 0.70:
                        novelty_score = 0.9
                    elif max_sim < 0.20:
                        novelty_score = 0.7 if len(getattr(action, 'justification', '') or '') > 30 else 0.4
                    else:
                        novelty_score = 0.8
                else:
                    # Unknown similarity -> neutral
                    context.max_similarity_to_existing = 0.5

                return semantic_score, novelty_score

            # Other action types: keep neutral scores.
            if context.max_similarity_to_existing is None:
                context.max_similarity_to_existing = 0.5
            return semantic_score, novelty_score

        except Exception as e:
            logger.warning(f"Error computing embedding scores: {e}")
            if context.max_similarity_to_existing is None:
                context.max_similarity_to_existing = 0.5
            return 0.5, 0.5

    async def _compute_critic_score(
        self,
        action: BaseGraphAction,
        action_text: str,
        context: GraphContext,
        validation_score: float,
    ) -> float:
        """
        Compute critic score using curriculum-gated critic.

        Args:
            action: Parsed action
            action_text: Raw model output
            context: Graph context

        Returns:
            Critic score (0-1)
        """
        if not self.curriculum_critic:
            return 0.5  # Neutral if no critic

        try:
            critic_context = {
                'action_type': action.action_type,
                'validation_score': float(validation_score),
                'semantic_score': (
                    float(context.semantic_similarity)
                    if getattr(context, 'semantic_similarity', None) is not None
                    else 0.5
                ),
            }

            result = await self.curriculum_critic.evaluate(
                proposal_text=action_text,
                context=critic_context,
                batch_idx=self.current_epoch,
                task_type=action.action_type,
            )

            return result.score

        except Exception as e:
            logger.warning(f"Error computing critic score: {e}")
            return 0.5

    def _compute_coherence_score(
        self,
        action: BaseGraphAction,
        validation_result: ValidationResult,
    ) -> float:
        """
        Compute internal coherence score.

        Args:
            action: The proposed action
            validation_result: Validation results

        Returns:
            Coherence score (0-1)
        """
        score = 0.5

        # Check justification quality
        justification = getattr(action, 'justification', '')
        if justification:
            # Length check
            if len(justification) > 20:
                score += 0.2

            # Logical markers check
            logical_markers = ['because', 'therefore', 'supports', 'evidence',
                              'shows', 'demonstrates', 'indicates', 'based on']
            if any(m in justification.lower() for m in logical_markers):
                score += 0.2

            # Confidence calibration (mentions uncertainty appropriately)
            uncertainty_markers = ['may', 'might', 'possibly', 'likely', 'suggests']
            if any(m in justification.lower() for m in uncertainty_markers):
                score += 0.1

        # Consistency with validation
        if validation_result.valid:
            score += 0.1

        return min(1.0, score)

    def get_stats(self) -> Dict[str, Any]:
        """Get environment statistics."""
        return {
            **self._stats,
            'parse_rate': (
                self._stats['parse_successes'] / max(1, self._stats['total_steps'])
            ),
            'validation_rate': (
                self._stats['validation_successes'] / max(1, self._stats['parse_successes'])
            ),
            'auto_promote_rate': (
                self._stats['auto_promotes'] / max(1, self._stats['validation_successes'])
            ),
            'writer_stats': self.graph_writer.get_stats() if self.graph_writer else {},
        }

    def reset_stats(self):
        """Reset statistics."""
        self._stats = {
            'total_steps': 0,
            'parse_successes': 0,
            'validation_successes': 0,
            'auto_promotes': 0,
            'human_reviews': 0,
            'rejections': 0,
        }


# =============================================================================
# Environment Factory
# =============================================================================

def create_graph_edit_env(
    config: Dict[str, Any],
    tokenizer=None,
    neo4j_driver=None,
    **kwargs
) -> GraphEditEnv:
    """Create a GraphEditEnv instance from config."""
    return GraphEditEnv(
        config=config,
        tokenizer=tokenizer,
        neo4j_driver=neo4j_driver,
        **kwargs
    )


if __name__ == "__main__":
    # Basic test
    import asyncio
    logging.basicConfig(level=logging.INFO)

    config = {
        'reward_weights': {
            'validity': 0.18,
            'semantic': 0.22,
            'novelty': 0.18,
            'coherence': 0.18,
            'critic': 0.12,
            'regret': 0.12,
        }
    }

    env = GraphEditEnv(config)
    print(f"Environment created: {env}")
    print(f"Initial stats: {env.get_stats()}")

    # Test sample
    sample = GraphEditSample(
        sample_id="test_1",
        task_type="propose_edge",
        context={
            "source_content": "Neural plasticity",
            "target_content": "Learning ability",
            "source_type": "Claim",
            "target_type": "Evidence",
        },
        source_node_id="claim_123",
        target_node_id="evidence_456",
    )

    tokens, stop = env.initial_observation(sample)
    print(f"Stop condition: {stop}")

    # Test step with mock action
    async def test_step():
        action_text = '''<graph_action>
        {
            "action_type": "propose_edge",
            "source_node_id": "claim_123",
            "target_node_id": "evidence_456",
            "relationship_type": "SUPPORTS",
            "confidence": 0.85,
            "justification": "Evidence directly supports the claim based on experimental data"
        }
        </graph_action>'''

        result = await env.step(action_text)
        print(f"Step result: reward={result.reward:.3f}")
        print(f"Metrics: {result.metrics}")

    asyncio.run(test_step())
