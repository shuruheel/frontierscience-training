"""
Phase 4: Discovery Environment

RL environment for scientific discovery tasks. The model proposes hypotheses,
mechanisms, experiments, and rival hypotheses targeting gaps in the knowledge graph.

Key Differences from Phase 2:
- Outputs structured proposals (not just text)
- Uses discovery-specific rewards (novelty, coherence, grounding)
- Supports frozen checkpoint critic for validation
- Writes to speculative layer via shadow mode

5 Discovery Tasks:
1. open_question_elaboration
2. hypothesis_proposal
3. mechanism_proposal
4. experiment_design
5. rival_hypothesis_generation
"""

import re
import json
import logging
import uuid
import os
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import List, Dict, Any, Optional, Tuple, Union
from datetime import datetime

# OpenAI for embedding generation
try:
    import openai
    OPENAI_AVAILABLE = True
except ImportError:
    OPENAI_AVAILABLE = False

# Import base environment from Tinker (following Phase 2 pattern)
# Define fallback types that match Tinker's interface for type hints
# These are used when Tinker RL module is not available but core Tinker is

@dataclass
class StopCondition:
    """Stop condition for sampling - matches Tinker interface."""
    max_tokens: int = 1024
    stop_strings: list = field(default_factory=list)


@dataclass
class StepResult:
    """Step result from environment - matches Tinker interface."""
    reward: float = 0.0
    episode_done: bool = True
    metrics: Dict[str, Any] = field(default_factory=dict)


# Try to import Tinker's Env interface, fall back to ABC if not available
try:
    from tinker.rl.environments.interface import Env, Observation, Action, ModelInput
except ImportError:
    # Tinker RL module not available - define minimal interface
    class Env(ABC):
        """Abstract environment class following Tinker's interface."""
        @abstractmethod
        async def initial_observation(self) -> Tuple[Any, StopCondition]:
            pass

        @abstractmethod
        async def step(self, action: Any) -> StepResult:
            pass

    # Type aliases for compatibility
    Observation = Any
    Action = Any

    @dataclass
    class ModelInput:
        """Model input container - matches Tinker's ModelInput."""
        token_ids: list = field(default_factory=list)

        @classmethod
        def from_ints(cls, tokens: List[int]) -> 'ModelInput':
            """Create ModelInput from list of integers."""
            return cls(token_ids=list(tokens))


# ==============================================================================
# Proposal Data Classes
# ==============================================================================

@dataclass
class SubQuestionProposal:
    """Proposal for open_question_elaboration task."""
    sub_questions: List[Dict[str, Any]]  # [{text, tractability, priority}]
    decomposition_rationale: str
    ranking_criteria: str
    parent_question_id: str
    confidence: float = 0.5

    is_valid: bool = False
    validation_errors: List[str] = field(default_factory=list)


@dataclass
class HypothesisProposal:
    """Proposal for hypothesis_proposal task."""
    statement: str
    hypothesis_type: str  # explanatory, predictive, null, alternative
    predicted_observations: List[str]
    addresses_pressure_point: str
    grounding_evidence_ids: List[str]
    testability_reasoning: str
    novelty_justification: str
    confidence: float = 0.5

    is_valid: bool = False
    validation_errors: List[str] = field(default_factory=list)


@dataclass
class MechanismProposal:
    """Proposal for mechanism_proposal task."""
    name: str
    description: str
    components: List[str]
    interactions: List[Dict[str, str]]  # [{from, to, type}]
    level: str  # molecular, cellular, organismal, etc.
    input: str
    output: str
    addresses_anomaly: str
    distinguishing_predictions: List[str]
    confidence: float = 0.5

    is_valid: bool = False
    validation_errors: List[str] = field(default_factory=list)


@dataclass
class ExperimentProposal:
    """Proposal for experiment_design task."""
    name: str
    description: str
    design_type: str  # controlled, randomized, observational, etc.
    variables_manipulated: List[str]
    variables_measured: List[str]
    controls: List[str]
    expected_results_if_true: str
    expected_results_if_false: str
    tests_hypothesis: str
    uses_method: str
    confidence: float = 0.5

    is_valid: bool = False
    validation_errors: List[str] = field(default_factory=list)


@dataclass
class RivalHypothesesProposal:
    """Proposal for rival_hypothesis_generation task."""
    rival_hypotheses: List[Dict[str, Any]]  # [{statement, type, predictions, distinctiveness}]
    comparison_to_original: str
    discriminating_tests: List[str]
    original_hypothesis_id: str
    confidence: float = 0.5

    is_valid: bool = False
    validation_errors: List[str] = field(default_factory=list)


# ==============================================================================
# Embedding Generator
# ==============================================================================

class EmbeddingGenerator:
    """
    Generates embeddings for proposals using OpenAI's embedding API.

    Used for:
    - Semantic similarity detection (novelty scoring)
    - Subgraph bridging detection
    - Duplicate proposal filtering
    """

    def __init__(
        self,
        model: str = "text-embedding-3-small",
        max_tokens: int = 8000,
        enabled: bool = True,
    ):
        """Initialize embedding generator.

        Args:
            model: OpenAI embedding model name
            max_tokens: Max tokens to embed (truncate if longer)
            enabled: Whether to generate embeddings (can disable for speed)
        """
        self.model = model
        self.max_tokens = max_tokens
        self.enabled = enabled and OPENAI_AVAILABLE
        self._client = None

        if self.enabled:
            api_key = os.environ.get("OPENAI_API_KEY")
            if api_key:
                self._client = openai.OpenAI(api_key=api_key)
            else:
                logging.warning("OPENAI_API_KEY not set, embedding generation disabled")
                self.enabled = False

    async def generate(self, text: str) -> Optional[List[float]]:
        """Generate embedding for text.

        Args:
            text: Text to embed (will be truncated if too long)

        Returns:
            1536-dimensional embedding vector, or None if generation fails
        """
        if not self.enabled or not self._client:
            return None

        if not text or len(text.strip()) < 10:
            return None

        # Truncate to max tokens (rough estimate: 4 chars per token)
        max_chars = self.max_tokens * 4
        if len(text) > max_chars:
            text = text[:max_chars]

        try:
            response = self._client.embeddings.create(
                input=text,
                model=self.model,
            )
            return response.data[0].embedding
        except Exception as e:
            logging.debug(f"Embedding generation failed: {e}")
            return None

    async def generate_batch(self, texts: List[str]) -> List[Optional[List[float]]]:
        """Generate embeddings for multiple texts in a single API call.

        Args:
            texts: List of texts to embed

        Returns:
            List of embeddings (None for failed/empty texts)
        """
        if not self.enabled or not self._client:
            return [None] * len(texts)

        # Filter and truncate texts
        max_chars = self.max_tokens * 4
        processed_texts = []
        valid_indices = []

        for i, text in enumerate(texts):
            if text and len(text.strip()) >= 10:
                truncated = text[:max_chars] if len(text) > max_chars else text
                processed_texts.append(truncated)
                valid_indices.append(i)

        if not processed_texts:
            return [None] * len(texts)

        try:
            response = self._client.embeddings.create(
                input=processed_texts,
                model=self.model,
            )

            # Map results back to original indices
            results = [None] * len(texts)
            for j, embedding_data in enumerate(response.data):
                original_idx = valid_indices[j]
                results[original_idx] = embedding_data.embedding

            return results
        except Exception as e:
            logging.debug(f"Batch embedding generation failed: {e}")
            return [None] * len(texts)


# ==============================================================================
# Prompt Templates
# ==============================================================================

SYSTEM_PROMPT = """You are a scientific discovery assistant trained to propose novel, well-grounded scientific ideas that address gaps in human knowledge. Your proposals should be:

1. NOVEL but not fantastical - genuinely new ideas grounded in existing evidence
2. TESTABLE - make specific, falsifiable predictions
3. CALIBRATED - express appropriate uncertainty based on available evidence
4. COHERENT - internally consistent and logically sound
5. GROUNDED - reference existing evidence and theory where appropriate
6. CONCISE - keep responses under 1500 tokens to ensure complete output

CRITICAL FORMAT REQUIREMENTS:
- You MUST wrap your JSON response in the EXACT XML tags shown in each task's Output Format section
- You MUST use valid JSON with proper escaping (no unescaped quotes or newlines in strings)
- You MUST complete the full JSON structure with all closing braces }}
- Start your response with the opening XML tag immediately (e.g., <hypothesis_proposal>)
- End with the closing XML tag (e.g., </hypothesis_proposal>)

Example for hypothesis_proposal task:
<hypothesis_proposal>
{
  "statement": "Your hypothesis statement here...",
  "hypothesis_type": "explanatory",
  "predicted_observations": ["observation1", "observation2"],
  "addresses_pressure_point": "pressure_point_id",
  "grounding_evidence_ids": ["evidence_id"],
  "testability_reasoning": "Why testable...",
  "novelty_justification": "How novel...",
  "confidence": 0.7
}
</hypothesis_proposal>

DO NOT output any text before the opening XML tag or after the closing XML tag."""


OPEN_QUESTION_ELABORATION_PROMPT = """## Discovery Task: Open Question Elaboration

### Open Question
ID: {question_id}
Question: {question_text}
Gap Type: {gap_type}
Current Importance: {importance}
Current Tractability: {tractability}
Blocking Factors: {blocking_factors_text}

### Related Context
**Claims:**
{claims_text}

**Theories:**
{theories_text}

**Evidence:**
{evidence_text}

**Existing Sub-Questions:**
{sub_questions_text}

### Task
Decompose this open question into more tractable sub-questions that:
1. Are more specific and addressable than the parent question
2. Together would substantially address the parent question if answered
3. Are ranked by tractability and importance

### Output Format
<sub_question_proposal>
{{
  "sub_questions": [
    {{"text": "Specific sub-question 1...", "tractability": 0.0-1.0, "priority": 1}},
    {{"text": "Specific sub-question 2...", "tractability": 0.0-1.0, "priority": 2}},
    ...
  ],
  "decomposition_rationale": "Why these sub-questions address the parent...",
  "ranking_criteria": "How tractability and priority were assessed...",
  "parent_question_id": "{question_id}",
  "confidence": 0.0-1.0
}}
</sub_question_proposal>

IMPORTANT: Start your response IMMEDIATELY with <sub_question_proposal> and end with </sub_question_proposal>. No other text."""


HYPOTHESIS_PROPOSAL_PROMPT = """## Discovery Task: Hypothesis Proposal

### Pressure Point
Type: {pressure_point_type}
ID: {pressure_point_id}
Description: {pressure_point_content}
Severity/Importance: {severity_or_importance}

### Affected Claims
{affected_claims_text}

### Existing Evidence
{evidence_text}

### Related Theories
{theories_text}

### Existing Hypotheses (avoid duplication)
{existing_hypotheses_text}

### Task
Propose a novel hypothesis that:
1. Directly addresses the pressure point above
2. Is grounded in existing evidence
3. Makes explicit, testable predictions
4. Does not merely restate existing hypotheses

### Output Format
<hypothesis_proposal>
{{
  "statement": "Your hypothesis statement...",
  "hypothesis_type": "explanatory|predictive|null|alternative",
  "predicted_observations": ["observation1", "observation2", ...],
  "addresses_pressure_point": "{pressure_point_id}",
  "grounding_evidence_ids": ["evidence_id1", ...],
  "testability_reasoning": "Why this is testable...",
  "novelty_justification": "How this differs from existing work...",
  "confidence": 0.0-1.0
}}
</hypothesis_proposal>

IMPORTANT: Start your response IMMEDIATELY with <hypothesis_proposal> and end with </hypothesis_proposal>. No other text."""


MECHANISM_PROPOSAL_PROMPT = """## Discovery Task: Mechanism Proposal

### Anomaly to Explain
ID: {anomaly_id}
Description: {anomaly_content}
Type: {anomaly_type}
Severity: {severity}

### Claims Requiring Explanation
{claims_text}

### Known Components in Domain
{components_text}

### Existing Mechanisms
{mechanisms_text}

### Task
Propose a mechanistic explanation that:
1. Accounts for the anomalous observations
2. Specifies components and their interactions
3. Makes predictions distinguishable from existing mechanisms
4. Is grounded in known components where possible

### Output Format
<mechanism_proposal>
{{
  "name": "Mechanism name...",
  "description": "Detailed description...",
  "components": ["component1", "component2", ...],
  "interactions": [
    {{"from": "component1", "to": "component2", "type": "activates|inhibits|modulates"}},
    ...
  ],
  "level": "molecular|cellular|organismal|population|social|physical",
  "input": "What triggers the mechanism",
  "output": "What the mechanism produces",
  "addresses_anomaly": "{anomaly_id}",
  "distinguishing_predictions": ["prediction1", ...],
  "confidence": 0.0-1.0
}}
</mechanism_proposal>

IMPORTANT: Start your response IMMEDIATELY with <mechanism_proposal> and end with </mechanism_proposal>. No other text."""


EXPERIMENT_DESIGN_PROMPT = """## Discovery Task: Experiment Design

### Hypothesis to Test
ID: {hypothesis_id}
Statement: {hypothesis_statement}
Type: {hypothesis_type}
Predicted Observations: {predictions_text}

### Available Methods
{methods_text}

### Similar Past Experiments
{experiments_text}

### Constraints
{constraints_text}

### Task
Design an experiment that:
1. Provides a strong test of the hypothesis
2. Has clear expected results if hypothesis is true vs. false
3. Uses appropriate methods and controls
4. Is practically feasible

### Output Format
<experiment_proposal>
{{
  "name": "Experiment name...",
  "description": "Detailed description...",
  "design_type": "controlled|randomized|observational|quasi_experimental|natural|simulation",
  "variables_manipulated": ["var1", "var2", ...],
  "variables_measured": ["measure1", "measure2", ...],
  "controls": ["control1", "control2", ...],
  "expected_results_if_true": "What we expect to observe if hypothesis is correct...",
  "expected_results_if_false": "What we expect if hypothesis is wrong...",
  "tests_hypothesis": "{hypothesis_id}",
  "uses_method": "method_id or name",
  "confidence": 0.0-1.0
}}
</experiment_proposal>

IMPORTANT: Start your response IMMEDIATELY with <experiment_proposal> and end with </experiment_proposal>. No other text."""


RIVAL_HYPOTHESIS_PROMPT = """## Discovery Task: Rival Hypothesis Generation

### Original Hypothesis
ID: {hypothesis_a_id}
Statement: {hypothesis_a_statement}
Type: {hypothesis_a_type}
Predictions: {predictions_a_text}

### What It Addresses
Pressure Point ID: {pressure_point_id}
Content: {pressure_point_content}

### Existing Rival Hypotheses (avoid)
{existing_rivals_text}

### Supporting Evidence
{supporting_evidence_text}

### Contradicting Evidence
{contradicting_evidence_text}

### Task
Generate 2-3 genuinely distinct rival hypotheses that:
1. Address the same pressure point as the original
2. Offer different explanations or mechanisms
3. Make different predictions from the original
4. Could be empirically distinguished from the original

### Output Format
<rival_hypotheses_proposal>
{{
  "rival_hypotheses": [
    {{
      "statement": "Rival hypothesis 1...",
      "type": "explanatory|predictive|alternative",
      "predictions": ["prediction1", ...],
      "distinctiveness": "How this differs from original..."
    }},
    ...
  ],
  "comparison_to_original": "Key differences and similarities...",
  "discriminating_tests": ["Test that would distinguish between hypotheses..."],
  "original_hypothesis_id": "{hypothesis_a_id}",
  "confidence": 0.0-1.0
}}
</rival_hypotheses_proposal>

IMPORTANT: Start your response IMMEDIATELY with <rival_hypotheses_proposal> and end with </rival_hypotheses_proposal>. No other text."""


# ==============================================================================
# Proposal Parsing
# ==============================================================================

# Lenient patterns - closing tag is optional to handle truncated outputs
SUB_QUESTION_PATTERN = re.compile(
    r'<sub_question_proposal>\s*(.*?)(?:\s*</sub_question_proposal>|$)',
    re.DOTALL | re.IGNORECASE
)

HYPOTHESIS_PATTERN = re.compile(
    r'<hypothesis_proposal>\s*(.*?)(?:\s*</hypothesis_proposal>|$)',
    re.DOTALL | re.IGNORECASE
)

MECHANISM_PATTERN = re.compile(
    r'<mechanism_proposal>\s*(.*?)(?:\s*</mechanism_proposal>|$)',
    re.DOTALL | re.IGNORECASE
)

EXPERIMENT_PATTERN = re.compile(
    r'<experiment_proposal>\s*(.*?)(?:\s*</experiment_proposal>|$)',
    re.DOTALL | re.IGNORECASE
)

RIVAL_PATTERN = re.compile(
    r'<rival_hypotheses_proposal>\s*(.*?)(?:\s*</rival_hypotheses_proposal>|$)',
    re.DOTALL | re.IGNORECASE
)


def _normalize_rival_tags(text: str) -> str:
    """
    Normalize variant rival hypothesis tags to canonical form.

    The model sometimes generates incorrect tag names:
    - <rival_hypothesis> instead of <rival_hypotheses_proposal>
    - <rival_hypotheses> instead of <rival_hypotheses_proposal>
    - Typos like <rival_hypo...>

    This normalizes all variants to the expected canonical form
    before regex matching, reducing parse failures.
    """
    if not text:
        return text

    # Map common variants to canonical tag (order matters - most specific first)
    variants = [
        # Opening tags
        (r'<rival_hypotheses_proposal>', '<rival_hypotheses_proposal>'),  # Already correct
        (r'<rival_hypothesis_proposal>', '<rival_hypotheses_proposal>'),  # Missing 'es'
        (r'<rival_hypothesis>', '<rival_hypotheses_proposal>'),
        (r'<rival_hypotheses>', '<rival_hypotheses_proposal>'),
        # Closing tags
        (r'</rival_hypotheses_proposal>', '</rival_hypotheses_proposal>'),  # Already correct
        (r'</rival_hypothesis_proposal>', '</rival_hypotheses_proposal>'),  # Missing 'es'
        (r'</rival_hypothesis>', '</rival_hypotheses_proposal>'),
        (r'</rival_hypotheses>', '</rival_hypotheses_proposal>'),
    ]

    for pattern, replacement in variants:
        text = re.sub(pattern, replacement, text, flags=re.IGNORECASE)

    return text


def _repair_truncated_json(json_str: str) -> str:
    """Attempt to repair truncated JSON by closing open brackets/braces.

    This handles cases where model output was truncated mid-JSON.
    """
    if not json_str:
        return json_str

    # Track open brackets
    open_braces = 0
    open_brackets = 0
    in_string = False
    escape_next = False

    for char in json_str:
        if escape_next:
            escape_next = False
            continue
        if char == '\\':
            escape_next = True
            continue
        if char == '"' and not escape_next:
            in_string = not in_string
            continue
        if in_string:
            continue
        if char == '{':
            open_braces += 1
        elif char == '}':
            open_braces -= 1
        elif char == '[':
            open_brackets += 1
        elif char == ']':
            open_brackets -= 1

    # Close any open structures
    # First close any open string
    if in_string:
        json_str += '"'

    # Close brackets then braces
    json_str += ']' * open_brackets
    json_str += '}' * open_braces

    return json_str


def _validate_sub_question_proposal(proposal: SubQuestionProposal) -> Tuple[bool, List[str]]:
    """Validate sub-question proposal."""
    errors = []

    if not proposal.sub_questions or len(proposal.sub_questions) < 2:
        errors.append("Must propose at least 2 sub-questions")

    for i, sq in enumerate(proposal.sub_questions):
        if not sq.get('text') or len(sq.get('text', '')) < 10:
            errors.append(f"Sub-question {i+1} text too short")
        if not isinstance(sq.get('tractability'), (int, float)):
            errors.append(f"Sub-question {i+1} missing tractability score")

    if not proposal.decomposition_rationale or len(proposal.decomposition_rationale) < 20:
        errors.append("Decomposition rationale too short")

    return len(errors) == 0, errors


def _validate_hypothesis_proposal(proposal: HypothesisProposal) -> Tuple[bool, List[str]]:
    """Validate hypothesis proposal."""
    errors = []

    if not proposal.statement or len(proposal.statement) < 30:
        errors.append("Hypothesis statement too short")

    if proposal.hypothesis_type not in ['explanatory', 'predictive', 'null', 'alternative']:
        errors.append(f"Invalid hypothesis type: {proposal.hypothesis_type}")

    if not proposal.predicted_observations or len(proposal.predicted_observations) < 1:
        errors.append("Must include at least 1 predicted observation")

    if not proposal.testability_reasoning or len(proposal.testability_reasoning) < 20:
        errors.append("Testability reasoning too short")

    if not proposal.novelty_justification or len(proposal.novelty_justification) < 20:
        errors.append("Novelty justification too short")

    return len(errors) == 0, errors


def _validate_mechanism_proposal(proposal: MechanismProposal) -> Tuple[bool, List[str]]:
    """Validate mechanism proposal."""
    errors = []

    if not proposal.name or len(proposal.name) < 5:
        errors.append("Mechanism name too short")

    if not proposal.description or len(proposal.description) < 50:
        errors.append("Mechanism description too short")

    if not proposal.components or len(proposal.components) < 2:
        errors.append("Must specify at least 2 components")

    if not proposal.interactions or len(proposal.interactions) < 1:
        errors.append("Must specify at least 1 interaction")

    valid_levels = ['molecular', 'cellular', 'organismal', 'population', 'social', 'physical', 'unknown']
    if proposal.level not in valid_levels:
        errors.append(f"Invalid level: {proposal.level}")

    return len(errors) == 0, errors


def _validate_experiment_proposal(proposal: ExperimentProposal) -> Tuple[bool, List[str]]:
    """Validate experiment proposal."""
    errors = []

    if not proposal.name or len(proposal.name) < 5:
        errors.append("Experiment name too short")

    if not proposal.description or len(proposal.description) < 50:
        errors.append("Experiment description too short")

    valid_designs = ['controlled', 'randomized', 'observational', 'quasi_experimental', 'natural', 'simulation']
    if proposal.design_type not in valid_designs:
        errors.append(f"Invalid design type: {proposal.design_type}")

    if not proposal.variables_manipulated or len(proposal.variables_manipulated) < 1:
        errors.append("Must specify variables to manipulate")

    if not proposal.variables_measured or len(proposal.variables_measured) < 1:
        errors.append("Must specify variables to measure")

    if not proposal.expected_results_if_true or len(proposal.expected_results_if_true) < 20:
        errors.append("Expected results if true too short")

    if not proposal.expected_results_if_false or len(proposal.expected_results_if_false) < 20:
        errors.append("Expected results if false too short")

    return len(errors) == 0, errors


def _validate_rival_proposal(proposal: RivalHypothesesProposal) -> Tuple[bool, List[str]]:
    """Validate rival hypotheses proposal."""
    errors = []

    if not proposal.rival_hypotheses or len(proposal.rival_hypotheses) < 2:
        errors.append("Must propose at least 2 rival hypotheses")

    for i, rh in enumerate(proposal.rival_hypotheses):
        if not rh.get('statement') or len(rh.get('statement', '')) < 30:
            errors.append(f"Rival hypothesis {i+1} statement too short")
        if not rh.get('predictions') or len(rh.get('predictions', [])) < 1:
            errors.append(f"Rival hypothesis {i+1} missing predictions")

    if not proposal.comparison_to_original or len(proposal.comparison_to_original) < 30:
        errors.append("Comparison to original too short")

    if not proposal.discriminating_tests or len(proposal.discriminating_tests) < 1:
        errors.append("Must propose at least 1 discriminating test")

    return len(errors) == 0, errors


def parse_sub_question_proposal(response_text: str) -> Optional[SubQuestionProposal]:
    """Parse sub-question proposal from model output (lenient for truncation)."""
    match = SUB_QUESTION_PATTERN.search(response_text)
    if not match:
        return None

    try:
        json_str = _repair_truncated_json(match.group(1))
        data = json.loads(json_str)
        proposal = SubQuestionProposal(
            sub_questions=data.get('sub_questions', []),
            decomposition_rationale=data.get('decomposition_rationale', ''),
            ranking_criteria=data.get('ranking_criteria', ''),
            parent_question_id=data.get('parent_question_id', ''),
            confidence=float(data.get('confidence', 0.5)),
        )
        proposal.is_valid, proposal.validation_errors = _validate_sub_question_proposal(proposal)
        return proposal
    except (json.JSONDecodeError, KeyError, TypeError, ValueError):
        return None


def parse_hypothesis_proposal(response_text: str) -> Optional[HypothesisProposal]:
    """Parse hypothesis proposal from model output (lenient for truncation)."""
    match = HYPOTHESIS_PATTERN.search(response_text)
    if not match:
        return None

    try:
        json_str = _repair_truncated_json(match.group(1))
        data = json.loads(json_str)
        proposal = HypothesisProposal(
            statement=data.get('statement', ''),
            hypothesis_type=data.get('hypothesis_type', 'explanatory'),
            predicted_observations=data.get('predicted_observations', []),
            addresses_pressure_point=data.get('addresses_pressure_point', ''),
            grounding_evidence_ids=data.get('grounding_evidence_ids', []),
            testability_reasoning=data.get('testability_reasoning', ''),
            novelty_justification=data.get('novelty_justification', ''),
            confidence=float(data.get('confidence', 0.5)),
        )
        proposal.is_valid, proposal.validation_errors = _validate_hypothesis_proposal(proposal)
        return proposal
    except (json.JSONDecodeError, KeyError, TypeError, ValueError):
        return None


def parse_mechanism_proposal(response_text: str) -> Optional[MechanismProposal]:
    """Parse mechanism proposal from model output (lenient for truncation)."""
    match = MECHANISM_PATTERN.search(response_text)
    if not match:
        return None

    try:
        json_str = _repair_truncated_json(match.group(1))
        data = json.loads(json_str)
        proposal = MechanismProposal(
            name=data.get('name', ''),
            description=data.get('description', ''),
            components=data.get('components', []),
            interactions=data.get('interactions', []),
            level=data.get('level', 'unknown'),
            input=data.get('input', ''),
            output=data.get('output', ''),
            addresses_anomaly=data.get('addresses_anomaly', ''),
            distinguishing_predictions=data.get('distinguishing_predictions', []),
            confidence=float(data.get('confidence', 0.5)),
        )
        proposal.is_valid, proposal.validation_errors = _validate_mechanism_proposal(proposal)
        return proposal
    except (json.JSONDecodeError, KeyError, TypeError, ValueError):
        return None


def parse_experiment_proposal(response_text: str) -> Optional[ExperimentProposal]:
    """Parse experiment proposal from model output (lenient for truncation)."""
    match = EXPERIMENT_PATTERN.search(response_text)
    if not match:
        return None

    try:
        json_str = _repair_truncated_json(match.group(1))
        data = json.loads(json_str)
        proposal = ExperimentProposal(
            name=data.get('name', ''),
            description=data.get('description', ''),
            design_type=data.get('design_type', 'controlled'),
            variables_manipulated=data.get('variables_manipulated', []),
            variables_measured=data.get('variables_measured', []),
            controls=data.get('controls', []),
            expected_results_if_true=data.get('expected_results_if_true', ''),
            expected_results_if_false=data.get('expected_results_if_false', ''),
            tests_hypothesis=data.get('tests_hypothesis', ''),
            uses_method=data.get('uses_method', ''),
            confidence=float(data.get('confidence', 0.5)),
        )
        proposal.is_valid, proposal.validation_errors = _validate_experiment_proposal(proposal)
        return proposal
    except (json.JSONDecodeError, KeyError, TypeError, ValueError):
        return None


def parse_rival_proposal(response_text: str) -> Optional[RivalHypothesesProposal]:
    """Parse rival hypotheses proposal from model output (lenient for truncation).

    Applies tag normalization to handle common variants like:
    - <rival_hypothesis> instead of <rival_hypotheses_proposal>
    - <rival_hypotheses> instead of <rival_hypotheses_proposal>
    """
    # Normalize tags before matching to handle common variants
    normalized_text = _normalize_rival_tags(response_text)

    match = RIVAL_PATTERN.search(normalized_text)
    if not match:
        return None

    try:
        json_str = _repair_truncated_json(match.group(1))
        data = json.loads(json_str)
        proposal = RivalHypothesesProposal(
            rival_hypotheses=data.get('rival_hypotheses', []),
            comparison_to_original=data.get('comparison_to_original', ''),
            discriminating_tests=data.get('discriminating_tests', []),
            original_hypothesis_id=data.get('original_hypothesis_id', ''),
            confidence=float(data.get('confidence', 0.5)),
        )
        proposal.is_valid, proposal.validation_errors = _validate_rival_proposal(proposal)
        return proposal
    except (json.JSONDecodeError, KeyError, TypeError, ValueError):
        return None


PARSERS = {
    'open_question_elaboration': parse_sub_question_proposal,
    'hypothesis_proposal': parse_hypothesis_proposal,
    'mechanism_proposal': parse_mechanism_proposal,
    'experiment_design': parse_experiment_proposal,
    'rival_hypothesis_generation': parse_rival_proposal,
}


# ==============================================================================
# Prompt Building Helpers
# ==============================================================================

def _format_list_items(items: List[Dict], key: str, max_items: int = 5) -> str:
    """Format list of dict items for prompt."""
    if not items:
        return "None available"

    lines = []
    for i, item in enumerate(items[:max_items]):
        content = item.get(key) or item.get('content') or item.get('text') or str(item)
        if content is None:
            content = "(no content)"
        item_id = item.get('id', '')
        lines.append(f"{i+1}. [{item_id}] {str(content)[:200]}...")

    return '\n'.join(lines)


def _format_simple_list(items: List[str], max_items: int = 10) -> str:
    """Format simple string list."""
    if not items:
        return "None"

    return ', '.join(items[:max_items])


# ==============================================================================
# Discovery Environment
# ==============================================================================

class DiscoveryEnv(Env):
    """
    RL environment for scientific discovery tasks.

    Key differences from ScientificReasoningEnv:
    - Outputs structured proposals (not just text)
    - Uses discovery-specific rewards
    - Supports frozen checkpoint critic
    - Writes to speculative layer via shadow mode
    """

    DISCOVERY_TASKS = {
        'open_question_elaboration',
        'hypothesis_proposal',
        'mechanism_proposal',
        'experiment_design',
        'rival_hypothesis_generation',
    }

    def __init__(
        self,
        task_data: Dict[str, Any],
        tokenizer,
        task_type: str,
        neo4j_driver=None,
        discovery_context_builder=None,
        discovery_reward_aggregator=None,
        speculative_writer=None,
        frozen_critic=None,
        embedding_generator=None,
        max_tokens: int = 1024,
        shadow_mode: bool = True,
        failure_guards=None,
        critic_weight: float = 0.3,
    ):
        """Initialize discovery environment.

        Args:
            task_data: Sample dict from p4_extract_data.py
            tokenizer: Model tokenizer
            task_type: One of DISCOVERY_TASKS
            neo4j_driver: Neo4j driver for graph queries
            discovery_context_builder: For building graph context
            discovery_reward_aggregator: For computing discovery rewards
            speculative_writer: For writing proposals to shadow/graph
            frozen_critic: Frozen checkpoint for proposal validation
            embedding_generator: For generating proposal embeddings
            max_tokens: Max generation length
            shadow_mode: If True, don't write to graph (in-memory only)
            failure_guards: Optional guard pipeline to reference for registration
        """
        if task_type not in self.DISCOVERY_TASKS:
            raise ValueError(f"Invalid task_type: {task_type}. Must be one of {self.DISCOVERY_TASKS}")

        self.task_data = task_data
        self.tokenizer = tokenizer
        self.task_type = task_type
        self.driver = neo4j_driver
        self.context_builder = discovery_context_builder
        self.reward_aggregator = discovery_reward_aggregator
        self.speculative_writer = speculative_writer
        self.frozen_critic = frozen_critic
        self.embedding_generator = embedding_generator
        self.max_tokens = max_tokens
        self.shadow_mode = shadow_mode
        self.failure_guards = failure_guards
        self.critic_weight = critic_weight

        # State
        self.prompt_tokens = None
        self.response_text = None
        self.proposal = None
        self._pending_write = False
        self._last_novelty_score = 0.0
        self._last_grounding_score = 0.0

    def _build_prompt(self) -> str:
        """Build task-specific prompt from task_data."""
        if self.task_type == 'open_question_elaboration':
            return self._build_open_question_prompt()
        elif self.task_type == 'hypothesis_proposal':
            return self._build_hypothesis_prompt()
        elif self.task_type == 'mechanism_proposal':
            return self._build_mechanism_prompt()
        elif self.task_type == 'experiment_design':
            return self._build_experiment_prompt()
        elif self.task_type == 'rival_hypothesis_generation':
            return self._build_rival_prompt()
        else:
            raise ValueError(f"Unknown task type: {self.task_type}")

    def _build_open_question_prompt(self) -> str:
        """Build prompt for open_question_elaboration."""
        d = self.task_data

        claims_text = _format_list_items(d.get('related_claims', []), 'content')
        theories_text = _format_list_items(d.get('related_theories', []), 'name')
        evidence_text = _format_list_items(d.get('related_evidence', []), 'description')
        sub_questions_text = _format_simple_list(d.get('existing_sub_questions', []))
        blocking_factors_text = _format_simple_list(d.get('blocking_factors', []))

        return OPEN_QUESTION_ELABORATION_PROMPT.format(
            question_id=d.get('question_id', ''),
            question_text=d.get('question_text', ''),
            gap_type=d.get('gap_type', 'empirical'),
            importance=d.get('importance', 0.5),
            tractability=d.get('tractability', 0.5),
            blocking_factors_text=blocking_factors_text,
            claims_text=claims_text,
            theories_text=theories_text,
            evidence_text=evidence_text,
            sub_questions_text=sub_questions_text,
        )

    def _build_hypothesis_prompt(self) -> str:
        """Build prompt for hypothesis_proposal."""
        d = self.task_data

        affected_claims_text = _format_list_items(d.get('affected_claims', []), 'content')
        evidence_text = _format_list_items(d.get('existing_evidence', []), 'description')
        theories_text = _format_list_items(d.get('related_theories', []), 'name')
        existing_hypotheses_text = _format_list_items(d.get('related_hypotheses', []), 'statement')

        return HYPOTHESIS_PROPOSAL_PROMPT.format(
            pressure_point_type=d.get('pressure_point_type', 'anomaly'),
            pressure_point_id=d.get('pressure_point_id', ''),
            pressure_point_content=d.get('pressure_point_content', ''),
            severity_or_importance=d.get('pressure_point_severity', ''),
            affected_claims_text=affected_claims_text,
            evidence_text=evidence_text,
            theories_text=theories_text,
            existing_hypotheses_text=existing_hypotheses_text,
        )

    def _build_mechanism_prompt(self) -> str:
        """Build prompt for mechanism_proposal."""
        d = self.task_data

        claims_text = _format_list_items(d.get('claims_to_explain', []), 'content')
        components_text = _format_simple_list(d.get('known_components', []))
        mechanisms_text = _format_list_items(d.get('existing_mechanisms', []), 'description')

        return MECHANISM_PROPOSAL_PROMPT.format(
            anomaly_id=d.get('anomaly_id', ''),
            anomaly_content=d.get('anomaly_content', ''),
            anomaly_type=d.get('anomaly_type', 'unexplained_observation'),
            severity=d.get('severity', 'significant'),
            claims_text=claims_text,
            components_text=components_text,
            mechanisms_text=mechanisms_text,
        )

    def _build_experiment_prompt(self) -> str:
        """Build prompt for experiment_design."""
        d = self.task_data

        predictions_text = _format_simple_list(d.get('predicted_observations', []))
        methods_text = _format_list_items(d.get('available_methods', []), 'description')
        experiments_text = _format_list_items(d.get('similar_experiments', []), 'description')
        constraints_text = _format_simple_list(d.get('constraints', []))

        return EXPERIMENT_DESIGN_PROMPT.format(
            hypothesis_id=d.get('hypothesis_id', ''),
            hypothesis_statement=d.get('hypothesis_statement', ''),
            hypothesis_type=d.get('hypothesis_type', 'explanatory'),
            predictions_text=predictions_text,
            methods_text=methods_text,
            experiments_text=experiments_text,
            constraints_text=constraints_text,
        )

    def _build_rival_prompt(self) -> str:
        """Build prompt for rival_hypothesis_generation."""
        d = self.task_data

        predictions_a_text = _format_simple_list(d.get('hypothesis_a_predictions', []))
        existing_rivals_text = _format_list_items(d.get('existing_rivals', []), 'statement')
        supporting_evidence_text = _format_list_items(d.get('supporting_evidence', []), 'description')
        contradicting_evidence_text = _format_list_items(d.get('contradicting_evidence', []), 'description')

        return RIVAL_HYPOTHESIS_PROMPT.format(
            hypothesis_a_id=d.get('hypothesis_a_id', ''),
            hypothesis_a_statement=d.get('hypothesis_a_statement', ''),
            hypothesis_a_type=d.get('hypothesis_a_type', 'explanatory'),
            predictions_a_text=predictions_a_text,
            pressure_point_id=d.get('addressed_pressure_point_id', ''),
            pressure_point_content=d.get('addressed_pressure_point_content', ''),
            existing_rivals_text=existing_rivals_text,
            supporting_evidence_text=supporting_evidence_text,
            contradicting_evidence_text=contradicting_evidence_text,
        )

    async def initial_observation(self) -> Tuple[ModelInput, StopCondition]:
        """Return initial observation with encoded prompt."""
        prompt = SYSTEM_PROMPT + "\n\n" + self._build_prompt()

        # Tokenize
        self.prompt_tokens = self.tokenizer.encode(prompt)

        # Build model input
        observation = ModelInput(
            token_ids=self.prompt_tokens,
        )

        stop_condition = StopCondition(
            max_tokens=self.max_tokens,
            stop_strings=['</sub_question_proposal>', '</hypothesis_proposal>',
                          '</mechanism_proposal>', '</experiment_proposal>',
                          '</rival_hypotheses_proposal>'],
        )

        return observation, stop_condition

    async def step(self, action: Action) -> StepResult:
        """Process model response and compute reward."""
        # Decode response
        response_tokens = action.token_ids if hasattr(action, 'token_ids') else action
        self.response_text = self.tokenizer.decode(response_tokens)

        # Parse proposal
        parser = PARSERS.get(self.task_type)
        self.proposal = parser(self.response_text) if parser else None

        # Log parse result for debugging
        if self.proposal is None:
            # Use DEBUG level since validity rate is typically >99%
            # Most failures are truncation (output cut before closing tag)
            response_preview = self.response_text[:300] if self.response_text else 'empty'
            logging.debug(
                f"Parse failed for task={self.task_type}; "
                f"response_preview={response_preview}"
            )
        else:
            logging.debug(
                f"Parsed proposal: valid={self.proposal.is_valid}, "
                f"errors={self.proposal.validation_errors}"
            )

        # Compute base reward
        if self.proposal is None:
            # Failed to parse
            reward = 0.0
            metrics = {
                'parse_success': 0,
                'validation_success': 0,
                'task_type': self.task_type,
            }
        else:
            metrics = {
                'parse_success': 1,
                'validation_success': 1 if self.proposal.is_valid else 0,
                'validation_errors': len(self.proposal.validation_errors),
                'task_type': self.task_type,
                'confidence': self.proposal.confidence,
            }

            # Compute discovery reward
            if self.reward_aggregator:
                reward_result = await self._compute_discovery_reward()
                reward = reward_result.get('total_reward', 0.5)
                metrics.update(reward_result.get('component_scores', {}))
                self._last_novelty_score = reward_result.get('component_scores', {}).get(
                    'novelty_constrained', 0.0
                )
                self._last_grounding_score = reward_result.get('component_scores', {}).get(
                    'grounding', 0.0
                )
                # Include discovery_context for graph metrics tracking
                if 'discovery_context' in reward_result:
                    metrics['discovery_context'] = reward_result['discovery_context']
            else:
                # Simple validation-based reward
                reward = 0.7 if self.proposal.is_valid else 0.3

            # Frozen critic validation
            if self.frozen_critic and self.proposal.is_valid:
                critic_result = await self._run_frozen_critic()
                critic_score = critic_result.get('score', 0.5)
                # Blend critic score
                blend = max(0.0, min(1.0, self.critic_weight))
                reward = (1 - blend) * reward + blend * critic_score
                metrics['critic_score'] = critic_score

            # Defer writes until guards have run; mark pending
            if self.proposal.is_valid and self.speculative_writer:
                self._pending_write = True

        return StepResult(
            reward=reward,
            episode_done=True,
            metrics=metrics,
        )

    async def _compute_discovery_reward(self) -> Dict[str, Any]:
        """Compute discovery-specific reward."""
        if not self.reward_aggregator:
            return {'total_reward': 0.5}

        # Build discovery context if context builder available
        context = None
        if self.context_builder:
            pressure_point_id = self._get_pressure_point_id()
            if pressure_point_id:
                # Generate embedding for proposal if generator available
                proposal_embedding = None
                if self.embedding_generator and self.response_text:
                    proposal_embedding = await self.embedding_generator.generate(
                        self.response_text[:8000]  # Truncate for token limit
                    )

                context = await self.context_builder.get_discovery_context(
                    pressure_point_id=pressure_point_id,
                    proposal_embedding=proposal_embedding,
                    proposal_text=self.response_text or "",
                    task_type=self.task_type,
                )

        # Compute reward
        result = self.reward_aggregator.compute(
            proposal=self.proposal,
            task_type=self.task_type,
            context=context,
            response_text=self.response_text,
        )

        # Include context in result for tracking graph-based metrics
        result['discovery_context'] = context

        return result

    async def commit_speculative_write(self) -> Optional[Any]:
        """Commit pending speculative write after guards pass."""
        if not self._pending_write or not self.speculative_writer or not self.proposal:
            return None

        self._pending_write = False
        node_ids = await self._write_to_speculative_layer()

        # Register speculative ids for self-reinforcement guard tracking
        if self.failure_guards and hasattr(self.failure_guards, 'register_speculative'):
            if isinstance(node_ids, list):
                for nid in node_ids:
                    self.failure_guards.register_speculative(nid)
            elif node_ids:
                self.failure_guards.register_speculative(node_ids)

        return node_ids

    async def _run_frozen_critic(self) -> Dict[str, Any]:
        """Run frozen critic on proposal."""
        if not self.frozen_critic:
            return {'score': 0.5}

        result = await self.frozen_critic.evaluate_proposal(
            proposal=self.proposal,
            task_type=self.task_type,
            task_data=self.task_data,
        )

        return result

    async def _write_to_speculative_layer(self):
        """Write proposal to speculative layer (shadow mode)."""
        if not self.speculative_writer:
            return None

        pressure_point_id = self._get_pressure_point_id()

        if self.task_type == 'hypothesis_proposal' and isinstance(self.proposal, HypothesisProposal):
            return await self.speculative_writer.write_hypothesis(
                proposal=self.proposal,
                pressure_point_id=pressure_point_id,
                novelty_score=self._last_novelty_score,
                grounding_score=self._last_grounding_score,
            )
        elif self.task_type == 'mechanism_proposal' and isinstance(self.proposal, MechanismProposal):
            return await self.speculative_writer.write_mechanism(
                proposal=self.proposal,
                anomaly_id=pressure_point_id,
                novelty_score=self._last_novelty_score,
                grounding_score=self._last_grounding_score,
            )
        elif self.task_type == 'experiment_design' and isinstance(self.proposal, ExperimentProposal):
            return await self.speculative_writer.write_experiment(
                proposal=self.proposal,
                hypothesis_id=self.task_data.get('hypothesis_id', ''),
                novelty_score=self._last_novelty_score,
                grounding_score=self._last_grounding_score,
            )
        elif self.task_type == 'open_question_elaboration' and isinstance(self.proposal, SubQuestionProposal):
            return await self.speculative_writer.write_sub_questions(
                proposal=self.proposal,
                parent_question_id=pressure_point_id,
            )
        elif self.task_type == 'rival_hypothesis_generation' and isinstance(self.proposal, RivalHypothesesProposal):
            return await self.speculative_writer.write_rival_hypotheses(
                proposal=self.proposal,
                original_hypothesis_id=pressure_point_id,
            )
        return None

    def _get_pressure_point_id(self) -> str:
        """Extract pressure point ID from task data."""
        if self.task_type == 'open_question_elaboration':
            return self.task_data.get('question_id', '')
        elif self.task_type == 'hypothesis_proposal':
            return self.task_data.get('pressure_point_id', '')
        elif self.task_type == 'mechanism_proposal':
            return self.task_data.get('anomaly_id', '')
        elif self.task_type == 'experiment_design':
            return self.task_data.get('hypothesis_id', '')
        elif self.task_type == 'rival_hypothesis_generation':
            return self.task_data.get('hypothesis_a_id', '')
        return ''
