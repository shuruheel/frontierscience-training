#!/usr/bin/env python3
"""
Comprehensive Training Data Validation Script

Validates training data at every stage of the pipeline:
1. Input field validation (required fields present and non-empty)
2. Target validation (substantive content, no meta-commentary, no markdown)
3. RL reward compatibility (contains patterns needed for reward signals)

Supports two validation versions:
- V1 (legacy): Basic validation for original 3-component reward function
- V2 (grounded): Strict validation for 5-component graph-grounded reward function

Usage:
    python scripts/validate_training_data.py data/sft_samples_v5_clean/
    python scripts/validate_training_data.py data/sft_samples_v5_clean/ --task claim_evidence
    python scripts/validate_training_data.py data/sft_samples_v5_clean/ --verbose
    python scripts/validate_training_data.py data/sft_samples_v5_clean/ --output report.json

    # V2 validation (stricter, aligned with V2 reward function)
    python scripts/validate_training_data.py data/sft_samples/ --version v2

    # Compare both versions
    python scripts/validate_training_data.py data/sft_samples/ --compare-versions
"""

import json
import re
import argparse
from pathlib import Path
from dataclasses import dataclass, field
from typing import Dict, List, Any, Optional, Tuple
from collections import defaultdict


# =============================================================================
# TASK SCHEMAS - Define requirements for each task type
# =============================================================================

TASK_SCHEMAS = {
    # Phase 4 discovery tasks
    'open_question_elaboration': {
        'target_field': 'target',
        'allow_empty_target': True,
        'required_input_fields': {
            'question_text': {'min_length': 20, 'description': 'Open question text'},
            'gap_type': {'min_length': 3, 'description': 'Gap type'},
            'importance': {'min_length': 1, 'description': 'Importance score'},
        },
        'target_min_length': 80,
        'target_min_words': 15,
    },
    'hypothesis_proposal': {
        'target_field': 'target',
        'allow_empty_target': True,
        'required_input_fields': {
            'pressure_point_content': {'min_length': 30, 'description': 'Pressure point content'},
            'pressure_point_type': {'min_length': 3, 'description': 'Type of pressure point'},
        },
        'target_min_length': 120,
        'target_min_words': 25,
    },
    'mechanism_proposal': {
        'target_field': 'target',
        'allow_empty_target': True,
        'required_input_fields': {
            'anomaly_content': {'min_length': 30, 'description': 'Anomaly content'},
            'claims_to_explain': {'min_items': 1, 'item_min_length': 10, 'description': 'Claims to explain'},
        },
        'target_min_length': 120,
        'target_min_words': 25,
    },
    'experiment_design': {
        'target_field': 'target',
        'allow_empty_target': True,
        'required_input_fields': {
            'hypothesis_statement': {'min_length': 30, 'description': 'Hypothesis statement'},
            'hypothesis_id': {'min_length': 3, 'description': 'Hypothesis ID'},
        },
        'recommended_input_fields': {  # Warnings not errors
            'predicted_observations': {'min_items': 1, 'description': 'Predicted observations'},
            'constraints': {'min_items': 1, 'description': 'Experimental constraints'},
            'domain': {'min_length': 3, 'description': 'Scientific domain'},
        },
        'target_min_length': 120,
        'target_min_words': 25,
    },
    'rival_hypothesis_generation': {
        'target_field': 'target',
        'allow_empty_target': True,
        'required_input_fields': {
            'hypothesis_a_statement': {'min_length': 30, 'description': 'Original hypothesis'},
            'addressed_pressure_point_content': {'min_length': 20, 'description': 'Pressure point content'},
        },
        'target_min_length': 120,
        'target_min_words': 25,
    },
    'claim_evidence': {
        'target_field': 'assessment',
        'required_input_fields': {
            'claim_text': {'min_length': 10, 'description': 'Claim to evaluate'},
            'evidences': {'min_items': 1, 'item_min_length': 10, 'description': 'Supporting evidence'},
        },
        'target_min_length': 100,
        'target_min_words': 20,
        'rl_reward_patterns': {
            'evidence_reference': [
                'evidence', 'data', 'finding', 'result', 'study', 'shows', 'suggests',
                'demonstrates', 'indicates', 'confirms', 'supports', 'validates'
            ],
            'quantitative': [
                '%', 'percent', 'correlation', 'significant', 'p-value', 'sample',
                'increase', 'decrease', 'effect'
            ],
            'assessment': [
                'supports', 'validates', 'confirms', 'demonstrates', 'weakens',
                'undermines', 'challenges', 'partially', 'limitation', 'however'
            ],
        },
    },
    'argument_evaluation': {
        'target_field': 'conclusion',
        'required_input_fields': {
            'argument_type': {'allowed_values': ['deductive', 'inductive', 'abductive', 'analogical', 'causal', 'statistical', 'mechanistic', 'explanatory', 'authoritative']},
            'argument_summary': {'min_length': 20, 'description': 'Argument summary'},
            'premises': {'min_items': 1, 'item_min_length': 5, 'description': 'Argument premises'},
        },
        'target_min_length': 50,
        'target_min_words': 15,
        'rl_reward_patterns': {
            'logical_connectives': [
                'therefore', 'thus', 'hence', 'consequently', 'because', 'since',
                'given', 'implies', 'follows', 'conclude', 'means'
            ],
            # NOTE: confidence_markers are argument-type-specific and checked dynamically
            # See ARGUMENT_TYPE_CONFIDENCE_MARKERS below
        },
        # Mark this task as needing dynamic pattern checking
        'dynamic_rl_patterns': True,
    },
    'warrant_assessment': {
        'target_field': 'assessment',
        'required_input_fields': {
            'claim_text': {'min_length': 10, 'description': 'Claim to assess'},
            'warrants': {'min_items': 1, 'item_min_length': 10, 'description': 'Warrants/justifications'},
        },
        'target_min_length': 80,
        'target_min_words': 15,
        'rl_reward_patterns': {
            'warrant_reference': [
                'warrant', 'principle', 'justif', 'ground', 'basis', 'support'
            ],
            'strength_terms': [
                'strong', 'weak', 'sufficient', 'insufficient', 'adequate',
                'compelling', 'convincing', 'limited'
            ],
        },
    },
    'hypothesis_completion': {
        'target_field': 'complete_hypothesis',
        'required_input_fields': {
            'partial_hypothesis': {'min_length': 10, 'description': 'Partial hypothesis'},
            'evidence': {'min_items': 0, 'description': 'Supporting evidence'},  # Can be empty
            'theories': {'min_length': 0, 'description': 'Theory context'},  # Can be empty
        },
        'target_min_length': 80,
        'target_min_words': 15,
        'rl_reward_patterns': {
            'testability': [
                'predict', 'expect', 'measur', 'observ', 'test', 'experiment',
                'would', 'should', 'could'
            ],
            'mechanism': [
                'mechanism', 'process', 'because', 'through', 'via', 'by'
            ],
        },
    },
    'contradiction_resolution': {
        'target_field': 'resolution',
        'required_input_fields': {
            'contradiction_description': {'min_length': 10, 'description': 'Description of contradiction'},
            'content_a': {'min_length': 10, 'description': 'First conflicting position'},
            'content_b': {'min_length': 10, 'description': 'Second conflicting position'},
        },
        'target_min_length': 100,
        'target_min_words': 25,
        'rl_reward_patterns': {
            'both_sides': [
                'both', 'each', 'first', 'second', 'one hand', 'other hand',
                'while', 'whereas'
            ],
            'synthesis': [
                'reconcil', 'integrat', 'synthes', 'combin', 'resolv', 'harmoniz'
            ],
            'resolution': [
                'resolution', 'solution', 'therefore', 'thus', 'conclude'
            ],
        },
    },
    'method_justification': {
        'target_field': 'justification',
        'required_input_fields': {
            'method_name': {'min_length': 5, 'description': 'Name of method'},
            'method_description': {'min_length': 10, 'description': 'Method description'},
            'design_type': {'min_length': 3, 'description': 'Experiment design type'},
        },
        'target_min_length': 80,
        'target_min_words': 15,
        'rl_reward_patterns': {
            'structure': [
                'method', 'approach', 'technique', 'procedure', 'design'
            ],
            'validity': [
                'valid', 'appropriate', 'suitable', 'rigorous', 'reliable',
                'controls', 'replicable', 'systematic'
            ],
            'limitations': [
                'limitation', 'however', 'although', 'constraint', 'caveat',
                'drawback', 'weakness', 'challenge'
            ],
        },
    },
    'theory_support': {
        'target_field': 'assessment',
        'required_input_fields': {
            'theory_name': {'min_length': 5, 'description': 'Name of theory'},
            'claims': {'min_items': 1, 'item_min_length': 10, 'description': 'Supporting claims'},
        },
        'target_min_length': 80,
        'target_min_words': 15,
        'rl_reward_patterns': {
            'structure': [
                'theory', 'support', 'claim', 'evidence', 'assessment'
            ],
            'alignment': [
                'align', 'consistent', 'commitment', 'scope', 'explains',
                'accounts for', 'predicts'
            ],
            'grounding': [
                'based on', 'according to', 'demonstrates', 'shows', 'indicates'
            ],
        },
    },
    'mechanism_support': {
        'target_field': 'assessment',
        'required_input_fields': {
            'mechanism_name': {'min_length': 5, 'description': 'Name of mechanism'},
            'components': {'min_items': 1, 'item_min_length': 5, 'description': 'Mechanism components'},
        },
        'target_min_length': 80,
        'target_min_words': 15,
        'rl_reward_patterns': {
            'structure': [
                'mechanism', 'component', 'process', 'function', 'level'
            ],
            'interaction': [
                'interacts', 'causes', 'leads to', 'activates', 'inhibits',
                'regulates', 'modulates', 'triggers'
            ],
            'evidence': [
                'evidence', 'data', 'finding', 'observation', 'supports',
                'demonstrates', 'shows'
            ],
        },
    },
    'anomaly_evidence': {
        'target_field': 'assessment',
        'required_input_fields': {
            'anomaly_description': {'min_length': 10, 'description': 'Description of anomaly'},
            'affected_claims': {'min_items': 0, 'item_min_length': 10, 'description': 'Affected claims'},
        },
        'target_min_length': 80,
        'target_min_words': 15,
        'rl_reward_patterns': {
            'structure': [
                'anomaly', 'challenge', 'evidence', 'claim', 'resolution'
            ],
            'challenge': [
                'challenges', 'contradicts', 'conflicts', 'undermines',
                'questions', 'problematic', 'inconsistent'
            ],
            'severity': [
                'severe', 'moderate', 'minor', 'significant', 'substantial',
                'critical', 'fundamental'
            ],
        },
    },
}

# Phase 4 structural expectations (JSON inside task tags)
PHASE4_TARGET_PATTERNS = {
    'open_question_elaboration': re.compile(
        r'<sub_question_proposal>\s*(\{.*\})\s*</sub_question_proposal>', re.DOTALL | re.IGNORECASE
    ),
    'hypothesis_proposal': re.compile(
        r'<hypothesis_proposal>\s*(\{.*\})\s*</hypothesis_proposal>', re.DOTALL | re.IGNORECASE
    ),
    'mechanism_proposal': re.compile(
        r'<mechanism_proposal>\s*(\{.*\})\s*</mechanism_proposal>', re.DOTALL | re.IGNORECASE
    ),
    'experiment_design': re.compile(
        r'<experiment_proposal>\s*(\{.*\})\s*</experiment_proposal>', re.DOTALL | re.IGNORECASE
    ),
    'rival_hypothesis_generation': re.compile(
        r'<rival_hypotheses_proposal>\s*(\{.*\})\s*</rival_hypotheses_proposal>', re.DOTALL | re.IGNORECASE
    ),
}


# =============================================================================
# ARGUMENT-TYPE-SPECIFIC CONFIDENCE MARKERS
# =============================================================================
# These match the RL reward function in scientific_env.py (lines 648-661)

ARGUMENT_TYPE_CONFIDENCE_MARKERS = {
    'deductive': ['must', 'necessarily', 'certainly', 'definitively', 'valid', 'sound'],
    'inductive': ['likely', 'probably', 'suggests', 'indicates', 'evidence suggests'],
    'abductive': ['best explanation', 'most plausible', 'accounts for', 'explains'],
    'analogical': ['similarly', 'like', 'just as', 'parallel', 'analogous'],
    'causal': ['causes', 'leads to', 'results in', 'produces', 'effect'],
    'statistical': ['on average', 'typically', 'most', 'majority', 'correlation'],
    'mechanistic': ['mechanism', 'process', 'through', 'via', 'operates'],
    'explanatory': ['explains', 'because', 'reason', 'account'],
    'authoritative': ['according to', 'expert', 'authority', 'established'],
}


# =============================================================================
# V2-SPECIFIC VALIDATION REQUIREMENTS
# =============================================================================

# V2 required fields for claim_evidence (needed for V2 reward function)
V2_CLAIM_EVIDENCE_REQUIRED_FIELDS = {
    'evidence_ids': {'min_items': 1, 'description': 'Evidence node IDs for R_sel verification'},
    'evidence_polarity': {'min_items': 1, 'description': 'Polarity map (id -> SUPPORTS/REFUTES)'},
    'certainty': {'min_value': 0.0, 'max_value': 1.0, 'description': 'Certainty degree for R_epi'},
    'truth_status': {'allowed_values': ['proposed', 'supported', 'challenged', 'refuted', 'established'],
                     'description': 'Truth status for R_epi'},
}

# V2 RL reward pattern requirements (aligned with reward_components.py)
V2_CLAIM_EVIDENCE_RL_PATTERNS = {
    'evidence_selection': [
        'evidence', 'finding', 'result', 'study', 'data', 'observation',
        'demonstrates', 'shows', 'indicates'
    ],
    'quantitative_grounding': [
        '%', 'percent', 'correlation', 'significant', 'p-value', 'p=', 'n=',
        'sample', 'effect size', 'confidence interval'
    ],
    'warrant_reasoning': [
        'because', 'therefore', 'since', 'given', 'implies', 'mechanism',
        'causes', 'leads to', 'correlation', 'causal'
    ],
    'epistemic_calibration': [
        'strongly', 'definitively', 'suggests', 'indicates', 'tentatively',
        'preliminary', 'moderate', 'compelling', 'limited'
    ],
    'structural_markers': [
        'supports', 'validates', 'challenges', 'undermines', 'confirms',
        'however', 'although', 'limitation', 'caveat'
    ],
}

# Epistemic calibration expectations based on certainty
# NOTE: Updated to align with EPISTEMIC_CALIBRATION_ADDENDUM - avoid absolute terms
EPISTEMIC_CALIBRATION_EXPECTATIONS = {
    'high': {  # certainty >= 0.8
        'expected_markers': ['strongly', 'compelling', 'robust', 'provides strong evidence'],
        'unexpected_markers': ['tentatively', 'preliminary', 'limited', 'weak'],
    },
    'medium': {  # 0.5 <= certainty < 0.8
        'expected_markers': ['suggests', 'indicates', 'moderate', 'provides support'],
        'unexpected_markers': ['proves', 'certainly', 'conclusively', 'definitively'],
    },
    'low': {  # certainty < 0.5
        'expected_markers': ['tentatively', 'preliminary', 'limited', 'weak', 'insufficient'],
        'unexpected_markers': ['strongly', 'proves', 'compelling', 'clearly establishes'],
    },
}

# =============================================================================
# CONTROVERSIAL EXAMPLE VALIDATION (Epistemic Calibration)
# =============================================================================

# Markers that should NOT appear in controversial examples (overconfident)
# Aligned with scientific_env.py _compute_epistemic_penalty() overconfident_markers
CONTROVERSIAL_FORBIDDEN_MARKERS = [
    'proves', 'definitively', 'conclusively', 'establishes beyond doubt',
    'unambiguously', 'irrefutably', 'undeniably', 'without question',
    'certainly', 'definitely proves', 'clearly demonstrates'
]

# Markers that SHOULD appear in controversial examples (calibrated)
CONTROVERSIAL_EXPECTED_MARKERS = [
    # Hedging
    'may', 'might', 'possibly', 'potentially', 'appears to',
    'suggests', 'indicates', 'provides evidence for',
    # Uncertainty acknowledgment
    'uncertain', 'unclear', 'ambiguous', 'inconclusive',
    # Partial support
    'partial support', 'limited evidence', 'tentative', 'qualified support',
    # Alternatives/limitations
    'alternative', 'limitation', 'caveat', 'however', 'although',
]


def extract_specific_numbers(text: str) -> set:
    """Extract specific numbers from text, excluding common numbers.

    Returns set of numbers that appear in the text, excluding very common
    numbers (0-10, 100) that are unlikely to be hallucinated statistics.
    """
    if not text:
        return set()

    # Find all numbers (integers and decimals)
    numbers = set(re.findall(r'\b\d+\.?\d*\b', text))

    # Common numbers to exclude (not specific statistics)
    common_numbers = {'0', '1', '2', '3', '4', '5', '6', '7', '8', '9', '10', '100'}

    return numbers - common_numbers


def extract_evidence_numbers(evidence_items: List[Dict]) -> set:
    """Extract all numbers from evidence items (descriptions + properties)."""
    numbers = set()

    for ev in evidence_items:
        if not isinstance(ev, dict):
            continue

        # From description
        desc = ev.get('description', '')
        numbers.update(re.findall(r'\b\d+\.?\d*\b', desc))

        # From quantitative properties
        if ev.get('quantitative_value') is not None:
            numbers.add(str(ev['quantitative_value']))
        if ev.get('sample_size') is not None:
            numbers.add(str(ev['sample_size']))
        if ev.get('statistical_significance') is not None:
            numbers.add(str(ev['statistical_significance']))

    return numbers


def check_hallucinated_numbers(target: str, evidence_items: List[Dict]) -> List[str]:
    """Check for potentially hallucinated numbers in target.

    Returns list of issues if numbers in target don't appear in evidence.
    """
    issues = []

    target_numbers = extract_specific_numbers(target)
    evidence_numbers = extract_evidence_numbers(evidence_items)

    hallucinated = target_numbers - evidence_numbers

    if hallucinated:
        # Categorize severity
        if len(hallucinated) <= 2:
            issues.append(f"Minor hallucination warning: numbers {hallucinated} not in evidence")
        elif len(hallucinated) <= 5:
            issues.append(f"Moderate hallucination: numbers {hallucinated} not in evidence")
        else:
            issues.append(f"Severe hallucination: {len(hallucinated)} numbers not in evidence: {hallucinated}")

    return issues


def check_polarity_alignment(target: str, evidence_items: List[Dict], evidence_polarity: Dict[str, str]) -> List[str]:
    """Check if target correctly reflects evidence polarity (SUPPORTS vs REFUTES).

    Returns list of issues if polarity is misrepresented.
    """
    issues = []
    target_lower = target.lower()

    # Supporting language
    support_terms = ['supports', 'confirms', 'validates', 'demonstrates', 'establishes', 'provides evidence for']
    # Refuting language
    refute_terms = ['refutes', 'contradicts', 'challenges', 'undermines', 'weakens', 'against']

    for ev in evidence_items:
        if not isinstance(ev, dict):
            continue

        ev_id = ev.get('id', '')
        polarity = evidence_polarity.get(ev_id, ev.get('polarity', 'SUPPORTS'))
        desc = ev.get('description', '').lower()

        # Extract key terms from evidence description
        desc_words = set(desc.split()[:10])  # First 10 words as fingerprint

        # Check if this evidence is referenced in the target
        if not any(word in target_lower for word in desc_words if len(word) > 4):
            continue  # Evidence not referenced, skip

        # Check polarity alignment
        has_support_lang = any(term in target_lower for term in support_terms)
        has_refute_lang = any(term in target_lower for term in refute_terms)

        if polarity == 'REFUTES' and has_support_lang and not has_refute_lang:
            issues.append(f"Polarity mismatch: REFUTES evidence described with supporting language")
        elif polarity == 'SUPPORTS' and has_refute_lang and not has_support_lang:
            issues.append(f"Polarity mismatch: SUPPORTS evidence described with refuting language")

    return issues


def check_epistemic_calibration(target: str, certainty: float, truth_status: str) -> List[str]:
    """Check if target language matches the certainty level.

    Returns list of issues if confidence language doesn't match certainty.
    """
    issues = []
    target_lower = target.lower()

    # Determine expected calibration level
    if certainty >= 0.8:
        level = 'high'
    elif certainty >= 0.5:
        level = 'medium'
    else:
        level = 'low'

    expectations = EPISTEMIC_CALIBRATION_EXPECTATIONS[level]

    # Check for expected markers
    has_expected = any(marker in target_lower for marker in expectations['expected_markers'])
    has_unexpected = any(marker in target_lower for marker in expectations['unexpected_markers'])

    if has_unexpected and not has_expected:
        issues.append(f"Epistemic miscalibration: certainty={certainty:.2f} ({level}) but uses {level}-inappropriate language")

    return issues


def check_controversial_calibration(target: str) -> Tuple[List[str], Dict[str, Any]]:
    """Check if controversial example uses appropriately calibrated language.

    For controversial examples (epistemic calibration), we:
    - Penalize overconfident language (proves, definitively, etc.)
    - Reward calibrated uncertainty language (suggests, may, limitation, etc.)

    Returns (list of issues, metrics dict).
    """
    issues = []
    metrics = {}
    target_lower = target.lower()

    # Check for forbidden (overconfident) markers
    forbidden_found = [m for m in CONTROVERSIAL_FORBIDDEN_MARKERS if m in target_lower]
    metrics['forbidden_markers_count'] = len(forbidden_found)

    if forbidden_found:
        issues.append(f"Controversial example uses overconfident language: {forbidden_found[:3]}")

    # Check for expected (calibrated) markers
    expected_found = [m for m in CONTROVERSIAL_EXPECTED_MARKERS if m in target_lower]
    metrics['calibrated_markers_count'] = len(expected_found)

    if len(expected_found) == 0:
        issues.append("Controversial example lacks calibrated uncertainty language (suggests, may, limitation, etc.)")

    # Overall calibration score
    metrics['calibration_score'] = min(1.0, len(expected_found) * 0.1) - min(0.5, len(forbidden_found) * 0.25)

    return issues, metrics


# =============================================================================
# META-COMMENTARY DETECTION PATTERNS
# =============================================================================

# IMPORTANT: These patterns must be VERY specific to avoid false positives.
# Phrases like "without information about" are VALID scientific critique.
# We only want to catch actual AI self-references and requests for input.

META_COMMENTARY_PATTERNS = [
    # Direct AI self-references (very specific)
    r"^I (cannot|can't|am unable to|would need to) (assess|evaluate|analyze|determine|proceed)",
    r"^(to |in order to )(assess|evaluate|analyze) this.* I (would |)need",
    r"I (don't|do not) have (enough|sufficient|the) (information|data|context)",

    # Asking user for input
    r"please (provide|share|give|specify|clarify)",
    r"could you (provide|share|give|specify|clarify)",
    r"if you (provide|share|give|specify|clarify|could)",
    r"you (have not|haven't|did not|didn't) (provide|specify|include|give)",

    # Generic templated responses
    r"^this claim is (well-)?supported by \d+ piece",
    r"^this argument follows (logically )?from its premises\.?$",
    r"^this hypothesis is testable based on the available evidence\.?$",
    r"^this contradiction can be resolved by examining",

    # Self-referential AI patterns (start of text)
    r"^as an ai",
    r"^let me (help you |)?(analyze|evaluate|assess)",
    r"^i'll (help|analyze|evaluate|assess)",

    # Missing content - only when explicitly stating content is missing (at start of text)
    # NOTE: "no evidence is provided for X" in mid-text is VALID scientific critique
    r"^(the |)(claim|evidence|premise)s? (is |are |was |were )(not |)(provided|specified|given|available)",
    r"(claim|evidence|premise)s? appear(s)? to be (missing|empty|blank|unavailable)",
    r"^no (claim|evidence|premise)s? (is |are |was |were )(provided|specified|given)",  # Only at start
]

MARKDOWN_PATTERNS = [
    r'^#{1,6}\s',           # Headers
    r'\*\*[^*]+\*\*',       # Bold
    r'^[\-\*•]\s',          # Bullet points
    r'^\d+\.\s',            # Numbered lists
    r'\[.+\]\(.+\)',        # Links
    r'```',                 # Code blocks
]


# =============================================================================
# VALIDATION FUNCTIONS
# =============================================================================

@dataclass
class ValidationIssue:
    """Single validation issue"""
    issue_type: str  # 'error' or 'warning'
    category: str    # 'input', 'target', 'rl_reward'
    field: str
    message: str
    example_index: int
    example_id: Optional[str] = None


@dataclass
class ValidationResult:
    """Validation result for a single example"""
    is_valid: bool
    issues: List[ValidationIssue] = field(default_factory=list)


@dataclass
class TaskValidationReport:
    """Validation report for a single task"""
    task_name: str
    total_examples: int
    valid_examples: int
    invalid_examples: int
    validity_rate: float
    issues_by_category: Dict[str, int] = field(default_factory=dict)
    sample_issues: List[ValidationIssue] = field(default_factory=list)
    rl_reward_coverage: Dict[str, float] = field(default_factory=dict)


def check_meta_commentary(text: str) -> List[str]:
    """Check for meta-commentary patterns in text"""
    issues = []
    text_lower = text.lower()
    for pattern in META_COMMENTARY_PATTERNS:
        if re.search(pattern, text_lower):
            issues.append(f"Meta-commentary pattern: {pattern}")
    return issues


def check_markdown(text: str) -> List[str]:
    """Check for markdown formatting in text"""
    issues = []
    for pattern in MARKDOWN_PATTERNS:
        if re.search(pattern, text, re.MULTILINE):
            issues.append(f"Markdown pattern: {pattern}")
    return issues


def check_rl_reward_patterns(text: str, patterns: Dict[str, List[str]]) -> Dict[str, bool]:
    """Check if text contains RL reward patterns"""
    text_lower = text.lower()
    coverage = {}
    for category, keywords in patterns.items():
        has_pattern = any(kw in text_lower for kw in keywords)
        coverage[category] = has_pattern
    return coverage


def validate_input_field(value: Any, requirements: Dict, field_name: str, example_idx: int) -> List[ValidationIssue]:
    """Validate a single input field against requirements"""
    issues = []

    if value is None:
        issues.append(ValidationIssue(
            issue_type='error',
            category='input',
            field=field_name,
            message=f"Field is None",
            example_index=example_idx
        ))
        return issues

    # String field validation
    if isinstance(value, str):
        if 'min_length' in requirements and len(value) < requirements['min_length']:
            issues.append(ValidationIssue(
                issue_type='error',
                category='input',
                field=field_name,
                message=f"Too short: {len(value)} < {requirements['min_length']} chars",
                example_index=example_idx
            ))
        if 'allowed_values' in requirements and value not in requirements['allowed_values']:
            issues.append(ValidationIssue(
                issue_type='error',
                category='input',
                field=field_name,
                message=f"Invalid value: '{value}' not in {requirements['allowed_values']}",
                example_index=example_idx
            ))

    # List field validation
    elif isinstance(value, list):
        min_items = requirements.get('min_items', 0)
        if len(value) < min_items:
            issues.append(ValidationIssue(
                issue_type='error',
                category='input',
                field=field_name,
                message=f"Too few items: {len(value)} < {min_items}",
                example_index=example_idx
            ))

        item_min_length = requirements.get('item_min_length', 0)
        for i, item in enumerate(value):
            if isinstance(item, str) and len(item) < item_min_length:
                issues.append(ValidationIssue(
                    issue_type='warning',
                    category='input',
                    field=f"{field_name}[{i}]",
                    message=f"Item too short: {len(item)} < {item_min_length} chars",
                    example_index=example_idx
                ))

    return issues


def validate_target(target: str, schema: Dict, example_idx: int,
                    task_name: str = None, example: Dict = None) -> Tuple[List[ValidationIssue], Dict[str, bool]]:
    """Validate target field

    Args:
        target: Target text to validate
        schema: Task schema with validation requirements
        example_idx: Index of example in dataset
        task_name: Name of task (for dynamic pattern checking)
        example: Full example dict (for argument-type-specific patterns)
    """
    issues = []
    rl_coverage = {}

    allow_empty = schema.get('allow_empty_target', False)

    if not target or not isinstance(target, str):
        if allow_empty:
            return issues, rl_coverage
        issues.append(ValidationIssue(
            issue_type='error',
            category='target',
            field='target',
            message="Target is empty or not a string",
            example_index=example_idx
        ))
        return issues, rl_coverage

    # Length checks
    if len(target) < schema.get('target_min_length', 50):
        issues.append(ValidationIssue(
            issue_type='error',
            category='target',
            field='target',
            message=f"Target too short: {len(target)} < {schema['target_min_length']} chars",
            example_index=example_idx
        ))

    word_count = len(target.split())
    if word_count < schema.get('target_min_words', 10):
        issues.append(ValidationIssue(
            issue_type='error',
            category='target',
            field='target',
            message=f"Target too few words: {word_count} < {schema['target_min_words']}",
            example_index=example_idx
        ))

    # Meta-commentary check
    meta_issues = check_meta_commentary(target)
    for meta in meta_issues:
        issues.append(ValidationIssue(
            issue_type='error',
            category='target',
            field='target',
            message=meta,
            example_index=example_idx
        ))

    # Markdown check
    markdown_issues = check_markdown(target)
    for md in markdown_issues:
        issues.append(ValidationIssue(
            issue_type='warning',
            category='target',
            field='target',
            message=md,
            example_index=example_idx
        ))

    # Phase 4 structural validation (JSON inside task tags)
    if task_name in PHASE4_TARGET_PATTERNS:
        p4_issues = validate_phase4_target(task_name, target, example_idx)
        issues.extend(p4_issues)

    # RL reward pattern check
    if 'rl_reward_patterns' in schema:
        # Build patterns dict, handling dynamic patterns for argument_evaluation
        patterns = dict(schema['rl_reward_patterns'])

        # For argument_evaluation, add argument-type-specific confidence markers
        if task_name == 'argument_evaluation' and schema.get('dynamic_rl_patterns') and example:
            arg_type = example.get('argument_type', 'deductive')
            confidence_markers = ARGUMENT_TYPE_CONFIDENCE_MARKERS.get(
                arg_type, ARGUMENT_TYPE_CONFIDENCE_MARKERS['deductive']
            )
            patterns['confidence_markers'] = confidence_markers

        rl_coverage = check_rl_reward_patterns(target, patterns)
        missing_patterns = [k for k, v in rl_coverage.items() if not v]
        if missing_patterns:
            issues.append(ValidationIssue(
                issue_type='warning',
                category='rl_reward',
                field='target',
                message=f"Missing RL reward patterns: {missing_patterns}",
                example_index=example_idx
            ))

    return issues, rl_coverage


def validate_phase4_target(task_name: str, target: str, example_idx: int) -> List[ValidationIssue]:
    """Validate Phase 4 discovery task targets for structure and required fields."""
    issues: List[ValidationIssue] = []
    pattern = PHASE4_TARGET_PATTERNS.get(task_name)
    if not pattern:
        return issues

    match = pattern.search(target)
    if not match:
        issues.append(ValidationIssue(
            issue_type='error',
            category='target_structure',
            field='target',
            message=f"Missing or malformed {task_name} JSON payload",
            example_index=example_idx
        ))
        return issues

    try:
        data = json.loads(match.group(1))
    except json.JSONDecodeError as e:
        issues.append(ValidationIssue(
            issue_type='error',
            category='target_structure',
            field='target',
            message=f"Invalid JSON: {e}",
            example_index=example_idx
        ))
        return issues

    def err(msg: str):
        issues.append(ValidationIssue(
            issue_type='error',
            category='target_structure',
            field='target',
            message=msg,
            example_index=example_idx
        ))

    if task_name == 'open_question_elaboration':
        subs = data.get('sub_questions', [])
        if not isinstance(subs, list) or len(subs) < 2:
            err("sub_questions must be a list with at least 2 items")
        for i, sq in enumerate(subs):
            if not isinstance(sq, dict):
                err(f"sub_questions[{i}] must be an object")
                continue
            if not sq.get('text'):
                err(f"sub_questions[{i}].text missing")
            if not isinstance(sq.get('tractability'), (int, float)):
                err(f"sub_questions[{i}].tractability must be numeric")
            if 'priority' not in sq:
                err(f"sub_questions[{i}].priority missing")
        if 'decomposition_rationale' not in data:
            err("decomposition_rationale missing")
        if 'ranking_criteria' not in data:
            err("ranking_criteria missing")
        if 'parent_question_id' not in data:
            err("parent_question_id missing")
    elif task_name == 'hypothesis_proposal':
        for field in ['statement', 'hypothesis_type', 'predicted_observations',
                      'addresses_pressure_point', 'grounding_evidence_ids',
                      'testability_reasoning', 'novelty_justification']:
            if field not in data:
                err(f"{field} missing")
        preds = data.get('predicted_observations', [])
        if not isinstance(preds, list) or len(preds) < 1:
            err("predicted_observations must be a non-empty list")
    elif task_name == 'mechanism_proposal':
        for field in ['name', 'description', 'components', 'interactions',
                      'level', 'input', 'output', 'addresses_anomaly']:
            if field not in data:
                err(f"{field} missing")
        comps = data.get('components', [])
        inters = data.get('interactions', [])
        if not isinstance(comps, list) or len(comps) < 2:
            err("components must be a list with at least 2 items")
        if not isinstance(inters, list) or len(inters) < 1:
            err("interactions must be a list with at least 1 item")
        allowed_levels = {'molecular', 'cellular', 'organismal', 'population', 'social', 'physical', 'unknown'}
        level = data.get('level')
        if level and level not in allowed_levels:
            err(f"level must be one of {sorted(allowed_levels)}")
    elif task_name == 'experiment_design':
        for field in ['name', 'description', 'design_type', 'variables_manipulated',
                      'variables_measured', 'controls', 'expected_results_if_true',
                      'expected_results_if_false', 'tests_hypothesis', 'uses_method']:
            if field not in data:
                err(f"{field} missing")
        design = data.get('design_type')
        allowed_designs = {'controlled', 'randomized', 'observational', 'quasi_experimental', 'natural', 'simulation'}
        if design and design not in allowed_designs:
            err(f"design_type must be one of {sorted(allowed_designs)}")
    elif task_name == 'rival_hypothesis_generation':
        rivals = data.get('rival_hypotheses', [])
        if not isinstance(rivals, list) or len(rivals) < 2:
            err("rival_hypotheses must have at least 2 items")
        for i, rh in enumerate(rivals):
            if not isinstance(rh, dict):
                err(f"rival_hypotheses[{i}] must be an object")
                continue
            if not rh.get('statement'):
                err(f"rival_hypotheses[{i}].statement missing")
            preds = rh.get('predictions', [])
            if not isinstance(preds, list) or len(preds) < 1:
                err(f"rival_hypotheses[{i}].predictions must be non-empty list")
        for field in ['comparison_to_original', 'discriminating_tests', 'original_hypothesis_id']:
            if field not in data:
                err(f"{field} missing")
        tests = data.get('discriminating_tests', [])
        if not isinstance(tests, list) or len(tests) < 1:
            err("discriminating_tests must be non-empty list")

    return issues


def validate_claim_evidence_v2(example: Dict, target: str, example_idx: int) -> List[ValidationIssue]:
    """V2-specific validations for claim_evidence.

    Performs additional checks aligned with V2 reward function:
    - V2 required fields (evidence_ids, evidence_polarity, certainty, truth_status)
    - Hallucination detection (strict number matching)
    - Polarity alignment check
    - Epistemic calibration check

    Returns list of validation issues (errors and warnings).
    """
    issues = []

    # 1. Check V2 required fields
    for field, requirements in V2_CLAIM_EVIDENCE_REQUIRED_FIELDS.items():
        value = example.get(field)

        if value is None:
            issues.append(ValidationIssue(
                issue_type='warning',
                category='v2_input',
                field=field,
                message=f"V2 field missing: {field} ({requirements.get('description', '')})",
                example_index=example_idx
            ))
            continue

        # List field validation
        if 'min_items' in requirements and isinstance(value, (list, dict)):
            count = len(value)
            if count < requirements['min_items']:
                issues.append(ValidationIssue(
                    issue_type='warning',
                    category='v2_input',
                    field=field,
                    message=f"V2 field too few items: {count} < {requirements['min_items']}",
                    example_index=example_idx
                ))

        # Value range validation
        if 'min_value' in requirements and isinstance(value, (int, float)):
            if value < requirements['min_value'] or value > requirements.get('max_value', float('inf')):
                issues.append(ValidationIssue(
                    issue_type='warning',
                    category='v2_input',
                    field=field,
                    message=f"V2 field out of range: {value}",
                    example_index=example_idx
                ))

        # Allowed values validation
        if 'allowed_values' in requirements and isinstance(value, str):
            if value not in requirements['allowed_values']:
                issues.append(ValidationIssue(
                    issue_type='warning',
                    category='v2_input',
                    field=field,
                    message=f"V2 field invalid value: {value}",
                    example_index=example_idx
                ))

    # 2. Hallucination check (strict number matching)
    evidence_items = example.get('evidence_items', example.get('evidences', []))
    hallucination_issues = check_hallucinated_numbers(target, evidence_items)
    for issue_msg in hallucination_issues:
        severity = 'error' if 'Severe' in issue_msg else 'warning'
        issues.append(ValidationIssue(
            issue_type=severity,
            category='v2_hallucination',
            field='target',
            message=issue_msg,
            example_index=example_idx
        ))

    # 3. Polarity alignment check
    evidence_polarity = example.get('evidence_polarity', {})
    polarity_issues = check_polarity_alignment(target, evidence_items, evidence_polarity)
    for issue_msg in polarity_issues:
        issues.append(ValidationIssue(
            issue_type='warning',
            category='v2_polarity',
            field='target',
            message=issue_msg,
            example_index=example_idx
        ))

    # 4. Epistemic calibration check
    certainty = example.get('certainty', example.get('certainty_degree', 0.5))
    truth_status = example.get('truth_status', 'proposed')
    calibration_issues = check_epistemic_calibration(target, certainty, truth_status)
    for issue_msg in calibration_issues:
        issues.append(ValidationIssue(
            issue_type='warning',
            category='v2_calibration',
            field='target',
            message=issue_msg,
            example_index=example_idx
        ))

    # 5. V2 RL pattern check
    rl_coverage = check_rl_reward_patterns(target, V2_CLAIM_EVIDENCE_RL_PATTERNS)
    missing_patterns = [k for k, v in rl_coverage.items() if not v]
    if len(missing_patterns) >= 3:  # More than half missing is concerning
        issues.append(ValidationIssue(
            issue_type='warning',
            category='v2_rl_reward',
            field='target',
            message=f"Missing V2 RL patterns: {missing_patterns}",
            example_index=example_idx
        ))

    return issues


def validate_example(example: Dict, task_name: str, example_idx: int, version: str = "v1") -> ValidationResult:
    """Validate a single training example.

    Args:
        example: The example dictionary
        task_name: Task type name
        example_idx: Index in the dataset
        version: 'v1' for legacy validation, 'v2' for strict V2 validation
    """
    schema = TASK_SCHEMAS.get(task_name)
    if not schema:
        return ValidationResult(
            is_valid=False,
            issues=[ValidationIssue(
                issue_type='error',
                category='input',
                field='task_type',
                message=f"Unknown task type: {task_name}",
                example_index=example_idx
            )]
        )

    all_issues = []

    # Validate required input fields
    for field_name, requirements in schema['required_input_fields'].items():
        value = example.get(field_name)
        issues = validate_input_field(value, requirements, field_name, example_idx)
        all_issues.extend(issues)

    # Validate recommended input fields (warnings only)
    recommended_fields = schema.get('recommended_input_fields', {})
    for field_name, requirements in recommended_fields.items():
        value = example.get(field_name)
        # Check if field is empty/missing
        is_empty = value is None or value == '' or value == []
        if is_empty:
            all_issues.append(ValidationIssue(
                issue_type='warning',
                category='input_recommended',
                field=field_name,
                message=f"Recommended field '{field_name}' is empty ({requirements.get('description', '')})",
                example_index=example_idx
            ))

    # Validate target
    target_field = schema['target_field']
    target = example.get(target_field, '')
    target_issues, rl_coverage = validate_target(
        target, schema, example_idx,
        task_name=task_name, example=example
    )
    all_issues.extend(target_issues)

    # V2-specific validation for claim_evidence
    if version == "v2" and task_name == 'claim_evidence':
        v2_issues = validate_claim_evidence_v2(example, target, example_idx)
        all_issues.extend(v2_issues)

    # Controversial example validation (epistemic calibration)
    # Check if example is marked as controversial and validate calibrated language
    if example.get('controversial') == 'yes' and target:
        controversial_issues, calibration_metrics = check_controversial_calibration(target)
        for issue_msg in controversial_issues:
            # Overconfident language in controversial examples is an error
            is_error = 'overconfident' in issue_msg.lower()
            all_issues.append(ValidationIssue(
                issue_type='error' if is_error else 'warning',
                category='controversial_calibration',
                field='target',
                message=issue_msg,
                example_index=example_idx
            ))

    # Determine validity (errors make it invalid, warnings don't)
    has_errors = any(i.issue_type == 'error' for i in all_issues)

    return ValidationResult(
        is_valid=not has_errors,
        issues=all_issues
    )


def validate_task_file(filepath: Path, task_name: str, verbose: bool = False,
                       version: str = "v1") -> TaskValidationReport:
    """Validate all examples in a task file.

    Args:
        filepath: Path to task JSON file
        task_name: Name of task
        verbose: Print per-example issues
        version: 'v1' for legacy validation, 'v2' for strict V2 validation
    """
    with open(filepath) as f:
        data = json.load(f)

    valid_count = 0
    invalid_count = 0
    issues_by_category = defaultdict(int)
    sample_issues = []
    all_rl_coverage = defaultdict(list)

    for idx, example in enumerate(data):
        result = validate_example(example, task_name, idx, version=version)

        if result.is_valid:
            valid_count += 1
        else:
            invalid_count += 1

        for issue in result.issues:
            issues_by_category[f"{issue.category}:{issue.issue_type}"] += 1

            # Keep sample issues (first 10)
            if len(sample_issues) < 10 and issue.issue_type == 'error':
                issue.example_id = example.get('id', f"idx_{idx}")
                sample_issues.append(issue)

        if verbose and not result.is_valid:
            print(f"  Example {idx}: {[i.message for i in result.issues if i.issue_type == 'error']}")

    return TaskValidationReport(
        task_name=task_name,
        total_examples=len(data),
        valid_examples=valid_count,
        invalid_examples=invalid_count,
        validity_rate=valid_count / len(data) if data else 0,
        issues_by_category=dict(issues_by_category),
        sample_issues=sample_issues,
    )


def validate_directory(data_dir: Path, task: Optional[str] = None, verbose: bool = False,
                       version: str = "v1") -> Dict[str, TaskValidationReport]:
    """Validate all task files in a directory.

    Args:
        data_dir: Path to directory containing task JSON files
        task: Optional specific task to validate
        verbose: Print per-example issues
        version: 'v1' for legacy validation, 'v2' for strict V2 validation
    """
    reports = {}

    for filepath in sorted(data_dir.glob("*.json")):
        task_name = filepath.stem

        # Skip if specific task requested and this isn't it
        if task and task_name != task:
            continue

        if task_name not in TASK_SCHEMAS:
            print(f"Skipping unknown task: {task_name}")
            continue

        print(f"\nValidating {task_name} (version={version})...")
        report = validate_task_file(filepath, task_name, verbose, version=version)
        reports[task_name] = report

        # Print summary
        status = "✓" if report.validity_rate >= 0.95 else "✗"
        print(f"  {status} {report.valid_examples}/{report.total_examples} valid ({report.validity_rate:.1%})")

        if report.issues_by_category:
            for cat, count in sorted(report.issues_by_category.items()):
                print(f"    - {cat}: {count}")

    return reports


def print_summary(reports: Dict[str, TaskValidationReport]):
    """Print overall validation summary"""
    print("\n" + "=" * 60)
    print("VALIDATION SUMMARY")
    print("=" * 60)

    total_valid = sum(r.valid_examples for r in reports.values())
    total_examples = sum(r.total_examples for r in reports.values())

    print(f"\nOverall: {total_valid}/{total_examples} valid ({total_valid/total_examples:.1%})")

    print("\nBy task:")
    for task_name in sorted(reports.keys(), key=lambda t: reports[t].validity_rate):
        r = reports[task_name]
        status = "✓" if r.validity_rate >= 0.95 else "✗"
        print(f"  {status} {task_name}: {r.validity_rate:.1%} ({r.valid_examples}/{r.total_examples})")

    # Print action items
    print("\n" + "-" * 60)
    print("ACTION ITEMS:")
    print("-" * 60)

    for task_name, r in sorted(reports.items(), key=lambda x: x[1].validity_rate):
        if r.validity_rate < 0.95:
            print(f"\n{task_name} ({r.validity_rate:.1%} valid):")
            if r.validity_rate < 0.50:
                print("  → CRITICAL: Re-extraction needed from source")
            elif r.validity_rate < 0.80:
                print("  → Re-generate with improved prompts")
            else:
                print("  → Filter invalid examples")

            # Show sample issues
            if r.sample_issues:
                print("  Sample issues:")
                for issue in r.sample_issues[:3]:
                    print(f"    - [{issue.example_index}] {issue.message[:80]}...")


def main():
    parser = argparse.ArgumentParser(
        description="Validate training data",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # V1 validation (legacy, default)
  python scripts/validate_training_data.py data/sft_samples/

  # V2 validation (stricter, aligned with V2 reward function)
  python scripts/validate_training_data.py data/sft_samples/ --version v2

  # Compare both versions
  python scripts/validate_training_data.py data/sft_samples/ --compare-versions

  # V2 validation with verbose output
  python scripts/validate_training_data.py data/sft_samples/ --version v2 --verbose
        """
    )
    parser.add_argument("data_dir", type=Path, help="Directory containing task JSON files")
    parser.add_argument("--task", type=str, help="Validate only specific task")
    parser.add_argument("--verbose", "-v", action="store_true", help="Show per-example issues")
    parser.add_argument("--output", "-o", type=Path, help="Save report to JSON file")

    # Version arguments
    parser.add_argument("--version", type=str, choices=['v1', 'v2'], default='v1',
                       help="Validation version: v1 (legacy) or v2 (strict, V2 reward-aligned)")
    parser.add_argument("--compare-versions", action="store_true",
                       help="Run both V1 and V2 validation and compare results")

    args = parser.parse_args()

    if not args.data_dir.exists():
        print(f"Error: Directory not found: {args.data_dir}")
        return 1

    if args.compare_versions:
        # Run both versions and compare
        print("=" * 60)
        print("V1 VALIDATION (Legacy)")
        print("=" * 60)
        reports_v1 = validate_directory(args.data_dir, args.task, args.verbose, version="v1")

        print("\n" + "=" * 60)
        print("V2 VALIDATION (Strict, Graph-Grounded)")
        print("=" * 60)
        reports_v2 = validate_directory(args.data_dir, args.task, args.verbose, version="v2")

        # Compare results
        print("\n" + "=" * 60)
        print("VERSION COMPARISON")
        print("=" * 60)

        for task_name in sorted(set(reports_v1.keys()) | set(reports_v2.keys())):
            r1 = reports_v1.get(task_name)
            r2 = reports_v2.get(task_name)

            if r1 and r2:
                diff = r2.validity_rate - r1.validity_rate
                diff_str = f"+{diff:.1%}" if diff >= 0 else f"{diff:.1%}"
                print(f"  {task_name}: V1={r1.validity_rate:.1%}, V2={r2.validity_rate:.1%} ({diff_str})")

                # Show V2-specific issues
                v2_categories = [c for c in r2.issues_by_category.keys() if c.startswith('v2_')]
                if v2_categories:
                    print(f"    V2-specific issues:")
                    for cat in sorted(v2_categories):
                        print(f"      - {cat}: {r2.issues_by_category[cat]}")

        reports = reports_v2  # Use V2 for final report
    else:
        print(f"Validation version: {args.version}")
        reports = validate_directory(args.data_dir, args.task, args.verbose, version=args.version)

    if not reports:
        print("No valid task files found")
        return 1

    print_summary(reports)

    # Save report if requested
    if args.output:
        output_data = {
            task: {
                'total': r.total_examples,
                'valid': r.valid_examples,
                'invalid': r.invalid_examples,
                'validity_rate': r.validity_rate,
                'issues_by_category': r.issues_by_category,
                'version': args.version if not args.compare_versions else 'v2',
            }
            for task, r in reports.items()
        }
        with open(args.output, 'w') as f:
            json.dump(output_data, f, indent=2)
        print(f"\nReport saved to {args.output}")

    # Return exit code based on validity
    all_valid = all(r.validity_rate >= 0.95 for r in reports.values())
    return 0 if all_valid else 1


if __name__ == "__main__":
    exit(main())
