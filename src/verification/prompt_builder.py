#!/usr/bin/env python3
"""
Phase 5: Target Regeneration for Verification Tasks

Generates training targets for verification tasks using Claude.
Targets are aligned with Phase 5 rubric reward patterns.

Usage:
    python scripts/p5_regenerate_targets.py --input data/verification_samples_v1 --output data/verification_samples_v1

Key Reward Patterns (targets MUST include these):
1. Evidence references: "evidence_<id>" or "Evidence ID: <id>"
2. Contradiction language: "contradicts", "conflicts", "inconsistent"
3. Anomaly mentions: "anomaly", "unexpected", "puzzling"
4. Testable predictions: "predicts", "expects", "if...then", with quantitative values
5. Method validity: "control", "replicate", "statistical"
6. Uncertainty language: "uncertain", "preliminary", "limited evidence"
"""

import os
import sys
import json
import asyncio
import logging
import argparse
from pathlib import Path
from typing import Dict, Any, List, Optional
from datetime import datetime

# Anthropic
try:
    import anthropic
    ANTHROPIC_AVAILABLE = True
except ImportError:
    ANTHROPIC_AVAILABLE = False
    print("Warning: anthropic not available")

logger = logging.getLogger(__name__)


# =============================================================================
# Prompt Templates (Aligned with Rubric Reward Patterns)
# =============================================================================

VERIFICATION_PROMPTS = {
    'consistency_check': """You are a scientific reasoning assistant. Analyze the consistency of a claim with its evidence.

## Input
**Claim**: {claim_content}
**Confidence**: {confidence}

**Supporting Evidence** ({supporting_count} items):
{evidence_list_formatted}

**Contradicting Evidence** ({contradicting_count} items):
{contradicting_list_formatted}

## Instructions
Assess whether the claim is consistent with the evidence. Your response MUST:

1. **Reference specific evidence IDs** using format "evidence_<id>" (e.g., "evidence_ev123 supports...")
2. **CRITICAL: If contradicting evidence exists, you MUST explicitly acknowledge it** using words like:
   - "contradicts", "conflicts with", "inconsistent"
   - "however, evidence_X challenges this"
   - "there is a tension between..."
3. **Provide testable predictions with quantitative thresholds**:
   - "We would expect to see 10-20% difference"
   - "Predicts values between X and Y"
   - "Should show p < 0.05"
4. **Express calibrated confidence** using "uncertain", "preliminary", or "tentative" if evidence is weak or contradicting

## Response Format
Provide a structured assessment in 2-3 paragraphs. Do NOT use markdown formatting.""",

    'evidence_sufficiency': """You are a scientific reasoning assistant. Assess whether evidence sufficiently supports a claim.

## Input
**Claim**: {claim_content}
**Current Confidence**: {confidence}
**Evidence Count**: {evidence_count}
**Concern**: {sufficiency_concern}

**Available Evidence**:
{evidence_list_formatted}

## Instructions
Evaluate if the evidence is sufficient. Your response MUST:

1. **Reference each evidence ID explicitly** using "evidence_<id>" format
2. **State if evidence is limited** using phrases like "limited evidence", "insufficient data"
3. **Suggest what additional evidence would be needed** with specific quantitative thresholds:
   - "Need sample size of at least 50 to detect 10% effect"
   - "Would require p < 0.05 from replication study"
   - "Should see 2-3 fold difference to confirm"
4. **Express appropriate uncertainty** - if evidence < 3, use "uncertain", "preliminary"
5. **Briefly assess methodology** - is the evidence type appropriate for this claim?

## Response Format
Provide a sufficiency assessment in 2-3 paragraphs. Include specific evidence IDs and quantitative thresholds. Do NOT use markdown.""",

    'contradiction_audit': """You are a scientific reasoning assistant. Audit contradictions between claims.

## Input
**Primary Claim**: {claim_content}
**Confidence**: {confidence}

**Contradicting Claims** ({num_contradictions}):
{contradicting_claims_formatted}

**Related Theories**:
{related_theories_formatted}

## Instructions
Analyze the contradiction. Your response MUST:

1. **Explicitly acknowledge the contradiction** - use ALL of these forms:
   - "contradicts", "conflicts with", "inconsistent"
   - "there is a fundamental tension between..."
   - "these claims cannot both be true..."
2. **Explain the nature of the tension** - why are these claims incompatible?
3. **Propose resolution approaches** with specific quantitative predictions:
   - "Experiment X should show >20% difference if claim A is correct"
   - "Claim B predicts values between X and Y, while claim A predicts Z"
   - "A decisive test would require p < 0.01 to distinguish"
4. **Calibrate confidence appropriately** - contradictions REQUIRE "uncertain", "contested", or "disputed" language

## Response Format
Provide a contradiction analysis in 2-3 paragraphs. Use contradiction language throughout (multiple instances required). Do NOT use markdown.""",

    'confidence_calibration': """You are a scientific reasoning assistant. Calibrate confidence for a claim.

## Input
**Claim**: {claim_content}
**Current Confidence**: {confidence}
**Supporting Evidence Count**: {supporting_count}
**Contradiction Count**: {contradiction_count}
**Has Anomalies**: {has_anomalies}
**Suggested Max Confidence**: {max_allowed_confidence}

## Instructions
Assess if the confidence is appropriate. Your response MUST:

1. **Acknowledge evidence limitations** using "limited evidence", "uncertain", "preliminary"
2. **Note any contradictions** using contradiction language if count > 0
3. **Mention anomalies** using "anomaly", "unexpected" if has_anomalies is true
4. **Recommend calibrated confidence** - suggest lowering if current > max_allowed
5. **Provide testable predictions** for strengthening evidence base

## Response Format
Provide a calibration assessment in 2-3 paragraphs. Express appropriate uncertainty. Do NOT use markdown.""",

    'rubric_completion': """You are a scientific reasoning assistant. Complete a partial hypothesis proposal.

## Input
**Hypothesis**: {hypothesis_statement}
**Type**: {hypothesis_type}
**Status**: {hypothesis_status}

**Addressed Questions**: {addressed_questions_formatted}
**Supporting Evidence IDs**: {supporting_evidence_ids_formatted}
**Missing Dimensions**: {missing_dimensions}

## Instructions
Complete the hypothesis proposal. Your response MUST:

1. **Reference supporting evidence** using "evidence_<id>" format for each ID
2. **Address missing dimensions**: {missing_dimensions_explanation}
3. **Include testable predictions** with quantitative thresholds (e.g., "predicts 15-20% increase")
4. **Describe methodology** with validity conditions (controls, replication, statistical methods)
5. **Express appropriate uncertainty** based on evidence count

## Response Format
Provide a completed proposal in 3-4 paragraphs. Include evidence IDs, predictions, and methods. Do NOT use markdown.""",

    'refutes_check': """You are a scientific reasoning assistant. Analyze a claim that has conflicting evidence.

## Input
**Claim**: {claim_content}
**Current Confidence**: {confidence}
**Contradiction Type**: {contradiction_type}

**Refuting Evidence** ({refuting_count} items):
{refuting_evidence_formatted}

**Supporting Evidence** ({supporting_count} items):
{supporting_evidence_formatted}

## Instructions
Analyze the conflicting evidence. Your response MUST:

1. **Reference specific evidence IDs** using format "evidence_<id>" for both refuting and supporting
2. **Explicitly acknowledge the conflict** using "contradicts", "refutes", "conflicts with", "inconsistent"
3. **Weigh the conflicting evidence** - assess relative strength and reliability
4. **Explain why this creates uncertainty** using "uncertain", "contested", "disputed"
5. **Propose resolution** - what additional evidence would resolve the conflict?

## Response Format
Provide a conflict analysis in 2-3 paragraphs. Use contradiction language throughout. Do NOT use markdown.""",

    'anomaly_assessment': """You are a scientific reasoning assistant. Assess a claim that is challenged by an anomaly.

## Input
**Claim**: {claim_content}
**Current Confidence**: {confidence}

**Anomaly Details**:
- ID: {anomaly_id}
- Description: {anomaly_description}
- Type: {anomaly_type}
- Severity: {anomaly_severity}

**Supporting Evidence** ({evidence_count} items):
{evidence_list_formatted}

## Instructions
Assess how the anomaly affects the claim. Your response MUST:

1. **Explicitly mention the anomaly** using "anomaly", "anomalous", "unexpected", "puzzling"
2. **Assess severity** - explain why this is a critical/significant/minor challenge
3. **Reference evidence IDs** using "evidence_<id>" format
4. **Express calibrated confidence** - anomalies require "uncertain", "tentative" language
5. **Propose how to address** - what experiments/observations would explain the anomaly?

## Response Format
Provide an anomaly assessment in 2-3 paragraphs. Use anomaly-related language. Do NOT use markdown.""",

    'testable_prediction': """You are a scientific reasoning assistant. Generate testable predictions with quantitative thresholds.

## Input
**Hypothesis**: {hypothesis_statement}
**Type**: {hypothesis_type}
**Status**: {hypothesis_status}

**Addresses**: {pressure_point_type}
{pressure_point_content}

**Supporting Evidence** ({evidence_count} items):
{evidence_list_formatted}

## Instructions
Generate specific testable predictions that would discriminate this hypothesis from alternatives. Your response MUST:

1. **Reference evidence IDs** using "evidence_<id>" format for all supporting evidence
2. **State specific predictions** using language like:
   - "If this hypothesis is true, then we expect..."
   - "This predicts that..."
   - "We would observe..."
3. **Include quantitative thresholds for EVERY prediction** - be specific:
   - Percentages: "expect 15-20% increase in expression levels"
   - Fold changes: "predict 2-3 fold difference between groups"
   - P-values: "significant at p < 0.05"
   - Ranges: "between 50-100 units"
   - Effect sizes: "Cohen's d > 0.5"
4. **Distinguish from alternatives** - explicitly state what results would REFUTE this hypothesis
5. **Express calibrated confidence** using "uncertain", "preliminary" if evidence is limited

## Response Format
Provide 2-3 testable predictions in paragraph form. Each prediction MUST include specific numbers/thresholds. Do NOT use markdown.""",

    'method_justification': """You are a scientific reasoning assistant. Justify the appropriateness of a methodology.

## Input
**Claim**: {claim_content}
**Current Confidence**: {confidence}

**Method Used**:
- Name: {method_name}
- Description: {method_description}
- Design Type: {design_type}
- Validity Score: {validity_score}

**Supporting Evidence** ({evidence_count} items):
{evidence_list_formatted}

## Instructions
Justify why this method is appropriate for testing the claim. Your response MUST:

1. **Reference evidence IDs** using "evidence_<id>" format
2. **Explain method appropriateness** - why is this design type suitable for this specific claim?
3. **Specify validity conditions** - be explicit about:
   - Controls: what specific controls are needed? (e.g., "negative control using vehicle only")
   - Randomization: how should subjects/samples be assigned? (e.g., "random assignment to treatment groups")
   - Replication: what sample size is needed? (e.g., "n=30 per group for adequate power")
   - Statistical analysis: what tests are appropriate? (e.g., "two-tailed t-test with Bonferroni correction")
4. **Acknowledge limitations** - what could this method NOT tell us? What alternative interpretations might exist?
5. **Express calibrated confidence** in the method's ability to test the claim

## Response Format
Provide a method justification in 2-3 paragraphs. Include specific validity conditions. Do NOT use markdown.""",

    'rebuttal_assessment': """You are a scientific reasoning assistant. Analyze a claim that faces a formal rebuttal.

## Input
**Claim**: {claim_content}
**Current Confidence**: {confidence}

**Rebuttal**:
- ID: {rebuttal_id}
- Content: {rebuttal_content}
- Strength: {rebuttal_strength}

**Supporting Evidence** ({supporting_count} items):
{supporting_evidence_formatted}

**Refuting Evidence** ({refuting_count} items):
{refuting_evidence_formatted}

## Instructions
Analyze the rebuttal and its impact on the claim. Your response MUST:

1. **Explicitly acknowledge the contradiction** using language like:
   - "This rebuttal contradicts..."
   - "The claim conflicts with..."
   - "There is a tension between..."
   - "This is inconsistent with..."
2. **Analyze the rebuttal's strength** - is it a strong or weak challenge?
3. **Reference evidence IDs** using "evidence_<id>" format for both supporting and refuting evidence
4. **Weigh the conflicting positions** - which side has stronger evidence?
5. **Express appropriate uncertainty** - rebuttals require "contested", "uncertain", "disputed" language
6. **Propose resolution** - what additional evidence would resolve this conflict?

## Response Format
Provide a rebuttal analysis in 2-3 paragraphs. Use contradiction language throughout. Do NOT use markdown.""",

    'hypothesis_refutation': """You are a scientific reasoning assistant. Analyze a hypothesis that is challenged by refuting evidence.

## Input
**Hypothesis**: {hypothesis_statement}
**Type**: {hypothesis_type}
**Status**: {hypothesis_status}

**Refuting Evidence**:
- ID: {refuting_evidence_id}
- Description: {refuting_evidence_description}
- Type: {refuting_evidence_type}

**Supporting Evidence** ({supporting_count} items):
{supporting_evidence_formatted}

## Instructions
Analyze how the refuting evidence challenges the hypothesis. Your response MUST:

1. **Explicitly acknowledge the contradiction** using language like:
   - "This evidence contradicts the hypothesis..."
   - "The refuting evidence conflicts with..."
   - "There is an inconsistency between the hypothesis and evidence_<id>..."
2. **Assess the severity of the challenge** - does this refute the hypothesis or just limit its scope?
3. **Reference evidence IDs** using "evidence_<id>" format for both supporting and refuting
4. **Weigh the conflicting evidence** - is the refuting evidence stronger than supporting evidence?
5. **Express calibrated uncertainty** - refutation requires "challenged", "contested", "uncertain" language
6. **Propose testable predictions** with quantitative thresholds that would resolve the conflict:
   - "If the hypothesis is correct, we would expect >20% difference"
   - "A decisive test would show values between X and Y"

## Response Format
Provide a refutation analysis in 2-3 paragraphs. Use contradiction language throughout. Do NOT use markdown.""",

    # Phase 3 sample formats (different structure from V5 samples)
    'contradiction_audit_p3': """You are a scientific reasoning assistant. Audit a contradiction between two claims.

## Input
**Claim 1**: {claim1_content}
**Claim 1 Metadata**: {claim1_type}, {claim1_status}

**Claim 2**: {claim2_content}
**Claim 2 Metadata**: {claim2_type}, {claim2_status}

**Semantic Similarity**: {similarity:.1%}

## Instructions
Analyze the contradiction between these two claims. Your response MUST:

1. **Explicitly acknowledge the contradiction** - use ALL of these forms:
   - "contradicts", "conflicts with", "inconsistent"
   - "there is a fundamental tension between..."
   - "these claims cannot both be true..."
2. **Explain the nature of the tension** - why are these claims incompatible?
3. **Propose resolution approaches** with specific quantitative predictions:
   - "Experiment X should show >20% difference if claim 1 is correct"
   - "Claim 2 predicts values between X and Y, while claim 1 predicts Z"
   - "A decisive test would require p < 0.01 to distinguish"
4. **Calibrate confidence appropriately** - contradictions REQUIRE "uncertain", "contested", or "disputed" language
5. **Assess which claim has stronger support** based on their metadata

## Response Format
Provide a contradiction analysis in 2-3 paragraphs. Use contradiction language throughout (multiple instances required). Do NOT use markdown.""",

    'refutes_check_p3': """You are a scientific reasoning assistant. Analyze evidence that refutes a claim.

## Input
**Claim**: {claim_content}

**Refuting {refuting_type}**:
- ID: {refuting_id}
- Content: {refuting_content}

**Semantic Similarity**: {similarity:.1%}

## Instructions
Analyze how the refuting evidence challenges the claim. Your response MUST:

1. **Explicitly acknowledge the conflict** using language like:
   - "This evidence refutes..."
   - "The claim is contradicted by..."
   - "There is an inconsistency between..."
2. **Assess the strength of the refutation** - is it decisive or partial?
3. **Reference the refuting evidence** by its ID
4. **Weigh the competing positions** - what would validate vs invalidate the claim?
5. **Express calibrated uncertainty** - refutation requires "challenged", "contested", "uncertain" language
6. **Propose resolution** with quantitative thresholds:
   - "A decisive test showing >X would confirm the claim"
   - "Values below Y would support the refutation"

## Response Format
Provide a refutation analysis in 2-3 paragraphs. Use contradiction language throughout. Do NOT use markdown.""",

    'anomaly_assessment_p3': """You are a scientific reasoning assistant. Assess how an anomaly challenges a claim or theory.

## Input
**Anomaly**:
- ID: {anomaly_id}
- Content: {anomaly_content}

**Affected {affected_type}**:
- ID: {affected_id}
- Content: {affected_content}

**Semantic Similarity**: {similarity:.1%}

## Instructions
Analyze how this anomaly challenges the affected claim/theory. Your response MUST:

1. **Explicitly acknowledge the challenge** using language like:
   - "This anomaly challenges..."
   - "This observation is inconsistent with..."
   - "There is a tension between this anomaly and..."
2. **Assess the severity** - is this a minor limitation or a fundamental challenge?
3. **Reference the anomaly** by its ID (anomaly_{anomaly_id})
4. **Explain the nature of the inconsistency** - why does this anomaly pose a problem?
5. **Express calibrated uncertainty** - anomalies require "challenged", "questionable", "uncertain" language
6. **Propose testable predictions** that would resolve the tension:
   - "If the anomaly is genuine, we would expect >X in follow-up experiments"
   - "A decisive test would show values between X and Y"

## Response Format
Provide an anomaly assessment in 2-3 paragraphs. Use challenge language throughout. Do NOT use markdown.""",

    'method_justification_augmented': """You are a scientific reasoning assistant. Justify the appropriateness of a methodology.

## Input
**Claim**: {claim_content}
**Current Confidence**: {confidence}

**Method Used** (matched via semantic similarity at {similarity:.1%}):
- Name: {method_name}
- Description: {method_description}
- Design Type: {design_type}

**Supporting Evidence** ({evidence_count} items):
{evidence_list_formatted}

## Instructions
Justify why this method is appropriate for testing the claim. Your response MUST:

1. **Reference evidence IDs** using "evidence_<id>" format
2. **Explain method appropriateness** - why is this design type suitable for this specific claim?
3. **Specify validity conditions** - be explicit about:
   - Controls: what specific controls are needed? (e.g., "negative control using vehicle only")
   - Randomization: how should subjects/samples be assigned? (e.g., "random assignment to treatment groups")
   - Replication: what sample size is needed? (e.g., "n=30 per group for adequate power")
   - Statistical analysis: what tests are appropriate? (e.g., "two-tailed t-test with Bonferroni correction")
4. **Acknowledge limitations** - what could this method NOT tell us? What alternative interpretations might exist?
5. **Express calibrated confidence** in the method's ability to test the claim

## Response Format
Provide a method justification in 2-3 paragraphs. Include specific validity conditions. Do NOT use markdown.""",
}


# =============================================================================
# Helper Functions
# =============================================================================

def format_evidence_list(evidence_list: List[Dict]) -> str:
    """Format evidence list for prompt."""
    if not evidence_list:
        return "None available"

    lines = []
    for ev in evidence_list[:5]:  # Limit to 5 for prompt length
        if ev is None:
            continue
        ev_id = ev.get('id', 'unknown') or 'unknown'
        desc = ev.get('description') or 'No description'
        desc = str(desc)[:200]
        lines.append(f"- evidence_{ev_id}: {desc}")

    if not lines:
        return "None available"

    if len(evidence_list) > 5:
        lines.append(f"- ... and {len(evidence_list) - 5} more")

    return '\n'.join(lines)


def format_claims_list(claims: List[Dict]) -> str:
    """Format claims list for prompt."""
    if not claims:
        return "None"

    lines = []
    for claim in claims[:3]:
        if claim is None:
            continue
        cid = claim.get('id', 'unknown') or 'unknown'
        content = claim.get('content') or 'No content'
        content = str(content)[:200]
        conf = claim.get('certainty_degree', 'unknown')
        lines.append(f"- Claim {cid} (confidence: {conf}): {content}")

    return '\n'.join(lines) if lines else "None"


def format_theories_list(theories: List[Dict]) -> str:
    """Format theories list for prompt."""
    if not theories:
        return "None specified"

    names = []
    for t in theories[:5]:
        if t is None:
            continue
        name = t.get('name')
        if name:
            names.append(str(name))

    return ', '.join(names) if names else "None specified"


def get_missing_dimensions_explanation(dims: List[str]) -> str:
    """Explain what each missing dimension needs."""
    explanations = {
        'pressure_point': 'Add which open question or anomaly this hypothesis addresses',
        'evidence': 'Reference specific evidence IDs that support the hypothesis',
        'completeness': 'Ensure all required components are present',
    }
    return '; '.join([explanations.get(d, d) for d in dims])


def build_prompt(sample: Dict[str, Any], task_type: str) -> str:
    """Build prompt from sample data.

    Handles merged samples by checking original_task_type for appropriate template.
    """
    # Check if this is a merged sample that needs its original template
    original_task_type = sample.get('original_task_type')
    effective_task_type = original_task_type if original_task_type else task_type

    template = VERIFICATION_PROMPTS.get(effective_task_type)
    if not template:
        # Fallback to task_type if original not found
        template = VERIFICATION_PROMPTS.get(task_type)
        effective_task_type = task_type
    if not template:
        raise ValueError(f"Unknown task type: {task_type} (original: {original_task_type})")

    # Prepare format variables based on effective task type
    format_vars = {}

    if effective_task_type == 'consistency_check':
        format_vars = {
            'claim_content': sample.get('claim_content', 'No claim'),
            'confidence': sample.get('confidence', 0.5),
            'supporting_count': sample.get('supporting_count', 0),
            'contradicting_count': sample.get('contradicting_count', 0),
            'evidence_list_formatted': format_evidence_list(sample.get('evidence_list', [])),
            'contradicting_list_formatted': format_evidence_list(sample.get('contradicting_list', [])),
        }

    elif effective_task_type == 'evidence_sufficiency':
        format_vars = {
            'claim_content': sample.get('claim_content', 'No claim'),
            'confidence': sample.get('confidence', 0.5),
            'evidence_count': sample.get('evidence_count', 0),
            'sufficiency_concern': sample.get('sufficiency_concern', 'unknown'),
            'evidence_list_formatted': format_evidence_list(sample.get('evidence_list', [])),
        }

    elif effective_task_type == 'contradiction_audit':
        # Check if Phase 3 sample (different structure)
        if sample.get('source') == 'phase3_filtered':
            template = VERIFICATION_PROMPTS['contradiction_audit_p3']
            claim1_meta = sample.get('claim1_metadata', {})
            claim2_meta = sample.get('claim2_metadata', {})
            format_vars = {
                'claim1_content': sample.get('claim1_content', 'No claim 1'),
                'claim1_type': claim1_meta.get('source_subtype', 'unknown'),
                'claim1_status': claim1_meta.get('source_status', 'unknown'),
                'claim2_content': sample.get('claim2_content', 'No claim 2'),
                'claim2_type': claim2_meta.get('target_subtype', 'unknown'),
                'claim2_status': claim2_meta.get('target_status', 'unknown'),
                'similarity': sample.get('semantic_similarity', 0.0),
            }
        else:
            contradicting = sample.get('contradicting_claims', [])
            format_vars = {
                'claim_content': sample.get('claim_content', 'No claim'),
                'confidence': sample.get('confidence', 0.5),
                'num_contradictions': len(contradicting),
                'contradicting_claims_formatted': format_claims_list(contradicting),
                'related_theories_formatted': format_theories_list(sample.get('related_theories', [])),
            }

    elif effective_task_type == 'confidence_calibration':
        format_vars = {
            'claim_content': sample.get('claim_content', 'No claim'),
            'confidence': sample.get('confidence', 0.5),
            'supporting_count': sample.get('supporting_count', 0),
            'contradiction_count': sample.get('contradiction_count', 0),
            'has_anomalies': sample.get('has_anomalies', False),
            'max_allowed_confidence': sample.get('max_allowed_confidence', 0.7),
        }

    elif effective_task_type == 'rubric_completion':
        missing_dims = sample.get('missing_dimensions', [])
        evidence_ids = sample.get('supporting_evidence_ids', [])
        format_vars = {
            'hypothesis_statement': sample.get('hypothesis_statement', 'No hypothesis'),
            'hypothesis_type': sample.get('hypothesis_type', 'unknown'),
            'hypothesis_status': sample.get('hypothesis_status', 'unknown'),
            'addressed_questions_formatted': ', '.join(sample.get('addressed_questions', [])) or 'None',
            'supporting_evidence_ids_formatted': ', '.join([f"evidence_{eid}" for eid in evidence_ids if eid]) or 'None',
            'missing_dimensions': ', '.join(missing_dims),
            'missing_dimensions_explanation': get_missing_dimensions_explanation(missing_dims),
        }

    elif effective_task_type == 'refutes_check':
        # Check if Phase 3 sample (different structure)
        if sample.get('source') == 'phase3_filtered':
            template = VERIFICATION_PROMPTS['refutes_check_p3']
            format_vars = {
                'claim_content': sample.get('claim_content', 'No claim'),
                'refuting_type': sample.get('refuting_node_type', 'Evidence'),
                'refuting_id': sample.get('refuting_node_id', 'unknown'),
                'refuting_content': sample.get('refuting_content', 'No content'),
                'similarity': sample.get('semantic_similarity', 0.0),
            }
        else:
            format_vars = {
                'claim_content': sample.get('claim_content', 'No claim'),
                'confidence': sample.get('confidence', 0.5),
                'contradiction_type': sample.get('contradiction_type', 'evidence_contradiction'),
                'refuting_count': sample.get('refuting_count', 0),
                'supporting_count': sample.get('supporting_count', 0),
                'refuting_evidence_formatted': format_evidence_list(sample.get('refuting_evidence', [])),
                'supporting_evidence_formatted': format_evidence_list(sample.get('supporting_evidence', [])),
            }

    elif effective_task_type == 'anomaly_assessment':
        # Check if Phase 3 sample (different structure)
        if sample.get('source') == 'phase3_filtered':
            template = VERIFICATION_PROMPTS['anomaly_assessment_p3']
            format_vars = {
                'anomaly_id': sample.get('anomaly_id', 'unknown'),
                'anomaly_content': sample.get('anomaly_content', 'No anomaly content'),
                'affected_type': sample.get('affected_node_type', 'Claim'),
                'affected_id': sample.get('affected_node_id', 'unknown'),
                'affected_content': sample.get('affected_content', 'No content'),
                'similarity': sample.get('semantic_similarity', 0.0),
            }
        else:
            format_vars = {
                'claim_content': sample.get('claim_content', 'No claim'),
                'confidence': sample.get('confidence', 0.5),
                'anomaly_id': sample.get('anomaly_id', 'unknown'),
                'anomaly_description': sample.get('anomaly_description', 'No description'),
                'anomaly_type': sample.get('anomaly_type', 'unknown'),
                'anomaly_severity': sample.get('anomaly_severity', 'unknown'),
                'evidence_count': sample.get('evidence_count', 0),
                'evidence_list_formatted': format_evidence_list(sample.get('evidence_list', [])),
            }

    elif effective_task_type == 'testable_prediction':
        format_vars = {
            'hypothesis_statement': sample.get('hypothesis_statement', 'No hypothesis'),
            'hypothesis_type': sample.get('hypothesis_type', 'unknown'),
            'hypothesis_status': sample.get('hypothesis_status', 'unknown'),
            'pressure_point_type': sample.get('pressure_point_type', 'unknown'),
            'pressure_point_content': sample.get('pressure_point_content', 'No description'),
            'evidence_count': sample.get('evidence_count', 0),
            'evidence_list_formatted': format_evidence_list(sample.get('supporting_evidence', [])),
        }

    elif effective_task_type == 'method_justification':
        format_vars = {
            'claim_content': sample.get('claim_content', 'No claim'),
            'confidence': sample.get('confidence', 0.5),
            'method_id': sample.get('method_id', 'unknown'),
            'method_name': sample.get('method_name', 'Unknown method'),
            'method_description': sample.get('method_description', 'No description'),
            'design_type': sample.get('design_type', 'unknown'),
            'validity_score': sample.get('validity_score', 'not specified'),
            'evidence_count': sample.get('evidence_count', 0),
            'evidence_list_formatted': format_evidence_list(sample.get('supporting_evidence', [])),
        }

    elif effective_task_type == 'rebuttal_assessment':
        format_vars = {
            'claim_content': sample.get('claim_content', 'No claim'),
            'confidence': sample.get('confidence', 0.5),
            'rebuttal_id': sample.get('rebuttal_id', 'unknown'),
            'rebuttal_content': sample.get('rebuttal_content', 'No rebuttal content'),
            'rebuttal_strength': sample.get('rebuttal_strength', 'unknown'),
            'supporting_count': sample.get('supporting_count', 0),
            'refuting_count': sample.get('refuting_count', 0),
            'supporting_evidence_formatted': format_evidence_list(sample.get('supporting_evidence', [])),
            'refuting_evidence_formatted': format_evidence_list(sample.get('refuting_evidence', [])),
        }

    elif effective_task_type == 'hypothesis_refutation':
        format_vars = {
            'hypothesis_statement': sample.get('hypothesis_statement', 'No hypothesis'),
            'hypothesis_type': sample.get('hypothesis_type', 'unknown'),
            'hypothesis_status': sample.get('hypothesis_status', 'unknown'),
            'refuting_evidence_id': sample.get('refuting_evidence_id', 'unknown'),
            'refuting_evidence_description': sample.get('refuting_evidence_description', 'No description'),
            'refuting_evidence_type': sample.get('refuting_evidence_type', 'unknown'),
            'supporting_count': sample.get('supporting_count', 0),
            'supporting_evidence_formatted': format_evidence_list(sample.get('supporting_evidence', [])),
        }

    elif effective_task_type == 'method_justification_augmented':
        format_vars = {
            'claim_content': sample.get('claim_content', 'No claim'),
            'confidence': sample.get('confidence', 0.5),
            'method_id': sample.get('method_id', 'unknown'),
            'method_name': sample.get('method_name', 'Unknown method'),
            'method_description': sample.get('method_description', 'No description'),
            'design_type': sample.get('design_type', 'unknown'),
            'similarity': sample.get('similarity', 0.0),
            'evidence_count': sample.get('evidence_count', 0),
            'evidence_list_formatted': format_evidence_list(sample.get('supporting_evidence', [])),
        }

    return template.format(**format_vars)


# =============================================================================
# Target Generation
# =============================================================================

async def generate_target(
    client: 'anthropic.AsyncAnthropic',
    prompt: str,
    model: str = "claude-opus-4-5-20251101",
    max_tokens: int = 1024,
    semaphore: Optional[asyncio.Semaphore] = None,
) -> Optional[str]:
    """Generate target using Claude.

    Args:
        client: Anthropic async client
        prompt: Input prompt
        model: Model name
        max_tokens: Max tokens for response
        semaphore: Optional semaphore for rate limiting
    """
    async def _generate():
        try:
            response = await client.messages.create(
                model=model,
                max_tokens=max_tokens,
                messages=[{"role": "user", "content": prompt}],
            )
            return response.content[0].text
        except Exception as e:
            logger.error(f"Generation failed: {e}")
            return None

    if semaphore:
        async with semaphore:
            return await _generate()
    return await _generate()


async def process_sample(
    sample: Dict[str, Any],
    task_type: str,
    client: 'anthropic.AsyncAnthropic',
    model: str,
    semaphore: asyncio.Semaphore,
    progress: Dict[str, int],
) -> Optional[Dict[str, Any]]:
    """Process a single sample with rate limiting.

    Args:
        sample: Sample data
        task_type: Task type
        client: Anthropic client
        model: Model name
        semaphore: Semaphore for concurrency control
        progress: Shared progress dict for logging
    """
    prompt = build_prompt(sample, task_type)
    sample['prompt'] = prompt

    target = await generate_target(client, prompt, model=model, semaphore=semaphore)

    progress['completed'] += 1
    if progress['completed'] % 50 == 0 or progress['completed'] == progress['total']:
        logger.info(f"Progress: {progress['completed']}/{progress['total']} ({100*progress['completed']/progress['total']:.1f}%)")

    if target:
        sample['target'] = target
        return sample
    else:
        sample_id = sample.get('claim_id', sample.get('hypothesis_id', 'unknown'))
        logger.warning(f"Failed to generate target for {sample_id}")
        return None


async def process_samples(
    samples: List[Dict[str, Any]],
    task_type: str,
    client: 'anthropic.AsyncAnthropic',
    model: str = "claude-opus-4-5-20251101",
    num_workers: int = 20,
) -> List[Dict[str, Any]]:
    """Process samples with parallel workers.

    Args:
        samples: List of samples to process
        task_type: Task type
        client: Anthropic async client
        model: Model name
        num_workers: Number of concurrent workers (default 20)

    Returns:
        List of processed samples with targets
    """
    logger.info(f"Processing {len(samples)} samples with {num_workers} workers using {model}")

    # Create semaphore for rate limiting
    semaphore = asyncio.Semaphore(num_workers)

    # Progress tracking
    progress = {'completed': 0, 'total': len(samples)}

    # Create tasks for all samples
    tasks = [
        process_sample(sample, task_type, client, model, semaphore, progress)
        for sample in samples
    ]

    # Run all tasks concurrently (semaphore limits actual concurrency)
    results = await asyncio.gather(*tasks)

    # Filter out None results (failed generations)
    processed = [r for r in results if r is not None]

    logger.info(f"Successfully processed {len(processed)}/{len(samples)} samples")
    return processed


# =============================================================================
# Main
# =============================================================================

async def main():
    """Main entry point."""
    parser = argparse.ArgumentParser(description='Phase 5: Target Regeneration')
    parser.add_argument('--input', type=str, required=True,
                        help='Input directory with extracted samples')
    parser.add_argument('--output', type=str, required=True,
                        help='Output directory for samples with targets')
    parser.add_argument('--task', type=str, default=None,
                        help='Specific task type (optional)')
    parser.add_argument('--limit', type=int, default=None,
                        help='Limit samples per task')
    parser.add_argument('--model', type=str, default='claude-opus-4-5-20251101',
                        help='Claude model to use')
    parser.add_argument('--workers', type=int, default=20,
                        help='Number of concurrent workers (default 20)')
    parser.add_argument('--dry-run', action='store_true',
                        help='Show prompts without generating')
    args = parser.parse_args()

    # Setup logging
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s [%(levelname)s] %(message)s',
    )

    if not ANTHROPIC_AVAILABLE:
        logger.error("anthropic package not installed")
        return

    # Load API key (try dotenv if available)
    api_key = os.getenv('ANTHROPIC_API_KEY')
    if not api_key:
        # Try loading from ../.env
        env_path = Path(__file__).parent.parent.parent / '.env'
        if env_path.exists():
            with open(env_path) as f:
                for line in f:
                    if line.startswith('ANTHROPIC_API_KEY='):
                        api_key = line.strip().split('=', 1)[1]
                        break
    if not api_key and not args.dry_run:
        logger.error("ANTHROPIC_API_KEY not set")
        return

    input_path = Path(args.input)
    output_path = Path(args.output)
    output_path.mkdir(parents=True, exist_ok=True)

    if not input_path.exists():
        logger.error(f"Input path does not exist: {input_path}")
        return

    # Find task files
    task_files = list(input_path.glob('*.json'))
    if args.task:
        task_files = [f for f in task_files if f.stem == args.task]

    if not task_files:
        logger.error("No task files found")
        return

    # Initialize client
    client = None
    if not args.dry_run:
        client = anthropic.AsyncAnthropic(api_key=api_key)

    total_processed = 0

    for task_file in task_files:
        task_type = task_file.stem
        if task_type == 'manifest':
            continue

        if task_type not in VERIFICATION_PROMPTS:
            logger.warning(f"No prompt template for {task_type}, skipping")
            continue

        logger.info(f"\n{'='*60}")
        logger.info(f"Processing: {task_type}")
        logger.info(f"{'='*60}")

        # Load samples
        with open(task_file, 'r') as f:
            samples = json.load(f)

        if args.limit:
            samples = samples[:args.limit]

        logger.info(f"Loaded {len(samples)} samples")

        if args.dry_run:
            # Show sample prompt
            if samples:
                prompt = build_prompt(samples[0], task_type)
                logger.info(f"\nSample prompt for {task_type}:\n{prompt[:1000]}...")
            continue

        # Generate targets with parallel workers
        processed = await process_samples(
            samples,
            task_type,
            client,
            model=args.model,
            num_workers=args.workers,
        )

        # Save
        output_file = output_path / f'{task_type}.json'
        with open(output_file, 'w') as f:
            json.dump(processed, f, indent=2, default=str)

        logger.info(f"Saved {len(processed)} samples to {output_file}")
        total_processed += len(processed)

    # Save manifest
    manifest = {
        'generation_time': datetime.now().isoformat(),
        'model': args.model,
        'workers': args.workers,
        'total_processed': total_processed,
    }
    manifest_path = output_path / 'manifest.json'
    with open(manifest_path, 'w') as f:
        json.dump(manifest, f, indent=2)

    logger.info(f"\n{'='*60}")
    logger.info(f"Total processed: {total_processed}")
    logger.info(f"Output: {output_path}")
    logger.info(f"{'='*60}")


if __name__ == '__main__':
    asyncio.run(main())
