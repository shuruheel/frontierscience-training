# Data Validation Framework for Scientific Reasoning Training

This document defines the comprehensive validation framework for the scientific reasoning training pipeline. Every stage of data extraction, generation, and preparation MUST pass these validation checks before proceeding.

## Overview

The training pipeline has three critical stages, each with specific validation requirements:

1. **Extraction** - Pulling data from Neo4j knowledge graph
2. **Generation** - Creating substantive reasoning targets with LLM
3. **Pre-Training** - Final validation before SFT/RL training

```
┌─────────────┐    ┌─────────────┐    ┌─────────────┐    ┌─────────────┐
│  Neo4j KG   │ -> │ Extraction  │ -> │ Generation  │ -> │  Training   │
│             │    │ Validation  │    │ Validation  │    │ Validation  │
└─────────────┘    └─────────────┘    └─────────────┘    └─────────────┘
```

---

## Stage 1: Extraction Validation

### 1.1 Graph Schema Compliance

All Cypher queries MUST use the correct property names and relationship types as defined in the knowledge graph schema (`docs/graph_schema_json.py`).

#### Node Properties by Type

| Node Type | Required Properties | Notes |
|-----------|---------------------|-------|
| `Claim` | `content`, `claim_type`, `certainty_degree`, `truth_status` | `claim_type`: empirical/theoretical/methodological/definitional/interpretive |
| `Evidence` | `description`, `evidence_type`, `quantitative_value` | `evidence_type`: experimental_result/observation/measurement/statistical_analysis/simulation/case_study/survey_data/literature_synthesis |
| `Warrant` | `principle`, `warrant_type`, `strength` | `warrant_type`: causal/statistical/analogical/mechanistic/definitional/authoritative/methodological |
| `Argument` | `summary`, `argument_type`, `strength`, `is_valid`, `is_sound` | `argument_type`: deductive/inductive/abductive/analogical/causal/statistical/mechanistic/explanatory/authoritative |
| `Hypothesis` | `statement`, `hypothesis_type`, `status`, `predicted_observations` | `hypothesis_type`: explanatory/predictive/null/alternative |
| `Contradiction` | `description`, `contradiction_type`, `resolution_status`, `proposed_resolution` | `contradiction_type`: logical/empirical/methodological/interpretive |
| `Method` | `name`, `description`, `method_type`, `limitations`, `validity_conditions`, `parameters` | `method_type`: experimental/observational/computational/statistical/analytical/qualitative |
| `Theory` | `name`, `description`, `status`, `core_commitments`, `explanatory_scope` | `status`: emerging/established/contested/superseded |
| `Mechanism` | `name`, `description`, `level`, `components`, `interactions`, `input`, `output` | `level`: molecular/cellular/organismal/population/social/physical |
| `Anomaly` | `description`, `anomaly_type`, `severity`, `affected_claims` | `anomaly_type`: unexplained_observation/prediction_failure/methodological_puzzle/theoretical_inconsistency |

#### Relationship Types

| Relationship | Source -> Target | Description |
|--------------|------------------|-------------|
| `SUPPORTS` | Evidence/Claim -> Claim | Supporting evidence or claim |
| `REFUTES` | Evidence/Claim -> Claim | Contradicting evidence |
| `JUSTIFIES` | Warrant -> Argument | Warrant justifying inference |
| `HAS_PREMISE` | Argument -> Claim | Argument has premise |
| `HAS_CONCLUSION` | Argument -> Claim | Argument has conclusion |
| `HAS_WARRANT` | Argument/Evidence -> Warrant | Has warrant |
| `CONTRADICTS` | Claim <-> Claim | Claims contradict each other |
| `USES_METHOD` | Experiment -> Method | Experiment uses method |
| `PRODUCES` | Experiment -> Evidence | Experiment produces evidence |
| `PART_OF` | Claim -> Theory | Claim is part of theory |
| `EXTENDS` | Theory -> Theory | Theory extends another |
| `HAS_COMPONENT` | Mechanism -> * | Mechanism has component |
| `ANOMALOUS_TO` | Anomaly -> Claim/Theory | Anomaly challenges claim/theory |

### 1.2 Extraction Validation Checks

Run these checks after extraction:

```python
# Post-extraction validation checklist
# NOTE: Field names must match what extraction scripts produce and what
# regenerate_sft_targets.py expects for prepare_user_message()
EXTRACTION_CHECKS = {
    # === CORE TASKS (extract_training_data.py -> data/sft_samples_v8_core/) ===
    'argument_evaluation': {
        'required_fields': ['argument_type', 'argument_summary', 'premises', 'conclusion'],
        'field_validations': {
            'argument_type': lambda x: x in ['deductive', 'inductive', 'abductive', 'analogical', 'causal', 'statistical', 'mechanistic', 'explanatory', 'authoritative'],
            'argument_summary': lambda x: isinstance(x, str) and len(x) >= 20,
            'premises': lambda x: isinstance(x, list) and len(x) >= 1 and all(len(p) >= 5 for p in x),
            'conclusion': lambda x: isinstance(x, str) and len(x) >= 10,
        },
    },
    'claim_evidence': {
        'required_fields': ['claim_text', 'claim_type', 'evidences'],  # Note: 'evidences' not 'evidence_items'
        'field_validations': {
            'claim_text': lambda x: isinstance(x, str) and len(x) >= 10,
            'evidences': lambda x: isinstance(x, list) and len(x) >= 1,
        },
    },
    'warrant_assessment': {
        'required_fields': ['claim_text', 'warrants'],
        'field_validations': {
            'claim_text': lambda x: isinstance(x, str) and len(x) >= 10,
            'warrants': lambda x: isinstance(x, list) and len(x) >= 1,
        },
    },
    'hypothesis_completion': {
        'required_fields': ['partial_hypothesis', 'hypothesis_type', 'evidence', 'theories'],  # Note: 'evidence' and 'theories'
        'field_validations': {
            'partial_hypothesis': lambda x: isinstance(x, str) and len(x) >= 10,
            'evidence': lambda x: isinstance(x, list),  # Can be empty
            'theories': lambda x: isinstance(x, list),  # Can be empty
        },
    },
    'contradiction_resolution': {
        'required_fields': ['contradiction_description', 'contradiction_type', 'content_a', 'content_b'],  # Note: 'content_a/b' not 'claim_a/b'
        'field_validations': {
            'contradiction_description': lambda x: isinstance(x, str) and len(x) >= 10,
            'content_a': lambda x: isinstance(x, str) and len(x) >= 10,  # CRITICAL: Must be non-empty
            'content_b': lambda x: isinstance(x, str) and len(x) >= 10,  # CRITICAL: Must be non-empty
        },
    },
    'inference_chain': {
        'required_fields': ['chain_description', 'steps', 'final_conclusion'],
        'field_validations': {
            'chain_description': lambda x: isinstance(x, str) and len(x) >= 10,
            'steps': lambda x: isinstance(x, list) and len(x) >= 1,
            'final_conclusion': lambda x: isinstance(x, str),
        },
    },
    # === EVIDENCE TASKS (extract_evidence_tasks.py -> data/sft_samples_v8_evidence/) ===
    'method_justification': {
        'required_fields': ['method_name', 'method_description', 'design_type'],
        'field_validations': {
            'method_name': lambda x: isinstance(x, str) and len(x) >= 5,
            'method_description': lambda x: isinstance(x, str) and len(x) >= 10,
            'design_type': lambda x: isinstance(x, str) and len(x) >= 3,
        },
    },
    'theory_support': {
        'required_fields': ['theory_name', 'claims'],  # Note: 'claims' not 'supporting_claims'
        'field_validations': {
            'theory_name': lambda x: isinstance(x, str) and len(x) >= 5,
            'claims': lambda x: isinstance(x, list) and len(x) >= 1,
        },
    },
    'mechanism_support': {
        'required_fields': ['mechanism_name', 'evidence'],  # Note: 'evidence' not 'evidence_items'
        'field_validations': {
            'mechanism_name': lambda x: isinstance(x, str) and len(x) >= 5,
            'evidence': lambda x: isinstance(x, list) and len(x) >= 1,
        },
    },
    'anomaly_evidence': {
        'required_fields': ['anomaly_description', 'anomaly_type', 'evidence'],  # Note: 'evidence' required
        'field_validations': {
            'anomaly_description': lambda x: isinstance(x, str) and len(x) >= 10,
            'anomaly_type': lambda x: isinstance(x, str) and len(x) >= 5,
            'evidence': lambda x: isinstance(x, list) and len(x) >= 1,  # CRITICAL: Must have evidence
        },
    },
}
```

### 1.3 Common Extraction Failures

| Issue | Detection | Fix |
|-------|-----------|-----|
| Empty content_a/content_b | `len(content_a) < 10` | Fix Cypher query to include both CONTRADICTS relationships |
| Missing premises | `len(premises) == 0` | Ensure HAS_PREMISE relationships are included |
| Wrong field names | KeyError on access | Check field mapping - v8 uses `evidences`, `evidence`, `claims`, `theories` |
| Missing evidence | `len(evidence) == 0` | Check SUPPORTS relationship direction and similarity thresholds |
| Empty anomaly evidence | All samples have empty evidence | Run create_similarity_relationships.py first |

### 1.4 V8 Data Directory Structure

```
data/
├── sft_samples_v8_core/           # Core tasks (extract_training_data.py)
│   ├── argument_evaluation.json
│   ├── claim_evidence.json
│   ├── warrant_assessment.json
│   ├── hypothesis_completion.json
│   ├── contradiction_resolution.json
│   ├── inference_chain.json
│   └── all_examples.json
│
└── sft_samples_v8_evidence/       # Evidence tasks (extract_evidence_tasks.py)
    ├── method_justification.json
    ├── theory_support.json
    ├── mechanism_support.json
    └── anomaly_evidence.json
```

**NOTE**: All files use `.json` format (JSON arrays), not `.jsonl`.

---

## Stage 2: Generation Validation

### 2.1 Prompt Requirements

When generating substantive reasoning targets with LLM, prompts MUST:

1. **Explicitly forbid problematic patterns:**
   ```
   CRITICAL FORMATTING RULES - MUST FOLLOW:
   - Output ONLY plain prose text
   - NO markdown headers (# or ##)
   - NO bold text (**text**)
   - NO bullet points (-, *, •)
   - NO numbered lists (1., 2., etc.)
   - NO special formatting of any kind
   - Start directly with the assessment content
   ```

2. **Include RL reward function patterns:**
   Each task's prompt should list the specific terms/patterns that trigger rewards (see CLAUDE.md "RL Reward Function Patterns" section).

3. **Forbid meta-commentary:**
   ```
   DO NOT include:
   - Self-referential statements ("I cannot assess...", "As an AI...")
   - Requests for information ("Please provide...", "Could you share...")
   - Template phrases ("well-supported by X pieces of evidence")
   - Acknowledgment of missing content ("The claim is not provided...")
   ```

### 2.2 Target Quality Thresholds

| Task | Min Length | Min Words | Required Patterns |
|------|------------|-----------|-------------------|
| claim_evidence | 100 chars | 20 words | Evidence references, quantitative language |
| argument_evaluation | 50 chars | 15 words | Logical connectives (therefore, thus, because) |
| warrant_assessment | 80 chars | 15 words | Warrant references, strength terms |
| hypothesis_completion | 80 chars | 15 words | Testability language, predictions |
| contradiction_resolution | 100 chars | 25 words | Both-sides coverage, synthesis |
| method_justification | 80 chars | 15 words | Method/approach terms, validity language, limitation awareness |
| theory_support | 80 chars | 15 words | Theory references, claim coverage, commitment alignment |
| mechanism_support | 80 chars | 15 words | Component/interaction terms, mechanism grounding |
| anomaly_evidence | 80 chars | 15 words | Anomaly/challenge language, severity terms, affected claims |

### 2.3 Meta-Commentary Detection Patterns

These patterns indicate INVALID generated content:

```python
META_COMMENTARY_PATTERNS = [
    # Direct AI self-references
    r"^I (cannot|can't|am unable to|would need to) (assess|evaluate|analyze)",
    r"I (don't|do not) have (enough|sufficient|the) (information|data|context)",

    # Asking user for input
    r"please (provide|share|give|specify|clarify)",
    r"could you (provide|share|give|specify|clarify)",

    # Generic templates
    r"^this claim is (well-)?supported by \d+ piece",
    r"^this argument follows (logically )?from its premises\.?$",

    # Missing content acknowledgment
    r"^(the |)(claim|evidence|premise)s? (is |are )?(not |)(provided|specified|given)",
    r"(claim|evidence|premise)s? appear(s)? to be (missing|empty|blank)",
]
```

**NOTE**: Phrases like "without information about X" when used in scientific critique are VALID and should NOT be flagged.

### 2.4 Post-Generation Validation

Run `scripts/validate_training_data.py` after generation:

```bash
# Validate core tasks
python scripts/validate_training_data.py data/sft_samples_v8_core_final/

# Validate evidence tasks
python scripts/validate_training_data.py data/sft_samples_v8_evidence_final/

# With V2 strict validation
python scripts/validate_training_data.py data/sft_samples_v8_core_final/ --version v2
```

Expected output:
- All tasks should be **>95% valid**
- If any task is <50% valid, re-extraction is needed
- If 50-95% valid, filter invalid examples

---

## Stage 3: Pre-Training Validation

### 3.1 Final Dataset Requirements

Before starting training, verify:

```bash
# Run comprehensive validation on both data directories
python scripts/validate_training_data.py data/sft_samples_v8_core_final/ --output validation_report_core.json
python scripts/validate_training_data.py data/sft_samples_v8_evidence_final/ --output validation_report_evidence.json

# Check output
cat validation_report_core.json | python -m json.tool
cat validation_report_evidence.json | python -m json.tool
```

### 3.2 Validity Thresholds

| Threshold | Action |
|-----------|--------|
| >95% valid | Ready for training |
| 80-95% valid | Filter invalid examples, proceed with caution |
| 50-80% valid | Re-generate with improved prompts, investigate root cause |
| <50% valid | DO NOT USE - extraction is broken, fix source queries |

### 3.3 Dataset Statistics

Expected statistics after validation (V8 - 10 tasks):

| Task | Source Script | Min Examples | Target Valid % |
|------|---------------|-------------|----------------|
| **Core Tasks** (6) | `extract_training_data.py` | | |
| claim_evidence | core | 1000+ | >99% |
| warrant_assessment | core | 1000+ | >99% |
| argument_evaluation | core | 800+ | >99% |
| hypothesis_completion | core | 100+ | >99% |
| contradiction_resolution | core | 300+ | >95% |
| inference_chain | core | 50+ | >95% |
| **Evidence Tasks** (4) | `extract_evidence_tasks.py` | | |
| method_justification | evidence | 500+ | >95% |
| theory_support | evidence | 200+ | >95% |
| mechanism_support | evidence | 200+ | >95% |
| anomaly_evidence | evidence | 200+ | >95% |

---

## Validation Scripts

### Primary Validation Script

`scripts/validate_training_data.py` - Comprehensive validation:

```bash
# Validate all tasks (core)
python scripts/validate_training_data.py data/sft_samples_v8_core/

# Validate all tasks (evidence)
python scripts/validate_training_data.py data/sft_samples_v8_evidence/

# Validate specific task
python scripts/validate_training_data.py data/sft_samples_v8_core/ --task claim_evidence

# Verbose output (show each invalid example)
python scripts/validate_training_data.py data/sft_samples_v8_core/ --verbose

# Save report to JSON
python scripts/validate_training_data.py data/sft_samples_v8_core/ --output report.json

# V2 validation (stricter, with hallucination detection)
python scripts/validate_training_data.py data/sft_samples_v8_core/ --version v2
```

### Pre-Regeneration Dry-Run

`scripts/regenerate_sft_targets.py --dry-run` - Validate data compatibility WITHOUT API calls:

```bash
# Check if extraction data is compatible with regeneration script
python scripts/regenerate_sft_targets.py --all --dry-run \
    --input-dir data/sft_samples_v8_core

python scripts/regenerate_sft_targets.py --all --dry-run \
    --input-dir data/sft_samples_v8_evidence
```

This validates:
- File format (must be `.json` arrays)
- Required fields for each task
- Template formatting (catches missing field handlers)
- Reports sample prompts for review

### Filter Script

`scripts/filter_training_data.py` - Remove invalid examples:

```bash
# Filter invalid examples (dry run)
python scripts/filter_training_data.py data/sft_samples_v8_core/ --dry-run

# Filter and save to new directory
python scripts/filter_training_data.py data/sft_samples_v8_core/ \
    --output data/sft_samples_v8_core_filtered/
```

### Regeneration Script

`scripts/regenerate_sft_targets.py` - Regenerate targets with substantive reasoning:

```bash
# Regenerate all tasks
python scripts/regenerate_sft_targets.py --all \
    --input-dir data/sft_samples_v8_core \
    --output-dir data/sft_samples_v8_core_final \
    --model claude-sonnet-4-5-20250929

# Regenerate specific task
python scripts/regenerate_sft_targets.py \
    --task claim_evidence \
    --input-dir data/sft_samples_v8_core \
    --output-dir data/sft_samples_v8_core_final \
    --model claude-sonnet-4-5-20250929

# Incremental regeneration (reuse existing valid targets)
python scripts/regenerate_sft_targets.py --all --incremental \
    --existing-dir data/sft_samples_v7_final/ \
    --input-dir data/sft_samples_v8_core \
    --output-dir data/sft_samples_v8_core_final
```

---

## Troubleshooting Guide

### Issue: High percentage of invalid examples (>50%)

**Symptoms**: Task validation shows <50% valid
**Root Cause**: Usually extraction issues - missing fields or wrong property names
**Fix**:
1. Check Cypher query against schema
2. Verify relationship directions
3. Run extraction with debug logging
4. Re-extract affected task

### Issue: Meta-commentary in generated text

**Symptoms**: "I cannot assess...", "Please provide...", etc.
**Root Cause**: Missing/empty input fields cause LLM to ask for clarification
**Fix**:
1. Validate extraction first
2. Add stricter field validation before generation
3. Filter invalid inputs before sending to LLM

### Issue: Markdown formatting in output

**Symptoms**: Headers (#), bullets (-), bold (**text**)
**Root Cause**: Prompt not strict enough about formatting
**Fix**:
1. Update prompt with explicit formatting rules
2. Add post-processing to strip markdown
3. Regenerate affected examples

### Issue: Template-like responses

**Symptoms**: "This claim is well-supported by 3 pieces of evidence"
**Root Cause**: LLM defaulting to generic templates
**Fix**:
1. Add more specific instructions in prompt
2. Include example substantive responses
3. Increase temperature slightly for variety
4. Regenerate affected examples

---

## Historical Issues and Lessons Learned

### v1-v4 Issues

1. **Markdown headers in targets (v3)**: RL rewards dropped to 0.0 because targets contained `## Assessment` headers
2. **Template responses (v2)**: SFT model learned to produce generic "well-supported by X pieces" phrases
3. **Empty claim_a/claim_b (v4)**: Contradiction extraction used wrong relationship direction
4. **False positive validation (v5)**: Pattern `without (the |specific |more )?` matched valid scientific critique

### Key Learnings

1. **Always validate at every stage** - Don't assume extraction worked
2. **Extraction errors cascade** - Bad inputs cause bad generation
3. **Validation patterns must be specific** - Overly broad patterns cause false positives
4. **Test prompts on sample data** - Before full regeneration, test on 10-20 examples
5. **Keep original data** - Store `original_*` fields so regeneration is possible

---

## Stage 2.5: V2 Claim-Evidence Validation (NEW)

Version-aware validation for the `claim_evidence` task aligned with V2 reward function.

### V2 Reward Function Overview

The V2 reward function upgrades from 3-component keyword matching to 5-component graph-grounded architecture:

| Component | V1 Weight | V2 Weight | Description |
|-----------|-----------|-----------|-------------|
| Evidence Selection | 0.40 | 0.30 | V2: Verify actual evidence referenced |
| Quantitative Grounding | 0.30 | 0.25 | V2: Strict number matching from Evidence |
| Assessment Structure | 0.30 | - | Merged into R_struct |
| Warrant-Style Reasoning | - | 0.25 | V2: Match to Warrant types |
| Epistemic Calibration | - | 0.10 | V2: Confidence matches certainty |
| Structural Adherence | - | 0.10 | V2: Format compliance |

### V2-Specific Extraction Checks

| Field | V1 Required | V2 Required | V2 Purpose |
|-------|-------------|-------------|------------|
| claim_text | Yes | Yes | Base claim |
| evidence_items | Yes | Yes | Evidence descriptions |
| evidence_ids | No | Yes | For R_sel verification |
| evidence_polarity | No | Yes | For polarity penalty |
| warrant_types | No | Optional | For R_link |
| warrant_principles | No | Optional | For R_link |
| truth_status | Optional | Yes | For R_epi calibration |
| certainty | Optional | Yes | For R_epi calibration |

### V2 Hallucination Detection

Pre-training validation MUST check for potentially hallucinated numbers:

```python
V2_VALIDATION_CHECKS = {
    'claim_evidence': {
        # V1 checks (preserved)
        'required_fields': ['claim_text', 'evidence_items'],
        # V2 additions
        'v2_required_fields': ['evidence_ids', 'evidence_polarity', 'certainty', 'truth_status'],
        'v2_validations': {
            'no_hallucinated_numbers': True,  # Check target doesn't invent stats
            'polarity_alignment': True,       # Check SUPPORTS/REFUTES reflected
            'epistemic_calibration': True,    # Check confidence matches certainty
        },
    },
}
```

**Hallucination Detection Logic**:
- Extract specific numbers from target (excluding 0-10, 100)
- Extract all numbers from evidence (descriptions + properties)
- Flag any numbers in target not found in evidence

**Severity Levels**:
- Minor (1-2 numbers): Warning
- Moderate (3-5 numbers): Warning
- Severe (6+ numbers): Error (blocks training)

### Validation Mode Selection

```bash
# V1 validation (legacy)
python scripts/validate_training_data.py data/sft_samples_v8_core/ --version v1

# V2 validation (new, stricter)
python scripts/validate_training_data.py data/sft_samples_v8_core/ --version v2

# Comparison mode (both)
python scripts/validate_training_data.py data/sft_samples_v8_core/ --compare-versions
```

### V2 Validation Rollback Triggers

If V2 validation causes issues, rollback to V1:

| Issue | V2 Behavior | V1 Fallback |
|-------|-------------|-------------|
| High false-positive hallucination rate | Strict number match | No number check |
| Polarity errors cascade | Block training | Warning only |
| Missing V2 fields | Warning | Skip check |

**Rollback command**:
```bash
# Revalidate with V1 rules
python scripts/validate_training_data.py data/sft_samples_v8_core/ --version v1

# If V1 passes but V2 fails, investigate V2 rules
python scripts/validate_training_data.py data/sft_samples_v8_core/ --compare-versions --verbose
```

---

## Quick Reference Commands

```bash
# Full validation pipeline
cd frontierscience-training
source venv/bin/activate

# =============================================================================
# STEP 0: Prerequisites (run once if evidence relationships are missing)
# =============================================================================
# Create SUPPORTS relationships via vector similarity (if mechanism_support/anomaly_evidence have few examples)
python scripts/create_similarity_relationships.py

# =============================================================================
# STEP 1: Extract data (10 tasks total)
# =============================================================================
# Core tasks (6 tasks) -> data/sft_samples_v8_core/
python scripts/extract_training_data.py \
    --output data/sft_samples_v8_core/ \
    --limit 1000 \
    --version v2

# Evidence tasks (4 tasks) -> data/sft_samples_v8_evidence/
python scripts/extract_evidence_tasks.py \
    --output data/sft_samples_v8_evidence/ \
    --limit 500

# =============================================================================
# STEP 2: Validate extraction (before regeneration)
# =============================================================================
# Dry-run regeneration to check data compatibility (NO API calls)
python scripts/regenerate_sft_targets.py --all --dry-run \
    --input-dir data/sft_samples_v8_core

python scripts/regenerate_sft_targets.py --all --dry-run \
    --input-dir data/sft_samples_v8_evidence

# =============================================================================
# STEP 3: Regenerate targets with substantive reasoning
# =============================================================================
# Core tasks
python scripts/regenerate_sft_targets.py --all \
    --input-dir data/sft_samples_v8_core \
    --output-dir data/sft_samples_v8_core_final \
    --model claude-sonnet-4-5-20250929 \
    --workers 10

# Evidence tasks
python scripts/regenerate_sft_targets.py --all \
    --input-dir data/sft_samples_v8_evidence \
    --output-dir data/sft_samples_v8_evidence_final \
    --model claude-sonnet-4-5-20250929 \
    --workers 10

# Incremental regeneration (reuse existing, regenerate only new)
python scripts/regenerate_sft_targets.py --all --incremental \
    --existing-dir data/sft_samples_v7_final/ \
    --input-dir data/sft_samples_v8_core \
    --output-dir data/sft_samples_v8_core_final

# =============================================================================
# STEP 4: Validate regenerated data
# =============================================================================
python scripts/validate_training_data.py data/sft_samples_v8_core_final/ --version v2
python scripts/validate_training_data.py data/sft_samples_v8_evidence_final/ --version v2

# =============================================================================
# STEP 5: Filter invalid examples (if needed)
# =============================================================================
python scripts/filter_training_data.py data/sft_samples_v8_core_final/ \
    --output data/sft_samples_v8_core_filtered/

# =============================================================================
# STEP 6: Training (if all >95% valid)
# =============================================================================
# SFT training
python scripts/train_sft_tinker.py --config configs/sft_config.yaml

# RL training (after SFT)
python scripts/train_rl_tinker.py --config configs/rl_config.yaml
```
