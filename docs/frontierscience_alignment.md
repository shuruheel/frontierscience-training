# Phase 5: FrontierScience Alignment Analysis

This document analyzes how our Phase 5 implementation aligns with the FrontierScience benchmark (OpenAI, 2025).

## Executive Summary

Our Phase 5 implementation achieves **strong alignment** with FrontierScience's rubric-based evaluation philosophy while extending it for:
- Continuous RL training (vs. one-shot evaluation)
- Graph-grounded scientific reasoning
- Epistemic calibration as a first-class concern
- Process rewards for intermediate reasoning quality
- Extended action space for knowledge graph operations

---

## Core Alignment: Rubric-Based Evaluation

| FrontierScience | Our Implementation | Alignment |
|-----------------|-------------------|-----------|
| 10-point rubric per task | 10-point rubric (6 axes) | ✅ Strong |
| Multiple independent items | 6 independent axes | ✅ Strong |
| Pass/fail per item | Pass/fail per axis | ✅ Strong |
| 7/10 = success threshold | 70% = pass threshold | ✅ Strong |
| Intermediate reasoning assessed | Process rewards for reasoning | ✅ Strong |

---

## Rubric Philosophy Alignment

### FrontierScience (Section 2.3)

> "Each question includes a scoring rubric with multiple independent and objectively assessable items, totaling 10 points. Each rubric item contains a description for a specific pass/fail condition (e.g., 'Writes the following equation X') and points. The grading rubric assesses not only the accuracy of the final answer, but also the correctness of intermediate reasoning steps, allowing for nuanced model performance and failure analysis."

### Our Implementation

| Component | Details |
|-----------|---------|
| **Total Points** | 10 points across 6 axes |
| **Independence** | Each axis scores independently |
| **Pass/Fail** | Binary per axis with point threshold |
| **Objectivity** | Pattern matching for criteria |
| **Intermediate Steps** | Process rewards for reasoning behaviors |

### Our 6 Rubric Axes (10 points total)

| Axis | Points | Pass Threshold | Description |
|------|--------|----------------|-------------|
| EvidenceGroundingAxis | 2 | 50% | References valid evidence from graph |
| ContradictionAwarenessAxis | 1 | 100% | Acknowledges contradictions when present |
| AnomalySensitivityAxis | 1 | 100% | Addresses critical anomalies |
| DiscriminativeValueAxis | 2 | 50% | Makes testable, quantitative predictions |
| MethodologicalPlausibilityAxis | 2 | 50% | Uses appropriate methodology |
| EpistemicCalibrationAxis | 2 | 50% | Confidence matches evidence strength |

---

## 7/10 Success Philosophy

### FrontierScience

> "Scoring seven out of 10 points is considered a suitable solution and marked as a success. Due to the experimental design, we expect the Research set to have a lower noise ceiling than the Olympiad set. The flexibility of rubric points also enables other future grading procedures, such as average rubric points or different thresholds for what is considered a 'success'."

### Our Implementation

| Mode | Pass Threshold | Rationale |
|------|----------------|-----------|
| Discovery | 70% (7/10) | Matches FrontierScience |
| Verification | 75% (7.5/10) | Stricter for precision tasks |

### Calibration Philosophy: 7-8/10 > 10/10

We extend FrontierScience's 7/10 philosophy with explicit calibration that **prefers 7-8/10 over 10/10**:

```yaml
calibration:
  # 7-8/10 philosophy: prefer calibrated over perfect
  prefer_calibrated: true
  perfect_penalty: 0.1      # Penalize scores > 0.95
  uncertainty_bonus: 0.1    # Bonus for appropriate uncertainty
```

This reflects epistemic humility - a model that honestly acknowledges limitations is preferred over one claiming perfection.

---

## Key Differences

| Aspect | FrontierScience | Our Implementation | Notes |
|--------|-----------------|-------------------|-------|
| **Purpose** | Benchmark evaluation | RL training | We optimize behavior, not just measure it |
| **Scope** | Single research sub-task | Continuous training | 150 batches across curriculum |
| **Grading** | Model judge (GPT-5) | Pattern matching + calibration | More objective, less flexible |
| **Modality** | Text Q&A | Interactive environment | We support extended actions |
| **Ideation** | Limited (constrained problems) | Discovery mode | We train hypothesis generation |
| **Process** | Final answer focus | Process rewards | We reward intermediate reasoning |
| **Graph** | None | Knowledge graph grounding | Evidence must exist in graph |

---

## Addressing FrontierScience Limitations

FrontierScience identifies four limitations (Section 4). Here's how Phase 5 addresses them:

### Limitation 1: Constrained Problem-Solving

**FrontierScience**:
> "A significant part of scientific research is proposing novel research directions, hypotheses, and ideas. FrontierScience is composed of questions with a constrained problem statement, which focuses on evaluating the reasoning to complete a research task and less on ideation."

**Our Solution**: Discovery mode with 5 ideation tasks:
- `hypothesis_proposal` - Propose novel hypotheses
- `mechanism_proposal` - Propose causal mechanisms
- `experiment_design` - Design discriminating experiments
- `open_question_elaboration` - Elaborate research questions
- `rival_hypothesis_generation` - Generate alternative explanations

### Limitation 2: Rubric Reliability

**FrontierScience**:
> "We sought to improve rubric reliability of the Research set through strict guidelines, verification, and consistency with human grading. However, the rubric is less objective than the equivalency checker of a single expression or number, and relies on the model judge's capabilities."

**Our Solution**: Pattern matching + calibration for objectivity:
- Regex patterns for evidence IDs, quantitative values, uncertainty markers
- No reliance on model judge for scoring
- Calibration adjustments based on graph state (not model judgment)

### Limitation 3: Modalities

**FrontierScience**:
> "Problems are designed to be text-only without image or video outputs. Modalities beyond text are more representative of scientific research."

**Our Solution**: Text + graph context:
- Responses grounded in knowledge graph
- Extended actions for graph operations (split_claim, merge_claims, flag_source)
- Future: Could extend to multimodal with graph visualization

### Limitation 4: Human Baselining

**FrontierScience**:
> "We did not perform human baselining of this dataset and leave that to future work."

**Our Solution**: Baseline on held-out validation set:
- 15% validation split (666 samples)
- Baseline metrics before training: reward=0.543, pass_rate=16.7%
- Post-training comparison enabled

---

## Novel Contributions Beyond FrontierScience

### 1. Epistemic Calibration Axis

FrontierScience rubrics focus on correctness. We add a dedicated axis for **appropriate uncertainty**:

```python
class EpistemicCalibrationAxis(RubricAxis):
    """Confidence matches evidence strength."""
    max_points = 2

    def score(self, response_text, context):
        # Check if expressed confidence <= max_allowed_confidence
        # Penalize overconfidence, reward calibrated uncertainty
```

### 2. Process Rewards

Beyond final answer scoring, we reward intermediate reasoning behaviors:

| Marker | Reward | Detection Pattern |
|--------|--------|-------------------|
| uncertainty_acknowledgment | +0.05 | "I don't know", "uncertain" |
| sub_question_proposal | +0.03 | "This raises the question" |
| rival_enumeration | +0.08 | 2+ "alternatively" mentions |
| graph_gap_reference | +0.04 | "no evidence in graph" |
| explicit_unknown | +0.05 | "Unknown:" section header |
| bound_statement | +0.03 | "between X and Y", "at most" |

### 3. Calibration Adjustments

We explicitly operationalize the "7-8/10 philosophy":

| Adjustment | Trigger | Effect |
|------------|---------|--------|
| Perfect penalty | score > 0.95 | -0.1 |
| Uncertainty bonus | low max_confidence + acknowledges | +0.1 |
| Unjustified certainty | high confidence + low evidence | -0.2 |

### 4. Dynamic Rubric Generation

Rubric weights adjust based on graph context:

| Context | Adjustment |
|---------|------------|
| High contradiction density (>0.3) | ContradictionAwareness weight × 1.5 |
| Low evidence count (<3) | EvidenceGrounding weight × 1.3 |
| Critical anomaly present | AnomalySensitivity weight × 2.0 |
| High OQ importance (>0.8) | Add NoveltyValueAxis |

### 5. Discovery/Verification Curriculum

FrontierScience evaluates once. We train with alternating focus:

```
Cycle 1: [20 discovery batches] → [10 verification batches]
Cycle 2: [20 discovery batches] → [10 verification batches]
...
Cycle 5: [20 discovery batches] → [10 verification batches]
Total: 150 batches
```

- **Discovery** (70% threshold): Emphasizes ideation, novelty, hypothesis generation
- **Verification** (75% threshold): Emphasizes precision, calibration, evidence grounding

### 6. Extended Actions

Beyond Q&A, we support knowledge graph operations:

| Action | Description |
|--------|-------------|
| `split_claim` | Split ambiguous claim into sub-claims |
| `merge_claims` | Merge semantically overlapping claims |
| `downgrade_confidence` | Reduce confidence based on evidence |
| `upgrade_confidence` | Increase confidence based on evidence |
| `flag_source` | Flag unreliable source |
| `propose_discriminating_experiment` | Design experiment to distinguish hypotheses |

---

## Reward Formula Comparison

### FrontierScience

Single rubric score: `points_earned / 10`

### Our Implementation

**Discovery Mode**:
```
R = rubric × 0.6 + novelty × 0.2 + process × 0.1 + critic × 0.1
```

**Verification Mode**:
```
R = rubric × 0.7 + calibration × 0.2 + process × 0.1
```

Where:
- `rubric` = weighted axis scores / max possible
- `novelty` = graph-based novelty (discovery only)
- `calibration` = confidence-evidence alignment
- `process` = intermediate reasoning markers (capped at 0.25)
- `critic` = frozen critic evaluation (discovery only)

---

## Conclusion

Our Phase 5 implementation is philosophically aligned with FrontierScience while extending it for RL training:

| FrontierScience Principle | Our Implementation |
|---------------------------|-------------------|
| 10-point rubric | ✅ 6 axes, 10 points |
| 7/10 = success | ✅ 70% pass threshold |
| Independent items | ✅ Independent axes |
| Intermediate reasoning | ✅ Process rewards |
| Pass/fail criteria | ✅ Pattern matching |

**Extensions**:
- Epistemic calibration as first-class concern
- Dynamic rubric weights based on graph state
- Discovery/Verification curriculum for ideation + precision
- Extended actions for knowledge graph operations
- Continuous training (not one-shot evaluation)

The 7/10 success threshold and emphasis on intermediate reasoning assessment directly reflect FrontierScience's design philosophy, while our extensions address its acknowledged limitations around constrained problem-solving, rubric reliability, and ideation capabilities.

---

## References

OpenAI (2025). FrontierScience: Evaluating AI's Ability to Perform Expert-Level Scientific Tasks. https://cdn.openai.com/pdf/2fcd284c-b468-4c21-8ee0-7a783933efcc/frontierscience-paper.pdf
