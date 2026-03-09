# Architecture

## Pipeline Design

The pipeline trains a language model (Qwen3-32B) through three progressive stages. Each stage produces a checkpoint that serves as the starting point for the next.

```
                    SFT           RL            RL
Base Model ──> Discovery ──> Verification ──> Graph Improvement
              (Stage 1)     (Stage 2)        (Stage 3)
```

### Why Progressive Training?

1. **Stage 1** teaches the model to generate structured scientific proposals (XML+JSON format)
2. **Stage 2** teaches it to evaluate those proposals rigorously using a rubric system
3. **Stage 3** closes the loop: the model improves the knowledge graph it was trained on

Each stage requires capabilities from the previous one. A model that can't generate proposals (Stage 1) can't evaluate them (Stage 2), and a model that can't evaluate proposals can't self-improve (Stage 3).

## Stage 1: Discovery

### Tasks

| Task | Description |
|------|------------|
| `hypothesis_proposal` | Propose novel hypotheses for open questions |
| `mechanism_proposal` | Propose causal mechanisms explaining relationships |
| `experiment_design` | Design experiments to test hypotheses |
| `open_question_elaboration` | Elaborate on unanswered scientific questions |
| `rival_hypothesis_generation` | Generate competing hypotheses |

### Output Format

```xml
<hypothesis_proposal>
{
  "statement": "...",
  "testability": "...",
  "assumptions": [...],
  "confidence": 0.65
}
</hypothesis_proposal>
```

### Reward Equation

```
R_total = 0.15*R_structure + 0.20*R_coherence + 0.25*R_grounding
        + 0.18*R_novelty + 0.22*R_informativeness
```

### Safety: Shadow Mode

All proposals are written to an in-memory speculative layer, never directly to the knowledge graph during training. A `FailureGuardPipeline` monitors for:
- Self-reinforcement (citing own speculative proposals)
- Over-hedging (excessive uncertainty language)
- Mode collapse (all proposals the same type)
- Degenerate novelty (pseudoscience patterns)

## Stage 2: Verification

### FrontierScience Alignment

This stage is inspired by OpenAI's FrontierScience benchmark, which evaluates scientific reasoning on a 10-point rubric across multiple axes. Our implementation:

**Discovery Rubric (6 axes, 10 points total)**:
| Axis | Max Points | Description |
|------|-----------|-------------|
| Testability | 2 | Testable predictions with if-then structure |
| Coherence | 2 | Internal logical consistency |
| Novelty Value | 2 | Distinct from existing, addresses gap |
| Assumption Clarity | 2 | Explicitly labels assumptions |
| Pressure Point Relevance | 1 | Addresses open question/anomaly |
| Comparative Advantage | 1 | Why better than alternatives |

**Acceptance threshold**: Score >= 5/10 (50%)

### Alternating Curriculum

Training alternates between discovery and verification modes in 5 cycles:

```
Cycle 1:  [Discovery x15] [Verification x15]
Cycle 2:  [Discovery x15] [Verification x15]
...
Cycle 5:  [Discovery x15] [Verification x15]
```

Each mode uses different reward weights:
- **Discovery**: 0.40 rubric + 0.30 novelty + 0.15 process + 0.15 critic
- **Verification**: 0.70 rubric + 0.20 calibration + 0.10 process

### Curriculum-Gated Critic

A frozen checkpoint from the previous stage serves as a critic, with weight that increases over training:
- Batches 0-30: weight = 0.05 (let style emerge)
- Batches 31-80: weight = 0.10 (gradual shaping)
- Batches 81+: weight = 0.15 (full epistemic discipline)

## Stage 3: Graph Self-Improvement

### Action Types

| Action | Description | Auto-Promote? |
|--------|------------|---------------|
| `propose_edge` | Add relationship between existing nodes | Yes (if conf > 0.85) |
| `add_node` | Create new node in the graph | No (human review) |
| `update_node` | Modify node properties/confidence | No |
| `split_node` | Split one node into two | No |
| `merge_nodes` | Merge two nodes into one | No |
| `retype_node` | Change a node's type label | No |
| `deprecate_node` | Mark a node as deprecated | No |

### 5-Stage Validation Pipeline

```
Proposal ──> Schema ──> Semantic ──> Hallucination ──> Structural ──> Ensemble
             (HARD)     (SOFT)      (THREE-CLASS)     (SOFT)         (DECISION)
```

1. **Schema Compliance** (HARD GATE): Node types must be in the 28-type schema, relationships in the 35-type schema
2. **Semantic Plausibility** (SOFT): Embedding similarity between source and target nodes >= 0.60
3. **Graded Hallucination Detection**: Three classes:
   - `fabricated`: Source document doesn't exist → reject
   - `misattributed`: Wrong source/location → human review
   - `speculative`: Explicitly labeled → allow
4. **Structural Validation**: Check for orphans, cycles, duplicates
5. **Ensemble Validator**: Frozen critic from Stage 2, minimum score 0.60

### Three-Layer Architecture

```
┌─────────────────────────────────────────────────┐
│ Speculative Layer (in-memory)                    │
│ All proposals start here during training         │
│ No persistence, no query visibility              │
├─────────────────────────────────────────────────┤
│ Probationary Layer (Neo4j, query-isolated)       │
│ Validated proposals under temporal review        │
│ Survival: 5 epochs, Decay: 3 unused epochs      │
├─────────────────────────────────────────────────┤
│ Main Graph (Neo4j, production)                   │
│ Only proven proposals reach here                 │
│ propose_edge auto-promotes; nodes need review    │
└─────────────────────────────────────────────────┘
```

### Reward Equation

```
R = 0.18*validity + 0.22*semantic + 0.18*novelty + 0.18*coherence
  + 0.12*critic - 0.12*regret - penalties + bonuses
```

**Penalties**:
- `fabricated_source`: -0.50
- `schema_violation`: -0.50
- `orphan_creation`: -0.30
- `misattributed_source`: -0.25
- `duplicate`: -0.25

**Bonuses**:
- `contradiction_resolution`: +0.20
- `gap_filling`: +0.15
- `cross_domain`: +0.12
- `evidence_linking`: +0.10

### Drift Control

Circuit breakers auto-pause training when:
- Hallucination rate > 10%
- Mode collapse (entropy < 0.3)
- Review backlog > 1000
- Structural/semantic drift exceeds thresholds

### Regret Proxy

Estimates future cleanup cost of accepting a proposal:

```
Regret = 0.30*degree_explosion + 0.30*boundary_strain
       + 0.20*duplication_risk + 0.20*validator_variance
```

## Training Infrastructure

### GRPO Training Loop

All stages use Group Relative Policy Optimization:
- Group size: 16 samples
- Groups per batch: 16
- Temperature: 1.0 (required for logprob accuracy)
- KL penalty: 0.1

### Key Patterns

**KL Divergence**: Prompt tokens are masked (weight=0.0), only completion tokens contribute. Weights are shifted by 1 for next-token prediction alignment.

**Sampling Client Refresh**: After each training step, the sampling client must be refreshed to use updated weights for the next rollout.

**TensorData Format**: All loss function inputs must use Tinker's `TensorData` type with explicit dtype and shape, never raw Python lists.
