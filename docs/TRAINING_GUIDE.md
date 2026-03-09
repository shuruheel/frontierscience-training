# Training Guide

## Prerequisites

1. Complete [Setup Guide](SETUP.md)
2. Tinker SDK installed and configured
3. Training data in `data/` (included in the repository)
4. OpenAI API key (for embeddings)

## Stage 1: Discovery

### SFT Phase

```bash
python -m src.discovery.train \
    --config configs/discovery.yaml \
    --mode sft
```

**Expected metrics**:
- Target loss: 0.8-1.0 (not lower — prevents RL exploration)
- Duration: ~1 epoch

**Common issue**: Over-optimization (loss < 0.5) makes RL harder. Use early stopping.

### RL Phase

```bash
python -m src.discovery.train \
    --config configs/discovery.yaml \
    --mode rl \
    --batches 25
```

**Expected metrics**:
| Metric | Target |
|--------|--------|
| Validity Rate | >= 60% |
| Mean Reward | >= 0.55 |
| Collapse Risk | < 0.30 |
| Novelty Score | 0.4-0.6 |
| Grounding Score | >= 0.50 |

**Common issues**:
- Zero rewards: Wrong base checkpoint (must understand XML+JSON format)
- Mode collapse: Check temperature (must be 1.0) and task weights
- Self-reinforcement: Model citing its own speculative proposals

## Stage 2: Verification

```bash
python -m src.verification.train \
    --config configs/verification.yaml \
    --batches 150
```

This runs an alternating curriculum of 5 cycles, each with 15 discovery + 15 verification batches.

**Expected metrics**:
| Metric | Target |
|--------|--------|
| Discovery Reward | >= 0.55 |
| Discovery Acceptance | >= 25% |
| Verification Reward | >= 0.70 |
| Verification Pass Rate | >= 50% |
| Mode Gap | < 0.20 |

**Common issues**:
- Discovery reward drops during verification batches (normal, should recover)
- Zero discovery acceptance: Check rubric axes — must use discovery rubric, not verification rubric
- Calibration collapse: Confidence variance < 0.10 triggers diversity incentive

### Monitoring Interference

Watch for verification training hurting discovery performance:

```bash
grep "interference\|discovery_dip" logs/verification/*.log | tail -20
```

If discovery reward drops > 5% during verification batches, the system recommends adjusting the curriculum ratio (e.g., 20:10 instead of 15:15).

## Stage 3: Graph Improvement

### SFT Phase

```bash
python -m src.graph_improvement.train \
    --config configs/graph_improvement.yaml \
    --mode sft
```

### RL Phase

```bash
python -m src.graph_improvement.train \
    --config configs/graph_improvement.yaml \
    --mode rl \
    --batches 100
```

**Expected metrics**:
| Metric | Target | Achieved (our run) |
|--------|--------|-------------------|
| Final Reward | >= 0.60 | 0.814 |
| Parse Rate | >= 90% | 98.6% |
| Validation Rate | >= 85% | 90.8% |
| Action Entropy | >= 0.5 | 1.548 |

### Dry Run (No External Dependencies)

```bash
python -m src.graph_improvement.train \
    --config configs/graph_improvement.yaml \
    --mode rl --batches 5 --dry-run
```

### Resume from Checkpoint

```bash
python -m src.graph_improvement.train \
    --config configs/graph_improvement.yaml \
    --mode rl --batches 50 \
    --checkpoint checkpoints/graph_improvement/step_50
```

### Human Review

After training, review proposals:

```bash
python -m src.graph_improvement.human_review_cli \
    --input checkpoints/graph_improvement/shadow_batch_99.json
```

Analyze calibration:

```bash
python -m src.graph_improvement.analyze_reviews
```

## Diagnostics

### Check Training Progress

```bash
# Latest log
tail -f logs/graph_improvement/$(ls -t logs/graph_improvement/*.log | head -1)

# Acceptance/validation rates
grep "validation_rate\|acceptance_rate" logs/graph_improvement/*.log | tail -20

# Per-action rewards
grep "action_type_distribution\|_reward_mean" logs/graph_improvement/*.log | tail -20

# Circuit breaker triggers
grep "circuit_breaker\|drift_exceeded" logs/graph_improvement/*.log
```

### Data Validation

Validate training data quality before training:

```bash
python -m src.common.validate_data data/discovery --version v2
```

| Threshold | Action |
|-----------|--------|
| >95% valid | Ready for training |
| 80-95% valid | Filter invalid examples |
| <80% valid | Re-extract or regenerate |

### Data Extraction (Requires Neo4j)

Extract new training data from your knowledge graph:

```bash
python -m src.graph_improvement.extract_data --task all --limit 1000
python -m src.graph_improvement.extract_data --task propose_edge --limit 3000 --dry-run
```

### Target Regeneration (Requires Anthropic API)

Regenerate training targets with Claude:

```bash
python -m src.graph_improvement.regenerate_targets \
    --all --incremental \
    --input-dir data/graph_improvement/ \
    --output-dir data/graph_improvement_regenerated/
```

## Troubleshooting

### General

| Problem | Cause | Fix |
|---------|-------|-----|
| KL divergence explodes | Missing prompt token masking | Verify weight shifting in loss function |
| Rewards constant | Model output doesn't match expected format | Check XML tag names in parser |
| Loss doesn't decrease | Learning rate too high/low | Try 3e-6 (proven stable) |

### Stage-Specific

| Problem | Stage | Fix |
|---------|-------|-----|
| Zero rewards | Discovery | Must use discovery SFT checkpoint, not base model |
| Parse failures | Discovery | RL training naturally reduces typos in XML tags |
| Discovery acceptance 0% | Verification | Using wrong rubric (verification instead of discovery) |
| Frozen critic constant 0.5 | Verification | Update to checkpoint that understands output format |
| Schema violations | Graph | Verify action uses types from `docs/graph_schema.py` |
| Type errors in rewards | Graph | Model outputs strings for numeric fields — add float() |
| Circuit breaker fires | Graph | Check logs for which breaker; common: hallucination > 10% |
