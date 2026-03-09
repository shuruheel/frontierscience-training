# Training Data

This directory contains pre-extracted training data for each stage of the pipeline.

## Directory Structure

```
data/
├── discovery/          # Stage 1: Scientific Discovery (71MB)
├── verification/       # Stage 2: Rubric-Based Verification (20MB)
└── graph_improvement/  # Stage 3: Graph Self-Improvement (9MB)
```

## Discovery Data (`discovery/`)

Training samples for 5 scientific discovery tasks, extracted from a Neo4j knowledge graph.

**Files**: One JSON file per task type, plus metadata.
- `hypothesis_proposal.json` (500 samples)
- `mechanism_proposal.json`
- `experiment_design.json`
- `open_question_elaboration.json`
- `rival_hypothesis_generation.json`
- `claim_evidence.json`, `argument_evaluation.json`, `warrant_assessment.json` (legacy tasks)

**Sample schema** (hypothesis_proposal):
```json
{
  "task_type": "hypothesis_proposal",
  "pressure_point_type": "open_question|anomaly",
  "pressure_point_id": "node-id",
  "pressure_point_content": "The question or anomaly text",
  "pressure_point_severity": "critical|significant|minor",
  "affected_claims": [...],
  "existing_evidence": [...],
  "related_theories": [...],
  "related_hypotheses": [...],
  "domain": "neuroscience|economics|..."
}
```

## Verification Data (`verification/`)

Training samples for 11 verification task types, split into train/val.

**Structure**:
```
verification/
├── train/           # Training split
│   ├── consistency_check.json
│   ├── evidence_sufficiency.json
│   ├── contradiction_audit.json
│   ├── confidence_calibration.json
│   ├── rubric_completion.json
│   ├── refutes_check.json
│   ├── anomaly_assessment.json
│   ├── testable_prediction.json
│   ├── method_justification.json
│   └── ...
├── val/             # Validation split
│   └── ...
└── split_manifest.json
```

**Task types**: `consistency_check`, `evidence_sufficiency`, `contradiction_audit`, `confidence_calibration`, `rubric_completion`, `refutes_check`, `anomaly_assessment`, `testable_prediction`, `method_justification`, `rebuttal_assessment`, `hypothesis_refutation`

## Graph Improvement Data (`graph_improvement/`)

Training samples for 7 graph editing action types.

**Files**: One JSON file per action type, plus metadata.
- `propose_edge.json` (3,000 samples)
- `add_node.json` (1,428 samples)
- `update_node.json` (610 samples)
- `split_node.json`
- `merge_nodes.json`
- `retype_node.json`
- `deprecate_node.json`

**Sample schema** (propose_edge):
```json
{
  "sample_id": "unique-id",
  "task_type": "propose_edge",
  "context": "Graph context prompt with node descriptions",
  "target": "Expected XML+JSON output",
  "source_node_id": "node-id",
  "target_node_id": "node-id",
  "relationship_type": "SUPPORTS|HAS_COMPONENT|...",
  "source_doc_id": "provenance-doc-id",
  "pressure_point": "Why this edge is needed"
}
```

## Data Format Notes

- All files are JSON arrays of sample objects
- Text fields may contain newlines and special characters
- Node/edge IDs reference the source knowledge graph (users bring their own)
- The `target` field contains the expected model output in XML+JSON format
- Checkpoint and backup files (`*_checkpoint.json`, `*_backup.json`) are intermediate artifacts from extraction and can be ignored
