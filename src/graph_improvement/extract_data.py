"""
Phase 7: Graph Editing Data Extraction

Extracts samples for training graph editing actions from the knowledge graph.

Action Types:
1. propose_edge - Propose new relationships between existing nodes
2. add_node - Add new nodes with supporting evidence
3. update_node - Update node properties (confidence, content)
4. deprecate_node - Mark nodes for removal

Usage:
    python scripts/p7_extract_data.py --task all --limit 1000
    python scripts/p7_extract_data.py --task propose_edge --limit 3000

Output format:
    Writes Phase-7 canonical samples (GraphEditSample-compatible JSON):
    {
      "sample_id": "...",
      "task_type": "propose_edge|add_node|update_node|deprecate_node",
      "context": {...},            # prompt context used by env + regen
      "target": "<graph_action>...</graph_action>" | "",
      # optional convenience fields
      "source_node_id": "...",
      "target_node_id": "...",
      "relationship_type": "...",
      "node_id": "...",
      "source_doc_id": "...",
      "pressure_point": "..."
    }
"""

import os
import json
import uuid
import hashlib
import argparse
from dataclasses import dataclass, field, asdict
from typing import List, Dict, Any, Optional, Tuple, Set
from pathlib import Path
from datetime import datetime
from concurrent.futures import ThreadPoolExecutor, as_completed

from neo4j import GraphDatabase
from dotenv import load_dotenv

# Optional: Anthropic client for generating targets
try:
    import anthropic
    ANTHROPIC_AVAILABLE = True
except ImportError:
    ANTHROPIC_AVAILABLE = False
    print("Warning: anthropic package not installed. Claude generation disabled.")


# ==============================================================================
# Data Classes for Graph Editing Samples
# ==============================================================================

@dataclass
class ProposeEdgeSample:
    """Sample for propose_edge task."""
    task_type: str = "propose_edge"

    # Source and target nodes
    source_node_id: str = ""
    source_node_type: str = ""
    source_node_content: str = ""

    target_node_id: str = ""
    target_node_type: str = ""
    target_node_content: str = ""

    # Context from graph
    source_node_relationships: List[Dict[str, str]] = field(default_factory=list)
    target_node_relationships: List[Dict[str, str]] = field(default_factory=list)
    similar_edges_in_domain: List[Dict[str, str]] = field(default_factory=list)

    # Expected relationship type (for training)
    expected_relationship_type: str = ""

    # Domain context
    domain: str = ""

    # Target (to be generated or existing)
    target: str = ""

    # Metadata
    source_doc_id: str = ""
    extraction_timestamp: str = ""


@dataclass
class AddNodeSample:
    """Sample for add_node task."""
    task_type: str = "add_node"

    # Context - what triggers the need for a new node
    trigger_type: str = ""  # "gap_fill", "evidence_synthesis", "claim_refinement"
    trigger_context: str = ""

    # Related nodes for context
    related_nodes: List[Dict[str, Any]] = field(default_factory=list)

    # Expected node type and properties
    expected_node_type: str = ""
    expected_properties: Dict[str, Any] = field(default_factory=dict)

    # Proposed edges for the new node
    proposed_edges: List[Dict[str, str]] = field(default_factory=list)

    # Domain
    domain: str = ""

    # Provenance context (used for prompting, not necessarily ground-truth)
    source_location: str = ""
    source_content: str = ""  # excerpt-like text for prompting

    # Target
    target: str = ""

    # Metadata
    source_doc_id: str = ""
    extraction_timestamp: str = ""


@dataclass
class UpdateNodeSample:
    """Sample for update_node task."""
    task_type: str = "update_node"

    # Node to update
    node_id: str = ""
    node_type: str = ""
    current_content: str = ""
    current_properties: Dict[str, Any] = field(default_factory=dict)

    # Reason for update
    update_reason: str = ""  # "new_evidence", "refinement", "correction"

    # New evidence or context
    new_evidence: List[Dict[str, str]] = field(default_factory=list)
    contradicting_evidence: List[Dict[str, str]] = field(default_factory=list)

    # Expected updates
    expected_property_updates: Dict[str, Any] = field(default_factory=dict)
    expected_confidence_change: Optional[float] = None

    # Target
    target: str = ""

    # Metadata
    source_doc_id: str = ""
    extraction_timestamp: str = ""


@dataclass
class DeprecateNodeSample:
    """Sample for deprecate_node task."""
    task_type: str = "deprecate_node"

    # Node to deprecate
    node_id: str = ""
    node_type: str = ""
    node_content: str = ""

    # Reason for deprecation
    deprecation_reason: str = ""  # "superseded", "refuted", "duplicate", "low_quality"

    # Replacement or successor (if any)
    replacement_id: Optional[str] = None
    replacement_content: Optional[str] = None

    # Evidence for deprecation
    refuting_evidence: List[Dict[str, str]] = field(default_factory=list)

    # Dependent nodes that will be affected
    dependent_nodes: List[Dict[str, str]] = field(default_factory=list)

    # Target
    target: str = ""

    # Metadata
    source_doc_id: str = ""
    extraction_timestamp: str = ""


@dataclass
class SplitNodeSample:
    """Sample for split_node task (Phase 7.4 - Structural Operations)."""
    task_type: str = "split_node"

    # Node to split
    source_node_id: str = ""
    source_node_type: str = ""
    source_node_content: str = ""
    source_node_properties: Dict[str, Any] = field(default_factory=dict)

    # Reason for split
    split_reason: str = ""  # "compound_claim", "multiple_topics", "internal_contradiction"

    # Context - what suggests this should be split
    split_indicators: List[str] = field(default_factory=list)  # e.g., conjunctions, topic markers

    # Existing edges that need reassignment
    existing_edges: List[Dict[str, Any]] = field(default_factory=list)

    # Suggested splits (populated by Claude target generation)
    suggested_splits: List[Dict[str, Any]] = field(default_factory=list)

    # Target
    target: str = ""

    # Metadata
    source_doc_id: str = ""
    extraction_timestamp: str = ""


@dataclass
class MergeNodesSample:
    """Sample for merge_nodes task (Phase 7.4 - Structural Operations)."""
    task_type: str = "merge_nodes"

    # Nodes to merge
    node_ids: List[str] = field(default_factory=list)
    node_contents: List[str] = field(default_factory=list)
    node_types: List[str] = field(default_factory=list)
    node_properties: List[Dict[str, Any]] = field(default_factory=list)

    # Reason for merge
    merge_reason: str = ""  # "near_duplicate", "same_concept", "related_claims"

    # Similarity context
    similarity_score: float = 0.0

    # Edges from both nodes
    combined_edges: List[Dict[str, Any]] = field(default_factory=list)

    # Expected merged properties
    merged_properties: Dict[str, Any] = field(default_factory=dict)

    # Target
    target: str = ""

    # Metadata
    source_doc_id: str = ""
    extraction_timestamp: str = ""


@dataclass
class RetypeNodeSample:
    """Sample for retype_node task (Phase 7.4 - Structural Operations)."""
    task_type: str = "retype_node"

    # Node to retype
    node_id: str = ""
    current_type: str = ""
    node_content: str = ""
    node_properties: Dict[str, Any] = field(default_factory=dict)

    # Proposed new type
    new_type: str = ""

    # Reason for retype
    retype_reason: str = ""  # "misclassified", "type_evolution", "schema_alignment"

    # Context - what suggests this should be retyped
    type_indicators: List[str] = field(default_factory=list)

    # Type-specific property mapping requirements
    property_mapping: Dict[str, str] = field(default_factory=dict)

    # Existing edges (some may become invalid after retype)
    existing_edges: List[Dict[str, Any]] = field(default_factory=list)

    # Target
    target: str = ""

    # Metadata
    source_doc_id: str = ""
    extraction_timestamp: str = ""


# ==============================================================================
# Cypher Queries
# ==============================================================================

# Query for existing edges to use as positive examples for propose_edge
EXISTING_EDGES_QUERY = """
MATCH (s)-[r]->(t)
WHERE s.id IS NOT NULL AND t.id IS NOT NULL
  AND labels(s)[0] IN ['Claim', 'Evidence', 'Hypothesis', 'Theory', 'Method', 'Mechanism', 'Anomaly']
  AND labels(t)[0] IN ['Claim', 'Evidence', 'Hypothesis', 'Theory', 'Method', 'Mechanism', 'Anomaly']
  AND type(r) IN ['SUPPORTS', 'REFUTES', 'ADDRESSES', 'TESTS', 'PRODUCES', 'USES_METHOD',
                  'HAS_PREMISE', 'HAS_CONCLUSION', 'JUSTIFIES', 'ANOMALOUS_TO', 'CONTRADICTS']
  AND coalesce(s.agent_type, '') <> 'ai_system'
  AND coalesce(t.agent_type, '') <> 'ai_system'
WITH s, r, t, rand() as random
ORDER BY random
LIMIT $limit
OPTIONAL MATCH (s)-[sr]->(other1)
WHERE other1 <> t
OPTIONAL MATCH (t)<-[tr]-(other2)
WHERE other2 <> s
WITH s, r, t,
     collect(DISTINCT {type: type(sr), target_type: labels(other1)[0], target_id: other1.id})[0..5] as source_rels,
     collect(DISTINCT {type: type(tr), source_type: labels(other2)[0], source_id: other2.id})[0..5] as target_rels
RETURN
    s.id AS source_id,
    labels(s)[0] AS source_type,
    COALESCE(s.content, s.description, s.statement, s.name, '') AS source_content,
    t.id AS target_id,
    labels(t)[0] AS target_type,
    COALESCE(t.content, t.description, t.statement, t.name, '') AS target_content,
    type(r) AS relationship_type,
    source_rels,
    target_rels,
    COALESCE(s.source_doc_id, t.source_doc_id, 'unknown') AS source_doc_id
"""

# Query for claims needing evidence (for propose_edge)
CLAIMS_NEEDING_EVIDENCE_QUERY = """
MATCH (c:Claim)
WHERE c.content IS NOT NULL
  AND size(c.content) > 30
  AND NOT (c)<-[:SUPPORTS]-(:Evidence)
  AND coalesce(c.agent_type, '') <> 'ai_system'
WITH c, rand() as random
ORDER BY random
LIMIT $limit
// Avoid a cross product between selected claims and all Evidence nodes.
// We provide (a) up to 10 doc-matched Evidence nodes when possible, else (b) a small
// global Evidence pool as fallback for prompting.
CALL () {
    MATCH (e:Evidence)
    WHERE e.description IS NOT NULL
      AND coalesce(e.agent_type, '') <> 'ai_system'
    WITH e LIMIT 10
    RETURN collect({id: e.id, description: e.description, type: e.evidence_type}) as global_evidence
}
CALL (c) {
    MATCH (e:Evidence)
    WHERE e.description IS NOT NULL
      AND coalesce(e.agent_type, '') <> 'ai_system'
      AND e.source_doc_id = c.source_doc_id
    WITH e LIMIT 10
    RETURN collect({id: e.id, description: e.description, type: e.evidence_type}) as doc_evidence
}
WITH c, global_evidence, doc_evidence
WITH c,
     CASE WHEN size(doc_evidence) > 0 THEN doc_evidence ELSE global_evidence END AS potential_evidence
RETURN
    c.id AS claim_id,
    c.content AS claim_content,
    c.claim_type AS claim_type,
    COALESCE(c.certainty_degree, 0.5) AS certainty,
    potential_evidence,
    COALESCE(c.source_doc_id, 'unknown') AS source_doc_id
"""

# Query for hypotheses needing tests (for propose_edge)
HYPOTHESES_NEEDING_TESTS_QUERY = """
// Pre-sample small global pools so we don't cross-product each Hypothesis with
// all Experiments/Methods.
CALL () {
    MATCH (exp:Experiment)
    WHERE exp.description IS NOT NULL
      AND coalesce(exp.agent_type, '') <> 'ai_system'
    WITH exp LIMIT 5
    RETURN collect({id: exp.id, description: exp.description, design: exp.design_type}) as potential_experiments
}
CALL () {
    MATCH (m:Method)
    WHERE m.name IS NOT NULL
      AND coalesce(m.agent_type, '') <> 'ai_system'
    WITH m LIMIT 5
    RETURN collect({id: m.id, name: m.name, type: m.method_type}) as available_methods
}
MATCH (h:Hypothesis)
WHERE h.statement IS NOT NULL
  AND size(h.statement) > 30
  AND NOT (h)<-[:TESTS]-(:Experiment)
  AND h.status IN ['proposed', 'under_test']
  AND coalesce(h.agent_type, '') <> 'ai_system'
WITH h, potential_experiments, available_methods, rand() as random
ORDER BY random
LIMIT $limit
RETURN
    h.id AS hypothesis_id,
    h.statement AS hypothesis_statement,
    h.hypothesis_type AS hypothesis_type,
    h.status AS status,
    potential_experiments,
    available_methods,
    COALESCE(h.source_doc_id, 'unknown') AS source_doc_id
"""

# Query for orphan nodes (for add_node context - understanding graph gaps)
ORPHAN_NODES_QUERY = """
MATCH (n)
WHERE n.id IS NOT NULL
  AND labels(n)[0] IN ['Claim', 'Evidence', 'Hypothesis']
  AND NOT (n)-[]-()
  AND coalesce(n.agent_type, '') <> 'ai_system'
WITH n, rand() as random
ORDER BY random
LIMIT $limit
RETURN
    n.id AS node_id,
    labels(n)[0] AS node_type,
    COALESCE(n.content, n.description, n.statement, '') AS content,
    properties(n) AS properties,
    COALESCE(n.source_doc_id, 'unknown') AS source_doc_id
"""

# Query for claims with evidence/uncertainty mismatch (for update_node)
CLAIMS_WITH_EVIDENCE_MISMATCH_QUERY = """
MATCH (c:Claim)<-[:SUPPORTS]-(e:Evidence)
WHERE c.content IS NOT NULL
  AND size(c.content) > 30
  AND COALESCE(c.certainty_degree, 0.5) <= 0.90
  AND coalesce(c.agent_type, '') <> 'ai_system'
  AND coalesce(e.agent_type, '') <> 'ai_system'
  AND e.description IS NOT NULL
WITH c, collect(DISTINCT {id: e.id, description: e.description, type: e.evidence_type}) as supporting_evidence
WHERE size(supporting_evidence) >= 2
WITH c, supporting_evidence, rand() as random
ORDER BY random
LIMIT $limit
OPTIONAL MATCH (c)<-[:REFUTES]-(re:Evidence)
WHERE re.description IS NOT NULL
  AND coalesce(re.agent_type, '') <> 'ai_system'
WITH c, supporting_evidence, collect(DISTINCT {id: re.id, description: re.description, type: re.evidence_type}) as refuting_evidence
RETURN
    c.id AS claim_id,
    c.content AS claim_content,
    c.certainty_degree AS current_certainty,
    properties(c) AS properties,
    supporting_evidence,
    refuting_evidence,
    COALESCE(c.source_doc_id, 'unknown') AS source_doc_id
"""

# Query for contradicted claims (for update_node or deprecate_node)
CONTRADICTED_CLAIMS_QUERY = """
MATCH (c1:Claim)-[:CONTRADICTS]-(c2:Claim)
WHERE c1.content IS NOT NULL AND c2.content IS NOT NULL
  AND c1.id IS NOT NULL AND c2.id IS NOT NULL
  AND c1.id < c2.id  // de-duplicate undirected matches
  AND coalesce(c1.agent_type, '') <> 'ai_system'
  AND coalesce(c2.agent_type, '') <> 'ai_system'
WITH c1, c2, rand() as random
ORDER BY random
LIMIT $limit
OPTIONAL MATCH (c1)<-[:SUPPORTS]-(e1:Evidence)
OPTIONAL MATCH (c2)<-[:SUPPORTS]-(e2:Evidence)
WITH c1, c2,
     collect(DISTINCT {id: e1.id, description: e1.description}) as evidence_for_c1,
     collect(DISTINCT {id: e2.id, description: e2.description}) as evidence_for_c2
RETURN
    c1.id AS claim1_id,
    c1.content AS claim1_content,
    COALESCE(c1.certainty_degree, 0.5) AS claim1_certainty,
    c2.id AS claim2_id,
    c2.content AS claim2_content,
    COALESCE(c2.certainty_degree, 0.5) AS claim2_certainty,
    evidence_for_c1,
    evidence_for_c2,
    COALESCE(c1.source_doc_id, c2.source_doc_id, 'unknown') AS source_doc_id
"""

# Query for duplicate or near-duplicate nodes (for deprecate_node)
SIMILAR_NODES_QUERY = """
MATCH (n1:Claim)
WHERE n1.content IS NOT NULL
  AND size(n1.content) > 50
  AND coalesce(n1.agent_type, '') <> 'ai_system'
WITH n1, rand() as random
ORDER BY random
LIMIT $limit
MATCH (n2:Claim)
WHERE n2.id <> n1.id
  AND n2.content IS NOT NULL
  AND coalesce(n2.agent_type, '') <> 'ai_system'
  AND (
    n2.content CONTAINS substring(n1.content, 0, 50)
    OR n1.content CONTAINS substring(n2.content, 0, 50)
  )
WITH n1, n2
LIMIT $limit
RETURN
    n1.id AS node1_id,
    n1.content AS node1_content,
    n2.id AS node2_id,
    n2.content AS node2_content,
    COALESCE(n1.source_doc_id, 'unknown') AS source_doc_id
"""

# ==============================================================================
# Vector Similarity Enhanced Queries
# ==============================================================================

# Query for vector-similar duplicates with validation criteria
# Uses embedding similarity + same claim_type + similar length + same source
VECTOR_DUPLICATE_QUERY = """
MATCH (c1:Claim)
WHERE c1.embedding IS NOT NULL
  AND c1.content IS NOT NULL
  AND size(c1.content) > 50
  AND coalesce(c1.agent_type, '') <> 'ai_system'
WITH c1, rand() as random
ORDER BY random
LIMIT $sample_limit
CALL db.index.vector.queryNodes('claim_embedding', $top_k, c1.embedding)
YIELD node AS c2, score
WHERE c2.id <> c1.id
  AND score >= $min_similarity
  AND c2.content IS NOT NULL
  AND coalesce(c2.agent_type, '') <> 'ai_system'
  // Additional validation: same claim_type OR same source document
  AND (
    c1.claim_type = c2.claim_type
    OR c1.source_doc_id = c2.source_doc_id
  )
  // Additional validation: similar content length (within 2x)
  AND size(c2.content) >= size(c1.content) * 0.5
  AND size(c2.content) <= size(c1.content) * 2.0
WITH c1, c2, score,
     c1.id < c2.id AS ordered  // Ensure consistent ordering for dedup
WHERE ordered = true
RETURN
    c1.id AS node1_id,
    c1.content AS node1_content,
    c1.claim_type AS node1_claim_type,
    c1.certainty_degree AS node1_certainty,
    c1.source_doc_id AS node1_source,
    c2.id AS node2_id,
    c2.content AS node2_content,
    c2.claim_type AS node2_claim_type,
    c2.certainty_degree AS node2_certainty,
    c2.source_doc_id AS node2_source,
    score AS similarity_score
ORDER BY score DESC
LIMIT $limit
"""

# Query for semantic contradictions: high embedding similarity but divergent certainty/status
SEMANTIC_CONTRADICTION_QUERY = """
MATCH (c1:Claim)
WHERE c1.embedding IS NOT NULL
  AND c1.content IS NOT NULL
  AND size(c1.content) > 30
  AND c1.certainty_degree IS NOT NULL
  AND coalesce(c1.agent_type, '') <> 'ai_system'
WITH c1, rand() as random
ORDER BY random
LIMIT $sample_limit
CALL db.index.vector.queryNodes('claim_embedding', $top_k, c1.embedding)
YIELD node AS c2, score
WHERE c2.id <> c1.id
  AND score >= $min_similarity
  AND score <= $max_similarity  // Not too similar (those are duplicates)
  AND c2.content IS NOT NULL
  AND c2.certainty_degree IS NOT NULL
  AND coalesce(c2.agent_type, '') <> 'ai_system'
  // Key validation: divergent certainty (one high, one low)
  AND abs(c1.certainty_degree - c2.certainty_degree) >= $certainty_gap
  // Additional: different truth_status if available
  AND (
    c1.truth_status IS NULL
    OR c2.truth_status IS NULL
    OR c1.truth_status <> c2.truth_status
  )
WITH c1, c2, score,
     c1.id < c2.id AS ordered
WHERE ordered = true
// Verify no existing CONTRADICTS relationship
OPTIONAL MATCH (c1)-[r:CONTRADICTS]-(c2)
WITH c1, c2, score, r
WHERE r IS NULL
RETURN
    c1.id AS claim1_id,
    c1.content AS claim1_content,
    c1.certainty_degree AS claim1_certainty,
    c1.truth_status AS claim1_status,
    c1.claim_type AS claim1_type,
    c2.id AS claim2_id,
    c2.content AS claim2_content,
    c2.certainty_degree AS claim2_certainty,
    c2.truth_status AS claim2_status,
    c2.claim_type AS claim2_type,
    score AS similarity_score
ORDER BY abs(c1.certainty_degree - c2.certainty_degree) DESC, score DESC
LIMIT $limit
"""

# Query for OpenQuestions needing Hypotheses
# Note: OpenQuestion uses 'text' property not 'question'
OPENQUESTION_HYPOTHESIS_GAP_QUERY = """
MATCH (oq:OpenQuestion)
WHERE oq.text IS NOT NULL
  AND size(oq.text) > 20
  AND oq.embedding IS NOT NULL
  AND coalesce(oq.agent_type, '') <> 'ai_system'
  AND NOT (oq)<-[:ADDRESSES]-(:Hypothesis)
WITH oq, rand() as random
ORDER BY random
LIMIT $limit
// Find similar hypotheses for context (but OQ doesn't have one)
CALL db.index.vector.queryNodes('hypothesis_embedding', 3, oq.embedding)
YIELD node AS similar_hyp, score AS hyp_score
WHERE hyp_score >= 0.60
WITH oq, collect({id: similar_hyp.id, statement: similar_hyp.statement, score: hyp_score})[0..3] as similar_hypotheses
// Find related claims
OPTIONAL MATCH (oq)-[:GENERATES|ADDRESSES]-(c:Claim)
WITH oq, similar_hypotheses, collect(DISTINCT {id: c.id, content: c.content})[0..5] as related_claims
RETURN
    oq.id AS openquestion_id,
    oq.text AS question_content,
    oq.gap_type AS question_type,
    COALESCE(oq.domain, '') AS domain,
    oq.source_doc_id AS source_doc_id,
    similar_hypotheses,
    related_claims
"""

# Query for Evidence clusters needing Claim synthesis
EVIDENCE_CLUSTER_QUERY = """
MATCH (e1:Evidence)
WHERE e1.embedding IS NOT NULL
  AND e1.description IS NOT NULL
  AND size(e1.description) > 30
  AND coalesce(e1.agent_type, '') <> 'ai_system'
  AND NOT (e1)-[:SUPPORTS]->(:Claim)
WITH e1, rand() as random
ORDER BY random
LIMIT $sample_limit
// Find similar evidence also without claim links
CALL db.index.vector.queryNodes('evidence_embedding', 5, e1.embedding)
YIELD node AS e2, score
WHERE e2.id <> e1.id
  AND score >= $min_similarity
  AND e2.description IS NOT NULL
  AND coalesce(e2.agent_type, '') <> 'ai_system'
  AND NOT (e2)-[:SUPPORTS]->(:Claim)
WITH e1, collect({id: e2.id, description: e2.description, score: score})[0..4] as cluster_evidence
WHERE size(cluster_evidence) >= 2  // Need at least 2 similar evidence pieces
RETURN
    e1.id AS evidence_id,
    e1.description AS evidence_description,
    e1.evidence_type AS evidence_type,
    e1.source_doc_id AS source_doc_id,
    e1.source_location AS source_location,
    cluster_evidence
LIMIT $limit
"""

# Query for claims needing confidence refinement (similar to high-confidence claims)
CONFIDENCE_REFINEMENT_QUERY = """
MATCH (c_low:Claim)
WHERE c_low.embedding IS NOT NULL
  AND c_low.content IS NOT NULL
  AND c_low.certainty_degree IS NOT NULL
  AND c_low.certainty_degree <= $low_certainty_threshold
  AND coalesce(c_low.agent_type, '') <> 'ai_system'
WITH c_low, rand() as random
ORDER BY random
LIMIT $sample_limit
// Find similar claims with higher certainty
CALL db.index.vector.queryNodes('claim_embedding', $top_k, c_low.embedding)
YIELD node AS c_high, score
WHERE c_high.id <> c_low.id
  AND score >= $min_similarity
  AND c_high.certainty_degree IS NOT NULL
  AND c_high.certainty_degree >= $high_certainty_threshold
  AND coalesce(c_high.agent_type, '') <> 'ai_system'
  // Same domain/type for validity
  AND (c_low.claim_type IS NULL OR c_high.claim_type IS NULL OR c_low.claim_type = c_high.claim_type)
WITH c_low, c_high, score
// Get supporting evidence for high-confidence claim
OPTIONAL MATCH (c_high)<-[:SUPPORTS]-(ev:Evidence)
WITH c_low, c_high, score, collect(DISTINCT {id: ev.id, description: ev.description})[0..3] as high_conf_evidence
WHERE size(high_conf_evidence) > 0  // High-conf claim must have evidence
RETURN
    c_low.id AS claim_id,
    c_low.content AS claim_content,
    c_low.certainty_degree AS current_certainty,
    c_low.claim_type AS claim_type,
    c_low.source_doc_id AS source_doc_id,
    c_high.id AS similar_high_conf_id,
    c_high.content AS similar_high_conf_content,
    c_high.certainty_degree AS similar_certainty,
    score AS similarity_score,
    high_conf_evidence
ORDER BY score DESC
LIMIT $limit
"""

# Query for anomalies and affected claims (for add_node - mechanism proposals)
ANOMALIES_WITH_CLAIMS_QUERY = """
MATCH (a:Anomaly)-[r]->(c:Claim)
WHERE a.description IS NOT NULL
  AND c.content IS NOT NULL
  AND coalesce(a.agent_type, '') <> 'ai_system'
  AND coalesce(c.agent_type, '') <> 'ai_system'
  AND type(r) IN ['ANOMALOUS_TO', 'CHALLENGES']
WITH a, collect(DISTINCT {id: c.id, content: c.content}) as affected_claims, rand() as random
WHERE size(affected_claims) > 0
ORDER BY random
LIMIT $limit
RETURN
    a.id AS anomaly_id,
    a.description AS anomaly_description,
    a.anomaly_type AS anomaly_type,
    a.severity AS severity,
    affected_claims,
    COALESCE(a.source_doc_id, 'unknown') AS source_doc_id,
    COALESCE(a.source_location, 'unknown') AS source_location
"""


# ==============================================================================
# Structural Operations Queries (Phase 7.4)
# ==============================================================================

# Query for compound claims that should be split
# Identifies claims with multiple distinct topics via sentence structure patterns
COMPOUND_CLAIMS_QUERY = """
MATCH (c:Claim)
WHERE c.content IS NOT NULL
  AND size(c.content) > 100
  AND c.embedding IS NOT NULL
  AND coalesce(c.agent_type, '') <> 'ai_system'
  // Look for compound indicators: "and", "but", "however", multiple sentences
  AND (
    c.content CONTAINS ' and '
    OR c.content CONTAINS '. '
    OR c.content CONTAINS '; '
    OR c.content CONTAINS ', however,'
    OR c.content CONTAINS ', but '
  )
WITH c, rand() as random
ORDER BY random
LIMIT $sample_limit
// Get edges to understand what needs reassignment
OPTIONAL MATCH (c)-[r_out]->(target)
WITH c, collect(DISTINCT {type: type(r_out), target_id: target.id, target_type: labels(target)[0]})[0..10] as outgoing_edges
OPTIONAL MATCH (source)-[r_in]->(c)
WITH c, outgoing_edges, collect(DISTINCT {type: type(r_in), source_id: source.id, source_type: labels(source)[0]})[0..10] as incoming_edges
RETURN
    c.id AS node_id,
    labels(c)[0] AS node_type,
    c.content AS content,
    c.claim_type AS claim_type,
    c.certainty_degree AS certainty,
    c.source_doc_id AS source_doc_id,
    properties(c) AS properties,
    outgoing_edges,
    incoming_edges
LIMIT $limit
"""

# Query for highly similar node pairs that should be merged
# Uses vector similarity to find near-duplicate nodes of the same type
MERGE_CANDIDATES_QUERY = """
MATCH (n1:Claim)
WHERE n1.embedding IS NOT NULL
  AND n1.content IS NOT NULL
  AND size(n1.content) > 30
  AND coalesce(n1.agent_type, '') <> 'ai_system'
WITH n1, rand() as random
ORDER BY random
LIMIT $sample_limit
CALL db.index.vector.queryNodes('claim_embedding', $top_k, n1.embedding)
YIELD node AS n2, score
WHERE n2.id <> n1.id
  AND score >= $min_similarity
  AND n2.content IS NOT NULL
  AND coalesce(n2.agent_type, '') <> 'ai_system'
  // Must be same type for merge
  AND labels(n2)[0] = labels(n1)[0]
  // Exclude if already marked as duplicate via CONTRADICTS or other special relationships
  AND NOT (n1)-[:CONTRADICTS]-(n2)
WITH n1, n2, score,
     n1.id < n2.id AS ordered
WHERE ordered = true
// Get edges from both nodes
OPTIONAL MATCH (n1)-[r1_out]->(t1)
WITH n1, n2, score, collect(DISTINCT {type: type(r1_out), target_id: t1.id})[0..5] as n1_out
OPTIONAL MATCH (s1)-[r1_in]->(n1)
WITH n1, n2, score, n1_out, collect(DISTINCT {type: type(r1_in), source_id: s1.id})[0..5] as n1_in
OPTIONAL MATCH (n2)-[r2_out]->(t2)
WITH n1, n2, score, n1_out, n1_in, collect(DISTINCT {type: type(r2_out), target_id: t2.id})[0..5] as n2_out
OPTIONAL MATCH (s2)-[r2_in]->(n2)
WITH n1, n2, score, n1_out, n1_in, n2_out, collect(DISTINCT {type: type(r2_in), source_id: s2.id})[0..5] as n2_in
RETURN
    n1.id AS node1_id,
    n1.content AS node1_content,
    n1.claim_type AS node1_claim_type,
    n1.certainty_degree AS node1_certainty,
    properties(n1) AS node1_properties,
    n2.id AS node2_id,
    n2.content AS node2_content,
    n2.claim_type AS node2_claim_type,
    n2.certainty_degree AS node2_certainty,
    properties(n2) AS node2_properties,
    score AS similarity_score,
    labels(n1)[0] AS node_type,
    n1_out + n2_out AS combined_outgoing,
    n1_in + n2_in AS combined_incoming,
    COALESCE(n1.source_doc_id, n2.source_doc_id, 'unknown') AS source_doc_id
ORDER BY score DESC
LIMIT $limit
"""

# Query for misclassified nodes that should be retyped
# Finds nodes whose content patterns suggest a different type
RETYPE_CANDIDATES_QUERY = """
MATCH (n)
WHERE n.content IS NOT NULL
  AND size(n.content) > 30
  AND n.embedding IS NOT NULL
  AND coalesce(n.agent_type, '') <> 'ai_system'
  AND labels(n)[0] IN ['Claim', 'Evidence', 'Hypothesis', 'Theory', 'Method', 'Mechanism']
WITH n, labels(n)[0] AS current_type, rand() as random
ORDER BY random
LIMIT $sample_limit
// Check content patterns that suggest different types
WITH n, current_type,
     CASE
       // Evidence patterns in a Claim
       WHEN current_type = 'Claim'
         AND (n.content CONTAINS 'study found' OR n.content CONTAINS 'data shows'
              OR n.content CONTAINS 'research demonstrates' OR n.content CONTAINS 'experiment')
       THEN 'Evidence'
       // Hypothesis patterns in a Claim
       WHEN current_type = 'Claim'
         AND (n.content CONTAINS 'if ' OR n.content CONTAINS 'predict'
              OR n.content CONTAINS 'hypothesis' OR n.content CONTAINS 'propose that')
       THEN 'Hypothesis'
       // Method patterns in a Claim or Evidence
       WHEN current_type IN ['Claim', 'Evidence']
         AND (n.content CONTAINS 'method' OR n.content CONTAINS 'procedure'
              OR n.content CONTAINS 'technique' OR n.content CONTAINS 'approach used')
       THEN 'Method'
       // Theory patterns in a Claim
       WHEN current_type = 'Claim'
         AND (n.content CONTAINS 'theory' OR n.content CONTAINS 'framework'
              OR n.content CONTAINS 'paradigm' OR n.content CONTAINS 'model explains')
       THEN 'Theory'
       // Mechanism patterns in a Claim
       WHEN current_type = 'Claim'
         AND (n.content CONTAINS 'mechanism' OR n.content CONTAINS 'pathway'
              OR n.content CONTAINS 'process by which' OR n.content CONTAINS 'causes')
       THEN 'Mechanism'
       ELSE NULL
     END AS suggested_type
WHERE suggested_type IS NOT NULL
  AND suggested_type <> current_type
// Get existing edges
OPTIONAL MATCH (n)-[r_out]->(target)
WITH n, current_type, suggested_type, collect(DISTINCT {type: type(r_out), target_id: target.id, target_type: labels(target)[0]})[0..10] as outgoing_edges
OPTIONAL MATCH (source)-[r_in]->(n)
WITH n, current_type, suggested_type, outgoing_edges, collect(DISTINCT {type: type(r_in), source_id: source.id, source_type: labels(source)[0]})[0..10] as incoming_edges
RETURN
    n.id AS node_id,
    current_type,
    suggested_type,
    n.content AS content,
    properties(n) AS properties,
    outgoing_edges,
    incoming_edges,
    COALESCE(n.source_doc_id, 'unknown') AS source_doc_id
LIMIT $limit
"""

# Query for low extraction_confidence nodes needing updates
LOW_CONFIDENCE_NODES_QUERY = """
MATCH (n)
WHERE n.content IS NOT NULL
  AND size(n.content) > 30
  AND coalesce(n.agent_type, '') <> 'ai_system'
  AND labels(n)[0] IN ['Claim', 'Evidence', 'Hypothesis']
  AND (
    n.extraction_confidence IS NOT NULL AND n.extraction_confidence < $confidence_threshold
    OR n.certainty_degree IS NOT NULL AND n.certainty_degree < $confidence_threshold
  )
WITH n, rand() as random
ORDER BY random
LIMIT $limit
// Get supporting/refuting evidence
OPTIONAL MATCH (n)<-[:SUPPORTS]-(e:Evidence)
WITH n, collect(DISTINCT {id: e.id, description: e.description})[0..5] as supporting
OPTIONAL MATCH (n)<-[:REFUTES]-(re:Evidence)
WITH n, supporting, collect(DISTINCT {id: re.id, description: re.description})[0..3] as refuting
RETURN
    n.id AS node_id,
    labels(n)[0] AS node_type,
    n.content AS content,
    properties(n) AS properties,
    COALESCE(n.extraction_confidence, n.certainty_degree, 0.3) AS current_confidence,
    supporting,
    refuting,
    COALESCE(n.source_doc_id, 'unknown') AS source_doc_id
"""

# Query for P4 shadow hypotheses that can be converted to nodes
# Looks for patterns in existing hypotheses to generate similar ones
P4_HYPOTHESIS_PATTERNS_QUERY = """
MATCH (h:Hypothesis)
WHERE h.statement IS NOT NULL
  AND size(h.statement) > 30
  AND h.status = 'proposed'
  AND h.embedding IS NOT NULL
  AND coalesce(h.agent_type, '') <> 'ai_system'
WITH h, rand() as random
ORDER BY random
LIMIT $sample_limit
// Find related claims that could spawn new hypotheses
OPTIONAL MATCH (h)-[:ADDRESSES|TESTS]-(c:Claim)
WHERE c.content IS NOT NULL
WITH h, collect(DISTINCT {id: c.id, content: c.content})[0..3] as related_claims
// Find open questions addressed by this hypothesis pattern
OPTIONAL MATCH (h)-[:ADDRESSES]-(oq:OpenQuestion)
WITH h, related_claims, collect(DISTINCT {id: oq.id, text: oq.text})[0..2] as open_questions
RETURN
    h.id AS hypothesis_id,
    h.statement AS hypothesis_statement,
    h.hypothesis_type AS hypothesis_type,
    h.testability_score AS testability,
    related_claims,
    open_questions,
    COALESCE(h.source_doc_id, 'unknown') AS source_doc_id
LIMIT $limit
"""


# ==============================================================================
# Validation Functions
# ==============================================================================

def validate_propose_edge(sample: Dict[str, Any]) -> bool:
    """Validate propose_edge sample."""
    if not sample.get('source_node_id') or not sample.get('target_node_id'):
        return False
    if not sample.get('source_node_content') or len(sample['source_node_content']) < 10:
        return False
    if not sample.get('target_node_content') or len(sample['target_node_content']) < 10:
        return False
    return True


def validate_add_node(sample: Dict[str, Any]) -> bool:
    """Validate add_node sample."""
    if not sample.get('trigger_context') or len(sample['trigger_context']) < 20:
        return False
    if not sample.get('expected_node_type'):
        return False
    return True


def validate_update_node(sample: Dict[str, Any]) -> bool:
    """Validate update_node sample."""
    if not sample.get('node_id'):
        return False
    if not sample.get('current_content') or len(sample['current_content']) < 10:
        return False
    if not sample.get('update_reason'):
        return False
    return True


def validate_deprecate_node(sample: Dict[str, Any]) -> bool:
    """Validate deprecate_node sample."""
    if not sample.get('node_id'):
        return False
    if not sample.get('node_content') or len(sample['node_content']) < 10:
        return False
    if not sample.get('deprecation_reason'):
        return False
    return True


def validate_split_node(sample: Dict[str, Any]) -> bool:
    """Validate split_node sample."""
    if not sample.get('source_node_id'):
        return False
    if not sample.get('source_node_content') or len(sample['source_node_content']) < 50:
        return False
    if not sample.get('split_reason'):
        return False
    return True


def validate_merge_nodes(sample: Dict[str, Any]) -> bool:
    """Validate merge_nodes sample."""
    node_ids = sample.get('node_ids', [])
    if not node_ids or len(node_ids) < 2:
        return False
    node_contents = sample.get('node_contents', [])
    if not node_contents or len(node_contents) < 2:
        return False
    if not sample.get('merge_reason'):
        return False
    return True


def validate_retype_node(sample: Dict[str, Any]) -> bool:
    """Validate retype_node sample."""
    if not sample.get('node_id'):
        return False
    if not sample.get('node_content') or len(sample['node_content']) < 20:
        return False
    if not sample.get('current_type') or not sample.get('new_type'):
        return False
    if sample.get('current_type') == sample.get('new_type'):
        return False
    return True


VALIDATORS = {
    'propose_edge': validate_propose_edge,
    'add_node': validate_add_node,
    'update_node': validate_update_node,
    'deprecate_node': validate_deprecate_node,
    'split_node': validate_split_node,
    'merge_nodes': validate_merge_nodes,
    'retype_node': validate_retype_node,
}


# ==============================================================================
# Canonical Sample Conversion (Extraction -> Phase 7 Training/Targets)
# ==============================================================================

def _make_sample_id(prefix: str, *parts: str) -> str:
    safe = "_".join([p for p in parts if p])
    safe = safe.replace(" ", "_").replace("/", "_")
    if safe:
        return f"{prefix}_{safe}"[:120]
    return f"{prefix}_{uuid.uuid4().hex[:12]}"


def _format_related_nodes(nodes: List[Dict[str, Any]], max_nodes: int = 6) -> str:
    if not nodes:
        return "None"
    lines: List[str] = []
    for node in nodes[:max_nodes]:
        node_id = node.get('id', '')
        node_type = node.get('type', '')
        content = (
            node.get('content')
            or node.get('description')
            or node.get('statement')
            or node.get('name')
            or ""
        )
        content = content.replace("\n", " ").strip()
        if len(content) > 180:
            content = content[:177] + "..."
        lines.append(f"- {node_type} {node_id}: {content}")
    if len(nodes) > max_nodes:
        lines.append(f"- ... and {len(nodes) - max_nodes} more")
    return "\n".join(lines)


def _format_evidence_list(evidence: List[Dict[str, Any]], max_items: int = 5) -> str:
    if not evidence:
        return "None"
    lines: List[str] = []
    for ev in evidence[:max_items]:
        ev_id = ev.get('id', '')
        text = (ev.get('description') or ev.get('content') or "")
        text = text.replace("\n", " ").strip()
        if len(text) > 180:
            text = text[:177] + "..."
        lines.append(f"- {ev_id}: {text}")
    if len(evidence) > max_items:
        lines.append(f"- ... and {len(evidence) - max_items} more")
    return "\n".join(lines)


def to_graph_edit_sample(sample: Any) -> Dict[str, Any]:
    """
    Convert an extracted task-specific dataclass into a Phase 7 canonical sample dict.
    This aligns extraction -> target regeneration -> env/trainer expectations.
    """
    task = getattr(sample, 'task_type', '')

    if task == 'propose_edge':
        source_id = getattr(sample, 'source_node_id', '')
        target_id = getattr(sample, 'target_node_id', '')
        rel = getattr(sample, 'expected_relationship_type', '') or ""
        sample_id = _make_sample_id("p7_pe", source_id, target_id, rel)
        context = {
            'source_node_id': source_id,
            'target_node_id': target_id,
            'source_type': getattr(sample, 'source_node_type', ''),
            'target_type': getattr(sample, 'target_node_type', ''),
            'source_content': getattr(sample, 'source_node_content', ''),
            'target_content': getattr(sample, 'target_node_content', ''),
            'source_relationships': getattr(sample, 'source_node_relationships', []),
            'target_relationships': getattr(sample, 'target_node_relationships', []),
            'expected_relationship_type': rel,
            'source_doc_id': getattr(sample, 'source_doc_id', ''),
        }
        return {
            'sample_id': sample_id,
            'task_type': 'propose_edge',
            'context': context,
            'target': getattr(sample, 'target', ''),
            'source_node_id': source_id,
            'target_node_id': target_id,
            'relationship_type': rel,
            'source_doc_id': getattr(sample, 'source_doc_id', ''),
            'pressure_point': getattr(sample, 'domain', '') or '',
        }

    if task == 'add_node':
        doc_id = getattr(sample, 'source_doc_id', '')
        loc = getattr(sample, 'source_location', '') or 'unknown'
        expected_type = getattr(sample, 'expected_node_type', '') or ''

        related_nodes = getattr(sample, 'related_nodes', []) or []
        anomaly_id = ""
        for n in related_nodes:
            if (n.get('type') == 'Anomaly' or n.get('node_type') == 'Anomaly') and n.get('id'):
                anomaly_id = n.get('id', '')
                break

        trigger_type = getattr(sample, 'trigger_type', '')
        trigger_context = getattr(sample, 'trigger_context', '')
        source_content = getattr(sample, 'source_content', '') or trigger_context

        fingerprint_src = json.dumps(
            {
                'doc_id': doc_id,
                'source_location': loc,
                'anomaly_id': anomaly_id,
                'trigger_type': trigger_type,
                'trigger_context': trigger_context,
                'related_ids': [n.get('id', '') for n in related_nodes if n.get('id')],
            },
            sort_keys=True,
        )
        fingerprint = hashlib.sha256(fingerprint_src.encode()).hexdigest()[:10]
        sample_id = _make_sample_id("p7_an", anomaly_id or expected_type, fingerprint)

        # Ensure proposed edge types are schema-valid (Phase 4 learnings: EXPLAINS removed).
        proposed_edges: List[Dict[str, Any]] = []
        for edge in (getattr(sample, 'proposed_edges', []) or []):
            rel = edge.get('relationship_type', '')
            if rel == 'EXPLAINS':
                rel = 'JUSTIFIES'
            proposed_edges.append({**edge, 'relationship_type': rel})

        context = {
            'description': f"{trigger_type}: {trigger_context}".strip(": "),
            'related_nodes_text': _format_related_nodes(related_nodes),
            'related_nodes': related_nodes,
            'gaps': trigger_type,
            'domain': getattr(sample, 'domain', ''),
            'node_type': expected_type or 'Claim',
            'source_doc_id': doc_id,
            'source_location': loc,
            'source_excerpt': source_content,
            'proposed_edges': proposed_edges,
            'expected_properties': getattr(sample, 'expected_properties', {}) or {},
        }
        return {
            'sample_id': sample_id,
            'task_type': 'add_node',
            'context': context,
            'target': getattr(sample, 'target', ''),
            'source_doc_id': doc_id,
            'pressure_point': trigger_type or '',
        }

    if task == 'update_node':
        node_id = getattr(sample, 'node_id', '')
        sample_id = _make_sample_id("p7_un", node_id)
        current_props = getattr(sample, 'current_properties', {}) or {}
        context = {
            'node_id': node_id,
            'node_type': getattr(sample, 'node_type', '') or 'Claim',
            'properties': {
                **current_props,
                'content': getattr(sample, 'current_content', ''),
            },
            'new_evidence': _format_evidence_list(getattr(sample, 'new_evidence', []) or []),
            'contradicting_evidence': _format_evidence_list(getattr(sample, 'contradicting_evidence', []) or []),
            'update_reason': getattr(sample, 'update_reason', ''),
            'expected_confidence_change': getattr(sample, 'expected_confidence_change', None),
        }
        return {
            'sample_id': sample_id,
            'task_type': 'update_node',
            'context': context,
            'target': getattr(sample, 'target', ''),
            'node_id': node_id,
            'source_doc_id': getattr(sample, 'source_doc_id', ''),
            'pressure_point': getattr(sample, 'update_reason', '') or '',
        }

    if task == 'deprecate_node':
        node_id = getattr(sample, 'node_id', '')
        replacement_id = getattr(sample, 'replacement_id', '') or ''
        sample_id = _make_sample_id("p7_dn", node_id, replacement_id)
        replacement_content = getattr(sample, 'replacement_content', '') or ''
        context = {
            'node_id': node_id,
            'node_type': getattr(sample, 'node_type', '') or 'Claim',
            'node_content': getattr(sample, 'node_content', ''),
            'deprecation_reason': getattr(sample, 'deprecation_reason', ''),
            'replacement_info': f"{replacement_id}: {replacement_content}".strip(": "),
            'refuting_evidence': _format_evidence_list(getattr(sample, 'refuting_evidence', []) or []),
        }
        return {
            'sample_id': sample_id,
            'task_type': 'deprecate_node',
            'context': context,
            'target': getattr(sample, 'target', ''),
            'node_id': node_id,
            'source_doc_id': getattr(sample, 'source_doc_id', ''),
            'pressure_point': getattr(sample, 'deprecation_reason', '') or '',
        }

    if task == 'split_node':
        node_id = getattr(sample, 'source_node_id', '')
        sample_id = _make_sample_id("p7_sn", node_id)
        existing_edges = getattr(sample, 'existing_edges', []) or []

        def _format_edges(edges: List[Dict[str, Any]]) -> str:
            if not edges:
                return "None"
            lines = []
            for e in edges[:8]:
                edge_type = e.get('type', '')
                target = e.get('target_id') or e.get('source_id', '')
                lines.append(f"- {edge_type} -> {target}")
            if len(edges) > 8:
                lines.append(f"- ... and {len(edges) - 8} more")
            return "\n".join(lines)

        context = {
            'source_node_id': node_id,
            'source_node_type': getattr(sample, 'source_node_type', '') or 'Claim',
            'source_node_content': getattr(sample, 'source_node_content', ''),
            'source_node_properties': getattr(sample, 'source_node_properties', {}) or {},
            'split_reason': getattr(sample, 'split_reason', ''),
            'split_indicators': getattr(sample, 'split_indicators', []),
            'existing_edges_text': _format_edges(existing_edges),
            'existing_edges': existing_edges,
        }
        return {
            'sample_id': sample_id,
            'task_type': 'split_node',
            'context': context,
            'target': getattr(sample, 'target', ''),
            'node_id': node_id,
            'source_doc_id': getattr(sample, 'source_doc_id', ''),
            'pressure_point': getattr(sample, 'split_reason', '') or '',
        }

    if task == 'merge_nodes':
        node_ids = getattr(sample, 'node_ids', [])
        sample_id = _make_sample_id("p7_mn", *node_ids[:3])
        node_contents = getattr(sample, 'node_contents', [])

        def _format_nodes_to_merge(ids: List[str], contents: List[str]) -> str:
            lines = []
            for i, (nid, content) in enumerate(zip(ids, contents)):
                truncated = (content or '')[:180]
                if len(content or '') > 180:
                    truncated += "..."
                lines.append(f"{i+1}. {nid}: {truncated}")
            return "\n".join(lines)

        context = {
            'node_ids': node_ids,
            'node_types': getattr(sample, 'node_types', []),
            'nodes_to_merge': _format_nodes_to_merge(node_ids, node_contents),
            'node_contents': node_contents,
            'node_properties': getattr(sample, 'node_properties', []),
            'merge_reason': getattr(sample, 'merge_reason', ''),
            'similarity_score': getattr(sample, 'similarity_score', 0.0),
            'combined_edges': getattr(sample, 'combined_edges', []),
        }
        return {
            'sample_id': sample_id,
            'task_type': 'merge_nodes',
            'context': context,
            'target': getattr(sample, 'target', ''),
            'node_ids': node_ids,
            'source_doc_id': getattr(sample, 'source_doc_id', ''),
            'pressure_point': getattr(sample, 'merge_reason', '') or '',
        }

    if task == 'retype_node':
        node_id = getattr(sample, 'node_id', '')
        current_type = getattr(sample, 'current_type', '')
        new_type = getattr(sample, 'new_type', '')
        sample_id = _make_sample_id("p7_rt", node_id, current_type, new_type)

        context = {
            'node_id': node_id,
            'current_type': current_type,
            'new_type': new_type,
            'node_content': getattr(sample, 'node_content', ''),
            'node_properties': getattr(sample, 'node_properties', {}) or {},
            'retype_reason': getattr(sample, 'retype_reason', ''),
            'type_indicators': getattr(sample, 'type_indicators', []),
            'property_mapping': getattr(sample, 'property_mapping', {}),
            'existing_edges': getattr(sample, 'existing_edges', []),
        }
        return {
            'sample_id': sample_id,
            'task_type': 'retype_node',
            'context': context,
            'target': getattr(sample, 'target', ''),
            'node_id': node_id,
            'source_doc_id': getattr(sample, 'source_doc_id', ''),
            'pressure_point': getattr(sample, 'retype_reason', '') or '',
        }

    raise ValueError(f"Unknown task_type for conversion: {task}")


# ==============================================================================
# Extraction Class
# ==============================================================================

class GraphEditingDataExtractor:
    """Extracts graph editing task samples from Neo4j."""

    def __init__(self, driver, enable_claude_generation: bool = False):
        self.driver = driver
        self.timestamp = datetime.now().isoformat()

        # Initialize Anthropic client for generating targets
        self.claude_client = None
        if enable_claude_generation and ANTHROPIC_AVAILABLE:
            api_key = os.getenv('ANTHROPIC_API_KEY')
            if api_key:
                self.claude_client = anthropic.Anthropic(api_key=api_key)
                print("Claude generation enabled for targets")
            else:
                print("Warning: ANTHROPIC_API_KEY not set. Claude generation disabled.")

    def _run_query(self, query: str, params: Dict[str, Any]) -> List[Dict]:
        """Execute a Cypher query and return results."""
        with self.driver.session() as session:
            result = session.run(query, params)
            return [dict(record) for record in result]

    # --------------------------------------------------------------------------
    # Extraction Methods
    # --------------------------------------------------------------------------

    def extract_propose_edge_from_existing(
        self,
        limit: int = 1000
    ) -> List[ProposeEdgeSample]:
        """Extract propose_edge samples from existing edges."""
        print(f"Extracting propose_edge samples from existing edges (limit={limit})...")

        records = self._run_query(EXISTING_EDGES_QUERY, {'limit': limit})

        samples = []
        for record in records:
            sample = ProposeEdgeSample(
                source_node_id=record.get('source_id', ''),
                source_node_type=record.get('source_type', ''),
                source_node_content=record.get('source_content', ''),
                target_node_id=record.get('target_id', ''),
                target_node_type=record.get('target_type', ''),
                target_node_content=record.get('target_content', ''),
                source_node_relationships=record.get('source_rels', []) or [],
                target_node_relationships=record.get('target_rels', []) or [],
                expected_relationship_type=record.get('relationship_type', ''),
                target='',  # To be generated
                source_doc_id=record.get('source_doc_id', 'unknown'),
                extraction_timestamp=self.timestamp,
            )

            if validate_propose_edge(asdict(sample)):
                samples.append(sample)

        print(f"  Extracted {len(samples)} valid samples from existing edges")
        return samples

    def extract_propose_edge_from_gaps(
        self,
        limit: int = 500
    ) -> List[ProposeEdgeSample]:
        """Extract propose_edge samples from claims needing evidence."""
        print(f"Extracting propose_edge samples from evidence gaps (limit={limit})...")

        # `limit` is a max sample count; each claim can generate multiple samples.
        # Keep the Neo4j row limit bounded to avoid large transactions.
        claim_limit = min(max(1, limit), 500)
        records = self._run_query(CLAIMS_NEEDING_EVIDENCE_QUERY, {'limit': claim_limit})

        samples = []
        for record in records:
            potential_evidence = record.get('potential_evidence', []) or []

            # Create sample for each potential claim-evidence pair
            for evidence in potential_evidence[:3]:  # Limit pairs per claim
                if not evidence.get('id') or not evidence.get('description'):
                    continue

                sample = ProposeEdgeSample(
                    source_node_id=evidence.get('id', ''),
                    source_node_type='Evidence',
                    source_node_content=evidence.get('description', ''),
                    target_node_id=record.get('claim_id', ''),
                    target_node_type='Claim',
                    target_node_content=record.get('claim_content', ''),
                    expected_relationship_type='SUPPORTS',
                    domain='',
                    target='',
                    source_doc_id=record.get('source_doc_id', 'unknown'),
                    extraction_timestamp=self.timestamp,
                )

                if validate_propose_edge(asdict(sample)):
                    samples.append(sample)
                    if len(samples) >= limit:
                        break
            if len(samples) >= limit:
                break

        print(f"  Extracted {len(samples)} valid samples from evidence gaps")
        return samples

    def extract_propose_edge_from_hypotheses(
        self,
        limit: int = 500
    ) -> List[ProposeEdgeSample]:
        """Extract propose_edge samples from hypotheses needing tests."""
        print(f"Extracting propose_edge samples from hypothesis gaps (limit={limit})...")

        # `limit` is a max sample count; each hypothesis can generate multiple samples.
        # Keep the Neo4j row limit bounded to avoid large transactions.
        hypothesis_limit = min(max(1, limit), 500)
        records = self._run_query(HYPOTHESES_NEEDING_TESTS_QUERY, {'limit': hypothesis_limit})

        samples = []
        for record in records:
            potential_experiments = record.get('potential_experiments', []) or []
            available_methods = record.get('available_methods', []) or []

            # Create samples for experiment-hypothesis pairs
            for exp in potential_experiments[:2]:
                if not exp.get('id') or not exp.get('description'):
                    continue

                sample = ProposeEdgeSample(
                    source_node_id=exp.get('id', ''),
                    source_node_type='Experiment',
                    source_node_content=exp.get('description', ''),
                    target_node_id=record.get('hypothesis_id', ''),
                    target_node_type='Hypothesis',
                    target_node_content=record.get('hypothesis_statement', ''),
                    expected_relationship_type='TESTS',
                    target='',
                    source_doc_id=record.get('source_doc_id', 'unknown'),
                    extraction_timestamp=self.timestamp,
                )

                if validate_propose_edge(asdict(sample)):
                    samples.append(sample)
                    if len(samples) >= limit:
                        break
            if len(samples) >= limit:
                break

            # Create samples for method-hypothesis pairs
            for method in available_methods[:2]:
                if len(samples) >= limit:
                    break
                if not method.get('id') or not method.get('name'):
                    continue

                sample = ProposeEdgeSample(
                    # Align with EDGE_TYPE_CONSTRAINTS: TESTS allows (Method -> Hypothesis).
                    source_node_id=method.get('id', ''),
                    source_node_type='Method',
                    source_node_content=method.get('name', ''),
                    target_node_id=record.get('hypothesis_id', ''),
                    target_node_type='Hypothesis',
                    target_node_content=record.get('hypothesis_statement', ''),
                    expected_relationship_type='TESTS',
                    target='',
                    source_doc_id=record.get('source_doc_id', 'unknown'),
                    extraction_timestamp=self.timestamp,
                )

                if validate_propose_edge(asdict(sample)):
                    samples.append(sample)
                    if len(samples) >= limit:
                        break
            if len(samples) >= limit:
                break

        print(f"  Extracted {len(samples)} valid samples from hypothesis gaps")
        return samples

    def extract_add_node_samples(
        self,
        limit: int = 500
    ) -> List[AddNodeSample]:
        """Extract add_node samples from anomalies needing explanations."""
        print(f"Extracting add_node samples (limit={limit})...")

        records = self._run_query(ANOMALIES_WITH_CLAIMS_QUERY, {'limit': limit})

        samples = []
        for record in records:
            affected_claims = record.get('affected_claims', []) or []

            # Create sample for mechanism proposal
            sample = AddNodeSample(
                trigger_type='gap_fill',
                trigger_context=f"Anomaly: {record.get('anomaly_description', '')}",
                related_nodes=[
                    {'id': record.get('anomaly_id'), 'type': 'Anomaly', 'content': record.get('anomaly_description')},
                    *[{'id': c.get('id'), 'type': 'Claim', 'content': c.get('content')} for c in affected_claims[:5]]
                ],
                expected_node_type='Mechanism',
                expected_properties={
                    'description': '',  # To be filled
                    'level': 'unknown',
                },
                proposed_edges=[
                    {'relationship_type': 'ADDRESSES', 'target_id': record.get('anomaly_id')},
                    *[{'relationship_type': 'JUSTIFIES', 'target_id': c.get('id')} for c in affected_claims[:3]]
                ],
                domain='',
                source_location=record.get('source_location', 'unknown'),
                source_content=f"{record.get('anomaly_description', '')}\n\nRelated claims:\n" + "\n".join(
                    [f"- {(c.get('content') or '')[:180]}" for c in affected_claims[:5]]
                ),
                target='',
                source_doc_id=record.get('source_doc_id', 'unknown'),
                extraction_timestamp=self.timestamp,
            )

            if validate_add_node(asdict(sample)):
                samples.append(sample)

        print(f"  Extracted {len(samples)} valid add_node samples")
        return samples

    def extract_update_node_samples(
        self,
        limit: int = 500
    ) -> List[UpdateNodeSample]:
        """Extract update_node samples from claims with evidence mismatches."""
        print(f"Extracting update_node samples (limit={limit})...")

        records = self._run_query(CLAIMS_WITH_EVIDENCE_MISMATCH_QUERY, {'limit': limit})

        def _json_primitive(value: Any) -> Any:
            if value is None or isinstance(value, (str, int, float, bool)):
                return value
            if isinstance(value, dict):
                return {k: _json_primitive(v) for k, v in value.items()}
            if isinstance(value, (list, tuple)):
                return [_json_primitive(v) for v in value]
            iso_format = getattr(value, 'iso_format', None)
            if callable(iso_format):
                try:
                    return iso_format()
                except Exception:
                    pass
            isoformat = getattr(value, 'isoformat', None)
            if callable(isoformat):
                try:
                    return isoformat()
                except Exception:
                    pass
            return str(value)

        samples = []
        for record in records:
            supporting = record.get('supporting_evidence', []) or []
            refuting = record.get('refuting_evidence', []) or []
            properties = record.get('properties', {}) or {}

            # Determine suggested confidence based on evidence
            current_certainty = record.get('current_certainty', 0.5)
            support_count = len(supporting)
            refute_count = len(refuting)

            if support_count > refute_count * 2:
                suggested_change = min(0.3, 0.1 * (support_count - refute_count))
            elif refute_count > support_count:
                suggested_change = -min(0.2, 0.1 * (refute_count - support_count))
            else:
                suggested_change = 0.0

            sample = UpdateNodeSample(
                node_id=record.get('claim_id', ''),
                node_type='Claim',
                current_content=record.get('claim_content', ''),
                # Drop embedding fields (large + irrelevant for prompting) and coerce
                # remaining values to JSON-serializable primitives.
                current_properties={
                    k: _json_primitive(v)
                    for k, v in properties.items()
                    if k not in {
                        'id',
                        'content',
                        'embedding',
                        'embedding_model',
                        'embedding_dimensions',
                        'embedding_updated_at',
                    }
                },
                update_reason='new_evidence' if support_count > 1 else 'refinement',
                new_evidence=supporting[:5],
                contradicting_evidence=refuting[:3],
                expected_property_updates={'certainty_degree': current_certainty + suggested_change},
                expected_confidence_change=suggested_change,
                target='',
                source_doc_id=record.get('source_doc_id', 'unknown'),
                extraction_timestamp=self.timestamp,
            )

            if validate_update_node(asdict(sample)):
                samples.append(sample)

        print(f"  Extracted {len(samples)} valid update_node samples")
        return samples

    def extract_deprecate_node_samples(
        self,
        limit: int = 200
    ) -> List[DeprecateNodeSample]:
        """Extract deprecate_node samples from contradicted + near-duplicate claims."""
        print(f"Extracting deprecate_node samples (limit={limit})...")

        samples = []

        seen_pairs: Set[tuple] = set()

        # 1) Contradicted claims (superseded)
        records = self._run_query(CONTRADICTED_CLAIMS_QUERY, {'limit': limit})
        for record in records:
            evidence_c1 = record.get('evidence_for_c1', []) or []
            evidence_c2 = record.get('evidence_for_c2', []) or []

            # Determine which claim has less support
            if len(evidence_c1) < len(evidence_c2):
                weaker_id = record.get('claim1_id')
                weaker_content = record.get('claim1_content')
                stronger_id = record.get('claim2_id')
                stronger_content = record.get('claim2_content')
                refuting = evidence_c2
            else:
                weaker_id = record.get('claim2_id')
                weaker_content = record.get('claim2_content')
                stronger_id = record.get('claim1_id')
                stronger_content = record.get('claim1_content')
                refuting = evidence_c1

            pair_key = (weaker_id or "", stronger_id or "")
            if pair_key in seen_pairs:
                continue
            seen_pairs.add(pair_key)

            sample = DeprecateNodeSample(
                node_id=weaker_id or '',
                node_type='Claim',
                node_content=weaker_content or '',
                deprecation_reason='superseded',
                replacement_id=stronger_id,
                replacement_content=stronger_content,
                refuting_evidence=refuting[:5],
                dependent_nodes=[],  # Would need another query
                target='',
                source_doc_id=record.get('source_doc_id', 'unknown'),
                extraction_timestamp=self.timestamp,
            )

            if validate_deprecate_node(asdict(sample)):
                samples.append(sample)

        # 2) Near-duplicates (duplicate)
        remaining = max(0, limit - len(samples))
        if remaining > 0:
            # Over-sample since substring-based matching can return fewer unique pairs.
            extra_limit = min(1000, remaining * 3)
            dup_records = self._run_query(SIMILAR_NODES_QUERY, {'limit': extra_limit})
            for record in dup_records:
                if len(samples) >= limit:
                    break

                node1_id = record.get('node1_id') or ''
                node2_id = record.get('node2_id') or ''
                if not node1_id or not node2_id:
                    continue

                # Prefer a stable ordering to reduce duplicates across runs.
                if node2_id < node1_id:
                    node1_id, node2_id = node2_id, node1_id
                    node1_content = record.get('node2_content') or ''
                    node2_content = record.get('node1_content') or ''
                else:
                    node1_content = record.get('node1_content') or ''
                    node2_content = record.get('node2_content') or ''

                pair_key = (node2_id, node1_id)  # deprecate node2 -> replacement node1
                if pair_key in seen_pairs:
                    continue
                seen_pairs.add(pair_key)

                sample = DeprecateNodeSample(
                    node_id=node2_id,
                    node_type='Claim',
                    node_content=node2_content,
                    deprecation_reason='duplicate',
                    replacement_id=node1_id,
                    replacement_content=node1_content,
                    refuting_evidence=[],
                    dependent_nodes=[],
                    target='',
                    source_doc_id=record.get('source_doc_id', 'unknown'),
                    extraction_timestamp=self.timestamp,
                )

                if validate_deprecate_node(asdict(sample)):
                    samples.append(sample)

        print(f"  Extracted {len(samples)} valid deprecate_node samples")
        return samples

    # --------------------------------------------------------------------------
    # Vector Similarity Enhanced Extraction Methods
    # --------------------------------------------------------------------------

    def extract_deprecate_node_from_vector_duplicates(
        self,
        limit: int = 200,
        min_similarity: float = 0.88,  # Lowered from 0.92 for more candidates
        top_k: int = 8,  # Increased from 5
    ) -> List[DeprecateNodeSample]:
        """
        Extract deprecate_node samples using vector similarity to find near-duplicates.

        Validation criteria beyond similarity:
        - Same claim_type OR same source_doc_id
        - Similar content length (within 2x)
        - Similarity >= 0.92 (very high)
        """
        print(f"Extracting deprecate_node samples from vector duplicates (limit={limit}, min_sim={min_similarity})...")

        # Sample more to account for filtering
        sample_limit = min(limit * 5, 2000)

        records = self._run_query(VECTOR_DUPLICATE_QUERY, {
            'sample_limit': sample_limit,
            'top_k': top_k,
            'min_similarity': min_similarity,
            'limit': limit * 2,  # Over-sample for dedup
        })

        samples = []
        seen_pairs: Set[tuple] = set()

        for record in records:
            node1_id = record.get('node1_id', '')
            node2_id = record.get('node2_id', '')

            if not node1_id or not node2_id:
                continue

            # Deduplicate pairs
            pair_key = tuple(sorted([node1_id, node2_id]))
            if pair_key in seen_pairs:
                continue
            seen_pairs.add(pair_key)

            # Determine which node to deprecate (prefer lower certainty)
            cert1 = record.get('node1_certainty') or 0.5
            cert2 = record.get('node2_certainty') or 0.5

            if cert1 < cert2:
                deprecate_id = node1_id
                deprecate_content = record.get('node1_content', '')
                keep_id = node2_id
                keep_content = record.get('node2_content', '')
            else:
                deprecate_id = node2_id
                deprecate_content = record.get('node2_content', '')
                keep_id = node1_id
                keep_content = record.get('node1_content', '')

            sample = DeprecateNodeSample(
                node_id=deprecate_id,
                node_type='Claim',
                node_content=deprecate_content,
                deprecation_reason='duplicate',
                replacement_id=keep_id,
                replacement_content=keep_content,
                refuting_evidence=[],
                dependent_nodes=[],
                target='',
                source_doc_id=record.get('node1_source', 'unknown'),
                extraction_timestamp=self.timestamp,
            )

            if validate_deprecate_node(asdict(sample)):
                samples.append(sample)
                if len(samples) >= limit:
                    break

        print(f"  Extracted {len(samples)} valid vector-duplicate samples (sim >= {min_similarity})")
        return samples

    def extract_deprecate_node_from_semantic_contradictions(
        self,
        limit: int = 150,
        min_similarity: float = 0.65,  # Lowered from 0.70
        max_similarity: float = 0.88,  # Lowered from 0.90 to avoid overlap with duplicates
        certainty_gap: float = 0.25,   # Lowered from 0.35 for more candidates
        top_k: int = 15,  # Increased from 10
    ) -> List[DeprecateNodeSample]:
        """
        Extract deprecate_node samples using vector similarity + certainty divergence.

        Validation criteria beyond similarity:
        - Embedding similarity in 0.70-0.90 range (similar topic, not duplicates)
        - Certainty difference >= 0.35 (one high, one low)
        - Different truth_status if available
        - No existing CONTRADICTS relationship
        """
        print(f"Extracting deprecate_node samples from semantic contradictions (limit={limit})...")

        sample_limit = min(limit * 5, 2000)

        records = self._run_query(SEMANTIC_CONTRADICTION_QUERY, {
            'sample_limit': sample_limit,
            'top_k': top_k,
            'min_similarity': min_similarity,
            'max_similarity': max_similarity,
            'certainty_gap': certainty_gap,
            'limit': limit * 2,
        })

        samples = []
        seen_pairs: Set[tuple] = set()

        for record in records:
            claim1_id = record.get('claim1_id', '')
            claim2_id = record.get('claim2_id', '')

            if not claim1_id or not claim2_id:
                continue

            pair_key = tuple(sorted([claim1_id, claim2_id]))
            if pair_key in seen_pairs:
                continue
            seen_pairs.add(pair_key)

            # Deprecate the lower-certainty claim (superseded by higher-certainty)
            cert1 = record.get('claim1_certainty') or 0.5
            cert2 = record.get('claim2_certainty') or 0.5

            if cert1 < cert2:
                weaker_id = claim1_id
                weaker_content = record.get('claim1_content', '')
                stronger_id = claim2_id
                stronger_content = record.get('claim2_content', '')
            else:
                weaker_id = claim2_id
                weaker_content = record.get('claim2_content', '')
                stronger_id = claim1_id
                stronger_content = record.get('claim1_content', '')

            sample = DeprecateNodeSample(
                node_id=weaker_id,
                node_type='Claim',
                node_content=weaker_content,
                deprecation_reason='superseded',
                replacement_id=stronger_id,
                replacement_content=stronger_content,
                refuting_evidence=[],  # No explicit refuting evidence in this case
                dependent_nodes=[],
                target='',
                source_doc_id='vector_similarity_detection',
                extraction_timestamp=self.timestamp,
            )

            if validate_deprecate_node(asdict(sample)):
                samples.append(sample)
                if len(samples) >= limit:
                    break

        print(f"  Extracted {len(samples)} valid semantic-contradiction samples")
        return samples

    def extract_add_node_from_openquestion_gaps(
        self,
        limit: int = 200,
    ) -> List[AddNodeSample]:
        """
        Extract add_node samples for Hypotheses from OpenQuestions.

        Finds OpenQuestions that:
        - Have no associated Hypothesis
        - Have similar hypotheses in the graph (provides context)
        """
        print(f"Extracting add_node samples from OpenQuestion gaps (limit={limit})...")

        records = self._run_query(OPENQUESTION_HYPOTHESIS_GAP_QUERY, {'limit': limit})

        samples = []
        for record in records:
            oq_id = record.get('openquestion_id', '')
            question = record.get('question_content', '')

            if not oq_id or not question or len(question) < 20:
                continue

            similar_hyps = record.get('similar_hypotheses', []) or []
            related_claims = record.get('related_claims', []) or []

            # Build context from similar hypotheses and related claims
            related_nodes = [
                {'id': oq_id, 'type': 'OpenQuestion', 'content': question}
            ]
            for hyp in similar_hyps[:3]:
                if hyp.get('id') and hyp.get('statement'):
                    related_nodes.append({
                        'id': hyp['id'],
                        'type': 'Hypothesis',
                        'content': hyp['statement'],
                        'note': f"Similar hypothesis (score={hyp.get('score', 0):.2f})"
                    })
            for claim in related_claims[:3]:
                if claim.get('id') and claim.get('content'):
                    related_nodes.append({
                        'id': claim['id'],
                        'type': 'Claim',
                        'content': claim['content']
                    })

            sample = AddNodeSample(
                trigger_type='hypothesis_generation',
                trigger_context=f"OpenQuestion: {question}",
                related_nodes=related_nodes,
                expected_node_type='Hypothesis',
                expected_properties={
                    'statement': '',  # To be filled
                    'hypothesis_type': 'exploratory',
                    'status': 'proposed',
                },
                proposed_edges=[
                    {'relationship_type': 'ADDRESSES', 'target_id': oq_id}
                ],
                domain=record.get('domain', ''),
                source_location='',
                source_content=question,
                target='',
                source_doc_id=record.get('source_doc_id', 'unknown'),
                extraction_timestamp=self.timestamp,
            )

            if validate_add_node(asdict(sample)):
                samples.append(sample)

        print(f"  Extracted {len(samples)} valid OpenQuestion->Hypothesis samples")
        return samples

    def extract_add_node_from_evidence_clusters(
        self,
        limit: int = 150,
        min_similarity: float = 0.75,
    ) -> List[AddNodeSample]:
        """
        Extract add_node samples for Claims from Evidence clusters.

        Finds Evidence nodes that:
        - Have no SUPPORTS relationship to any Claim
        - Are similar to other orphan Evidence nodes
        - Suggests synthesizing a new Claim from the evidence cluster
        """
        print(f"Extracting add_node samples from Evidence clusters (limit={limit})...")

        sample_limit = min(limit * 3, 1000)

        records = self._run_query(EVIDENCE_CLUSTER_QUERY, {
            'sample_limit': sample_limit,
            'min_similarity': min_similarity,
            'limit': limit,
        })

        samples = []
        for record in records:
            ev_id = record.get('evidence_id', '')
            ev_desc = record.get('evidence_description', '')

            if not ev_id or not ev_desc or len(ev_desc) < 30:
                continue

            cluster = record.get('cluster_evidence', []) or []
            if len(cluster) < 2:
                continue

            # Build related nodes from the evidence cluster
            related_nodes = [
                {'id': ev_id, 'type': 'Evidence', 'content': ev_desc}
            ]
            for ev in cluster[:4]:
                if ev.get('id') and ev.get('description'):
                    related_nodes.append({
                        'id': ev['id'],
                        'type': 'Evidence',
                        'content': ev['description'],
                        'note': f"Similar evidence (score={ev.get('score', 0):.2f})"
                    })

            sample = AddNodeSample(
                trigger_type='evidence_synthesis',
                trigger_context=f"Evidence cluster of {len(cluster) + 1} similar items needs a synthesizing Claim",
                related_nodes=related_nodes,
                expected_node_type='Claim',
                expected_properties={
                    'content': '',  # To be synthesized
                    'claim_type': 'empirical',
                    'certainty_degree': 0.6,  # Moderate confidence for synthesis
                },
                proposed_edges=[
                    {'relationship_type': 'SUPPORTS', 'source_id': ev_id},
                    *[{'relationship_type': 'SUPPORTS', 'source_id': e['id']}
                      for e in cluster[:3] if e.get('id')]
                ],
                domain='',
                source_location=record.get('source_location', ''),
                source_content=ev_desc + "\n\nRelated evidence:\n" + "\n".join(
                    [f"- {e.get('description', '')[:150]}" for e in cluster[:3]]
                ),
                target='',
                source_doc_id=record.get('source_doc_id', 'unknown'),
                extraction_timestamp=self.timestamp,
            )

            if validate_add_node(asdict(sample)):
                samples.append(sample)

        print(f"  Extracted {len(samples)} valid Evidence->Claim synthesis samples")
        return samples

    def extract_update_node_refinement_samples(
        self,
        limit: int = 200,
        low_certainty_threshold: float = 0.60,   # Increased from 0.55 for more candidates
        high_certainty_threshold: float = 0.75,  # Lowered from 0.80 for more candidates
        min_similarity: float = 0.72,            # Lowered from 0.78
        top_k: int = 10,  # Increased from 5
    ) -> List[UpdateNodeSample]:
        """
        Extract update_node samples for confidence refinement.

        Finds Claims that:
        - Have low certainty (< 0.55)
        - Are similar to high-certainty Claims (>= 0.80)
        - The high-certainty claim has supporting evidence

        This suggests the low-certainty claim may warrant increased confidence.
        """
        print(f"Extracting update_node refinement samples (limit={limit})...")

        sample_limit = min(limit * 3, 1000)

        records = self._run_query(CONFIDENCE_REFINEMENT_QUERY, {
            'sample_limit': sample_limit,
            'low_certainty_threshold': low_certainty_threshold,
            'high_certainty_threshold': high_certainty_threshold,
            'min_similarity': min_similarity,
            'top_k': top_k,
            'limit': limit,
        })

        samples = []
        seen_claims: Set[str] = set()

        for record in records:
            claim_id = record.get('claim_id', '')

            if not claim_id or claim_id in seen_claims:
                continue
            seen_claims.add(claim_id)

            current_certainty = record.get('current_certainty') or 0.5
            similar_certainty = record.get('similar_certainty') or 0.8
            high_conf_evidence = record.get('high_conf_evidence', []) or []

            # Suggest refinement based on similar high-conf claim
            suggested_change = min(0.2, (similar_certainty - current_certainty) * 0.5)

            sample = UpdateNodeSample(
                node_id=claim_id,
                node_type='Claim',
                current_content=record.get('claim_content', ''),
                current_properties={
                    'claim_type': record.get('claim_type'),
                    'certainty_degree': current_certainty,
                },
                update_reason='refinement',
                new_evidence=[
                    {
                        'id': f"similar_claim:{record.get('similar_high_conf_id', '')}",
                        'description': f"Similar claim with higher certainty ({similar_certainty:.2f}): {record.get('similar_high_conf_content', '')[:200]}",
                        'type': 'analogical_support',
                    }
                ] + [
                    {'id': e.get('id', ''), 'description': e.get('description', ''), 'type': 'supporting'}
                    for e in high_conf_evidence[:2]
                ],
                contradicting_evidence=[],
                expected_property_updates={'certainty_degree': current_certainty + suggested_change},
                expected_confidence_change=suggested_change,
                target='',
                source_doc_id=record.get('source_doc_id', 'unknown'),
                extraction_timestamp=self.timestamp,
            )

            if validate_update_node(asdict(sample)):
                samples.append(sample)

        print(f"  Extracted {len(samples)} valid refinement samples")
        return samples

    # --------------------------------------------------------------------------
    # Structural Operation Extraction Methods (Phase 7.4)
    # --------------------------------------------------------------------------

    def extract_split_node_samples(
        self,
        limit: int = 200,
    ) -> List[SplitNodeSample]:
        """
        Extract split_node samples from compound claims.

        Identifies claims with:
        - Multiple distinct parts (conjunctions, multiple sentences)
        - Content patterns suggesting separate concepts
        """
        print(f"Extracting split_node samples (limit={limit})...")

        sample_limit = min(limit * 3, 1000)

        records = self._run_query(COMPOUND_CLAIMS_QUERY, {
            'sample_limit': sample_limit,
            'limit': limit,
        })

        samples = []
        seen_nodes: Set[str] = set()

        for record in records:
            node_id = record.get('node_id', '')
            content = record.get('content', '')

            if not node_id or not content or node_id in seen_nodes:
                continue
            seen_nodes.add(node_id)

            # Identify split indicators in the content
            split_indicators = []
            if '. ' in content:
                split_indicators.append('multiple_sentences')
            if ' and ' in content.lower():
                split_indicators.append('conjunction_and')
            if '; ' in content:
                split_indicators.append('semicolon_separator')
            if ', however,' in content.lower() or ', but ' in content.lower():
                split_indicators.append('contrastive_clause')

            # Combine outgoing and incoming edges
            outgoing = record.get('outgoing_edges', []) or []
            incoming = record.get('incoming_edges', []) or []
            all_edges = outgoing + incoming

            # Clean properties to be JSON-serializable
            raw_props = record.get('properties', {}) or {}
            props = {}
            for k, v in raw_props.items():
                if k in {'embedding', 'embedding_model', 'embedding_dimensions', 'embedding_updated_at'}:
                    continue
                if v is None or isinstance(v, (str, int, float, bool)):
                    props[k] = v
                elif isinstance(v, (list, dict)):
                    props[k] = v
                else:
                    props[k] = str(v)

            sample = SplitNodeSample(
                source_node_id=node_id,
                source_node_type=record.get('node_type', 'Claim'),
                source_node_content=content,
                source_node_properties=props,
                split_reason='compound_claim' if len(split_indicators) > 1 else 'multiple_topics',
                split_indicators=split_indicators,
                existing_edges=all_edges,
                suggested_splits=[],  # To be filled by target generation
                target='',
                source_doc_id=record.get('source_doc_id', 'unknown'),
                extraction_timestamp=self.timestamp,
            )

            if validate_split_node(asdict(sample)):
                samples.append(sample)
                if len(samples) >= limit:
                    break

        print(f"  Extracted {len(samples)} valid split_node samples")
        return samples

    def extract_merge_nodes_samples(
        self,
        limit: int = 200,
        min_similarity: float = 0.85,  # Lowered from 0.90 for more candidates
        top_k: int = 8,
    ) -> List[MergeNodesSample]:
        """
        Extract merge_nodes samples from highly similar node pairs.

        Identifies pairs with:
        - High embedding similarity (>= 0.85)
        - Same node type
        - No existing CONTRADICTS relationship
        """
        print(f"Extracting merge_nodes samples (limit={limit}, min_sim={min_similarity})...")

        sample_limit = min(limit * 3, 1000)

        records = self._run_query(MERGE_CANDIDATES_QUERY, {
            'sample_limit': sample_limit,
            'top_k': top_k,
            'min_similarity': min_similarity,
            'limit': limit * 2,
        })

        samples = []
        seen_pairs: Set[tuple] = set()

        for record in records:
            node1_id = record.get('node1_id', '')
            node2_id = record.get('node2_id', '')

            if not node1_id or not node2_id:
                continue

            pair_key = tuple(sorted([node1_id, node2_id]))
            if pair_key in seen_pairs:
                continue
            seen_pairs.add(pair_key)

            node_type = record.get('node_type', 'Claim')
            similarity = record.get('similarity_score', 0.0)

            # Clean properties
            def _clean_props(props: Dict) -> Dict:
                result = {}
                for k, v in (props or {}).items():
                    if k in {'embedding', 'embedding_model', 'embedding_dimensions', 'embedding_updated_at', 'id'}:
                        continue
                    if v is None or isinstance(v, (str, int, float, bool)):
                        result[k] = v
                    elif isinstance(v, (list, dict)):
                        result[k] = v
                    else:
                        result[k] = str(v)
                return result

            props1 = _clean_props(record.get('node1_properties', {}))
            props2 = _clean_props(record.get('node2_properties', {}))

            # Combine edges
            combined_out = record.get('combined_outgoing', []) or []
            combined_in = record.get('combined_incoming', []) or []

            sample = MergeNodesSample(
                node_ids=[node1_id, node2_id],
                node_contents=[
                    record.get('node1_content', ''),
                    record.get('node2_content', ''),
                ],
                node_types=[node_type, node_type],
                node_properties=[props1, props2],
                merge_reason='near_duplicate' if similarity >= 0.95 else 'same_concept',
                similarity_score=similarity,
                combined_edges=combined_out + combined_in,
                merged_properties={},  # To be generated
                target='',
                source_doc_id=record.get('source_doc_id', 'unknown'),
                extraction_timestamp=self.timestamp,
            )

            if validate_merge_nodes(asdict(sample)):
                samples.append(sample)
                if len(samples) >= limit:
                    break

        print(f"  Extracted {len(samples)} valid merge_nodes samples (sim >= {min_similarity})")
        return samples

    def extract_retype_node_samples(
        self,
        limit: int = 200,
    ) -> List[RetypeNodeSample]:
        """
        Extract retype_node samples from misclassified nodes.

        Identifies nodes where:
        - Content patterns suggest a different node type
        - e.g., a "Claim" with method/procedure language should be "Method"
        """
        print(f"Extracting retype_node samples (limit={limit})...")

        sample_limit = min(limit * 3, 1000)

        records = self._run_query(RETYPE_CANDIDATES_QUERY, {
            'sample_limit': sample_limit,
            'limit': limit,
        })

        samples = []
        seen_nodes: Set[str] = set()

        for record in records:
            node_id = record.get('node_id', '')
            content = record.get('content', '')
            current_type = record.get('current_type', '')
            suggested_type = record.get('suggested_type', '')

            if not node_id or not content or node_id in seen_nodes:
                continue
            if not current_type or not suggested_type:
                continue
            seen_nodes.add(node_id)

            # Identify type indicators
            type_indicators = []
            content_lower = content.lower()
            if suggested_type == 'Evidence':
                if 'study found' in content_lower:
                    type_indicators.append('study_finding_pattern')
                if 'data shows' in content_lower:
                    type_indicators.append('data_reference')
                if 'research demonstrates' in content_lower:
                    type_indicators.append('research_reference')
            elif suggested_type == 'Hypothesis':
                if 'if ' in content_lower:
                    type_indicators.append('conditional_statement')
                if 'predict' in content_lower:
                    type_indicators.append('prediction_language')
            elif suggested_type == 'Method':
                if 'method' in content_lower:
                    type_indicators.append('method_keyword')
                if 'procedure' in content_lower:
                    type_indicators.append('procedure_keyword')
            elif suggested_type == 'Theory':
                if 'theory' in content_lower:
                    type_indicators.append('theory_keyword')
                if 'framework' in content_lower:
                    type_indicators.append('framework_keyword')
            elif suggested_type == 'Mechanism':
                if 'mechanism' in content_lower:
                    type_indicators.append('mechanism_keyword')
                if 'pathway' in content_lower:
                    type_indicators.append('pathway_keyword')

            # Clean properties
            raw_props = record.get('properties', {}) or {}
            props = {}
            for k, v in raw_props.items():
                if k in {'embedding', 'embedding_model', 'embedding_dimensions', 'embedding_updated_at', 'id'}:
                    continue
                if v is None or isinstance(v, (str, int, float, bool)):
                    props[k] = v
                elif isinstance(v, (list, dict)):
                    props[k] = v
                else:
                    props[k] = str(v)

            # Combine edges
            outgoing = record.get('outgoing_edges', []) or []
            incoming = record.get('incoming_edges', []) or []
            all_edges = outgoing + incoming

            sample = RetypeNodeSample(
                node_id=node_id,
                current_type=current_type,
                node_content=content,
                node_properties=props,
                new_type=suggested_type,
                retype_reason='misclassified',
                type_indicators=type_indicators,
                property_mapping={},  # To be generated based on type requirements
                existing_edges=all_edges,
                target='',
                source_doc_id=record.get('source_doc_id', 'unknown'),
                extraction_timestamp=self.timestamp,
            )

            if validate_retype_node(asdict(sample)):
                samples.append(sample)
                if len(samples) >= limit:
                    break

        print(f"  Extracted {len(samples)} valid retype_node samples")
        return samples

    def extract_update_node_from_low_confidence(
        self,
        limit: int = 300,
        confidence_threshold: float = 0.70,  # Raised from 0.50 - graph is mostly high-confidence
    ) -> List[UpdateNodeSample]:
        """
        Extract update_node samples from lower-confidence nodes.

        Finds nodes with:
        - Lower extraction_confidence or certainty_degree (< 0.70)
        - Supporting or refuting evidence

        Note: This graph is predominantly high-confidence, so the threshold
        is set at 0.70 to capture the relatively lower-confidence nodes.
        """
        print(f"Extracting update_node samples from low confidence nodes (limit={limit})...")

        records = self._run_query(LOW_CONFIDENCE_NODES_QUERY, {
            'limit': limit,
            'confidence_threshold': confidence_threshold,
        })

        def _json_primitive(value: Any) -> Any:
            if value is None or isinstance(value, (str, int, float, bool)):
                return value
            if isinstance(value, dict):
                return {k: _json_primitive(v) for k, v in value.items()}
            if isinstance(value, (list, tuple)):
                return [_json_primitive(v) for v in value]
            return str(value)

        samples = []
        seen_nodes: Set[str] = set()

        for record in records:
            node_id = record.get('node_id', '')
            content = record.get('content', '')

            if not node_id or not content or node_id in seen_nodes:
                continue
            seen_nodes.add(node_id)

            supporting = record.get('supporting', []) or []
            refuting = record.get('refuting', []) or []
            current_conf = record.get('current_confidence', 0.3)

            # Clean properties
            raw_props = record.get('properties', {}) or {}
            props = {}
            for k, v in raw_props.items():
                if k in {'embedding', 'embedding_model', 'embedding_dimensions', 'embedding_updated_at', 'id', 'content'}:
                    continue
                props[k] = _json_primitive(v)

            # Suggest confidence change based on evidence
            support_count = len(supporting)
            refute_count = len(refuting)

            if support_count > refute_count:
                suggested_change = min(0.3, 0.1 * support_count)
            elif refute_count > support_count:
                suggested_change = -min(0.2, 0.1 * refute_count)
            else:
                suggested_change = 0.0

            sample = UpdateNodeSample(
                node_id=node_id,
                node_type=record.get('node_type', 'Claim'),
                current_content=content,
                current_properties=props,
                update_reason='low_confidence',
                new_evidence=supporting[:5],
                contradicting_evidence=refuting[:3],
                expected_property_updates={'certainty_degree': min(1.0, max(0.0, current_conf + suggested_change))},
                expected_confidence_change=suggested_change,
                target='',
                source_doc_id=record.get('source_doc_id', 'unknown'),
                extraction_timestamp=self.timestamp,
            )

            if validate_update_node(asdict(sample)):
                samples.append(sample)

        print(f"  Extracted {len(samples)} valid low-confidence update samples")
        return samples

    # --------------------------------------------------------------------------
    # Main Extraction Orchestration
    # --------------------------------------------------------------------------

    def extract_all(
        self,
        output_dir: Path,
        limits: Dict[str, int] = None,
        tasks: List[str] = None,
        dry_run: bool = False
    ) -> Dict[str, int]:
        """Extract all graph editing task samples.

        Args:
            output_dir: Directory to save extracted samples
            limits: Dict mapping task_type -> limit
            tasks: List of tasks to extract (None = all)
            dry_run: If True, don't write files

        Returns:
            Dict mapping task_type -> count of extracted samples
        """
        # Plan targets (from p7_implementation_plan.md Section 6):
        # - ProposeEdge: 3,000 (Phase 7.1)
        # - AddNode: 1,500 (Phase 7.2)
        # - UpdateNode: 1,000 (Phase 7.3)
        # - Structural (split/merge/retype): 500 total (Phase 7.4)
        default_limits = {
            'propose_edge': 3000,
            'add_node': 1500,       # Target: 1,500 (anomaly + openquestion + evidence_cluster)
            'update_node': 1000,    # Target: 1,000 (evidence_mismatch + low_confidence)
            'deprecate_node': 300,  # ~300 (contradicts + vector_dup)
            'split_node': 170,      # ~500 total structural / 3
            'merge_nodes': 170,
            'retype_node': 160,
        }

        if limits is None:
            limits = default_limits
        else:
            limits = {**default_limits, **limits}

        all_tasks = [
            'propose_edge', 'add_node', 'update_node', 'deprecate_node',
            'split_node', 'merge_nodes', 'retype_node'  # Phase 7.4 structural operations
        ]

        if tasks is None:
            tasks = all_tasks

        counts = {}

        # Create output directory
        if not dry_run:
            output_dir.mkdir(parents=True, exist_ok=True)

        # Extract each task
        for task in tasks:
            if task not in all_tasks:
                print(f"  Skipping unknown task: {task}")
                continue

            limit = limits.get(task, 500)

            if task == 'propose_edge':
                # Combine multiple sources for propose_edge
                samples = []

                # From existing edges (ground truth)
                existing_samples = self.extract_propose_edge_from_existing(min(limit, 2000))
                samples.extend(existing_samples)
                if len(samples) >= limit:
                    samples = samples[:limit]

                # From evidence gaps
                if len(samples) < limit:
                    gap_samples = self.extract_propose_edge_from_gaps(min(limit - len(samples), 500))
                    samples.extend(gap_samples)
                    if len(samples) >= limit:
                        samples = samples[:limit]

                # From hypothesis gaps
                if len(samples) < limit:
                    hyp_samples = self.extract_propose_edge_from_hypotheses(min(limit - len(samples), 500))
                    samples.extend(hyp_samples)
                    if len(samples) >= limit:
                        samples = samples[:limit]

            elif task == 'add_node':
                # Combine multiple sources for add_node
                # Target: 1,500 samples (per p7_implementation_plan.md)
                samples = []

                # 1) From anomalies (Mechanism proposals) - original source
                # Increase limit to extract more mechanism proposals
                anomaly_samples = self.extract_add_node_samples(min(limit, 600))
                samples.extend(anomaly_samples)

                # 2) From OpenQuestion gaps (Hypothesis proposals) - NEW
                # Per plan: "P4 hypothesis→node conversion"
                if len(samples) < limit:
                    oq_samples = self.extract_add_node_from_openquestion_gaps(
                        min(limit - len(samples), 500)
                    )
                    samples.extend(oq_samples)

                # 3) From Evidence clusters (Claim synthesis) - NEW
                if len(samples) < limit:
                    ev_samples = self.extract_add_node_from_evidence_clusters(
                        min(limit - len(samples), 400)
                    )
                    samples.extend(ev_samples)

                if len(samples) > limit:
                    samples = samples[:limit]

            elif task == 'update_node':
                # Combine multiple sources for update_node
                # Target: 1,000 samples (per p7_implementation_plan.md)
                samples = []

                # 1) From evidence mismatch (new_evidence) - original source
                evidence_samples = self.extract_update_node_samples(min(limit, 600))
                samples.extend(evidence_samples)

                # 2) From low confidence nodes - NEW (per plan: "low-confidence node improvements")
                if len(samples) < limit:
                    low_conf_samples = self.extract_update_node_from_low_confidence(
                        min(limit - len(samples), 400)
                    )
                    samples.extend(low_conf_samples)

                # 3) From confidence refinement (refinement) - DISABLED
                # Refinement samples use analogical support which is too noisy.
                # Vector similarity alone doesn't establish that a similar high-confidence
                # claim provides evidence for the low-confidence claim.
                # if len(samples) < limit:
                #     refinement_samples = self.extract_update_node_refinement_samples(
                #         min(limit - len(samples), 200)
                #     )
                #     samples.extend(refinement_samples)

                if len(samples) > limit:
                    samples = samples[:limit]

            elif task == 'deprecate_node':
                # Combine multiple sources for deprecate_node
                samples = []
                seen_node_ids: Set[str] = set()

                # 1) From CONTRADICTS relationships (superseded) - original source
                contradict_samples = self.extract_deprecate_node_samples(min(limit, 200))
                for s in contradict_samples:
                    if s.node_id not in seen_node_ids:
                        samples.append(s)
                        seen_node_ids.add(s.node_id)

                # 2) From vector similarity duplicates - NEW
                # Note: Requires post-extraction filtering to keep only high word-overlap pairs
                if len(samples) < limit:
                    vector_dup_samples = self.extract_deprecate_node_from_vector_duplicates(
                        min(limit - len(samples), 200)
                    )
                    for s in vector_dup_samples:
                        if s.node_id not in seen_node_ids:
                            samples.append(s)
                            seen_node_ids.add(s.node_id)

                # 3) From semantic contradictions - DISABLED
                # Semantic contradiction detection using vector similarity + certainty divergence
                # is too noisy - claims with similar topics but different certainty levels
                # are not necessarily contradictions.
                # if len(samples) < limit:
                #     sem_contradict_samples = self.extract_deprecate_node_from_semantic_contradictions(
                #         min(limit - len(samples), 100)
                #     )
                #     for s in sem_contradict_samples:
                #         if s.node_id not in seen_node_ids:
                #             samples.append(s)
                #             seen_node_ids.add(s.node_id)

                if len(samples) > limit:
                    samples = samples[:limit]

            elif task == 'split_node':
                # Phase 7.4: Structural operations - split compound nodes
                samples = self.extract_split_node_samples(limit)

            elif task == 'merge_nodes':
                # Phase 7.4: Structural operations - merge similar nodes
                samples = self.extract_merge_nodes_samples(limit)

            elif task == 'retype_node':
                # Phase 7.4: Structural operations - retype misclassified nodes
                samples = self.extract_retype_node_samples(limit)

            else:
                samples = []

            # Convert to canonical Phase 7 format
            canonical_samples: List[Dict[str, Any]] = []
            for s in samples:
                try:
                    canonical_samples.append(to_graph_edit_sample(s))
                except Exception as e:
                    print(f"  Warning: failed to convert {task} sample: {e}")

            counts[task] = len(canonical_samples)

            # Save to file
            if not dry_run and canonical_samples:
                output_path = output_dir / f"{task}.json"
                with open(output_path, 'w') as f:
                    json.dump(canonical_samples, f, indent=2)
                print(f"  Saved {len(canonical_samples)} samples to {output_path}")

        # Save metadata
        if not dry_run:
            metadata = {
                'extraction_timestamp': self.timestamp,
                'tasks': tasks,
                'limits': limits,
                'counts': counts,
                'total_samples': sum(counts.values()),
            }
            metadata_path = output_dir / 'metadata.json'
            with open(metadata_path, 'w') as f:
                json.dump(metadata, f, indent=2)

        return counts


# ==============================================================================
# Main
# ==============================================================================

def main():
    parser = argparse.ArgumentParser(description='Extract graph editing task data from Neo4j')
    parser.add_argument('--task', type=str, default='all',
                        help='Task to extract (or "all")')
    parser.add_argument('--limit', type=int, default=1000,
                        help='Max samples per task')
    parser.add_argument('--output-dir', type=str,
                        default='data/p7_graph_editing_raw_v4',
                        help='Output directory')
    parser.add_argument('--dry-run', action='store_true',
                        help='Dry run (no file writes)')

    args = parser.parse_args()

    # Load environment
    env_path = Path(__file__).parent.parent.parent / '.env'
    load_dotenv(env_path)

    uri = os.getenv('NEO4J_URI')
    username = os.getenv('NEO4J_USERNAME')
    password = os.getenv('NEO4J_PASSWORD')

    if not all([uri, username, password]):
        print("Error: NEO4J_URI, NEO4J_USERNAME, NEO4J_PASSWORD must be set in .env")
        return

    print(f"Connecting to Neo4j at {uri}...")
    driver = GraphDatabase.driver(uri, auth=(username, password))

    try:
        # Test connection
        with driver.session() as session:
            result = session.run("RETURN 1")
            result.single()
        print("Connected successfully!")

        # Extract data
        extractor = GraphEditingDataExtractor(driver)

        output_dir = Path(__file__).parent.parent / args.output_dir

        tasks = None if args.task == 'all' else [args.task]

        # Use default limits from extract_all() unless specific task requested
        if args.task == 'all':
            limits = None  # Will use extract_all's default_limits
        else:
            limits = {args.task: args.limit}

        counts = extractor.extract_all(
            output_dir=output_dir,
            limits=limits,
            tasks=tasks,
            dry_run=args.dry_run,
        )

        print("\nExtraction complete!")
        print("Samples by task:")
        for task, count in counts.items():
            print(f"  {task}: {count}")
        print(f"  Total: {sum(counts.values())}")

    finally:
        driver.close()


if __name__ == '__main__':
    main()
