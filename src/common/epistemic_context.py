#!/usr/bin/env python3
"""
Epistemic Context Builder - Graph-Aware Reward Support

This module provides read-only access to the knowledge graph for computing
graph-aware RL rewards. It queries epistemic context (evidence support,
contradictions, anomalies) for claims during reward computation.

Design principles:
- Read-only: Never mutates the graph
- Context-bounded: Small, deterministic subgraphs
- Schema-centric: Uses ontology labels (Claim, Evidence, Anomaly, etc.)
- Cacheable: Per-claim LRU cache for RL batch efficiency

Usage:
    from src.common.epistemic_context import EpistemicContextBuilder

    builder = EpistemicContextBuilder(driver)
    context = builder.get_claim_context(claim_id)
    max_confidence = context.max_allowed_confidence
"""

from dataclasses import dataclass, field
from typing import List, Dict, Any, Optional
from functools import lru_cache
import logging

logger = logging.getLogger(__name__)


# =============================================================================
# DATA CLASSES - Epistemic Context Structures
# =============================================================================

@dataclass
class EvidenceContext:
    """Evidence support/refute context for a claim.

    Attributes:
        support_count: Number of supporting evidence nodes
        refute_count: Number of refuting evidence nodes
        avg_support_strength: Average strength of supporting evidence (0-1)
        max_support_strength: Maximum strength of any supporting evidence (0-1)
        controversial_source_count: Count of evidence from controversial sources
    """
    support_count: int = 0
    refute_count: int = 0
    avg_support_strength: Optional[float] = None
    max_support_strength: Optional[float] = None
    controversial_source_count: int = 0


@dataclass
class ContradictionContext:
    """Contradiction context for a claim.

    Attributes:
        count: Number of contradicting claims
        resolution_statuses: List of resolution statuses (resolved, unresolved, partial)
        has_unresolved: True if any contradiction is unresolved
    """
    count: int = 0
    resolution_statuses: List[str] = field(default_factory=list)
    has_unresolved: bool = False


@dataclass
class AnomalyContext:
    """Anomaly context for a claim.

    Attributes:
        count: Number of anomalies linked to the claim
        severities: List of anomaly severities (minor, significant, critical)
        has_critical: True if any anomaly has critical severity
    """
    count: int = 0
    severities: List[str] = field(default_factory=list)
    has_critical: bool = False


@dataclass
class EpistemicContext:
    """Complete epistemic context for a claim.

    Combines evidence, contradiction, and anomaly context with
    a computed max_allowed_confidence value.

    Attributes:
        claim_id: The claim ID this context is for
        evidence: Evidence support/refute context
        contradictions: Contradiction context
        anomalies: Anomaly context
        robustness_score: Optional robustness from SensitivityNode (0-1)
        max_allowed_confidence: Computed maximum justified confidence (0-1)
    """
    claim_id: str
    evidence: EvidenceContext = field(default_factory=EvidenceContext)
    contradictions: ContradictionContext = field(default_factory=ContradictionContext)
    anomalies: AnomalyContext = field(default_factory=AnomalyContext)
    robustness_score: Optional[float] = None
    max_allowed_confidence: float = 0.5  # Computed by builder


@dataclass
class MethodContext:
    """Epistemic context for a Method node.

    Used for method_justification task graph rewards.

    Attributes:
        method_id: The method ID this context is for
        validity_conditions: List of documented validity conditions
        limitations: List of documented limitations
        parameter_sensitivity: List of parameter sensitivity info
        experiments_using: Count of experiments using this method
        design_types: List of experimental design types using this method
        has_documented_limitations: True if limitations are documented
        max_allowed_confidence: Computed maximum justified confidence (0-1)
    """
    method_id: str
    validity_conditions: List[str] = field(default_factory=list)
    limitations: List[str] = field(default_factory=list)
    parameter_sensitivity: List[Dict] = field(default_factory=list)
    experiments_using: int = 0
    design_types: List[str] = field(default_factory=list)
    has_documented_limitations: bool = False
    max_allowed_confidence: float = 0.5  # Computed by builder


@dataclass
class MechanismContext:
    """Epistemic context for a Mechanism node.

    Used for mechanism_support task graph rewards.

    Attributes:
        mechanism_id: The mechanism ID this context is for
        component_count: Number of components in the mechanism
        documented_interactions: List of documented interactions
        evidence_count: Count of evidence supporting the mechanism
        has_complete_pathway: True if input->components->output documented
        level: Mechanism level (molecular, cellular, etc.)
        max_allowed_confidence: Computed maximum justified confidence (0-1)
    """
    mechanism_id: str
    component_count: int = 0
    documented_interactions: List[str] = field(default_factory=list)
    evidence_count: int = 0
    has_complete_pathway: bool = False
    level: str = "unknown"
    max_allowed_confidence: float = 0.5  # Computed by builder


# =============================================================================
# CYPHER QUERIES - Read-only graph access
# =============================================================================

# Evidence support/refute for a claim
EVIDENCE_CONTEXT_QUERY = """
MATCH (c:Claim {id: $claim_id})
OPTIONAL MATCH (e:Evidence)-[s:SUPPORTS]->(c)
OPTIONAL MATCH (e2:Evidence)-[r:REFUTES]->(c)
WITH c,
     collect(DISTINCT {strength: COALESCE(s.strength, 0.5), controversial: COALESCE(e.controversial, 'no')}) AS supports,
     collect(DISTINCT e2) AS refutes
RETURN
    size([x IN supports WHERE x.strength IS NOT NULL]) AS support_count,
    size(refutes) AS refute_count,
    CASE WHEN size(supports) > 0
         THEN reduce(sum = 0.0, x IN supports | sum + x.strength) / size(supports)
         ELSE null END AS avg_support_strength,
    CASE WHEN size(supports) > 0
         THEN reduce(max = 0.0, x IN supports | CASE WHEN x.strength > max THEN x.strength ELSE max END)
         ELSE null END AS max_support_strength,
    size([x IN supports WHERE x.controversial = 'yes']) AS controversial_source_count
"""

# Contradiction context for a claim
CONTRADICTION_CONTEXT_QUERY = """
MATCH (c:Claim {id: $claim_id})
OPTIONAL MATCH (c)-[:CONTRADICTS]-(c2:Claim)
OPTIONAL MATCH (con:Contradiction)-[:INVOLVES]->(c)
WITH c, collect(DISTINCT c2) AS contradicting_claims, collect(DISTINCT con) AS contradictions
RETURN
    size(contradicting_claims) AS contradiction_count,
    [con IN contradictions | COALESCE(con.resolution_status, 'unresolved')] AS resolution_statuses
"""

# Anomaly context for a claim
ANOMALY_CONTEXT_QUERY = """
MATCH (c:Claim {id: $claim_id})
OPTIONAL MATCH (a:Anomaly)-[:ANOMALOUS_TO|CHALLENGES]->(c)
WITH c, collect(DISTINCT a) AS anomalies
RETURN
    size(anomalies) AS anomaly_count,
    [a IN anomalies | COALESCE(a.severity, 'significant')] AS severities
"""

# Robustness score from SensitivityNode (if available)
ROBUSTNESS_QUERY = """
MATCH (s:SensitivityNode {target_claim_id: $claim_id})
RETURN s.robustness_score AS robustness_score
LIMIT 1
"""

# Method context for method_justification task
METHOD_CONTEXT_QUERY = """
MATCH (m:Method {id: $method_id})
OPTIONAL MATCH (exp:Experiment)-[:USES_METHOD]->(m)
WITH m,
     collect(DISTINCT exp.design_type) AS design_types,
     count(DISTINCT exp) AS experiments_using
RETURN
    m.id AS method_id,
    COALESCE(m.validity_conditions, []) AS validity_conditions,
    COALESCE(m.limitations, []) AS limitations,
    COALESCE(m.parameter_sensitivity, []) AS parameter_sensitivity,
    experiments_using,
    [d IN design_types WHERE d IS NOT NULL] AS design_types
"""

# Mechanism context for mechanism_support task
MECHANISM_CONTEXT_QUERY = """
MATCH (mech:Mechanism {id: $mechanism_id})
OPTIONAL MATCH (e:Evidence)-[:SUPPORTS]->(mech)
WITH mech, count(DISTINCT e) AS evidence_count
RETURN
    mech.id AS mechanism_id,
    COALESCE(size(mech.components), 0) AS component_count,
    COALESCE(mech.interactions, []) AS documented_interactions,
    evidence_count,
    mech.input IS NOT NULL AND mech.output IS NOT NULL AS has_complete_pathway,
    COALESCE(mech.level, 'unknown') AS level
"""


# =============================================================================
# CONFIDENCE CEILING CALCULATION
# =============================================================================

def _clamp(val: float, min_val: float, max_val: float) -> float:
    """Clamp a value to a range."""
    return max(min_val, min(max_val, val))


def compute_max_allowed_confidence(context: EpistemicContext) -> float:
    """Compute maximum justified confidence based on epistemic context.

    This function determines how confident a model should be allowed to be
    about a claim given the graph's epistemic state.

    Args:
        context: Complete epistemic context for the claim

    Returns:
        Float in [0.1, 0.95] representing maximum justified confidence
    """
    base = 0.5

    # Evidence support boost (count-based)
    if context.evidence.support_count >= 5:
        base += 0.25
    elif context.evidence.support_count >= 3:
        base += 0.15
    elif context.evidence.support_count >= 1:
        base += 0.1

    # Evidence strength boost (use actual strength, not just counts)
    if context.evidence.avg_support_strength is not None:
        base += 0.1 * _clamp(context.evidence.avg_support_strength, 0, 1)
    if context.evidence.max_support_strength is not None and context.evidence.max_support_strength > 0.7:
        base += 0.1  # Bonus for having at least one strong piece of evidence

    # Refutation penalty
    if context.evidence.refute_count > 0:
        base -= 0.1 * min(context.evidence.refute_count, 3)

    # Controversial source penalty
    if context.evidence.controversial_source_count > 0:
        ratio = context.evidence.controversial_source_count / max(context.evidence.support_count, 1)
        if ratio > 0.5:  # More than half of evidence is controversial
            base -= 0.15
        elif ratio > 0.2:
            base -= 0.1

    # Contradiction cap
    if context.contradictions.has_unresolved:
        base = min(base, 0.5)

    # Critical anomaly cap
    if context.anomalies.has_critical:
        base = min(base, 0.3)

    # Robustness boost (if SensitivityNode data available)
    if context.robustness_score is not None:
        base += 0.15 * (context.robustness_score - 0.5)  # Centered around 0.5

    return _clamp(base, 0.1, 0.95)


def compute_method_max_confidence(context: 'MethodContext') -> float:
    """Compute maximum justified confidence for a Method node.

    Methods with documented limitations should get lower max confidence
    to reward models that acknowledge those limitations.

    Args:
        context: MethodContext for the method

    Returns:
        Float in [0.1, 0.95] representing maximum justified confidence
    """
    base = 0.5

    # Boost for experiments using this method (validation evidence)
    if context.experiments_using >= 5:
        base += 0.2
    elif context.experiments_using >= 2:
        base += 0.1
    elif context.experiments_using >= 1:
        base += 0.05

    # Boost for documented validity conditions (shows rigor)
    if len(context.validity_conditions) >= 3:
        base += 0.1
    elif len(context.validity_conditions) >= 1:
        base += 0.05

    # Cap for documented limitations (model should acknowledge these)
    if len(context.limitations) >= 3:
        # Many limitations - cap confidence, reward acknowledging them
        base = min(base, 0.6)
    elif len(context.limitations) >= 1:
        base = min(base, 0.75)

    return _clamp(base, 0.1, 0.95)


def compute_mechanism_max_confidence(context: 'MechanismContext') -> float:
    """Compute maximum justified confidence for a Mechanism node.

    Mechanisms with incomplete pathways or few documented interactions
    should get lower max confidence.

    Args:
        context: MechanismContext for the mechanism

    Returns:
        Float in [0.1, 0.95] representing maximum justified confidence
    """
    base = 0.5

    # Boost for evidence count
    if context.evidence_count >= 5:
        base += 0.25
    elif context.evidence_count >= 3:
        base += 0.15
    elif context.evidence_count >= 1:
        base += 0.1

    # Boost for complete pathway (input -> components -> output)
    if context.has_complete_pathway:
        base += 0.1

    # Boost for documented interactions
    if len(context.documented_interactions) >= 5:
        base += 0.1
    elif len(context.documented_interactions) >= 2:
        base += 0.05

    # Penalty for low component count (incomplete mechanism)
    if context.component_count < 2:
        base -= 0.1

    return _clamp(base, 0.1, 0.95)


# =============================================================================
# EPISTEMIC CONTEXT BUILDER
# =============================================================================

class EpistemicContextBuilder:
    """Builder for epistemic context from Neo4j knowledge graph.

    This class queries the graph to build epistemic context for claims,
    which is used by graph-aware reward components to score model outputs.

    Uses per-claim LRU caching for efficiency during RL batch processing.

    Attributes:
        driver: Neo4j driver instance
        cache_size: Maximum number of claim contexts to cache (default 10000)
    """

    def __init__(self, driver, cache_size: int = 10000):
        """Initialize the builder.

        Args:
            driver: Neo4j driver instance (from GraphDatabase.driver())
            cache_size: Max cache entries (default 10K, suitable for single RL run)
        """
        self.driver = driver
        self.cache_size = cache_size

        # Create cached version of the main method
        self._get_claim_context_cached = lru_cache(maxsize=cache_size)(
            self._get_claim_context_impl
        )

        logger.info(f"EpistemicContextBuilder initialized with cache_size={cache_size}")

    def _run_query(self, query: str, params: Dict[str, Any]) -> List[Dict]:
        """Execute a Cypher query and return results."""
        with self.driver.session() as session:
            result = session.run(query, **params)
            return [dict(record) for record in result]

    def get_evidence_context(self, claim_id: str) -> EvidenceContext:
        """Get evidence support/refute context for a claim.

        Args:
            claim_id: The unique ID of the claim node

        Returns:
            EvidenceContext with support/refute counts and strengths
        """
        try:
            records = self._run_query(EVIDENCE_CONTEXT_QUERY, {'claim_id': claim_id})
            if not records:
                return EvidenceContext()

            record = records[0]
            return EvidenceContext(
                support_count=record.get('support_count', 0) or 0,
                refute_count=record.get('refute_count', 0) or 0,
                avg_support_strength=record.get('avg_support_strength'),
                max_support_strength=record.get('max_support_strength'),
                controversial_source_count=record.get('controversial_source_count', 0) or 0,
            )
        except Exception as e:
            logger.warning(f"Error fetching evidence context for {claim_id}: {e}")
            return EvidenceContext()

    def get_contradiction_context(self, claim_id: str) -> ContradictionContext:
        """Get contradiction context for a claim.

        Args:
            claim_id: The unique ID of the claim node

        Returns:
            ContradictionContext with contradiction count and resolution statuses
        """
        try:
            records = self._run_query(CONTRADICTION_CONTEXT_QUERY, {'claim_id': claim_id})
            if not records:
                return ContradictionContext()

            record = records[0]
            statuses = record.get('resolution_statuses', []) or []
            return ContradictionContext(
                count=record.get('contradiction_count', 0) or 0,
                resolution_statuses=statuses,
                has_unresolved='unresolved' in statuses or 'partial' in statuses,
            )
        except Exception as e:
            logger.warning(f"Error fetching contradiction context for {claim_id}: {e}")
            return ContradictionContext()

    def get_anomaly_context(self, claim_id: str) -> AnomalyContext:
        """Get anomaly context for a claim.

        Args:
            claim_id: The unique ID of the claim node

        Returns:
            AnomalyContext with anomaly count and severities
        """
        try:
            records = self._run_query(ANOMALY_CONTEXT_QUERY, {'claim_id': claim_id})
            if not records:
                return AnomalyContext()

            record = records[0]
            severities = record.get('severities', []) or []
            return AnomalyContext(
                count=record.get('anomaly_count', 0) or 0,
                severities=severities,
                has_critical='critical' in severities,
            )
        except Exception as e:
            logger.warning(f"Error fetching anomaly context for {claim_id}: {e}")
            return AnomalyContext()

    def get_robustness_score(self, claim_id: str) -> Optional[float]:
        """Get robustness score from SensitivityNode if available.

        Args:
            claim_id: The unique ID of the claim node

        Returns:
            Robustness score (0-1) or None if not available
        """
        try:
            records = self._run_query(ROBUSTNESS_QUERY, {'claim_id': claim_id})
            if records and records[0].get('robustness_score') is not None:
                return float(records[0]['robustness_score'])
            return None
        except Exception as e:
            logger.warning(f"Error fetching robustness score for {claim_id}: {e}")
            return None

    def _get_claim_context_impl(self, claim_id: str) -> EpistemicContext:
        """Internal implementation of get_claim_context (for caching).

        Note: This method is wrapped by lru_cache. The claim_id must be
        hashable (string).
        """
        evidence = self.get_evidence_context(claim_id)
        contradictions = self.get_contradiction_context(claim_id)
        anomalies = self.get_anomaly_context(claim_id)
        robustness = self.get_robustness_score(claim_id)

        context = EpistemicContext(
            claim_id=claim_id,
            evidence=evidence,
            contradictions=contradictions,
            anomalies=anomalies,
            robustness_score=robustness,
            max_allowed_confidence=0.5,  # Placeholder, computed next
        )

        # Compute the max allowed confidence
        context.max_allowed_confidence = compute_max_allowed_confidence(context)

        return context

    def get_claim_context(self, claim_id: str) -> EpistemicContext:
        """Get complete epistemic context for a claim (cached).

        This is the main entry point for reward computation. Results are
        cached per claim_id for efficiency during RL batch processing.

        Args:
            claim_id: The unique ID of the claim node

        Returns:
            Complete EpistemicContext with computed max_allowed_confidence
        """
        if not claim_id:
            logger.debug("Empty claim_id provided, returning default context")
            return EpistemicContext(claim_id="", max_allowed_confidence=0.5)

        return self._get_claim_context_cached(claim_id)

    def get_method_context(self, method_id: str) -> MethodContext:
        """Get epistemic context for a Method node.

        Used for method_justification task graph rewards.

        Args:
            method_id: The unique ID of the method node

        Returns:
            MethodContext with validity conditions, limitations, etc.
        """
        if not method_id:
            logger.debug("Empty method_id provided, returning default context")
            return MethodContext(method_id="", max_allowed_confidence=0.5)

        try:
            records = self._run_query(METHOD_CONTEXT_QUERY, {'method_id': method_id})
            if not records:
                logger.debug(f"No Method node found with id={method_id}")
                return MethodContext(method_id=method_id, max_allowed_confidence=0.5)

            record = records[0]

            # Parse validity_conditions and limitations (may be strings or lists)
            validity_conditions = record.get('validity_conditions', []) or []
            if isinstance(validity_conditions, str):
                validity_conditions = [v.strip() for v in validity_conditions.split(',') if v.strip()]

            limitations = record.get('limitations', []) or []
            if isinstance(limitations, str):
                limitations = [l.strip() for l in limitations.split(',') if l.strip()]

            context = MethodContext(
                method_id=method_id,
                validity_conditions=validity_conditions,
                limitations=limitations,
                parameter_sensitivity=record.get('parameter_sensitivity', []) or [],
                experiments_using=record.get('experiments_using', 0) or 0,
                design_types=record.get('design_types', []) or [],
                has_documented_limitations=len(limitations) > 0,
                max_allowed_confidence=0.5,  # Placeholder
            )

            # Compute max allowed confidence
            context.max_allowed_confidence = compute_method_max_confidence(context)

            return context

        except Exception as e:
            logger.warning(f"Error fetching method context for {method_id}: {e}")
            return MethodContext(method_id=method_id, max_allowed_confidence=0.5)

    def get_mechanism_context(self, mechanism_id: str) -> MechanismContext:
        """Get epistemic context for a Mechanism node.

        Used for mechanism_support task graph rewards.

        Args:
            mechanism_id: The unique ID of the mechanism node

        Returns:
            MechanismContext with component count, interactions, etc.
        """
        if not mechanism_id:
            logger.debug("Empty mechanism_id provided, returning default context")
            return MechanismContext(mechanism_id="", max_allowed_confidence=0.5)

        try:
            records = self._run_query(MECHANISM_CONTEXT_QUERY, {'mechanism_id': mechanism_id})
            if not records:
                logger.debug(f"No Mechanism node found with id={mechanism_id}")
                return MechanismContext(mechanism_id=mechanism_id, max_allowed_confidence=0.5)

            record = records[0]

            # Parse documented_interactions (may be string or list)
            interactions = record.get('documented_interactions', []) or []
            if isinstance(interactions, str):
                interactions = [i.strip() for i in interactions.split(',') if i.strip()]

            context = MechanismContext(
                mechanism_id=mechanism_id,
                component_count=record.get('component_count', 0) or 0,
                documented_interactions=interactions,
                evidence_count=record.get('evidence_count', 0) or 0,
                has_complete_pathway=record.get('has_complete_pathway', False) or False,
                level=record.get('level', 'unknown') or 'unknown',
                max_allowed_confidence=0.5,  # Placeholder
            )

            # Compute max allowed confidence
            context.max_allowed_confidence = compute_mechanism_max_confidence(context)

            return context

        except Exception as e:
            logger.warning(f"Error fetching mechanism context for {mechanism_id}: {e}")
            return MechanismContext(mechanism_id=mechanism_id, max_allowed_confidence=0.5)

    def clear_cache(self):
        """Clear the LRU cache. Useful between RL runs."""
        self._get_claim_context_cached.cache_clear()
        logger.info("Epistemic context cache cleared")

    def cache_info(self) -> Dict[str, int]:
        """Get cache statistics.

        Returns:
            Dict with hits, misses, maxsize, currsize
        """
        info = self._get_claim_context_cached.cache_info()
        return {
            'hits': info.hits,
            'misses': info.misses,
            'maxsize': info.maxsize,
            'currsize': info.currsize,
        }


# =============================================================================
# CONVENIENCE FUNCTIONS
# =============================================================================

def create_builder_from_env() -> Optional[EpistemicContextBuilder]:
    """Create an EpistemicContextBuilder from environment variables.

    Requires NEO4J_URI, NEO4J_USERNAME, NEO4J_PASSWORD in environment.

    Returns:
        EpistemicContextBuilder or None if credentials not available
    """
    import os
    from neo4j import GraphDatabase

    uri = os.getenv('NEO4J_URI')
    username = os.getenv('NEO4J_USERNAME')
    password = os.getenv('NEO4J_PASSWORD')

    if not all([uri, username, password]):
        logger.warning("Neo4j credentials not found in environment")
        return None

    try:
        driver = GraphDatabase.driver(uri, auth=(username, password))
        return EpistemicContextBuilder(driver)
    except Exception as e:
        logger.error(f"Failed to create EpistemicContextBuilder: {e}")
        return None


# =============================================================================
# PHASE 3: GRAPH EDITING SUPPORT - Edge Context and Vector Search
# =============================================================================

@dataclass
class EdgeContext:
    """Context for a proposed edge between two nodes.

    Used by Phase 3 graph editing validators to check edge validity.

    Attributes:
        source_exists: Whether the source node exists
        target_exists: Whether the target node exists
        source_type: Label of the source node (Claim, Evidence, etc.)
        target_type: Label of the target node
        source_content: Content/description of the source node
        target_content: Content/description of the target node
        source_embedding: Embedding vector of source (if available)
        target_embedding: Embedding vector of target (if available)
        edge_exists: Whether this exact edge already exists
        existing_relations: List of existing relationships between these nodes
        semantic_similarity: Computed cosine similarity (if embeddings available)
    """
    source_exists: bool = False
    target_exists: bool = False
    source_type: Optional[str] = None
    target_type: Optional[str] = None
    source_content: Optional[str] = None
    target_content: Optional[str] = None
    source_embedding: Optional[List[float]] = None
    target_embedding: Optional[List[float]] = None
    edge_exists: bool = False
    existing_relations: List[Dict[str, Any]] = field(default_factory=list)
    semantic_similarity: Optional[float] = None


# Query for edge context (used by graph validators)
EDGE_CONTEXT_QUERY = """
// Get source node info
OPTIONAL MATCH (source {id: $source_id})
WITH source,
     CASE WHEN source IS NOT NULL THEN true ELSE false END AS source_exists,
     CASE WHEN source IS NOT NULL THEN labels(source)[0] ELSE null END AS source_type,
     CASE WHEN source IS NOT NULL THEN
         COALESCE(source.content, source.description, source.name, source.statement)
     ELSE null END AS source_content,
     source.embedding AS source_embedding

// Get target node info
OPTIONAL MATCH (target {id: $target_id})
WITH source, source_exists, source_type, source_content, source_embedding,
     target,
     CASE WHEN target IS NOT NULL THEN true ELSE false END AS target_exists,
     CASE WHEN target IS NOT NULL THEN labels(target)[0] ELSE null END AS target_type,
     CASE WHEN target IS NOT NULL THEN
         COALESCE(target.content, target.description, target.name, target.statement)
     ELSE null END AS target_content,
     target.embedding AS target_embedding

// Check if specific edge type exists
OPTIONAL MATCH (source)-[existing_edge]->(target)
WHERE source IS NOT NULL AND target IS NOT NULL AND type(existing_edge) = $rel_type

// Get all existing relationships between these nodes
OPTIONAL MATCH (source)-[any_rel]-(target)
WHERE source IS NOT NULL AND target IS NOT NULL

RETURN
    source_exists,
    source_type,
    source_content,
    source_embedding,
    target_exists,
    target_type,
    target_content,
    target_embedding,
    CASE WHEN existing_edge IS NOT NULL THEN true ELSE false END AS edge_exists,
    collect(DISTINCT {
        type: type(any_rel),
        direction: CASE WHEN startNode(any_rel) = source THEN 'outgoing' ELSE 'incoming' END,
        properties: properties(any_rel)
    }) AS existing_relations
"""


# Query to find similar nodes using vector indexes
VECTOR_SIMILARITY_QUERY = """
MATCH (source {id: $source_id})
WHERE source.embedding IS NOT NULL
CALL db.index.vector.queryNodes($index_name, $top_k, source.embedding)
YIELD node, score
WHERE node.id <> $source_id
RETURN node.id AS id,
       labels(node)[0] AS type,
       COALESCE(node.content, node.description, node.name, node.statement) AS content,
       score
ORDER BY score DESC
"""


# Query to find potential SUPPORTS edges (Evidence -> Claim)
POTENTIAL_SUPPORTS_QUERY = """
MATCH (c:Claim {id: $claim_id})
WHERE c.embedding IS NOT NULL
CALL db.index.vector.queryNodes('evidence_embedding', $top_k, c.embedding)
YIELD node AS evidence, score
WHERE NOT (evidence)-[:SUPPORTS|REFUTES]->(c)
RETURN evidence.id AS id,
       evidence.description AS description,
       evidence.evidence_type AS evidence_type,
       score
ORDER BY score DESC
"""


# Query to find potential CONTRADICTS edges (Claim <-> Claim)
POTENTIAL_CONTRADICTIONS_QUERY = """
MATCH (c:Claim {id: $claim_id})
WHERE c.embedding IS NOT NULL
CALL db.index.vector.queryNodes('claim_embedding', $top_k, c.embedding)
YIELD node AS other_claim, score
WHERE other_claim.id <> $claim_id
  AND NOT (c)-[:CONTRADICTS]-(other_claim)
  AND score > $min_similarity
RETURN other_claim.id AS id,
       other_claim.content AS content,
       other_claim.claim_type AS claim_type,
       score
ORDER BY score DESC
"""


def _compute_cosine_similarity(a: Optional[List[float]], b: Optional[List[float]]) -> Optional[float]:
    """Compute cosine similarity between two embedding vectors."""
    if a is None or b is None or len(a) != len(b):
        return None

    dot_product = sum(x * y for x, y in zip(a, b))
    norm_a = sum(x * x for x in a) ** 0.5
    norm_b = sum(x * x for x in b) ** 0.5

    if norm_a == 0 or norm_b == 0:
        return 0.0

    return dot_product / (norm_a * norm_b)


class EdgeContextBuilder:
    """Builder for edge context from Neo4j knowledge graph.

    Provides methods for Phase 3 graph editing validation:
    - Edge existence checking
    - Node type validation
    - Semantic similarity computation
    - Candidate edge discovery via vector search

    Attributes:
        driver: Neo4j driver instance
    """

    def __init__(self, driver):
        """Initialize the builder.

        Args:
            driver: Neo4j driver instance (from GraphDatabase.driver())
        """
        self.driver = driver
        logger.info("EdgeContextBuilder initialized for Phase 3 graph editing")

    def _run_query(self, query: str, params: Dict[str, Any]) -> List[Dict]:
        """Execute a Cypher query and return results."""
        with self.driver.session() as session:
            result = session.run(query, **params)
            return [dict(record) for record in result]

    def get_edge_context(
        self,
        source_id: str,
        target_id: str,
        relationship_type: str = ""
    ) -> EdgeContext:
        """Get context for a proposed edge.

        Retrieves information about source and target nodes, checks if
        the edge already exists, and computes semantic similarity if
        embeddings are available.

        Args:
            source_id: ID of the source node
            target_id: ID of the target node
            relationship_type: Optional relationship type to check for existence

        Returns:
            EdgeContext with node info, existence flags, and similarity
        """
        context = EdgeContext()

        try:
            records = self._run_query(
                EDGE_CONTEXT_QUERY,
                {
                    'source_id': source_id,
                    'target_id': target_id,
                    'rel_type': relationship_type or 'UNKNOWN'
                }
            )

            if not records:
                return context

            record = records[0]

            context.source_exists = record.get('source_exists', False)
            context.target_exists = record.get('target_exists', False)
            context.source_type = record.get('source_type')
            context.target_type = record.get('target_type')
            context.source_content = record.get('source_content')
            context.target_content = record.get('target_content')
            context.source_embedding = record.get('source_embedding')
            context.target_embedding = record.get('target_embedding')
            context.edge_exists = record.get('edge_exists', False)
            context.existing_relations = record.get('existing_relations', []) or []

            # Compute semantic similarity
            context.semantic_similarity = _compute_cosine_similarity(
                context.source_embedding,
                context.target_embedding
            )

        except Exception as e:
            logger.warning(f"Error fetching edge context: {e}")

        return context

    def check_edge_exists(
        self,
        source_id: str,
        target_id: str,
        relationship_type: str
    ) -> bool:
        """Check if an edge exists between two nodes.

        Args:
            source_id: ID of the source node
            target_id: ID of the target node
            relationship_type: Type of relationship to check

        Returns:
            True if edge exists, False otherwise
        """
        query = """
        MATCH (source {id: $source_id})-[r]->(target {id: $target_id})
        WHERE type(r) = $rel_type
        RETURN count(r) > 0 AS exists
        """
        try:
            records = self._run_query(
                query,
                {
                    'source_id': source_id,
                    'target_id': target_id,
                    'rel_type': relationship_type
                }
            )
            return records[0]['exists'] if records else False
        except Exception as e:
            logger.warning(f"Error checking edge existence: {e}")
            return False

    def get_node_embedding(self, node_id: str) -> Optional[List[float]]:
        """Get the embedding vector for a node.

        Args:
            node_id: ID of the node

        Returns:
            Embedding vector or None if not available
        """
        query = """
        MATCH (n {id: $node_id})
        RETURN n.embedding AS embedding
        """
        try:
            records = self._run_query(query, {'node_id': node_id})
            return records[0]['embedding'] if records else None
        except Exception as e:
            logger.warning(f"Error fetching embedding: {e}")
            return None

    def find_similar_nodes(
        self,
        node_id: str,
        index_name: str,
        top_k: int = 10
    ) -> List[Dict[str, Any]]:
        """Find nodes similar to the given node using vector search.

        Args:
            node_id: ID of the source node
            index_name: Name of the vector index to query
            top_k: Number of similar nodes to return

        Returns:
            List of dicts with id, type, content, and score
        """
        try:
            return self._run_query(
                VECTOR_SIMILARITY_QUERY,
                {
                    'source_id': node_id,
                    'index_name': index_name,
                    'top_k': top_k
                }
            )
        except Exception as e:
            logger.warning(f"Error finding similar nodes: {e}")
            return []

    def find_potential_supports(
        self,
        claim_id: str,
        top_k: int = 10
    ) -> List[Dict[str, Any]]:
        """Find Evidence nodes that might support a Claim.

        Uses vector similarity to find Evidence nodes semantically
        similar to the claim that don't already have SUPPORTS/REFUTES edges.

        Args:
            claim_id: ID of the Claim node
            top_k: Number of candidates to return

        Returns:
            List of dicts with id, description, evidence_type, and score
        """
        try:
            return self._run_query(
                POTENTIAL_SUPPORTS_QUERY,
                {'claim_id': claim_id, 'top_k': top_k}
            )
        except Exception as e:
            logger.warning(f"Error finding potential supports: {e}")
            return []

    def find_potential_contradictions(
        self,
        claim_id: str,
        top_k: int = 10,
        min_similarity: float = 0.6
    ) -> List[Dict[str, Any]]:
        """Find Claims that might contradict the given Claim.

        Uses vector similarity to find Claims with high semantic
        similarity (same topic area) that don't have existing
        CONTRADICTS relationships.

        Args:
            claim_id: ID of the Claim node
            top_k: Number of candidates to return
            min_similarity: Minimum similarity threshold

        Returns:
            List of dicts with id, content, claim_type, and score
        """
        try:
            return self._run_query(
                POTENTIAL_CONTRADICTIONS_QUERY,
                {
                    'claim_id': claim_id,
                    'top_k': top_k,
                    'min_similarity': min_similarity
                }
            )
        except Exception as e:
            logger.warning(f"Error finding potential contradictions: {e}")
            return []

    def apply_edge(
        self,
        source_id: str,
        target_id: str,
        relationship_type: str,
        properties: Dict[str, Any]
    ) -> bool:
        """Apply a new edge to the graph.

        CAUTION: This mutates the graph. Should only be called after
        validation passes and audit logging is complete.

        Args:
            source_id: ID of the source node
            target_id: ID of the target node
            relationship_type: Type of relationship to create
            properties: Properties to set on the relationship

        Returns:
            True if edge was created successfully
        """
        # Add creation metadata
        props = properties.copy()
        props['created_by'] = 'model_phase3'
        props['created_at'] = 'datetime()'

        props_str = ", ".join(f"{k}: ${k}" for k in props.keys())

        query = f"""
        MATCH (source {{id: $source_id}})
        MATCH (target {{id: $target_id}})
        CREATE (source)-[r:{relationship_type} {{{props_str}}}]->(target)
        RETURN r
        """

        params = {
            'source_id': source_id,
            'target_id': target_id,
            **props
        }

        try:
            records = self._run_query(query, params)
            success = len(records) > 0
            if success:
                logger.info(
                    f"Applied edge: {source_id} -[{relationship_type}]-> {target_id}"
                )
            return success
        except Exception as e:
            logger.error(f"Error applying edge: {e}")
            return False

    def revert_edge(
        self,
        source_id: str,
        target_id: str,
        relationship_type: str
    ) -> bool:
        """Revert (delete) a model-created edge.

        Only deletes edges created by Phase 3 (created_by = 'model_phase3').

        Args:
            source_id: ID of the source node
            target_id: ID of the target node
            relationship_type: Type of relationship to delete

        Returns:
            True if edge was deleted successfully
        """
        query = f"""
        MATCH (source {{id: $source_id}})-[r:{relationship_type}]->(target {{id: $target_id}})
        WHERE r.created_by = 'model_phase3'
        DELETE r
        RETURN count(r) AS deleted
        """

        try:
            records = self._run_query(
                query,
                {'source_id': source_id, 'target_id': target_id}
            )
            deleted = records[0]['deleted'] if records else 0
            if deleted > 0:
                logger.info(
                    f"Reverted edge: {source_id} -[{relationship_type}]-> {target_id}"
                )
            return deleted > 0
        except Exception as e:
            logger.error(f"Error reverting edge: {e}")
            return False


def create_edge_builder_from_env() -> Optional[EdgeContextBuilder]:
    """Create an EdgeContextBuilder from environment variables.

    Requires NEO4J_URI, NEO4J_USERNAME, NEO4J_PASSWORD in environment.

    Returns:
        EdgeContextBuilder or None if credentials not available
    """
    import os
    from neo4j import GraphDatabase

    uri = os.getenv('NEO4J_URI')
    username = os.getenv('NEO4J_USERNAME')
    password = os.getenv('NEO4J_PASSWORD')

    if not all([uri, username, password]):
        logger.warning("Neo4j credentials not found in environment")
        return None

    try:
        driver = GraphDatabase.driver(uri, auth=(username, password))
        return EdgeContextBuilder(driver)
    except Exception as e:
        logger.error(f"Failed to create EdgeContextBuilder: {e}")
        return None
