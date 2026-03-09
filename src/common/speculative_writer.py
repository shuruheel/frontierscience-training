"""
Phase 4: Speculative Layer Writer

Writes proposed nodes and edges to the speculative layer (shadow mode or Neo4j).

Features:
- In-memory shadow mode (default) - no Neo4j writes during training
- Marks all writes with agent_type='ai_system', status='proposed'
- Provides assimilation pipeline for approved proposals
- Tracks proposal lineage for audit
- Computes novelty via vector similarity

Usage:
    # Shadow mode (default)
    writer = SpeculativeLayerWriter(driver, shadow_mode=True)
    node_id = await writer.write_hypothesis(proposal, pressure_point_id)
    stats = writer.get_shadow_stats()
    writer.clear_shadow()

    # Live mode (post-training assimilation)
    writer = SpeculativeLayerWriter(driver, shadow_mode=False)
    node_id = await writer.write_hypothesis(proposal, pressure_point_id)
    await writer.assimilate_proposal(node_id)
"""

import uuid
import json
import re
import logging
from dataclasses import dataclass, field, asdict
from typing import List, Dict, Any, Optional, Set
from datetime import datetime
from collections import defaultdict

logger = logging.getLogger(__name__)

# Import Tinker for frozen critic
try:
    import tinker
    from tinker import types as tinker_types
    TINKER_AVAILABLE = True
except ImportError:
    TINKER_AVAILABLE = False

# Import proposal types
from src.discovery.environment import (
    HypothesisProposal,
    MechanismProposal,
    ExperimentProposal,
    SubQuestionProposal,
    RivalHypothesesProposal,
)

import time


# ==============================================================================
# Neo4j Query Retry Helper
# ==============================================================================

def neo4j_query_with_retry(
    driver,
    query: str,
    params: Dict[str, Any],
    max_retries: int = 3,
    retry_delay: float = 1.0,
) -> Optional[Any]:
    """
    Execute a Neo4j query with retry logic for transient connection failures.

    Args:
        driver: Neo4j driver instance
        query: Cypher query string
        params: Query parameters
        max_retries: Maximum retry attempts
        retry_delay: Delay between retries (seconds)

    Returns:
        Query result or None if all retries fail
    """
    if not driver:
        return None

    last_error = None
    for attempt in range(max_retries):
        try:
            with driver.session() as session:
                result = session.run(query, **params)
                # Consume result before session closes
                return list(result)
        except Exception as e:
            last_error = e
            error_msg = str(e).lower()
            # Retry on connection-related errors
            if any(x in error_msg for x in ['broken pipe', 'connection', 'routing', 'timeout']):
                if attempt < max_retries - 1:
                    logging.warning(f"Neo4j query failed (attempt {attempt + 1}/{max_retries}): {e}")
                    time.sleep(retry_delay * (attempt + 1))  # Exponential backoff
                    continue
            # Don't retry on other errors (e.g., query syntax)
            break

    logging.error(f"Neo4j query failed after {max_retries} attempts: {last_error}")
    return None


# ==============================================================================
# Speculative Node Data Classes
# ==============================================================================

@dataclass
class SpeculativeNode:
    """Base class for speculative layer nodes."""
    node_id: str
    node_type: str
    properties: Dict[str, Any]

    # Speculative layer metadata
    agent_type: str = "ai_system"
    proposal_status: str = "proposed"  # proposed, under_review, approved, rejected
    proposed_by_model: str = ""
    proposed_at_step: int = 0
    proposal_timestamp: str = ""
    discovery_task_type: str = ""
    target_pressure_point_id: str = ""
    novelty_score: float = 0.0
    grounding_score: float = 0.0
    review_status: str = "pending"


@dataclass
class SpeculativeEdge:
    """Edge in speculative layer."""
    source_id: str
    target_id: str
    relationship_type: str
    properties: Dict[str, Any] = field(default_factory=dict)


# ==============================================================================
# Discovery Context Builder (for reward computation)
# ==============================================================================

class DiscoveryContextBuilder:
    """
    Builds context from Neo4j for discovery reward computation.

    Queries:
    - Similar hypotheses (vector similarity)
    - Existing evidence for pressure point
    - Contradictions and anomalies
    - Subgraph connectivity
    """

    # NOTE: Vector similarity uses Neo4j 5.x vector index procedure
    # The hypothesis_embedding index must exist on Hypothesis nodes
    SIMILAR_HYPOTHESIS_QUERY = """
    CALL db.index.vector.queryNodes('hypothesis_embedding', $limit, $embedding)
    YIELD node AS h, score AS similarity
    WHERE h.id <> $exclude_id
      AND coalesce(h.agent_type, '') <> 'ai_system'
      AND similarity > $threshold
    RETURN h.id AS id, h.statement AS statement, similarity
    ORDER BY similarity DESC
    """

    PRESSURE_POINT_EVIDENCE_QUERY = """
    MATCH (pp {id: $pressure_point_id})
    WHERE coalesce(pp.agent_type, '') <> 'ai_system'
    OPTIONAL MATCH (e:Evidence)-[:SUPPORTS|REFUTES|ADDRESSES]->(pp)
      WHERE coalesce(e.agent_type, '') <> 'ai_system'
    OPTIONAL MATCH (e2:Evidence)-[:SUPPORTS|REFUTES]->(c:Claim)-[:ANOMALOUS_TO]->(pp)
      WHERE coalesce(e2.agent_type, '') <> 'ai_system'
    WITH pp,
         collect(DISTINCT e.id) AS direct_evidence,
         collect(DISTINCT e2.id) AS indirect_evidence
    RETURN
        pp.id AS id,
        direct_evidence,
        indirect_evidence,
        size(direct_evidence) + size(indirect_evidence) AS total_evidence_count
    """

    # Contradiction context: look for CONTRADICTS relationships
    CONTRADICTION_CONTEXT_QUERY = """
    MATCH (pp {id: $pressure_point_id})
    WHERE coalesce(pp.agent_type, '') <> 'ai_system'
    OPTIONAL MATCH (pp)-[:CONTRADICTS]-(other)
    OPTIONAL MATCH (c:Contradiction) WHERE (c)-[:CONTRADICTS]->(pp) OR (pp)-[:CONTRADICTS]->(c)
    RETURN
        count(DISTINCT c) AS contradiction_count,
        count(DISTINCT other) AS direct_contradicts_count
    """

    def __init__(self, driver, embedding_dim: int = 1536):
        self.driver = driver
        self.embedding_dim = embedding_dim
        self._cache = {}

    async def get_discovery_context(
        self,
        pressure_point_id: str,
        proposal_embedding: Optional[List[float]] = None,
        proposal_text: str = "",
        task_type: str = ""
    ) -> 'DiscoveryContext':
        """Build full discovery context for reward computation.

        Enhanced to support graph-constrained novelty:
        - Tracks whether proposal addresses OpenQuestion or Anomaly
        - Computes coverage metrics for OpenQuestions and Anomalies
        - Checks for subgraph bridging
        - Detects contradiction acknowledgment in proposal text
        - Traces parent OQ/Anomaly for Hypothesis-based tasks (experiment_design, rival_hypothesis_generation)
        """
        from src.discovery.rewards import DiscoveryContext

        context = DiscoveryContext(pressure_point_id=pressure_point_id)

        if not self.driver:
            return context

        # Get pressure point details
        pp_details = self._get_pressure_point_details(pressure_point_id)
        context.pressure_point_type = pp_details.get('type', '')
        context.pressure_point_importance = pp_details.get('importance', 0.5)
        context.pressure_point_severity = pp_details.get('severity', '')
        context.domain = pp_details.get('domain', '')

        # =====================================================================
        # Determine if addressing OpenQuestion or Anomaly
        # For experiment_design and rival_hypothesis_generation, trace parent
        # =====================================================================
        pp_type = context.pressure_point_type.lower()
        if pp_type in ['openquestion', 'open_question']:
            context.addresses_open_question = True
            context.open_question_importance = context.pressure_point_importance
        elif pp_type == 'anomaly':
            context.addresses_anomaly = True
            context.anomaly_severity = context.pressure_point_severity
        elif pp_type == 'hypothesis' and task_type in ['experiment_design', 'rival_hypothesis_generation']:
            # Trace parent OQ/Anomaly from the Hypothesis
            parent_info = self._get_hypothesis_parent(pressure_point_id)
            if parent_info:
                parent_type = parent_info.get('type', '').lower()
                if parent_type in ['openquestion', 'open_question']:
                    context.addresses_open_question = True
                    context.open_question_importance = parent_info.get('importance', 0.5)
                elif parent_type == 'anomaly':
                    context.addresses_anomaly = True
                    context.anomaly_severity = parent_info.get('severity', '')

        # =====================================================================
        # Get similar content (if embedding provided)
        # =====================================================================
        if proposal_embedding:
            similar = self._find_similar_hypotheses(proposal_embedding)
            context.similar_hypotheses = similar
            if similar:
                context.max_similarity_to_existing = similar[0].get('similarity', 0.0)
                context.embedding_similarity = similar[0].get('similarity', 0.0)

        # =====================================================================
        # Get evidence context
        # =====================================================================
        evidence = self._get_evidence_context(pressure_point_id)
        context.existing_evidence_ids = evidence.get('evidence_ids', [])
        context.supporting_evidence_count = evidence.get('support_count', 0)
        context.contradicting_evidence_count = evidence.get('contradict_count', 0)

        # =====================================================================
        # Get contradiction context
        # =====================================================================
        contradictions = self._get_contradiction_context(pressure_point_id)
        context.has_contradictions = contradictions.get('has_contradictions', False)

        # =====================================================================
        # NEW: Check if proposal acknowledges contradictions
        # =====================================================================
        if proposal_text and context.has_contradictions:
            context.acknowledges_contradiction = self._check_acknowledges_contradiction(proposal_text)

        # =====================================================================
        # NEW: Get coverage metrics (fraction of OQs/Anomalies with hypotheses)
        # =====================================================================
        coverage = self._get_coverage_metrics()
        context.open_question_coverage = coverage.get('open_question_coverage', 0.0)
        context.anomaly_coverage = coverage.get('anomaly_coverage', 0.0)

        # =====================================================================
        # NEW: Check for subgraph bridging
        # =====================================================================
        if proposal_embedding:
            context.bridges_subgraphs = self._check_bridges_subgraphs(
                pressure_point_id, proposal_embedding
            )

        # =====================================================================
        # NEW: Get competing hypotheses (for discriminating test detection)
        # =====================================================================
        context.competing_hypotheses = self._get_competing_hypotheses(pressure_point_id)
        if context.competing_hypotheses and len(context.competing_hypotheses) > 1:
            # Check if proposal provides discriminating test
            if proposal_text:
                context.has_discriminating_test = self._check_discriminating_test(
                    proposal_text, context.competing_hypotheses
                )

        return context

    def _check_acknowledges_contradiction(self, proposal_text: str) -> bool:
        """Check if proposal text acknowledges contradictions."""
        contradiction_markers = [
            'however', 'although', 'despite', 'contradiction', 'conflict',
            'contrary', 'nevertheless', 'nonetheless', 'while some', 'while others',
            'on the other hand', 'in contrast', 'conversely', 'disagree',
            'opposing', 'alternative view', 'competing explanation'
        ]
        text_lower = proposal_text.lower()
        return any(marker in text_lower for marker in contradiction_markers)

    def _get_coverage_metrics(self) -> Dict[str, float]:
        """Get coverage metrics for OpenQuestions and Anomalies.

        Returns fraction of each with at least one associated hypothesis/explanation.
        Uses schema-compliant relationship types: ADDRESSES for hypotheses addressing questions.
        """
        if not self.driver:
            return {'open_question_coverage': 0.0, 'anomaly_coverage': 0.0}

        # Query OpenQuestion coverage: hypotheses that ADDRESSES open questions
        oq_query = """
        MATCH (oq:OpenQuestion)
        WHERE coalesce(oq.agent_type, '') <> 'ai_system'
        WITH count(oq) AS total_oq
        OPTIONAL MATCH (h:Hypothesis)-[:ADDRESSES]->(oq2:OpenQuestion)
        WHERE coalesce(oq2.agent_type, '') <> 'ai_system'
          AND coalesce(h.agent_type, '') <> 'ai_system'
        WITH total_oq, count(DISTINCT oq2) AS oq_with_hyp
        RETURN total_oq, oq_with_hyp,
               CASE WHEN total_oq > 0 THEN toFloat(oq_with_hyp) / total_oq ELSE 0.0 END AS oq_coverage
        """

        # Query Anomaly coverage: mechanisms/hypotheses that address anomalies via ANOMALOUS_TO
        anomaly_query = """
        MATCH (a:Anomaly)
        WHERE coalesce(a.agent_type, '') <> 'ai_system'
        WITH count(a) AS total_anomaly
        OPTIONAL MATCH (h)-[:ADDRESSES]->(a2:Anomaly)
        WHERE coalesce(a2.agent_type, '') <> 'ai_system'
          AND coalesce(h.agent_type, '') <> 'ai_system'
        WITH total_anomaly, count(DISTINCT a2) AS anomaly_with_exp
        RETURN total_anomaly, anomaly_with_exp,
               CASE WHEN total_anomaly > 0 THEN toFloat(anomaly_with_exp) / total_anomaly ELSE 0.0 END AS anomaly_coverage
        """

        oq_coverage = 0.0
        anomaly_coverage = 0.0

        try:
            with self.driver.session() as session:
                oq_result = session.run(oq_query)
                oq_record = oq_result.single()
                if oq_record:
                    oq_coverage = float(oq_record.get('oq_coverage', 0.0) or 0.0)

                anomaly_result = session.run(anomaly_query)
                anomaly_record = anomaly_result.single()
                if anomaly_record:
                    anomaly_coverage = float(anomaly_record.get('anomaly_coverage', 0.0) or 0.0)
        except Exception as e:
            logger.debug(f"Failed to get coverage metrics: {e}")

        return {'open_question_coverage': oq_coverage, 'anomaly_coverage': anomaly_coverage}

    def _check_bridges_subgraphs(
        self,
        pressure_point_id: str,
        proposal_embedding: List[float]
    ) -> bool:
        """Check if proposal would bridge previously unconnected subgraphs.

        A proposal bridges subgraphs if it connects concepts/evidence from
        different clusters that don't have direct paths between them.

        Uses APOC for subgraph traversal and Neo4j vector index for similarity.
        """
        if not self.driver or not proposal_embedding:
            return False

        # First, get the pressure point's connected component using APOC
        component_query = """
        MATCH (pp {id: $pressure_point_id})
        CALL apoc.path.subgraphNodes(pp, {maxLevel: 3}) YIELD node AS connected
        RETURN collect(DISTINCT connected.id) AS pp_component
        """

        # Then use vector index to find similar hypotheses
        similarity_query = """
        CALL db.index.vector.queryNodes('hypothesis_embedding', $limit, $embedding)
        YIELD node AS h, score AS similarity
        WHERE coalesce(h.agent_type, '') <> 'ai_system'
          AND similarity > 0.5
          AND NOT h.id IN $component_ids
        RETURN count(h) > 0 AS bridges
        """

        try:
            with self.driver.session() as session:
                # Get component IDs first
                component_result = session.run(component_query, pressure_point_id=pressure_point_id)
                component_record = component_result.single()
                component_ids = component_record.get('pp_component', []) if component_record else []

                # Then check for bridging hypotheses
                result = session.run(
                    similarity_query,
                    embedding=proposal_embedding,
                    limit=20,
                    component_ids=component_ids
                )
                record = result.single()
                if record:
                    return bool(record.get('bridges', False))
        except Exception as e:
            # APOC might not be available, use simpler heuristic
            logger.debug(f"Subgraph bridging check failed (APOC not available?): {e}")
            return self._simple_bridge_check(pressure_point_id, proposal_embedding)

        return False

    def _simple_bridge_check(
        self,
        pressure_point_id: str,
        proposal_embedding: List[float]
    ) -> bool:
        """Simple heuristic for subgraph bridging without APOC.

        Uses Neo4j vector index for similarity search.
        """
        if not self.driver:
            return False

        # First get neighbors of the pressure point
        neighbor_query = """
        MATCH (pp {id: $pressure_point_id})-[*1..2]-(neighbor)
        RETURN collect(DISTINCT neighbor.id) AS neighbors
        """

        # Then use vector index to find similar hypotheses not in neighbors
        similarity_query = """
        CALL db.index.vector.queryNodes('hypothesis_embedding', $limit, $embedding)
        YIELD node AS h, score AS similarity
        WHERE coalesce(h.agent_type, '') <> 'ai_system'
          AND similarity > 0.6
          AND NOT h.id IN $neighbor_ids
        RETURN count(h) > 0 AS potential_bridge
        """

        try:
            with self.driver.session() as session:
                # Get neighbor IDs first
                neighbor_result = session.run(neighbor_query, pressure_point_id=pressure_point_id)
                neighbor_record = neighbor_result.single()
                neighbor_ids = neighbor_record.get('neighbors', []) if neighbor_record else []

                # Then check for bridging hypotheses
                result = session.run(
                    similarity_query,
                    embedding=proposal_embedding,
                    limit=20,
                    neighbor_ids=neighbor_ids
                )
                record = result.single()
                if record:
                    return bool(record.get('potential_bridge', False))
        except Exception:
            pass

        return False

    def _get_competing_hypotheses(self, pressure_point_id: str) -> List[Dict[str, Any]]:
        """Get hypotheses that compete to explain the same pressure point.

        Uses ADDRESSES relationship (schema-compliant) to find hypotheses
        that address the same OpenQuestion, Anomaly, or other pressure point.
        """
        if not self.driver:
            return []

        query = """
        MATCH (pp {id: $pressure_point_id})<-[:ADDRESSES]-(h:Hypothesis)
        WHERE coalesce(h.agent_type, '') <> 'ai_system'
        RETURN h.id AS id, h.statement AS statement
        LIMIT 5
        """

        try:
            with self.driver.session() as session:
                result = session.run(query, pressure_point_id=pressure_point_id)
                return [dict(r) for r in result]
        except Exception:
            pass

        return []

    def _check_discriminating_test(
        self,
        proposal_text: str,
        competing_hypotheses: List[Dict[str, Any]]
    ) -> bool:
        """Check if proposal suggests a test that discriminates between competing hypotheses."""
        if not competing_hypotheses:
            return False

        text_lower = proposal_text.lower()

        # Check for discriminating test markers
        discriminating_markers = [
            'distinguish between', 'differentiate', 'discriminate',
            'if hypothesis a', 'if hypothesis b', 'whereas hypothesis',
            'would predict', 'in contrast to', 'unlike the alternative',
            'critical test', 'decisive experiment', 'falsify',
            'expected if', 'expected under', 'diagnostic'
        ]

        has_discriminating_language = any(marker in text_lower for marker in discriminating_markers)

        # Also check if multiple hypothesis terms are mentioned
        hyp_mentions = 0
        for hyp in competing_hypotheses[:3]:
            statement = hyp.get('statement', '').lower()
            key_terms = [t for t in statement.split() if len(t) > 4][:3]
            if any(term in text_lower for term in key_terms):
                hyp_mentions += 1

        return has_discriminating_language or hyp_mentions >= 2

    def _get_pressure_point_details(self, pp_id: str) -> Dict[str, Any]:
        """Get pressure point details from graph."""
        if not self.driver:
            return {}

        query = """
    MATCH (pp {id: $pp_id})
    WHERE coalesce(pp.agent_type, '') <> 'ai_system'
    RETURN
        labels(pp)[0] AS type,
        COALESCE(pp.importance, pp.severity, 0.5) AS importance,
            COALESCE(pp.severity, '') AS severity,
            COALESCE(pp.domain, '') AS domain
        """
        try:
            with self.driver.session() as session:
                result = session.run(query, pp_id=pp_id)
                record = result.single()
                if record:
                    return dict(record)
        except Exception as e:
            logger.debug(f"Failed to get pressure point info for {pp_id}: {e}")
        return {}

    def _get_hypothesis_parent(self, hypothesis_id: str) -> Optional[Dict[str, Any]]:
        """Trace back from a Hypothesis to its parent OpenQuestion or Anomaly.

        For experiment_design and rival_hypothesis_generation tasks, the pressure
        point is a Hypothesis. We need to find what OQ/Anomaly that hypothesis
        addresses to give proper graph-constrained novelty bonuses.

        Uses ADDRESSES relationship (schema-compliant).
        """
        if not self.driver:
            return None

        query = """
        MATCH (h:Hypothesis {id: $hypothesis_id})-[:ADDRESSES]->(parent)
        WHERE coalesce(h.agent_type, '') <> 'ai_system'
          AND coalesce(parent.agent_type, '') <> 'ai_system'
          AND (parent:OpenQuestion OR parent:Anomaly)
        RETURN
            labels(parent)[0] AS type,
            COALESCE(parent.importance, parent.severity, 0.5) AS importance,
            COALESCE(parent.severity, '') AS severity,
            parent.id AS id
        LIMIT 1
        """

        try:
            with self.driver.session() as session:
                result = session.run(query, hypothesis_id=hypothesis_id)
                record = result.single()
                if record:
                    return dict(record)
        except Exception as e:
            logger.debug(f"Failed to get hypothesis parent for {hypothesis_id}: {e}")

        return None

    def _find_similar_hypotheses(
        self,
        embedding: List[float],
        threshold: float = 0.5,
        limit: int = 5
    ) -> List[Dict[str, Any]]:
        """Find similar hypotheses via vector similarity."""
        if not self.driver or not embedding:
            return []

        result = neo4j_query_with_retry(
            self.driver,
            self.SIMILAR_HYPOTHESIS_QUERY,
            {'embedding': embedding, 'exclude_id': '', 'threshold': threshold, 'limit': limit},
        )
        if result is None:
            return []
        return [dict(r) for r in result]

    def _get_evidence_context(self, pp_id: str) -> Dict[str, Any]:
        """Get evidence context for pressure point."""
        if not self.driver:
            return {'evidence_ids': [], 'support_count': 0, 'contradict_count': 0}

        result = neo4j_query_with_retry(
            self.driver,
            self.PRESSURE_POINT_EVIDENCE_QUERY,
            {'pressure_point_id': pp_id},
        )
        if result and len(result) > 0:
            record = result[0]
            direct = record.get('direct_evidence', []) or []
            indirect = record.get('indirect_evidence', []) or []
            return {
                'evidence_ids': list(set(direct + indirect)),
                'support_count': len(direct) + len(indirect),
                'contradict_count': 0,  # Would need separate query
            }
        return {'evidence_ids': [], 'support_count': 0, 'contradict_count': 0}

    def _get_contradiction_context(self, pp_id: str) -> Dict[str, Any]:
        """Get contradiction context."""
        if not self.driver:
            return {'has_contradictions': False}

        result = neo4j_query_with_retry(
            self.driver,
            self.CONTRADICTION_CONTEXT_QUERY,
            {'pressure_point_id': pp_id},
        )
        if result and len(result) > 0:
            record = result[0]
            con_count = record.get('contradiction_count', 0) or 0
            direct_count = record.get('direct_contradicts_count', 0) or 0
            return {
                'has_contradictions': (con_count + direct_count) > 0,
                'contradiction_count': con_count,
            }
        return {'has_contradictions': False}


# ==============================================================================
# Speculative Layer Writer
# ==============================================================================

class SpeculativeLayerWriter:
    """
    Writes proposals to speculative layer.

    Shadow mode (default): In-memory only, no Neo4j writes
    Live mode: Writes to Neo4j with speculative metadata
    """

    def __init__(
        self,
        driver=None,
        model_checkpoint: str = "",
        training_step: int = 0,
        shadow_mode: bool = True,
        diversity_window: int = 100,
        diversity_threshold: float = 0.80,
    ):
        """Initialize writer.

        Args:
            driver: Neo4j driver (optional if shadow_mode=True)
            model_checkpoint: Model checkpoint name for provenance
            training_step: Current training step for provenance
            shadow_mode: If True, store in memory only (no Neo4j writes)
            diversity_window: Number of recent embeddings to track for diversity
            diversity_threshold: Similarity threshold above which diversity penalty applies
        """
        self.driver = driver
        self.model_checkpoint = model_checkpoint
        self.training_step = training_step
        self.shadow_mode = shadow_mode
        self.diversity_window = diversity_window
        self.diversity_threshold = diversity_threshold

        # Shadow graph storage
        self._shadow_nodes: Dict[str, SpeculativeNode] = {}
        self._shadow_edges: List[SpeculativeEdge] = []

        # Diversity tracking - store recent proposal embeddings
        self._recent_embeddings: List[List[float]] = []
        self._recent_texts: List[str] = []  # For fallback text comparison

        # Tracking
        self._write_count = 0
        self._by_task_type: Dict[str, int] = defaultdict(int)
        self._by_node_type: Dict[str, int] = defaultdict(int)

        # Graph-based metrics tracking (reset on clear_shadow)
        self._graph_metrics = {
            # Context availability
            'context_available': 0,
            'context_unavailable': 0,
            # Graph-constrained novelty
            'addresses_open_question': 0,
            'addresses_anomaly': 0,
            'embedding_similarity_nonzero': 0,
            'bridges_subgraphs': 0,
            # Grounding
            'has_contradictions': 0,
            'has_supporting_evidence': 0,
            # Diversity
            'diversity_penalties_applied': 0,
            'diversity_checks': 0,
            # Embedding stats
            'embedding_similarities': [],  # Store actual values for stats
        }

    def update_training_step(self, step: int):
        """Update current training step."""
        self.training_step = step

    # --------------------------------------------------------------------------
    # Graph Metrics Tracking
    # --------------------------------------------------------------------------

    def track_context_metrics(self, context: Optional[Any]):
        """Track graph-based context metrics for eval reporting.

        Call this for each proposal processed to track:
        - Whether context was available
        - Graph-constrained novelty features used
        - Grounding features used
        """
        if context is None:
            self._graph_metrics['context_unavailable'] += 1
            return

        self._graph_metrics['context_available'] += 1

        # Track novelty features
        if getattr(context, 'addresses_open_question', False):
            self._graph_metrics['addresses_open_question'] += 1
        if getattr(context, 'addresses_anomaly', False):
            self._graph_metrics['addresses_anomaly'] += 1
        if getattr(context, 'bridges_subgraphs', False):
            self._graph_metrics['bridges_subgraphs'] += 1

        # Track embedding similarity
        emb_sim = getattr(context, 'embedding_similarity', 0.0)
        if emb_sim > 0:
            self._graph_metrics['embedding_similarity_nonzero'] += 1
            self._graph_metrics['embedding_similarities'].append(emb_sim)

        # Track grounding features
        if getattr(context, 'has_contradictions', False):
            self._graph_metrics['has_contradictions'] += 1
        if getattr(context, 'supporting_evidence_count', 0) > 0:
            self._graph_metrics['has_supporting_evidence'] += 1

    def track_diversity_check(self, is_diverse: bool):
        """Track diversity check result."""
        self._graph_metrics['diversity_checks'] += 1
        if not is_diverse:
            self._graph_metrics['diversity_penalties_applied'] += 1

    def get_graph_metrics(self) -> Dict[str, Any]:
        """Get graph-based metrics for eval reporting."""
        total = self._graph_metrics['context_available'] + self._graph_metrics['context_unavailable']
        if total == 0:
            return {'no_proposals': True}

        ctx_available = self._graph_metrics['context_available']
        emb_sims = self._graph_metrics['embedding_similarities']

        metrics = {
            # Context availability
            'context_rate': ctx_available / total if total > 0 else 0.0,
            # Graph-constrained novelty rates (as % of proposals with context)
            'addresses_oq_rate': self._graph_metrics['addresses_open_question'] / ctx_available if ctx_available > 0 else 0.0,
            'addresses_anomaly_rate': self._graph_metrics['addresses_anomaly'] / ctx_available if ctx_available > 0 else 0.0,
            'embedding_sim_active_rate': self._graph_metrics['embedding_similarity_nonzero'] / ctx_available if ctx_available > 0 else 0.0,
            'bridges_subgraphs_rate': self._graph_metrics['bridges_subgraphs'] / ctx_available if ctx_available > 0 else 0.0,
            # Grounding rates
            'has_contradictions_rate': self._graph_metrics['has_contradictions'] / ctx_available if ctx_available > 0 else 0.0,
            'has_evidence_rate': self._graph_metrics['has_supporting_evidence'] / ctx_available if ctx_available > 0 else 0.0,
            # Diversity
            'diversity_penalty_rate': self._graph_metrics['diversity_penalties_applied'] / self._graph_metrics['diversity_checks'] if self._graph_metrics['diversity_checks'] > 0 else 0.0,
        }

        # Embedding similarity stats
        if emb_sims:
            metrics['embedding_sim_mean'] = sum(emb_sims) / len(emb_sims)
            metrics['embedding_sim_max'] = max(emb_sims)

        return metrics

    def _reset_graph_metrics(self):
        """Reset graph metrics for new eval period."""
        self._graph_metrics = {
            'context_available': 0,
            'context_unavailable': 0,
            'addresses_open_question': 0,
            'addresses_anomaly': 0,
            'embedding_similarity_nonzero': 0,
            'bridges_subgraphs': 0,
            'has_contradictions': 0,
            'has_supporting_evidence': 0,
            'diversity_penalties_applied': 0,
            'diversity_checks': 0,
            'embedding_similarities': [],
        }

    # --------------------------------------------------------------------------
    # Diversity Tracking Methods
    # --------------------------------------------------------------------------

    def check_diversity(
        self,
        proposal_embedding: Optional[List[float]] = None,
        proposal_text: str = ""
    ) -> Dict[str, Any]:
        """Check if a proposal is sufficiently diverse from recent proposals.

        Args:
            proposal_embedding: Embedding vector for the proposal
            proposal_text: Fallback text if no embedding

        Returns:
            Dict with:
            - is_diverse: bool - True if passes diversity threshold
            - max_similarity: float - Highest similarity to recent proposals
            - penalty: float - Suggested penalty (0.0 if diverse)
        """
        if not self._recent_embeddings and not self._recent_texts:
            return {'is_diverse': True, 'max_similarity': 0.0, 'penalty': 0.0}

        max_similarity = 0.0

        if proposal_embedding and self._recent_embeddings:
            # Compute cosine similarity with recent embeddings
            for recent_emb in self._recent_embeddings:
                similarity = self._cosine_similarity(proposal_embedding, recent_emb)
                max_similarity = max(max_similarity, similarity)
        elif proposal_text and self._recent_texts:
            # Fallback: simple word overlap similarity
            proposal_words = set(proposal_text.lower().split())
            for recent_text in self._recent_texts:
                recent_words = set(recent_text.lower().split())
                if proposal_words and recent_words:
                    overlap = len(proposal_words & recent_words)
                    union = len(proposal_words | recent_words)
                    similarity = overlap / union if union > 0 else 0.0
                    max_similarity = max(max_similarity, similarity)

        is_diverse = max_similarity < self.diversity_threshold
        penalty = 0.0 if is_diverse else (max_similarity - self.diversity_threshold) * 0.5

        return {
            'is_diverse': is_diverse,
            'max_similarity': max_similarity,
            'penalty': penalty,
        }

    def update_diversity_window(
        self,
        proposal_embedding: Optional[List[float]] = None,
        proposal_text: str = ""
    ):
        """Add a proposal to the diversity tracking window.

        Args:
            proposal_embedding: Embedding vector for the proposal
            proposal_text: Text of the proposal
        """
        if proposal_embedding:
            self._recent_embeddings.append(proposal_embedding)
            if len(self._recent_embeddings) > self.diversity_window:
                self._recent_embeddings.pop(0)

        if proposal_text:
            # Store first 500 chars for text comparison
            self._recent_texts.append(proposal_text[:500])
            if len(self._recent_texts) > self.diversity_window:
                self._recent_texts.pop(0)

    def _cosine_similarity(self, vec1: List[float], vec2: List[float]) -> float:
        """Compute cosine similarity between two vectors."""
        if len(vec1) != len(vec2):
            return 0.0

        dot_product = sum(a * b for a, b in zip(vec1, vec2))
        norm1 = sum(a * a for a in vec1) ** 0.5
        norm2 = sum(b * b for b in vec2) ** 0.5

        if norm1 == 0 or norm2 == 0:
            return 0.0

        return dot_product / (norm1 * norm2)

    def get_diversity_stats(self) -> Dict[str, Any]:
        """Get diversity tracking statistics."""
        return {
            'tracked_embeddings': len(self._recent_embeddings),
            'tracked_texts': len(self._recent_texts),
            'window_size': self.diversity_window,
            'threshold': self.diversity_threshold,
        }

    # --------------------------------------------------------------------------
    # Write Methods (Shadow or Live)
    # --------------------------------------------------------------------------

    async def write_hypothesis(
        self,
        proposal: HypothesisProposal,
        pressure_point_id: str,
        novelty_score: float = 0.0,
        grounding_score: float = 0.0,
    ) -> str:
        """Write hypothesis proposal to speculative layer.

        Returns:
            Node ID of created hypothesis
        """
        node_id = f"hyp_spec_{uuid.uuid4().hex[:12]}"

        properties = {
            'statement': proposal.statement,
            'hypothesis_type': proposal.hypothesis_type,
            'status': 'proposed',
            'predicted_observations': proposal.predicted_observations,
            'testability_reasoning': proposal.testability_reasoning,
            'novelty_justification': proposal.novelty_justification,
            'grounding_evidence_ids': proposal.grounding_evidence_ids,
            'confidence': proposal.confidence,
        }

        node = SpeculativeNode(
            node_id=node_id,
            node_type='Hypothesis',
            properties=properties,
            agent_type='ai_system',
            proposal_status='proposed',
            proposed_by_model=self.model_checkpoint,
            proposed_at_step=self.training_step,
            proposal_timestamp=datetime.now().isoformat(),
            discovery_task_type='hypothesis_proposal',
            target_pressure_point_id=pressure_point_id,
            novelty_score=novelty_score,
            grounding_score=grounding_score,
            review_status='pending',
        )

        if self.shadow_mode:
            self._shadow_nodes[node_id] = node
        else:
            await self._write_to_neo4j(node, pressure_point_id, 'ADDRESSES')

        self._track_write('hypothesis_proposal', 'Hypothesis')
        return node_id

    async def write_mechanism(
        self,
        proposal: MechanismProposal,
        anomaly_id: str,
        novelty_score: float = 0.0,
        grounding_score: float = 0.0,
    ) -> str:
        """Write mechanism proposal to speculative layer."""
        node_id = f"mech_spec_{uuid.uuid4().hex[:12]}"

        properties = {
            'name': proposal.name,
            'description': proposal.description,
            'components': proposal.components,
            'interactions': proposal.interactions,
            'level': proposal.level,
            'input': proposal.input,
            'output': proposal.output,
            'distinguishing_predictions': proposal.distinguishing_predictions,
            'confidence': proposal.confidence,
        }

        node = SpeculativeNode(
            node_id=node_id,
            node_type='Mechanism',
            properties=properties,
            agent_type='ai_system',
            proposal_status='proposed',
            proposed_by_model=self.model_checkpoint,
            proposed_at_step=self.training_step,
            proposal_timestamp=datetime.now().isoformat(),
            discovery_task_type='mechanism_proposal',
            target_pressure_point_id=anomaly_id,
            novelty_score=novelty_score,
            grounding_score=grounding_score,
            review_status='pending',
        )

        if self.shadow_mode:
            self._shadow_nodes[node_id] = node
        else:
            await self._write_to_neo4j(node, anomaly_id, 'PROPOSED_TO_EXPLAIN')

        self._track_write('mechanism_proposal', 'Mechanism')
        return node_id

    async def write_experiment(
        self,
        proposal: ExperimentProposal,
        hypothesis_id: str,
        novelty_score: float = 0.0,
        grounding_score: float = 0.0,
    ) -> str:
        """Write experiment proposal to speculative layer."""
        node_id = f"exp_spec_{uuid.uuid4().hex[:12]}"

        properties = {
            'name': proposal.name,
            'description': proposal.description,
            'design_type': proposal.design_type,
            'variables_manipulated': proposal.variables_manipulated,
            'variables_measured': proposal.variables_measured,
            'controls': proposal.controls,
            'expected_results_if_true': proposal.expected_results_if_true,
            'expected_results_if_false': proposal.expected_results_if_false,
            'uses_method': proposal.uses_method,
            'confidence': proposal.confidence,
        }

        node = SpeculativeNode(
            node_id=node_id,
            node_type='Experiment',
            properties=properties,
            agent_type='ai_system',
            proposal_status='proposed',
            proposed_by_model=self.model_checkpoint,
            proposed_at_step=self.training_step,
            proposal_timestamp=datetime.now().isoformat(),
            discovery_task_type='experiment_design',
            target_pressure_point_id=hypothesis_id,
            novelty_score=novelty_score,
            grounding_score=grounding_score,
            review_status='pending',
        )

        if self.shadow_mode:
            self._shadow_nodes[node_id] = node
        else:
            await self._write_to_neo4j(node, hypothesis_id, 'TESTS')

        self._track_write('experiment_design', 'Experiment')
        return node_id

    async def write_sub_questions(
        self,
        proposal: SubQuestionProposal,
        parent_question_id: str,
    ) -> List[str]:
        """Write sub-question proposals to speculative layer."""
        node_ids = []

        for sq in proposal.sub_questions:
            node_id = f"oq_spec_{uuid.uuid4().hex[:12]}"

            properties = {
                'text': sq.get('text', ''),
                'gap_type': 'empirical',  # Could infer from parent
                'importance': 0.5,
                'tractability': sq.get('tractability', 0.5),
                'blocking_factors': [],
            }

            node = SpeculativeNode(
                node_id=node_id,
                node_type='OpenQuestion',
                properties=properties,
                agent_type='ai_system',
                proposal_status='proposed',
                proposed_by_model=self.model_checkpoint,
                proposed_at_step=self.training_step,
                proposal_timestamp=datetime.now().isoformat(),
                discovery_task_type='open_question_elaboration',
                target_pressure_point_id=parent_question_id,
                novelty_score=0.0,
                grounding_score=0.0,
                review_status='pending',
            )

            if self.shadow_mode:
                self._shadow_nodes[node_id] = node
            else:
                await self._write_to_neo4j(node, parent_question_id, 'DECOMPOSES_INTO')

            node_ids.append(node_id)

        self._track_write('open_question_elaboration', 'OpenQuestion', count=len(node_ids))
        return node_ids

    async def write_rival_hypotheses(
        self,
        proposal: RivalHypothesesProposal,
        original_hypothesis_id: str,
    ) -> List[str]:
        """Write rival hypothesis proposals to speculative layer."""
        node_ids = []

        for rh in proposal.rival_hypotheses:
            node_id = f"hyp_spec_{uuid.uuid4().hex[:12]}"

            properties = {
                'statement': rh.get('statement', ''),
                'hypothesis_type': rh.get('type', 'alternative'),
                'status': 'proposed',
                'predicted_observations': rh.get('predictions', []),
                'distinctiveness': rh.get('distinctiveness', ''),
                'confidence': proposal.confidence,
            }

            node = SpeculativeNode(
                node_id=node_id,
                node_type='Hypothesis',
                properties=properties,
                agent_type='ai_system',
                proposal_status='proposed',
                proposed_by_model=self.model_checkpoint,
                proposed_at_step=self.training_step,
                proposal_timestamp=datetime.now().isoformat(),
                discovery_task_type='rival_hypothesis_generation',
                target_pressure_point_id=original_hypothesis_id,
                novelty_score=0.0,
                grounding_score=0.0,
                review_status='pending',
            )

            if self.shadow_mode:
                self._shadow_nodes[node_id] = node
                # Also track COMPETES_WITH edge
                self._shadow_edges.append(SpeculativeEdge(
                    source_id=node_id,
                    target_id=original_hypothesis_id,
                    relationship_type='COMPETES_WITH',
                ))
            else:
                await self._write_to_neo4j(node, original_hypothesis_id, 'COMPETES_WITH')

            node_ids.append(node_id)

        self._track_write('rival_hypothesis_generation', 'Hypothesis', count=len(node_ids))
        return node_ids

    # --------------------------------------------------------------------------
    # Neo4j Write Methods (Live Mode Only)
    # --------------------------------------------------------------------------

    async def _write_to_neo4j(
        self,
        node: SpeculativeNode,
        target_id: str,
        relationship_type: str,
    ):
        """Write node and edge to Neo4j."""
        if not self.driver:
            raise ValueError("Neo4j driver required for live mode")

        # Build node properties including speculative metadata
        props = {
            'id': node.node_id,
            **node.properties,
            'agent_type': node.agent_type,
            'proposal_status': node.proposal_status,
            'proposed_by_model': node.proposed_by_model,
            'proposed_at_step': node.proposed_at_step,
            'proposal_timestamp': node.proposal_timestamp,
            'discovery_task_type': node.discovery_task_type,
            'target_pressure_point_id': node.target_pressure_point_id,
            'novelty_score': node.novelty_score,
            'grounding_score': node.grounding_score,
            'review_status': node.review_status,
        }

        # Convert complex types to JSON
        for key, value in props.items():
            if isinstance(value, dict):
                props[key] = json.dumps(value)
            elif isinstance(value, list):
                # If list contains dicts or non-primitive types, serialize
                if any(isinstance(v, dict) for v in value):
                    props[key] = json.dumps(value)
                else:
                    props[key] = value

        query = f"""
        CREATE (n:{node.node_type} $props)
        WITH n
        MATCH (target {{id: $target_id}})
        CREATE (n)-[:{relationship_type}]->(target)
        RETURN n.id AS id
        """

        with self.driver.session() as session:
            session.run(query, props=props, target_id=target_id)

    # --------------------------------------------------------------------------
    # Shadow Graph Methods
    # --------------------------------------------------------------------------

    def get_shadow_graph(self) -> Dict[str, Any]:
        """Get complete shadow graph."""
        return {
            'nodes': {
                nid: asdict(node) for nid, node in self._shadow_nodes.items()
            },
            'edges': [asdict(e) for e in self._shadow_edges],
        }

    def get_shadow_stats(self) -> Dict[str, Any]:
        """Get shadow graph statistics."""
        return {
            'total_nodes': len(self._shadow_nodes),
            'total_edges': len(self._shadow_edges),
            'by_task_type': dict(self._by_task_type),
            'by_node_type': dict(self._by_node_type),
            'total_writes': self._write_count,
        }

    def save_shadow_to_json(
        self,
        output_path: str,
        include_stats: bool = True,
        min_score_threshold: float = 0.0
    ) -> str:
        """Save shadow graph to JSON file for post-training review.

        Args:
            output_path: Directory or file path to save to. If directory,
                         creates timestamped file.
            include_stats: Include aggregate statistics in output.
            min_score_threshold: Only include nodes with avg score above threshold.

        Returns:
            Path to saved file.
        """
        import os
        from pathlib import Path

        # Determine output file path
        output_path = Path(output_path)
        if output_path.is_dir() or not output_path.suffix:
            output_path.mkdir(parents=True, exist_ok=True)
            timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
            filename = f"shadow_graph_{timestamp}.json"
            file_path = output_path / filename
        else:
            file_path = output_path
            file_path.parent.mkdir(parents=True, exist_ok=True)

        # Filter nodes by score threshold
        filtered_nodes = {}
        for nid, node in self._shadow_nodes.items():
            avg_score = (node.novelty_score + node.grounding_score) / 2
            if avg_score >= min_score_threshold:
                filtered_nodes[nid] = asdict(node)

        # Build output data
        output_data = {
            'metadata': {
                'saved_at': datetime.now().isoformat(),
                'model_checkpoint': self.model_checkpoint,
                'training_step': self.training_step,
                'min_score_threshold': min_score_threshold,
                'total_nodes_before_filter': len(self._shadow_nodes),
                'total_nodes_after_filter': len(filtered_nodes),
            },
            'nodes': filtered_nodes,
            'edges': [asdict(e) for e in self._shadow_edges],
        }

        if include_stats:
            output_data['stats'] = self.get_shadow_stats()
            output_data['evaluation'] = self.evaluate_shadow()

        # Write to file
        with open(file_path, 'w') as f:
            json.dump(output_data, f, indent=2, default=str)

        logger.info(f"Saved shadow graph to {file_path} ({len(filtered_nodes)} nodes)")
        return str(file_path)

    def load_shadow_from_json(self, file_path: str) -> int:
        """Load shadow graph from JSON file.

        Args:
            file_path: Path to JSON file.

        Returns:
            Number of nodes loaded.
        """
        with open(file_path, 'r') as f:
            data = json.load(f)

        nodes_data = data.get('nodes', {})
        edges_data = data.get('edges', [])

        for nid, node_dict in nodes_data.items():
            self._shadow_nodes[nid] = SpeculativeNode(
                node_id=node_dict.get('node_id', nid),
                node_type=node_dict.get('node_type', ''),
                properties=node_dict.get('properties', {}),
                agent_type=node_dict.get('agent_type', 'ai_system'),
                proposal_status=node_dict.get('proposal_status', 'proposed'),
                proposed_by_model=node_dict.get('proposed_by_model', ''),
                proposed_at_step=node_dict.get('proposed_at_step', 0),
                proposal_timestamp=node_dict.get('proposal_timestamp', ''),
                discovery_task_type=node_dict.get('discovery_task_type', ''),
                target_pressure_point_id=node_dict.get('target_pressure_point_id', ''),
                novelty_score=node_dict.get('novelty_score', 0.0),
                grounding_score=node_dict.get('grounding_score', 0.0),
                review_status=node_dict.get('review_status', 'pending'),
            )

        for edge_dict in edges_data:
            self._shadow_edges.append(SpeculativeEdge(
                source_id=edge_dict.get('source_id', ''),
                target_id=edge_dict.get('target_id', ''),
                relationship_type=edge_dict.get('relationship_type', ''),
                properties=edge_dict.get('properties', {}),
            ))

        logger.info(f"Loaded {len(nodes_data)} nodes and {len(edges_data)} edges from {file_path}")
        return len(nodes_data)

    def get_shadow_node(self, node_id: str) -> Optional[SpeculativeNode]:
        """Get specific shadow node."""
        return self._shadow_nodes.get(node_id)

    def clear_shadow(self, clear_diversity: bool = False, clear_graph_metrics: bool = True):
        """Clear shadow graph (call between epochs/batches).

        Args:
            clear_diversity: If True, also clear diversity tracking window
            clear_graph_metrics: If True, reset graph-based metrics (default True)
        """
        self._shadow_nodes.clear()
        self._shadow_edges.clear()
        # Don't clear counts - keep running totals

        if clear_diversity:
            self._recent_embeddings.clear()
            self._recent_texts.clear()

        if clear_graph_metrics:
            self._reset_graph_metrics()

    def evaluate_shadow(self) -> Dict[str, Any]:
        """Evaluate shadow graph proposals."""
        if not self._shadow_nodes:
            return {'empty': True}

        novelty_scores = []
        grounding_scores = []
        by_task = defaultdict(list)

        for node in self._shadow_nodes.values():
            novelty_scores.append(node.novelty_score)
            grounding_scores.append(node.grounding_score)
            by_task[node.discovery_task_type].append({
                'novelty': node.novelty_score,
                'grounding': node.grounding_score,
            })

        return {
            'total_proposals': len(self._shadow_nodes),
            'avg_novelty': sum(novelty_scores) / len(novelty_scores) if novelty_scores else 0,
            'avg_grounding': sum(grounding_scores) / len(grounding_scores) if grounding_scores else 0,
            'by_task_type': {
                task: {
                    'count': len(scores),
                    'avg_novelty': sum(s['novelty'] for s in scores) / len(scores),
                    'avg_grounding': sum(s['grounding'] for s in scores) / len(scores),
                }
                for task, scores in by_task.items()
            },
        }

    # --------------------------------------------------------------------------
    # Assimilation Methods (Post-Training)
    # --------------------------------------------------------------------------

    async def assimilate_proposal(
        self,
        node_id: str,
        reviewer_notes: str = "",
    ) -> bool:
        """
        Move approved proposal from speculative to approved status.

        Note: agent_type remains 'ai_system' for provenance tracking.
        """
        if self.shadow_mode:
            # In shadow mode, just update status
            if node_id in self._shadow_nodes:
                self._shadow_nodes[node_id].proposal_status = 'approved'
                self._shadow_nodes[node_id].review_status = 'approved'
                return True
            return False

        if not self.driver:
            return False

        query = """
        MATCH (n {id: $node_id})
        WHERE n.agent_type = 'ai_system'
          AND n.proposal_status = 'proposed'
        SET n.proposal_status = 'approved',
            n.review_status = 'approved',
            n.reviewer_notes = $notes,
            n.assimilated_at = datetime()
        RETURN n.id AS id
        """

        with self.driver.session() as session:
            result = session.run(query, node_id=node_id, notes=reviewer_notes)
            return result.single() is not None

    async def reject_proposal(
        self,
        node_id: str,
        rejection_reason: str,
    ) -> bool:
        """Mark proposal as rejected (keep for audit)."""
        if self.shadow_mode:
            if node_id in self._shadow_nodes:
                self._shadow_nodes[node_id].proposal_status = 'rejected'
                self._shadow_nodes[node_id].review_status = 'rejected'
                return True
            return False

        if not self.driver:
            return False

        query = """
        MATCH (n {id: $node_id})
        WHERE n.agent_type = 'ai_system'
          AND n.proposal_status = 'proposed'
        SET n.proposal_status = 'rejected',
            n.review_status = 'rejected',
            n.reviewer_notes = $reason
        RETURN n.id AS id
        """

        with self.driver.session() as session:
            result = session.run(query, node_id=node_id, reason=rejection_reason)
            return result.single() is not None

    async def get_pending_proposals(
        self,
        limit: int = 100,
        min_score: float = 0.0,
    ) -> List[Dict[str, Any]]:
        """Get pending proposals for review."""
        if self.shadow_mode:
            pending = [
                asdict(node) for node in self._shadow_nodes.values()
                if node.review_status == 'pending'
                and (node.novelty_score + node.grounding_score) / 2 >= min_score
            ]
            return sorted(
                pending,
                key=lambda x: (x['novelty_score'] + x['grounding_score']) / 2,
                reverse=True
            )[:limit]

        if not self.driver:
            return []

        query = """
        MATCH (n)
        WHERE n.agent_type = 'ai_system'
          AND n.review_status = 'pending'
          AND (n.novelty_score + n.grounding_score) / 2 >= $min_score
        RETURN n
        ORDER BY (n.novelty_score + n.grounding_score) / 2 DESC
        LIMIT $limit
        """

        with self.driver.session() as session:
            result = session.run(query, min_score=min_score, limit=limit)
            return [dict(r['n']) for r in result]

    # --------------------------------------------------------------------------
    # Internal
    # --------------------------------------------------------------------------

    def _track_write(self, task_type: str, node_type: str, count: int = 1):
        """Track write statistics."""
        self._write_count += count
        self._by_task_type[task_type] += count
        self._by_node_type[node_type] += count


# ==============================================================================
# Frozen Critic (for proposal validation)
# ==============================================================================

class FrozenCriticValidator:
    """
    Uses frozen checkpoint to validate proposals.

    The critic evaluates:
    - Coherence: Does the proposal make internal sense?
    - Grounding: Is it appropriately grounded in evidence?
    - Plausibility: Is it scientifically reasonable?

    Uses a separate Tinker sampling client loaded from a frozen checkpoint.
    """

    CRITIC_SYSTEM_PROMPT = """You are a scientific review critic evaluating proposed hypotheses, mechanisms, and experiments.

Your task is to evaluate the proposal for:
1. COHERENCE (0-1): Does it make internal logical sense? Do predictions follow from the hypothesis?
2. GROUNDING (0-1): Is it grounded in referenced evidence? Are claims supported?
3. PLAUSIBILITY (0-1): Is it scientifically reasonable? Not fantastical or implausible?

Output your evaluation as JSON."""

    CRITIC_PROMPT_TEMPLATE = """## Proposal to Evaluate

Task Type: {task_type}
Proposal:
{proposal_text}

## Context
Pressure Point: {pressure_point_content}

## Evaluate
Provide scores (0-1) for coherence, grounding, and plausibility.

<critic_evaluation>
{{
  "coherence": 0.0-1.0,
  "grounding": 0.0-1.0,
  "plausibility": 0.0-1.0,
  "overall_score": 0.0-1.0,
  "concerns": ["concern1", ...],
  "strengths": ["strength1", ...]
}}
</critic_evaluation>"""

    def __init__(
        self,
        checkpoint_path: str = "",
        sampling_client=None,
        tokenizer=None,
        max_tokens: int = 512,
        temperature: float = 0.3,  # Lower temperature for consistent evaluation
    ):
        """Initialize frozen critic.

        Args:
            checkpoint_path: Path to frozen model checkpoint
            sampling_client: Pre-loaded Tinker sampling client (optional)
            tokenizer: Model tokenizer (required if sampling_client is provided)
            max_tokens: Max tokens for critic response
            temperature: Sampling temperature (lower = more deterministic)
        """
        self.checkpoint_path = checkpoint_path
        self.sampling_client = sampling_client
        self.tokenizer = tokenizer
        self.max_tokens = max_tokens
        self.temperature = temperature
        self._loaded = sampling_client is not None

    @classmethod
    async def from_checkpoint(
        cls,
        checkpoint_path: str,
        max_tokens: int = 512,
        temperature: float = 0.3,
    ) -> 'FrozenCriticValidator':
        """Create a frozen critic from a checkpoint.

        Args:
            checkpoint_path: Path to the model checkpoint
            max_tokens: Max generation tokens
            temperature: Sampling temperature

        Returns:
            Initialized FrozenCriticValidator with loaded model
        """
        if not TINKER_AVAILABLE:
            raise RuntimeError("Tinker is required for frozen critic evaluation")

        # Load model from checkpoint using ServiceClient pattern (same as main training)
        # This creates a read-only training client from the frozen checkpoint
        service_client = tinker.ServiceClient()
        training_client = await service_client.create_training_client_from_state_async(
            checkpoint_path
        )

        # Get sampling client for generation
        sampling_client = await training_client.save_weights_and_get_sampling_client_async()
        tokenizer = training_client.get_tokenizer()

        return cls(
            checkpoint_path=checkpoint_path,
            sampling_client=sampling_client,
            tokenizer=tokenizer,
            max_tokens=max_tokens,
            temperature=temperature,
        )

    async def evaluate_proposal(
        self,
        proposal,
        task_type: str,
        task_data: Dict[str, Any],
    ) -> Dict[str, Any]:
        """Evaluate proposal using frozen critic.

        Returns:
            Dict with 'score' (0-1) and component scores
        """
        if not self._loaded or self.sampling_client is None:
            # Fallback to heuristic evaluation if no model loaded
            return self._heuristic_evaluate(proposal)

        # Build critic prompt
        proposal_text = self._format_proposal(proposal)
        pressure_point = task_data.get('pressure_point_content', '')

        prompt = self.CRITIC_SYSTEM_PROMPT + "\n\n" + self.CRITIC_PROMPT_TEMPLATE.format(
            task_type=task_type,
            proposal_text=proposal_text,
            pressure_point_content=pressure_point,
        )

        # Generate critic response
        response = await self._generate_critic_response(prompt)

        # Parse response
        result = self._parse_critic_response(response)
        return result

    def _format_proposal(self, proposal) -> str:
        """Format proposal for critic prompt."""
        if hasattr(proposal, 'statement'):
            # HypothesisProposal
            parts = [f"Statement: {proposal.statement}"]
            if hasattr(proposal, 'predicted_observations') and proposal.predicted_observations:
                parts.append(f"Predictions: {', '.join(proposal.predicted_observations)}")
            if hasattr(proposal, 'testability_reasoning'):
                parts.append(f"Testability: {proposal.testability_reasoning}")
            return '\n'.join(parts)
        elif hasattr(proposal, 'name') and hasattr(proposal, 'components'):
            # MechanismProposal
            parts = [f"Name: {proposal.name}", f"Description: {proposal.description}"]
            parts.append(f"Components: {', '.join(proposal.components)}")
            if hasattr(proposal, 'interactions'):
                parts.append(f"Interactions: {len(proposal.interactions)} defined")
            return '\n'.join(parts)
        elif hasattr(proposal, 'name') and hasattr(proposal, 'variables_manipulated'):
            # ExperimentProposal
            parts = [f"Name: {proposal.name}", f"Description: {proposal.description}"]
            parts.append(f"Design: {proposal.design_type}")
            parts.append(f"Variables: {', '.join(proposal.variables_manipulated)}")
            return '\n'.join(parts)
        elif hasattr(proposal, 'sub_questions'):
            # SubQuestionProposal
            questions = [sq.get('text', '') for sq in proposal.sub_questions[:3]]
            return f"Sub-questions:\n" + '\n'.join(f"- {q}" for q in questions)
        elif hasattr(proposal, 'rival_hypotheses'):
            # RivalHypothesesProposal
            rivals = [rh.get('statement', '')[:100] for rh in proposal.rival_hypotheses[:2]]
            return f"Rival hypotheses:\n" + '\n'.join(f"- {r}" for r in rivals)
        else:
            return str(proposal)

    async def _generate_critic_response(self, prompt: str) -> str:
        """Generate response from frozen critic model."""
        if self.sampling_client is None or self.tokenizer is None:
            return ""

        # Tokenize prompt
        prompt_tokens = self.tokenizer.encode(prompt)
        model_input = tinker_types.ModelInput.from_ints(prompt_tokens)

        # Generate with frozen model
        result = await self.sampling_client.sample_async(
            prompt=model_input,
            sampling_params=tinker_types.SamplingParams(
                max_tokens=self.max_tokens,
                temperature=self.temperature,
                stop=['</critic_evaluation>'],
            ),
            num_samples=1,
        )

        # Decode response
        response_tokens = result.sequences[0].tokens
        response_text = self.tokenizer.decode(response_tokens)

        # Ensure we include the closing tag if truncated
        if '</critic_evaluation>' not in response_text:
            response_text += '</critic_evaluation>'

        return response_text

    def _parse_critic_response(self, response: str) -> Dict[str, Any]:
        """Parse critic evaluation from response."""
        pattern = re.compile(
            r'<critic_evaluation>\s*(.*?)\s*</critic_evaluation>',
            re.DOTALL | re.IGNORECASE
        )
        match = pattern.search(response)

        if match:
            try:
                data = json.loads(match.group(1))
                coherence = float(data.get('coherence', 0.5))
                grounding = float(data.get('grounding', 0.5))
                plausibility = float(data.get('plausibility', 0.5))

                # Compute overall if not provided
                overall = data.get('overall_score')
                if overall is None:
                    overall = (coherence + grounding + plausibility) / 3

                return {
                    'score': float(overall),
                    'coherence': coherence,
                    'grounding': grounding,
                    'plausibility': plausibility,
                    'concerns': data.get('concerns', []),
                    'strengths': data.get('strengths', []),
                }
            except (json.JSONDecodeError, KeyError, ValueError) as e:
                # Return default scores on parse error
                return {
                    'score': 0.5,
                    'parse_error': str(e),
                }

        return {'score': 0.5, 'parse_error': 'No critic_evaluation tag found'}

    def _heuristic_evaluate(self, proposal) -> Dict[str, Any]:
        """Heuristic evaluation when no model is available.

        Uses structural completeness as a proxy for quality.
        """
        coherence = 0.5
        grounding = 0.5
        plausibility = 0.5

        # Check validation status
        if hasattr(proposal, 'is_valid') and proposal.is_valid:
            coherence += 0.2
            plausibility += 0.1

        # Check confidence calibration
        if hasattr(proposal, 'confidence'):
            conf = proposal.confidence
            # Well-calibrated confidence (not extreme) is a good sign
            if 0.3 <= conf <= 0.8:
                grounding += 0.1
            elif conf > 0.95 or conf < 0.05:
                grounding -= 0.1

        # Check for grounding evidence
        if hasattr(proposal, 'grounding_evidence_ids') and proposal.grounding_evidence_ids:
            grounding += 0.1 * min(len(proposal.grounding_evidence_ids), 3)

        # Check for predictions (testability)
        if hasattr(proposal, 'predicted_observations') and proposal.predicted_observations:
            coherence += 0.1
            plausibility += 0.1

        # Clamp to [0, 1]
        coherence = max(0.0, min(1.0, coherence))
        grounding = max(0.0, min(1.0, grounding))
        plausibility = max(0.0, min(1.0, plausibility))

        overall = (coherence + grounding + plausibility) / 3

        return {
            'score': overall,
            'coherence': coherence,
            'grounding': grounding,
            'plausibility': plausibility,
            'heuristic': True,
        }
