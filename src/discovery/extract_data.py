"""
Phase 4: Discovery Task Data Extraction

Extracts pressure points (Anomalies, OpenQuestions, Contradictions) and their
context from the knowledge graph for training the Scientific Discovery Agent.

5 Discovery Tasks:
1. open_question_elaboration - Decompose OpenQuestion into sub-questions
2. hypothesis_proposal - Generate hypothesis addressing anomaly/question
3. mechanism_proposal - Propose mechanism explaining anomaly
4. experiment_design - Design experiment to test hypothesis
5. rival_hypothesis_generation - Generate competing hypotheses

Usage:
    python p4_extract_data.py --task all --limit 1000
    python p4_extract_data.py --task hypothesis_proposal --limit 500
"""

import os
import json
import uuid
import argparse
from dataclasses import dataclass, field, asdict
from typing import List, Dict, Any, Optional, Tuple
from pathlib import Path
from datetime import datetime
from concurrent.futures import ThreadPoolExecutor, as_completed

from neo4j import GraphDatabase
from dotenv import load_dotenv

# Optional: Anthropic client for generating missing fields
try:
    import anthropic
    ANTHROPIC_AVAILABLE = True
except ImportError:
    ANTHROPIC_AVAILABLE = False
    print("Warning: anthropic package not installed. Claude generation disabled.")


# ==============================================================================
# Data Classes for Discovery Tasks
# ==============================================================================

@dataclass
class PressurePoint:
    """Base class for discovery pressure points."""
    node_id: str = ""
    node_type: str = ""              # "Anomaly", "OpenQuestion", "Contradiction"
    content: str = ""
    severity_or_importance: float = 0.5
    domain: str = ""
    source_doc_id: str = ""


@dataclass
class OpenQuestionElaborationSample:
    """Task: Decompose OpenQuestion into tractable sub-questions."""
    task_type: str = "open_question_elaboration"

    # Input - OpenQuestion details
    question_id: str = ""
    question_text: str = ""
    gap_type: str = ""               # empirical, theoretical, methodological, integrative
    importance: float = 0.5
    tractability: float = 0.5
    blocking_factors: List[str] = field(default_factory=list)

    # Context from graph
    related_claims: List[Dict[str, str]] = field(default_factory=list)
    related_theories: List[Dict[str, str]] = field(default_factory=list)
    related_evidence: List[Dict[str, str]] = field(default_factory=list)
    existing_sub_questions: List[str] = field(default_factory=list)
    domain: str = ""

    # Target (to be generated)
    target: str = ""

    # Metadata
    source_doc_id: str = ""
    extraction_timestamp: str = ""


@dataclass
class HypothesisProposalSample:
    """Task: Generate hypothesis addressing anomaly/open question."""
    task_type: str = "hypothesis_proposal"

    # Pressure point (what needs explaining)
    pressure_point_type: str = ""    # "anomaly" or "open_question"
    pressure_point_id: str = ""
    pressure_point_content: str = ""
    pressure_point_severity: str = ""  # critical/significant/minor or importance float

    # Context for grounding
    affected_claims: List[Dict[str, str]] = field(default_factory=list)
    existing_evidence: List[Dict[str, str]] = field(default_factory=list)
    related_theories: List[Dict[str, str]] = field(default_factory=list)
    related_hypotheses: List[Dict[str, str]] = field(default_factory=list)
    domain: str = ""

    # For novelty reward computation
    existing_hypothesis_ids: List[str] = field(default_factory=list)

    # Target (to be generated)
    target: str = ""

    # Metadata
    source_doc_id: str = ""
    extraction_timestamp: str = ""


@dataclass
class MechanismProposalSample:
    """Task: Propose mechanism explaining anomaly/claims."""
    task_type: str = "mechanism_proposal"

    # Anomaly to explain
    anomaly_id: str = ""
    anomaly_content: str = ""
    anomaly_type: str = ""           # unexplained_observation, prediction_failure, etc.
    severity: str = ""               # minor, significant, critical

    # Claims needing mechanistic explanation
    claims_to_explain: List[Dict[str, str]] = field(default_factory=list)

    # Context
    existing_mechanisms: List[Dict[str, str]] = field(default_factory=list)
    known_components: List[str] = field(default_factory=list)
    domain_level: str = ""           # molecular, cellular, organismal, etc.
    domain: str = ""

    # Target (to be generated)
    target: str = ""

    # Metadata
    source_doc_id: str = ""
    extraction_timestamp: str = ""


@dataclass
class ExperimentDesignSample:
    """Task: Design experiment to test hypothesis."""
    task_type: str = "experiment_design"

    # Hypothesis to test
    hypothesis_id: str = ""
    hypothesis_statement: str = ""
    hypothesis_type: str = ""        # explanatory, predictive, null, alternative
    predicted_observations: List[str] = field(default_factory=list)

    # Context
    available_methods: List[Dict[str, str]] = field(default_factory=list)
    similar_experiments: List[Dict[str, str]] = field(default_factory=list)
    constraints: List[str] = field(default_factory=list)
    domain: str = ""

    # Target (to be generated)
    target: str = ""

    # Metadata
    source_doc_id: str = ""
    extraction_timestamp: str = ""
    generated_fields: Dict[str, bool] = field(default_factory=dict)  # Track Claude-generated fields


@dataclass
class RivalHypothesisSample:
    """Task: Generate competing hypotheses."""
    task_type: str = "rival_hypothesis_generation"

    # Primary hypothesis
    hypothesis_a_id: str = ""
    hypothesis_a_statement: str = ""
    hypothesis_a_type: str = ""
    hypothesis_a_predictions: List[str] = field(default_factory=list)

    # What it addresses
    addressed_pressure_point_id: str = ""
    addressed_pressure_point_content: str = ""

    # Existing rivals (to avoid duplication)
    existing_rivals: List[Dict[str, str]] = field(default_factory=list)

    # Context
    supporting_evidence: List[Dict[str, str]] = field(default_factory=list)
    contradicting_evidence: List[Dict[str, str]] = field(default_factory=list)
    related_claims: List[Dict[str, str]] = field(default_factory=list)  # Claims that support the hypothesis
    related_theories: List[Dict[str, str]] = field(default_factory=list)
    domain: str = ""

    # Target (to be generated)
    target: str = ""

    # Metadata
    source_doc_id: str = ""
    extraction_timestamp: str = ""


# ==============================================================================
# Cypher Queries for Pressure Point Extraction
# ==============================================================================

# Query for anomalies (all severities - minor also has valid training examples)
ANOMALY_PRESSURE_POINTS_QUERY = """
MATCH (a:Anomaly)
WHERE a.description IS NOT NULL
  AND size(a.description) > 30
  AND a.severity IN ['critical', 'significant', 'minor']
  AND coalesce(a.agent_type, '') <> 'ai_system'
OPTIONAL MATCH (a)-[:ANOMALOUS_TO|CHALLENGES]->(c:Claim)
WHERE c.content IS NOT NULL
  AND coalesce(c.agent_type, '') <> 'ai_system'
OPTIONAL MATCH (a)-[:ANOMALOUS_TO]->(t:Theory)
WHERE t.name IS NOT NULL
WITH a,
     collect(DISTINCT {id: c.id, content: c.content, certainty: c.certainty_degree}) AS affected_claims,
     collect(DISTINCT {id: t.id, name: t.name, domain: t.domain}) AS affected_theories
WHERE size(affected_claims) > 0 OR size(affected_theories) > 0
RETURN
    a.id AS anomaly_id,
    a.description AS content,
    a.anomaly_type AS anomaly_type,
    a.severity AS severity,
    COALESCE(a.resolution_attempts, 0) AS resolution_attempts,
    affected_claims,
    affected_theories,
    COALESCE(a.source_doc_id, 'unknown') AS source_doc_id
ORDER BY
    CASE a.severity WHEN 'critical' THEN 3 WHEN 'significant' THEN 2 ELSE 1 END DESC,
    a.resolution_attempts DESC
LIMIT $limit
"""

# Query for high-importance open questions
OPEN_QUESTION_PRESSURE_POINTS_QUERY = """
MATCH (oq:OpenQuestion)
WHERE oq.text IS NOT NULL
  AND size(oq.text) > 20
  AND coalesce(oq.agent_type, '') <> 'ai_system'
OPTIONAL MATCH (oq)<-[:ADDRESSES|RAISES]-(c:Claim)
WHERE c.content IS NOT NULL
  AND coalesce(c.agent_type, '') <> 'ai_system'
OPTIONAL MATCH (oq)<-[:GENERATES|RAISES]-(t:Theory)
WHERE t.name IS NOT NULL
OPTIONAL MATCH (e:Evidence)-[:ADDRESSES|RELEVANT_TO]->(oq)
  WHERE coalesce(e.agent_type, '') <> 'ai_system'
OPTIONAL MATCH (oq)-[:DECOMPOSES_INTO]->(sub:OpenQuestion)
WITH oq,
     collect(DISTINCT {id: c.id, content: c.content}) AS related_claims,
     collect(DISTINCT {id: t.id, name: t.name, domain: t.domain}) AS related_theories,
     collect(DISTINCT {id: e.id, description: e.description, type: e.evidence_type}) AS related_evidence,
     collect(DISTINCT sub.text) AS sub_questions
RETURN
    oq.id AS question_id,
    oq.text AS text,
    COALESCE(oq.gap_type, 'empirical') AS gap_type,
    COALESCE(oq.importance, 0.5) AS importance,
    COALESCE(oq.tractability, 0.5) AS tractability,
    COALESCE(oq.blocking_factors, []) AS blocking_factors,
    related_claims,
    related_theories,
    related_evidence,
    sub_questions,
    COALESCE(oq.source_doc_id, 'unknown') AS source_doc_id
ORDER BY oq.importance DESC, oq.tractability DESC
LIMIT $limit
"""

# Query for unresolved contradictions
CONTRADICTION_PRESSURE_POINTS_QUERY = """
MATCH (con:Contradiction)
WHERE con.resolution_status = 'unresolved'
  AND con.description IS NOT NULL
  AND size(con.description) > 20
OPTIONAL MATCH (con)-[:INVOLVES]->(c1:Claim)
OPTIONAL MATCH (con)-[:INVOLVES]->(c2:Claim)
WHERE c1 IS NOT NULL AND c2 IS NOT NULL AND id(c1) < id(c2)
WITH con, c1, c2
WHERE c1 IS NOT NULL AND c2 IS NOT NULL
RETURN
    con.id AS contradiction_id,
    con.description AS description,
    COALESCE(con.contradiction_type, 'empirical') AS contradiction_type,
    COALESCE(con.proposed_resolution, '') AS proposed_resolution,
    {id: c1.id, content: COALESCE(c1.content, ''), type: 'Claim'} AS claim_a,
    {id: c2.id, content: COALESCE(c2.content, ''), type: 'Claim'} AS claim_b,
    COALESCE(con.source_doc_id, 'unknown') AS source_doc_id
LIMIT $limit
"""

# Query for hypotheses (for experiment_design and rival_hypothesis tasks)
HYPOTHESIS_QUERY = """
MATCH (h:Hypothesis)
WHERE h.statement IS NOT NULL
  AND size(h.statement) > 30
  AND h.status IN ['proposed', 'under_test', 'supported']
  AND coalesce(h.agent_type, '') <> 'ai_system'
OPTIONAL MATCH (h)-[:ADDRESSES]->(pp)
WHERE (pp:Anomaly OR pp:OpenQuestion)
  AND coalesce(pp.agent_type, '') <> 'ai_system'
OPTIONAL MATCH (e:Evidence)-[:SUPPORTS]->(h)
OPTIONAL MATCH (e2:Evidence)-[:REFUTES]->(h)
OPTIONAL MATCH (c:Claim)-[:SUPPORTS]->(h)
OPTIONAL MATCH (h)<-[:COMPETES_WITH|ALTERNATIVE_TO]-(rival:Hypothesis)
WITH h, pp,
     collect(DISTINCT {id: e.id, description: e.description, type: e.evidence_type}) AS supporting_evidence,
     collect(DISTINCT {id: e2.id, description: e2.description, type: e2.evidence_type}) AS contradicting_evidence,
     collect(DISTINCT {id: c.id, content: c.content, type: c.claim_type}) AS related_claims,
     collect(DISTINCT {id: rival.id, statement: rival.statement}) AS existing_rivals
WHERE pp IS NOT NULL
RETURN
    h.id AS hypothesis_id,
    h.statement AS statement,
    COALESCE(h.hypothesis_type, 'explanatory') AS hypothesis_type,
    COALESCE(h.status, 'proposed') AS status,
    COALESCE(h.predicted_observations, []) AS predicted_observations,
    {id: pp.id, content: COALESCE(pp.description, pp.text, ''), type: labels(pp)[0]} AS pressure_point,
    supporting_evidence,
    contradicting_evidence,
    related_claims,
    existing_rivals,
    COALESCE(h.source_doc_id, 'unknown') AS source_doc_id
ORDER BY size(existing_rivals) ASC
LIMIT $limit
"""

# Query for existing mechanisms (context for mechanism_proposal)
EXISTING_MECHANISMS_QUERY = """
MATCH (m:Mechanism)
WHERE m.name IS NOT NULL AND m.description IS NOT NULL
  AND coalesce(m.agent_type, '') <> 'ai_system'
OPTIONAL MATCH (m)-[:EXPLAINS|PRODUCES]->(c:Claim)
WITH m, collect(DISTINCT c.content) AS explained_claims
RETURN
    m.id AS mechanism_id,
    m.name AS name,
    m.description AS description,
    COALESCE(m.components, []) AS components,
    COALESCE(m.level, 'unknown') AS level,
    explained_claims
LIMIT $limit
"""

# Query for available methods (context for experiment_design)
AVAILABLE_METHODS_QUERY = """
MATCH (m:Method)
WHERE m.name IS NOT NULL AND m.description IS NOT NULL
OPTIONAL MATCH (m)<-[:USES_METHOD]-(exp:Experiment)
WITH m, count(exp) AS usage_count
RETURN
    m.id AS method_id,
    m.name AS name,
    m.description AS description,
    COALESCE(m.method_type, 'experimental') AS method_type,
    COALESCE(m.limitations, []) AS limitations,
    COALESCE(m.validity_conditions, []) AS validity_conditions,
    usage_count
ORDER BY usage_count DESC
LIMIT $limit
"""

# Query for similar experiments (context for experiment_design)
SIMILAR_EXPERIMENTS_QUERY = """
MATCH (exp:Experiment)
WHERE exp.description IS NOT NULL
OPTIONAL MATCH (exp)-[:TESTS]->(h:Hypothesis)
OPTIONAL MATCH (exp)-[:USES_METHOD]->(m:Method)
WITH exp, h, m
RETURN
    exp.id AS experiment_id,
    exp.description AS description,
    COALESCE(exp.design_type, 'controlled') AS design_type,
    COALESCE(exp.variables_manipulated, []) AS variables_manipulated,
    COALESCE(exp.variables_measured, []) AS variables_measured,
    COALESCE(exp.controls, []) AS controls,
    {id: h.id, statement: h.statement} AS tested_hypothesis,
    {id: m.id, name: m.name} AS method_used
LIMIT $limit
"""


# ==============================================================================
# Validation Functions
# ==============================================================================

def validate_open_question_elaboration(sample: Dict[str, Any]) -> bool:
    """Validate open_question_elaboration sample."""
    if not sample.get('question_text') or len(sample['question_text']) < 20:
        return False
    if not sample.get('question_id'):
        return False
    return True


def validate_hypothesis_proposal(sample: Dict[str, Any]) -> bool:
    """Validate hypothesis_proposal sample."""
    if not sample.get('pressure_point_content') or len(sample['pressure_point_content']) < 20:
        return False
    if not sample.get('pressure_point_id'):
        return False
    if not sample.get('pressure_point_type'):
        return False
    # Need at least some context
    has_context = (
        len(sample.get('affected_claims', [])) > 0 or
        len(sample.get('existing_evidence', [])) > 0 or
        len(sample.get('related_theories', [])) > 0
    )
    return has_context


def validate_mechanism_proposal(sample: Dict[str, Any]) -> bool:
    """Validate mechanism_proposal sample."""
    if not sample.get('anomaly_content') or len(sample['anomaly_content']) < 20:
        return False
    if not sample.get('anomaly_id'):
        return False
    # Need claims to explain
    if not sample.get('claims_to_explain') or len(sample['claims_to_explain']) == 0:
        return False
    return True


def validate_experiment_design(sample: Dict[str, Any]) -> bool:
    """Validate experiment_design sample."""
    if not sample.get('hypothesis_statement') or len(sample['hypothesis_statement']) < 20:
        return False
    if not sample.get('hypothesis_id'):
        return False
    return True


def validate_rival_hypothesis(sample: Dict[str, Any]) -> bool:
    """Validate rival_hypothesis_generation sample."""
    if not sample.get('hypothesis_a_statement') or len(sample['hypothesis_a_statement']) < 20:
        return False
    if not sample.get('hypothesis_a_id'):
        return False
    if not sample.get('addressed_pressure_point_id'):
        return False
    return True


VALIDATORS = {
    'open_question_elaboration': validate_open_question_elaboration,
    'hypothesis_proposal': validate_hypothesis_proposal,
    'mechanism_proposal': validate_mechanism_proposal,
    'experiment_design': validate_experiment_design,
    'rival_hypothesis_generation': validate_rival_hypothesis,
}


# ==============================================================================
# Extraction Class
# ==============================================================================

class DiscoveryDataExtractor:
    """Extracts discovery task samples from Neo4j."""

    def __init__(self, driver, enable_claude_generation: bool = True):
        self.driver = driver
        self.timestamp = datetime.now().isoformat()

        # Initialize Anthropic client for generating missing fields
        self.claude_client = None
        if enable_claude_generation and ANTHROPIC_AVAILABLE:
            api_key = os.getenv('ANTHROPIC_API_KEY')
            if api_key:
                self.claude_client = anthropic.Anthropic(api_key=api_key)
                print("Claude generation enabled for missing fields")
            else:
                print("Warning: ANTHROPIC_API_KEY not set. Claude generation disabled.")

    def _run_query(self, query: str, params: Dict[str, Any]) -> List[Dict]:
        """Execute a Cypher query and return results."""
        with self.driver.session() as session:
            result = session.run(query, params)
            return [dict(record) for record in result]

    def _generate_predictions(self, hypothesis_statement: str, hypothesis_type: str) -> List[str]:
        """Generate predicted observations using Claude."""
        if not self.claude_client:
            return []

        try:
            prompt = f"""Given this {hypothesis_type} hypothesis:
"{hypothesis_statement}"

Generate 3-5 specific, testable predictions that would follow if this hypothesis is true.
Return as a JSON array of strings. Each prediction should:
- Be falsifiable
- Include measurable outcomes where possible
- Be distinct from each other

Return ONLY the JSON array, no other text."""

            response = self.claude_client.messages.create(
                model="claude-sonnet-4-20250514",
                max_tokens=500,
                messages=[{"role": "user", "content": prompt}]
            )

            text = response.content[0].text.strip()
            # Handle case where response might have markdown code block
            if text.startswith('```'):
                text = text.split('```')[1]
                if text.startswith('json'):
                    text = text[4:]
            return json.loads(text)
        except Exception as e:
            print(f"  Warning: Failed to generate predictions: {e}")
            return []

    def _generate_predictions_batch(
        self,
        hypotheses: List[Tuple[int, str, str]],
        max_workers: int = 10
    ) -> Dict[int, List[str]]:
        """Generate predicted observations for multiple hypotheses concurrently.

        Args:
            hypotheses: List of (index, statement, hypothesis_type) tuples
            max_workers: Maximum concurrent API calls

        Returns:
            Dict mapping index -> list of predictions
        """
        if not self.claude_client or not hypotheses:
            return {}

        results = {}
        total = len(hypotheses)
        print(f"    Generating predictions for {total} hypotheses using {max_workers} workers...")

        def generate_for_hypothesis(item):
            idx, statement, h_type = item
            predictions = self._generate_predictions(statement, h_type)
            return idx, predictions

        completed = 0
        with ThreadPoolExecutor(max_workers=max_workers) as executor:
            futures = {
                executor.submit(generate_for_hypothesis, h): h[0]
                for h in hypotheses
            }

            for future in as_completed(futures):
                try:
                    idx, predictions = future.result()
                    results[idx] = predictions
                    completed += 1
                    if completed % 10 == 0 or completed == total:
                        print(f"    Progress: {completed}/{total} predictions generated")
                except Exception as e:
                    idx = futures[future]
                    print(f"    Warning: Failed to generate predictions for index {idx}: {e}")
                    results[idx] = []

        return results

    def _infer_domain(self, hypothesis_statement: str) -> str:
        """Infer scientific domain from hypothesis statement using Claude."""
        if not self.claude_client:
            return ""

        try:
            prompt = f"""What is the primary scientific domain of this hypothesis?
"{hypothesis_statement}"

Return ONE of: physics, chemistry, biology, medicine, psychology,
neuroscience, ecology, geology, astronomy, computer_science,
mathematics, economics, sociology, or 'interdisciplinary' if multiple.

Return ONLY the domain name, no other text."""

            response = self.claude_client.messages.create(
                model="claude-sonnet-4-20250514",
                max_tokens=50,
                messages=[{"role": "user", "content": prompt}]
            )

            return response.content[0].text.strip().lower()
        except Exception as e:
            print(f"  Warning: Failed to infer domain: {e}")
            return ""

    # --------------------------------------------------------------------------
    # Extraction Methods
    # --------------------------------------------------------------------------

    def extract_open_question_elaboration(
        self,
        limit: int = 500
    ) -> List[OpenQuestionElaborationSample]:
        """Extract open_question_elaboration samples."""
        print(f"Extracting open_question_elaboration samples (limit={limit})...")

        records = self._run_query(OPEN_QUESTION_PRESSURE_POINTS_QUERY, {'limit': limit})

        samples = []
        for record in records:
            # Extract domain from theories if available
            domain = ""
            theories = record.get('related_theories', [])
            if theories and len(theories) > 0:
                domain = theories[0].get('domain', '')

            sample = OpenQuestionElaborationSample(
                question_id=record.get('question_id', ''),
                question_text=record.get('text', ''),
                gap_type=record.get('gap_type', 'empirical'),
                importance=float(record.get('importance', 0.5)),
                tractability=float(record.get('tractability', 0.5)),
                blocking_factors=record.get('blocking_factors', []) or [],
                related_claims=record.get('related_claims', []) or [],
                related_theories=record.get('related_theories', []) or [],
                related_evidence=record.get('related_evidence', []) or [],
                existing_sub_questions=record.get('sub_questions', []) or [],
                domain=domain,
                target='',  # To be generated
                source_doc_id=record.get('source_doc_id', 'unknown'),
                extraction_timestamp=self.timestamp,
            )

            if validate_open_question_elaboration(asdict(sample)):
                samples.append(sample)

        print(f"  Extracted {len(samples)} valid samples")
        return samples

    def extract_hypothesis_proposal(
        self,
        limit: int = 500
    ) -> List[HypothesisProposalSample]:
        """Extract hypothesis_proposal samples from anomalies and open questions."""
        print(f"Extracting hypothesis_proposal samples (limit={limit})...")

        samples = []

        # Extract from anomalies
        anomaly_records = self._run_query(
            ANOMALY_PRESSURE_POINTS_QUERY,
            {'limit': limit // 2}
        )

        for record in anomaly_records:
            # Get domain from affected theories
            domain = ""
            theories = record.get('affected_theories', [])
            if theories and len(theories) > 0:
                domain = theories[0].get('domain', '')

            sample = HypothesisProposalSample(
                pressure_point_type='anomaly',
                pressure_point_id=record.get('anomaly_id', ''),
                pressure_point_content=record.get('content', ''),
                pressure_point_severity=record.get('severity', 'significant'),
                affected_claims=record.get('affected_claims', []) or [],
                existing_evidence=[],  # Will be populated via separate query if needed
                related_theories=record.get('affected_theories', []) or [],
                related_hypotheses=[],
                domain=domain,
                existing_hypothesis_ids=[],
                target='',
                source_doc_id=record.get('source_doc_id', 'unknown'),
                extraction_timestamp=self.timestamp,
            )

            if validate_hypothesis_proposal(asdict(sample)):
                samples.append(sample)

        # Extract from open questions
        oq_records = self._run_query(
            OPEN_QUESTION_PRESSURE_POINTS_QUERY,
            {'limit': limit // 2}
        )

        for record in oq_records:
            domain = ""
            theories = record.get('related_theories', [])
            if theories and len(theories) > 0:
                domain = theories[0].get('domain', '')

            sample = HypothesisProposalSample(
                pressure_point_type='open_question',
                pressure_point_id=record.get('question_id', ''),
                pressure_point_content=record.get('text', ''),
                pressure_point_severity=str(record.get('importance', 0.5)),
                affected_claims=record.get('related_claims', []) or [],
                existing_evidence=record.get('related_evidence', []) or [],
                related_theories=record.get('related_theories', []) or [],
                related_hypotheses=[],
                domain=domain,
                existing_hypothesis_ids=[],
                target='',
                source_doc_id=record.get('source_doc_id', 'unknown'),
                extraction_timestamp=self.timestamp,
            )

            if validate_hypothesis_proposal(asdict(sample)):
                samples.append(sample)

        print(f"  Extracted {len(samples)} valid samples")
        return samples

    def extract_mechanism_proposal(
        self,
        limit: int = 500
    ) -> List[MechanismProposalSample]:
        """Extract mechanism_proposal samples."""
        print(f"Extracting mechanism_proposal samples (limit={limit})...")

        records = self._run_query(ANOMALY_PRESSURE_POINTS_QUERY, {'limit': limit})

        # Get existing mechanisms for context
        mechanism_records = self._run_query(EXISTING_MECHANISMS_QUERY, {'limit': 50})
        existing_mechanisms = [
            {
                'id': m.get('mechanism_id', ''),
                'name': m.get('name', ''),
                'description': m.get('description', ''),
                'level': m.get('level', 'unknown'),
            }
            for m in mechanism_records
        ]

        samples = []
        for record in records:
            # Determine domain level from theories or use default
            domain_level = 'unknown'
            domain = ""
            theories = record.get('affected_theories', [])
            if theories and len(theories) > 0:
                domain = theories[0].get('domain', '') or ''
                # Infer level from domain (matching graph schema enum)
                # Schema levels: molecular, cellular, organismal, population, social, physical
                domain_lower = domain.lower() if domain else ''
                if any(x in domain_lower for x in ['molecular', 'biochem', 'protein', 'gene']):
                    domain_level = 'molecular'
                elif any(x in domain_lower for x in ['cell', 'cellular']):
                    domain_level = 'cellular'
                elif any(x in domain_lower for x in ['neural', 'brain', 'cognitive', 'organ', 'organism']):
                    domain_level = 'organismal'
                elif any(x in domain_lower for x in ['population', 'ecology', 'evolution', 'species']):
                    domain_level = 'population'
                elif any(x in domain_lower for x in ['social', 'economic', 'political', 'cultural']):
                    domain_level = 'social'
                elif any(x in domain_lower for x in ['physics', 'quantum', 'nuclear', 'cosmology']):
                    domain_level = 'physical'

            # Extract known components from existing mechanisms in domain
            known_components = []
            for m in existing_mechanisms:
                if isinstance(m.get('components'), list):
                    known_components.extend(m['components'][:5])
            known_components = list(set(known_components))[:20]

            sample = MechanismProposalSample(
                anomaly_id=record.get('anomaly_id', ''),
                anomaly_content=record.get('content', ''),
                anomaly_type=record.get('anomaly_type', 'unexplained_observation'),
                severity=record.get('severity', 'significant'),
                claims_to_explain=record.get('affected_claims', []) or [],
                existing_mechanisms=existing_mechanisms[:10],
                known_components=known_components,
                domain_level=domain_level,
                domain=domain,
                target='',
                source_doc_id=record.get('source_doc_id', 'unknown'),
                extraction_timestamp=self.timestamp,
            )

            if validate_mechanism_proposal(asdict(sample)):
                samples.append(sample)

        print(f"  Extracted {len(samples)} valid samples")
        return samples

    def extract_experiment_design(
        self,
        limit: int = 500
    ) -> List[ExperimentDesignSample]:
        """Extract experiment_design samples."""
        print(f"Extracting experiment_design samples (limit={limit})...")

        records = self._run_query(HYPOTHESIS_QUERY, {'limit': limit})

        # Get available methods
        method_records = self._run_query(AVAILABLE_METHODS_QUERY, {'limit': 30})
        available_methods = [
            {
                'id': m.get('method_id', ''),
                'name': m.get('name', ''),
                'description': m.get('description', ''),
                'type': m.get('method_type', 'experimental'),
                'limitations': m.get('limitations', []),
            }
            for m in method_records
        ]

        # Get similar experiments
        exp_records = self._run_query(SIMILAR_EXPERIMENTS_QUERY, {'limit': 30})
        similar_experiments = [
            {
                'id': e.get('experiment_id', ''),
                'description': e.get('description', ''),
                'design_type': e.get('design_type', 'controlled'),
                'variables_manipulated': e.get('variables_manipulated', []),
                'variables_measured': e.get('variables_measured', []),
            }
            for e in exp_records
        ]

        # Aggregate unique limitations from available methods as constraints
        all_limitations = []
        for m in available_methods:
            all_limitations.extend(m.get('limitations', []))
        aggregated_constraints = list(set(all_limitations))[:10]  # Deduplicate, limit to 10

        samples = []
        generated_count = {'predictions': 0, 'domain': 0}
        total_records = len(records)
        print(f"  Processing {total_records} hypothesis records...")

        # Phase 1: Collect hypotheses that need predictions
        hypotheses_needing_predictions = []
        for i, record in enumerate(records):
            predicted_observations = record.get('predicted_observations', []) or []
            if not predicted_observations and self.claude_client:
                hypothesis_statement = record.get('statement', '')
                hypothesis_type = record.get('hypothesis_type', 'explanatory')
                hypotheses_needing_predictions.append((i, hypothesis_statement, hypothesis_type))

        # Phase 2: Batch generate predictions (concurrent)
        prediction_results = {}
        if hypotheses_needing_predictions:
            print(f"  Found {len(hypotheses_needing_predictions)} hypotheses needing predictions...")
            prediction_results = self._generate_predictions_batch(
                hypotheses_needing_predictions,
                max_workers=20
            )
            generated_count['predictions'] = len([v for v in prediction_results.values() if v])

        # Phase 3: Build samples with generated predictions
        for i, record in enumerate(records):
            pressure_point = record.get('pressure_point', {}) or {}
            generated_fields = {}

            # Get predicted_observations from graph or from batch results
            predicted_observations = record.get('predicted_observations', []) or []
            if not predicted_observations and i in prediction_results:
                predicted_observations = prediction_results[i]
                if predicted_observations:
                    generated_fields['predicted_observations'] = True

            # Get domain from pressure_point or infer via Claude
            domain = pressure_point.get('domain', '')
            if not domain and self.claude_client:
                hypothesis_statement = record.get('statement', '')
                domain = self._infer_domain(hypothesis_statement)
                if domain:
                    generated_fields['domain'] = True
                    generated_count['domain'] += 1

            sample = ExperimentDesignSample(
                hypothesis_id=record.get('hypothesis_id', ''),
                hypothesis_statement=record.get('statement', ''),
                hypothesis_type=record.get('hypothesis_type', 'explanatory'),
                predicted_observations=predicted_observations,
                available_methods=available_methods,
                similar_experiments=similar_experiments[:5],
                constraints=aggregated_constraints,
                domain=domain,
                target='',
                source_doc_id=record.get('source_doc_id', 'unknown'),
                extraction_timestamp=self.timestamp,
                generated_fields=generated_fields,
            )

            if validate_experiment_design(asdict(sample)):
                samples.append(sample)

        if generated_count['predictions'] or generated_count['domain']:
            print(f"  Claude generated: {generated_count['predictions']} prediction sets, {generated_count['domain']} domains")

        print(f"  Extracted {len(samples)} valid samples")
        return samples

    def extract_rival_hypothesis_generation(
        self,
        limit: int = 500
    ) -> List[RivalHypothesisSample]:
        """Extract rival_hypothesis_generation samples."""
        print(f"Extracting rival_hypothesis_generation samples (limit={limit})...")

        records = self._run_query(HYPOTHESIS_QUERY, {'limit': limit})

        samples = []
        for record in records:
            pressure_point = record.get('pressure_point', {}) or {}

            sample = RivalHypothesisSample(
                hypothesis_a_id=record.get('hypothesis_id', ''),
                hypothesis_a_statement=record.get('statement', ''),
                hypothesis_a_type=record.get('hypothesis_type', 'explanatory'),
                hypothesis_a_predictions=record.get('predicted_observations', []) or [],
                addressed_pressure_point_id=pressure_point.get('id', ''),
                addressed_pressure_point_content=pressure_point.get('content', ''),
                existing_rivals=record.get('existing_rivals', []) or [],
                supporting_evidence=record.get('supporting_evidence', []) or [],
                contradicting_evidence=record.get('contradicting_evidence', []) or [],
                related_claims=record.get('related_claims', []) or [],  # Claims that support this hypothesis
                related_theories=[],  # Could add separate query
                domain='',
                target='',
                source_doc_id=record.get('source_doc_id', 'unknown'),
                extraction_timestamp=self.timestamp,
            )

            if validate_rival_hypothesis(asdict(sample)):
                samples.append(sample)

        print(f"  Extracted {len(samples)} valid samples")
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
        """Extract all discovery task samples.

        Args:
            output_dir: Directory to save extracted samples
            limits: Dict mapping task_type -> limit
            tasks: List of tasks to extract (None = all)
            dry_run: If True, don't write files

        Returns:
            Dict mapping task_type -> count of extracted samples
        """
        default_limits = {
            'open_question_elaboration': 500,
            'hypothesis_proposal': 1000,
            'mechanism_proposal': 500,
            'experiment_design': 500,
            'rival_hypothesis_generation': 500,
        }

        if limits is None:
            limits = default_limits
        else:
            limits = {**default_limits, **limits}

        all_tasks = [
            'open_question_elaboration',
            'hypothesis_proposal',
            'mechanism_proposal',
            'experiment_design',
            'rival_hypothesis_generation',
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

            if task == 'open_question_elaboration':
                samples = self.extract_open_question_elaboration(limit)
            elif task == 'hypothesis_proposal':
                samples = self.extract_hypothesis_proposal(limit)
            elif task == 'mechanism_proposal':
                samples = self.extract_mechanism_proposal(limit)
            elif task == 'experiment_design':
                samples = self.extract_experiment_design(limit)
            elif task == 'rival_hypothesis_generation':
                samples = self.extract_rival_hypothesis_generation(limit)
            else:
                samples = []

            counts[task] = len(samples)

            # Save to file
            if not dry_run and samples:
                output_path = output_dir / f"{task}.json"
                with open(output_path, 'w') as f:
                    json.dump([asdict(s) for s in samples], f, indent=2)
                print(f"  Saved {len(samples)} samples to {output_path}")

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
    parser = argparse.ArgumentParser(description='Extract discovery task data from Neo4j')
    parser.add_argument('--task', type=str, default='all',
                        help='Task to extract (or "all")')
    parser.add_argument('--limit', type=int, default=500,
                        help='Max samples per task')
    parser.add_argument('--output-dir', type=str,
                        default='data/discovery_samples_v1',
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
        extractor = DiscoveryDataExtractor(driver)

        output_dir = Path(__file__).parent.parent / args.output_dir

        tasks = None if args.task == 'all' else [args.task]
        limits = {t: args.limit for t in [
            'open_question_elaboration',
            'hypothesis_proposal',
            'mechanism_proposal',
            'experiment_design',
            'rival_hypothesis_generation',
        ]}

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
