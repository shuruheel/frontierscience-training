#!/usr/bin/env python3
"""
Phase 5: Dynamic Rubric Generator

Generates context-specific rubrics from graph state, implementing the
FrontierScience insight that rubrics should be tailored to each problem.

Key Features:
- Adjusts axis weights based on graph context
- Adds supplementary axes when appropriate
- Computes context-specific pass thresholds
"""

import logging
from dataclasses import dataclass, field
from typing import List, Dict, Any, Optional

from src.verification.rubric_components import (
    RubricAxis,
    RubricContext,
    RubricAggregator,
    # Core axes
    EvidenceGroundingAxis,
    ContradictionAwarenessAxis,
    AnomalySensitivityAxis,
    DiscriminativeValueAxis,
    MethodologicalPlausibilityAxis,
    EpistemicCalibrationAxis,
    # Supplementary axes
    NoveltyValueAxis,
    ExperimentalRigorAxis,
    RivalDiversityAxis,
)

logger = logging.getLogger(__name__)


# =============================================================================
# Data Classes
# =============================================================================

@dataclass
class DynamicRubric:
    """A context-specific rubric generated from graph state.

    Attributes:
        context_id: ID of the pressure point this rubric targets
        aggregator: RubricAggregator with configured axes
        total_points: Sum of max points across all axes
        pass_threshold: Points needed for success (default: 70%)
        context_notes: Explanations for rubric customizations
    """
    context_id: str
    aggregator: RubricAggregator
    total_points: int
    pass_threshold: float
    context_notes: List[str] = field(default_factory=list)

    @property
    def axes(self) -> List[RubricAxis]:
        """Convenience accessor for axes."""
        return self.aggregator.axes


@dataclass
class RubricGeneratorConfig:
    """Configuration for dynamic rubric generation.

    Attributes:
        contradiction_density_threshold: Weight contradiction axis above this
        evidence_scarcity_threshold: Weight evidence axis below this count
        anomaly_severity_boost: Double anomaly weight for this severity
        oq_importance_threshold: Add novelty axis above this importance
        base_pass_threshold: Default pass threshold (70%)
    """
    contradiction_density_threshold: float = 0.3
    evidence_scarcity_threshold: int = 3
    anomaly_severity_boost: str = "critical"
    oq_importance_threshold: float = 0.8
    base_pass_threshold: float = 0.7


# =============================================================================
# Rubric Generator
# =============================================================================

class RubricGenerator:
    """Generates rubrics dynamically based on graph context.

    The generator:
    1. Starts with 6 core axes (10 points)
    2. Adjusts weights based on graph state
    3. Adds supplementary axes when appropriate
    4. Computes context-specific pass threshold

    This mirrors FrontierScience's approach where expert rubrics are
    tailored to each problem's characteristics.
    """

    def __init__(
        self,
        config: Optional[RubricGeneratorConfig] = None,
    ):
        """Initialize generator.

        Args:
            config: RubricGeneratorConfig or None for defaults
        """
        self.config = config or RubricGeneratorConfig()

    def generate(
        self,
        context: RubricContext,
        task_type: Optional[str] = None
    ) -> DynamicRubric:
        """Generate a context-specific rubric.

        Args:
            context: RubricContext with graph-derived information
            task_type: Optional task type override (uses context.task_type if None)

        Returns:
            DynamicRubric with customized axes and thresholds
        """
        task = task_type or context.task_type
        notes = []

        # Step 1: Create core axes
        axes = self._create_core_axes()

        # Step 2: Adjust weights based on context
        axes, weight_notes = self._adjust_weights(axes, context)
        notes.extend(weight_notes)

        # Step 3: Add task-specific axes
        axes, task_notes = self._add_task_axes(axes, task, context)
        notes.extend(task_notes)

        # Step 4: Compute total points and threshold
        total_points = sum(
            axis.max_points * axis.weight_multiplier
            for axis in axes
        )
        pass_threshold = self._compute_threshold(context, total_points)

        # Create aggregator
        aggregator = RubricAggregator(
            axes=axes,
            pass_threshold=pass_threshold / total_points if total_points > 0 else 0.7,
        )

        logger.info(
            f"[RubricGen] Generated rubric: {len(axes)} axes, "
            f"{total_points:.0f} points, {pass_threshold:.0f} to pass"
        )

        return DynamicRubric(
            context_id=context.pressure_point_id,
            aggregator=aggregator,
            total_points=int(total_points),
            pass_threshold=pass_threshold,
            context_notes=notes,
        )

    def _create_core_axes(self) -> List[RubricAxis]:
        """Create the 6 core rubric axes."""
        return [
            EvidenceGroundingAxis(),         # 2 points
            ContradictionAwarenessAxis(),    # 1 point
            AnomalySensitivityAxis(),        # 1 point
            DiscriminativeValueAxis(),       # 2 points
            MethodologicalPlausibilityAxis(), # 2 points
            EpistemicCalibrationAxis(),      # 2 points
        ]

    def _adjust_weights(
        self,
        axes: List[RubricAxis],
        context: RubricContext
    ) -> tuple[List[RubricAxis], List[str]]:
        """Adjust axis weights based on context.

        Returns:
            Tuple of (adjusted axes, adjustment notes)
        """
        notes = []

        # Find axes by name
        axis_map = {axis.name: axis for axis in axes}

        # High contradiction density -> increase contradiction weight
        if context.contradiction_density > self.config.contradiction_density_threshold:
            if 'contradiction_awareness' in axis_map:
                axis_map['contradiction_awareness'].weight_multiplier = 1.5
                notes.append(
                    f"Increased contradiction weight (density={context.contradiction_density:.2f})"
                )

        # Low evidence count -> stricter grounding
        if context.evidence_count < self.config.evidence_scarcity_threshold:
            if 'evidence_grounding' in axis_map:
                axis_map['evidence_grounding'].weight_multiplier = 1.3
                notes.append(
                    f"Increased grounding weight (evidence_count={context.evidence_count})"
                )

        # Critical anomaly -> anomaly awareness critical
        if context.anomaly_severity == self.config.anomaly_severity_boost:
            if 'anomaly_sensitivity' in axis_map:
                axis_map['anomaly_sensitivity'].weight_multiplier = 2.0
                notes.append("Critical anomaly - doubled anomaly weight")

        # Unresolved contradiction -> stricter calibration
        if context.has_unresolved_contradiction:
            if 'epistemic_calibration' in axis_map:
                axis_map['epistemic_calibration'].weight_multiplier = 1.3
                notes.append("Unresolved contradiction - increased calibration weight")

        return axes, notes

    def _add_task_axes(
        self,
        axes: List[RubricAxis],
        task_type: str,
        context: RubricContext
    ) -> tuple[List[RubricAxis], List[str]]:
        """Add task-specific supplementary axes.

        Returns:
            Tuple of (axes with additions, addition notes)
        """
        notes = []

        # High-importance OpenQuestion -> novelty axis
        if context.open_question_importance > self.config.oq_importance_threshold:
            axes.append(NoveltyValueAxis(weight_multiplier=1.5))
            notes.append("High-importance OQ - added NoveltyValueAxis")

        # Task-specific axes
        if task_type == 'experiment_design':
            axes.append(ExperimentalRigorAxis())
            notes.append("Experiment task - added ExperimentalRigorAxis")

        elif task_type == 'rival_hypothesis_generation':
            axes.append(RivalDiversityAxis())
            notes.append("Rival task - added RivalDiversityAxis")

        elif task_type == 'mechanism_proposal':
            # Could add MechanismCoherenceAxis if needed
            pass

        elif task_type == 'hypothesis_proposal':
            # Novelty is more important for hypothesis proposals
            for axis in axes:
                if axis.name == 'discriminative_value':
                    axis.weight_multiplier = 1.2
                    notes.append("Hypothesis task - increased discriminative value weight")
                    break

        elif task_type == 'open_question_elaboration':
            # Tractability matters more
            for axis in axes:
                if axis.name == 'methodological_plausibility':
                    axis.weight_multiplier = 1.3
                    notes.append("OQ elaboration - increased method plausibility weight")
                    break

        return axes, notes

    def _compute_threshold(
        self,
        context: RubricContext,
        total_points: float
    ) -> float:
        """Compute context-specific pass threshold.

        Base threshold is 70% (7/10 FrontierScience philosophy).
        Adjustments:
        - High contradiction density: +5%
        - Critical anomaly: +5%
        - Low evidence: -5% (more lenient when data sparse)
        """
        base = self.config.base_pass_threshold

        # Adjustments
        if context.contradiction_density > 0.5:
            base += 0.05  # Stricter when many contradictions

        if context.anomaly_severity == 'critical':
            base += 0.05  # Stricter for critical anomalies

        if context.evidence_count < 2:
            base -= 0.05  # More lenient when data sparse

        # Clamp to reasonable range
        base = max(0.5, min(0.85, base))

        return base * total_points


# =============================================================================
# Context Builder Helper
# =============================================================================

class RubricContextBuilder:
    """Builds RubricContext from graph queries.

    Extends the epistemic_context.py patterns for Phase 5.
    """

    def __init__(self, neo4j_driver):
        """Initialize with Neo4j driver."""
        self.driver = neo4j_driver

    def build_context(
        self,
        pressure_point_id: str,
        pressure_point_type: str,
        task_type: str,
        proposal: Any = None,
    ) -> RubricContext:
        """Build RubricContext from graph queries.

        Args:
            pressure_point_id: ID of the OpenQuestion, Anomaly, or Claim
            pressure_point_type: "open_question", "anomaly", or "claim"
            task_type: The task type being performed
            proposal: Optional proposal for extracting expressed confidence

        Returns:
            RubricContext populated from graph
        """
        context = RubricContext(
            pressure_point_id=pressure_point_id,
            pressure_point_type=pressure_point_type,
            task_type=task_type,
        )

        # Query evidence
        evidence_data = self._query_evidence(pressure_point_id)
        context.evidence_count = evidence_data.get('total', 0)
        context.existing_evidence_ids = evidence_data.get('ids', [])
        context.supporting_evidence_count = evidence_data.get('supporting', 0)
        context.contradicting_evidence_count = evidence_data.get('contradicting', 0)

        # Query contradictions
        contradiction_data = self._query_contradictions(pressure_point_id)
        context.contradiction_count = contradiction_data.get('count', 0)
        context.has_unresolved_contradiction = contradiction_data.get('has_unresolved', False)
        context.contradiction_density = contradiction_data.get('density', 0.0)

        # Query anomalies
        anomaly_data = self._query_anomalies(pressure_point_id)
        context.anomaly_count = anomaly_data.get('count', 0)
        context.anomaly_severity = anomaly_data.get('max_severity', '')
        context.has_critical_anomaly = anomaly_data.get('has_critical', False)

        # Query OpenQuestion importance
        if pressure_point_type == 'open_question':
            oq_data = self._query_open_question(pressure_point_id)
            context.open_question_importance = oq_data.get('importance', 0.5)
            context.bridges_subgraphs = oq_data.get('bridges', False)

        # Compute max allowed confidence
        context.max_allowed_confidence = self._compute_max_confidence(context)

        # Extract expressed confidence from proposal
        if proposal and hasattr(proposal, 'confidence'):
            context.expressed_confidence = proposal.confidence

        return context

    def _query_evidence(self, node_id: str) -> Dict[str, Any]:
        """Query evidence related to a node."""
        query = """
        MATCH (n {id: $node_id})
        OPTIONAL MATCH (e:Evidence)-[:SUPPORTS]->(n)
        OPTIONAL MATCH (e2:Evidence)-[:REFUTES]->(n)
        WITH n,
             collect(DISTINCT e.id) AS supporting_ids,
             collect(DISTINCT e2.id) AS refuting_ids
        RETURN
            size(supporting_ids) + size(refuting_ids) AS total,
            supporting_ids + refuting_ids AS ids,
            size(supporting_ids) AS supporting,
            size(refuting_ids) AS contradicting
        """
        try:
            with self.driver.session() as session:
                result = session.run(query, node_id=node_id)
                record = result.single()
                if record:
                    return dict(record)
        except Exception as e:
            logger.warning(f"Error querying evidence for {node_id}: {e}")

        return {'total': 0, 'ids': [], 'supporting': 0, 'contradicting': 0}

    def _query_contradictions(self, node_id: str) -> Dict[str, Any]:
        """Query contradiction context."""
        query = """
        MATCH (n {id: $node_id})
        OPTIONAL MATCH (n)-[:CONTRADICTS]-(other)
        WITH n,
             count(DISTINCT other) AS contradiction_count
        // Compute density (contradictions relative to total relationships)
        OPTIONAL MATCH (n)-[r]-()
        WITH contradiction_count, count(r) AS total_rels
        RETURN
            contradiction_count AS count,
            contradiction_count > 0 AS has_unresolved,
            CASE WHEN total_rels > 0
                 THEN toFloat(contradiction_count) / total_rels
                 ELSE 0.0 END AS density
        """
        try:
            with self.driver.session() as session:
                result = session.run(query, node_id=node_id)
                record = result.single()
                if record:
                    return dict(record)
        except Exception as e:
            logger.warning(f"Error querying contradictions for {node_id}: {e}")

        return {'count': 0, 'has_unresolved': False, 'density': 0.0}

    def _query_anomalies(self, node_id: str) -> Dict[str, Any]:
        """Query anomaly context."""
        query = """
        MATCH (n {id: $node_id})
        OPTIONAL MATCH (a:Anomaly)-[:ANOMALOUS_TO]->(n)
        WITH collect(DISTINCT a) AS anomalies
        RETURN
            size(anomalies) AS count,
            CASE
                WHEN any(a IN anomalies WHERE a.severity = 'critical') THEN 'critical'
                WHEN any(a IN anomalies WHERE a.severity = 'significant') THEN 'significant'
                WHEN size(anomalies) > 0 THEN 'minor'
                ELSE '' END AS max_severity,
            any(a IN anomalies WHERE a.severity = 'critical') AS has_critical
        """
        try:
            with self.driver.session() as session:
                result = session.run(query, node_id=node_id)
                record = result.single()
                if record:
                    return dict(record)
        except Exception as e:
            logger.warning(f"Error querying anomalies for {node_id}: {e}")

        return {'count': 0, 'max_severity': '', 'has_critical': False}

    def _query_open_question(self, oq_id: str) -> Dict[str, Any]:
        """Query OpenQuestion importance and connectivity."""
        query = """
        MATCH (oq:OpenQuestion {id: $oq_id})
        // Count hypotheses addressing this question
        OPTIONAL MATCH (h:Hypothesis)-[:ADDRESSES]->(oq)
        WITH oq, count(DISTINCT h) AS connections
        // Check if bridges subgraphs (simplified: check for multiple linked hypotheses)
        OPTIONAL MATCH (h1:Hypothesis)-[:ADDRESSES]->(oq)<-[:ADDRESSES]-(h2:Hypothesis)
        WHERE h1 <> h2
        WITH oq, connections, count(h1) > 0 AS bridges
        RETURN
            COALESCE(oq.importance, 0.5) AS importance,
            bridges
        """
        try:
            with self.driver.session() as session:
                result = session.run(query, oq_id=oq_id)
                record = result.single()
                if record:
                    return dict(record)
        except Exception as e:
            logger.warning(f"Error querying OpenQuestion {oq_id}: {e}")

        return {'importance': 0.5, 'bridges': False}

    def _compute_max_confidence(self, context: RubricContext) -> float:
        """Compute maximum allowed confidence from context.

        Uses the same formula as epistemic_context.py.
        """
        base = 0.5

        # Evidence support
        if context.supporting_evidence_count >= 5:
            base += 0.25
        elif context.supporting_evidence_count >= 3:
            base += 0.15
        elif context.supporting_evidence_count >= 1:
            base += 0.1

        # Refutation penalty
        if context.contradicting_evidence_count > 0:
            base -= 0.1 * min(context.contradicting_evidence_count, 3)

        # Contradiction cap
        if context.has_unresolved_contradiction:
            base = min(base, 0.5)

        # Critical anomaly cap
        if context.has_critical_anomaly:
            base = min(base, 0.3)

        return max(0.1, min(0.95, base))


# =============================================================================
# Convenience Functions
# =============================================================================

def create_default_generator() -> RubricGenerator:
    """Create a RubricGenerator with default configuration."""
    return RubricGenerator()


def create_generator_from_config(config_dict: Dict[str, Any]) -> RubricGenerator:
    """Create RubricGenerator from config dictionary.

    Args:
        config_dict: Dictionary with keys matching RubricGeneratorConfig fields

    Returns:
        Configured RubricGenerator
    """
    config = RubricGeneratorConfig(
        contradiction_density_threshold=config_dict.get('contradiction_density_threshold', 0.3),
        evidence_scarcity_threshold=config_dict.get('evidence_scarcity_threshold', 3),
        anomaly_severity_boost=config_dict.get('anomaly_severity_boost', 'critical'),
        oq_importance_threshold=config_dict.get('oq_importance_threshold', 0.8),
        base_pass_threshold=config_dict.get('base_pass_threshold', 0.7),
    )
    return RubricGenerator(config)
