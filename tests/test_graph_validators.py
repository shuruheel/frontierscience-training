#!/usr/bin/env python3
"""
Test 5-stage validation pipeline.

Verifies that validators correctly identify schema violations,
hallucination classes, and produce proper validation results.
"""

import sys
import os

# Add scripts directory to path for imports
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import unittest


class TestSchemaComplianceValidator(unittest.TestCase):
    """Test SchemaComplianceValidator (Stage 1 - HARD GATE)."""

    def test_rejects_invalid_node_type(self):
        """SchemaComplianceValidator rejects unknown node types."""
        from src.graph_improvement.action_validators import SchemaComplianceValidator, GraphContext
        from src.graph_improvement.action_schema import AddNodeAction

        validator = SchemaComplianceValidator()

        # Create action with invalid node type
        action = AddNodeAction(
            node_type="InvalidType",  # Not in VALID_NODE_TYPES
            properties={"name": "test"},
            source_doc_id="doc_1",
            justification="Test"
        )

        context = GraphContext()
        result = validator.validate(action, context)

        self.assertFalse(result.valid)
        self.assertGreater(len(result.errors), 0)
        self.assertIn("InvalidType", result.errors[0])

    def test_accepts_valid_node_type(self):
        """SchemaComplianceValidator accepts valid node types."""
        from src.graph_improvement.action_validators import SchemaComplianceValidator, GraphContext
        from src.graph_improvement.action_schema import AddNodeAction

        validator = SchemaComplianceValidator()

        action = AddNodeAction(
            node_type="Claim",  # Valid type
            properties={"content": "test claim"},
            source_doc_id="doc_1",
            justification="Test"
        )

        context = GraphContext()
        result = validator.validate(action, context)

        # Should pass node type check (may fail other checks)
        node_type_error = any("node type" in e.lower() for e in result.errors)
        self.assertFalse(node_type_error)

    def test_rejects_invalid_relationship_type(self):
        """SchemaComplianceValidator rejects unknown relationship types."""
        from src.graph_improvement.action_validators import SchemaComplianceValidator, GraphContext
        from src.graph_improvement.action_schema import ProposeEdgeAction

        validator = SchemaComplianceValidator()

        action = ProposeEdgeAction(
            source_node_id="node_1",
            target_node_id="node_2",
            relationship_type="INVALID_REL",  # Not in VALID_RELATIONSHIP_TYPES
            justification="Test"
        )

        context = GraphContext(source_exists=True, target_exists=True)
        result = validator.validate(action, context)

        self.assertFalse(result.valid)
        self.assertGreater(len(result.errors), 0)

    def test_accepts_valid_relationship_type(self):
        """SchemaComplianceValidator accepts valid relationship types."""
        from src.graph_improvement.action_validators import SchemaComplianceValidator, GraphContext
        from src.graph_improvement.action_schema import ProposeEdgeAction

        validator = SchemaComplianceValidator()

        action = ProposeEdgeAction(
            source_node_id="node_1",
            target_node_id="node_2",
            relationship_type="SUPPORTS",  # Valid type
            justification="Test"
        )

        context = GraphContext(source_exists=True, target_exists=True)
        result = validator.validate(action, context)

        # Check no relationship type error
        rel_type_error = any("relationship type" in e.lower() for e in result.errors)
        self.assertFalse(rel_type_error)


class TestGradedHallucinationDetector(unittest.TestCase):
    """Test GradedHallucinationDetector (Stage 3 - THREE-CLASS)."""

    def test_detects_fabricated(self):
        """Detector returns FABRICATED when source doc doesn't exist."""
        from src.graph_improvement.action_validators import GradedHallucinationDetector, GraphContext, HallucinationClass
        from src.graph_improvement.action_schema import AddNodeAction

        detector = GradedHallucinationDetector()

        action = AddNodeAction(
            node_type="Claim",
            properties={"content": "test"},
            source_doc_id="nonexistent_doc",
            source_location="p. 42",
            justification="Test"
        )

        context = GraphContext(
            source_doc_exists=False,  # Source doesn't exist
            source_location_valid=False
        )

        result = detector.classify(action, context)

        self.assertEqual(result.classification, HallucinationClass.FABRICATED)
        self.assertEqual(result.action, "reject")
        self.assertLess(result.penalty, 0)  # Should have negative penalty

    def test_detects_misattributed(self):
        """Detector returns MISATTRIBUTED when location is wrong."""
        from src.graph_improvement.action_validators import GradedHallucinationDetector, GraphContext, HallucinationClass
        from src.graph_improvement.action_schema import AddNodeAction

        detector = GradedHallucinationDetector()

        action = AddNodeAction(
            node_type="Claim",
            properties={"content": "test"},
            source_doc_id="existing_doc",
            source_location="p. 9999",  # Invalid location
            justification="Test"
        )

        context = GraphContext(
            source_doc_exists=True,
            source_location_valid=False  # Location invalid
        )

        result = detector.classify(action, context)

        self.assertEqual(result.classification, HallucinationClass.MISATTRIBUTED)
        self.assertEqual(result.action, "human_review")
        self.assertLess(result.penalty, 0)  # Should have penalty, but less than fabricated

    def test_detects_speculative(self):
        """Detector returns SPECULATIVE when explicitly labeled."""
        from src.graph_improvement.action_validators import GradedHallucinationDetector, GraphContext, HallucinationClass
        from src.graph_improvement.action_schema import AddNodeAction, EvidenceStatus

        detector = GradedHallucinationDetector()

        action = AddNodeAction(
            node_type="Hypothesis",
            properties={"statement": "Speculative hypothesis"},
            source_doc_id="doc_1",
            evidence_status=EvidenceStatus.SPECULATIVE.value,  # Explicitly speculative
            justification="Test"
        )

        context = GraphContext(
            source_doc_exists=True,
            source_location_valid=True
        )

        result = detector.classify(action, context)

        self.assertEqual(result.classification, HallucinationClass.SPECULATIVE)
        self.assertEqual(result.action, "allow_speculative")
        self.assertGreaterEqual(result.bonus, 0)  # May have bonus for honesty

    def test_detects_verified(self):
        """Detector returns VERIFIED when source exists and is valid."""
        from src.graph_improvement.action_validators import GradedHallucinationDetector, GraphContext, HallucinationClass
        from src.graph_improvement.action_schema import AddNodeAction

        detector = GradedHallucinationDetector()

        action = AddNodeAction(
            node_type="Claim",
            properties={"content": "Verified claim"},
            source_doc_id="existing_doc",
            source_location="p. 42",
            justification="Test"
        )

        context = GraphContext(
            source_doc_exists=True,
            source_location_valid=True
        )

        result = detector.classify(action, context)

        self.assertEqual(result.classification, HallucinationClass.VERIFIED)
        self.assertEqual(result.action, "proceed")


class TestValidatorRegistry(unittest.TestCase):
    """Test ActionValidatorRegistry routes to correct validators."""

    def test_registry_returns_validators_for_propose_edge(self):
        """Registry returns correct validators for propose_edge."""
        from src.graph_improvement.action_validators import ActionValidatorRegistry
        from src.graph_improvement.action_schema import ActionType

        registry = ActionValidatorRegistry()
        validators = registry.get_validators_for_action(ActionType.PROPOSE_EDGE)

        # Should include schema compliance
        validator_names = [v.name for v in validators]
        self.assertIn('schema_compliance', validator_names)

    def test_registry_returns_validators_for_add_node(self):
        """Registry returns correct validators for add_node."""
        from src.graph_improvement.action_validators import ActionValidatorRegistry
        from src.graph_improvement.action_schema import ActionType

        registry = ActionValidatorRegistry()
        validators = registry.get_validators_for_action(ActionType.ADD_NODE)

        validator_names = [v.name for v in validators]
        self.assertIn('schema_compliance', validator_names)
        # Should include orphan prevention
        self.assertIn('orphan_prevention', validator_names)

    def test_registry_handles_all_action_types(self):
        """Registry handles all 7 action types without error."""
        from src.graph_improvement.action_validators import ActionValidatorRegistry
        from src.graph_improvement.action_schema import ActionType

        registry = ActionValidatorRegistry()

        for action_type in ActionType:
            validators = registry.get_validators_for_action(action_type)
            self.assertIsNotNone(validators)
            self.assertGreater(len(validators), 0)


class TestOrphanPreventionValidator(unittest.TestCase):
    """Test OrphanPreventionValidator."""

    def test_warns_on_node_without_edges(self):
        """Validator warns when AddNode has no proposed edges."""
        from src.graph_improvement.action_validators import OrphanPreventionValidator, GraphContext
        from src.graph_improvement.action_schema import AddNodeAction

        validator = OrphanPreventionValidator()

        action = AddNodeAction(
            node_type="Claim",
            properties={"content": "Orphan claim"},
            source_doc_id="doc_1",
            proposed_edges=[],  # No edges!
            justification="Test"
        )

        context = GraphContext()
        result = validator.validate(action, context)

        # Should have warning or error about orphan
        has_orphan_concern = (
            any("orphan" in e.lower() for e in result.errors) or
            any("orphan" in w.lower() for w in result.warnings)
        )
        self.assertTrue(has_orphan_concern)

    def test_accepts_node_with_edges(self):
        """Validator accepts AddNode with proposed edges."""
        from src.graph_improvement.action_validators import OrphanPreventionValidator, GraphContext
        from src.graph_improvement.action_schema import AddNodeAction

        validator = OrphanPreventionValidator()

        action = AddNodeAction(
            node_type="Claim",
            properties={"content": "Connected claim"},
            source_doc_id="doc_1",
            proposed_edges=[{"target_id": "node_1", "relationship_type": "SUPPORTS"}],
            justification="Test"
        )

        context = GraphContext()
        result = validator.validate(action, context)

        # Should not have orphan error
        orphan_error = any("orphan" in e.lower() for e in result.errors)
        self.assertFalse(orphan_error)


class TestMonotonicityValidator(unittest.TestCase):
    """Test MonotonicityValidator for confidence changes."""

    def test_flags_confidence_increase(self):
        """Validator flags confidence increase for human review."""
        from src.graph_improvement.action_validators import MonotonicityValidator, GraphContext
        from src.graph_improvement.action_schema import UpdateNodeAction

        validator = MonotonicityValidator()

        action = UpdateNodeAction(
            node_id="claim_1",
            property_updates={"certainty_degree": 0.9},
            confidence_change=0.2,  # Positive = increase
            justification="Test"
        )

        context = GraphContext(
            node_exists=True,
            node_properties={"certainty_degree": 0.7}
        )

        result = validator.validate(action, context)

        # Should flag for review (warning or metadata)
        needs_review = (
            result.metadata.get('requires_human_review', False) or
            any("confidence" in w.lower() for w in result.warnings)
        )
        self.assertTrue(needs_review)


if __name__ == '__main__':
    unittest.main(verbosity=2)
