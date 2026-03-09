#!/usr/bin/env python3
"""
Test field alignment between P7 components.

Ensures all action schema fields are properly defined and consistent
across graph_writer, validators, and promotion gate.
"""

import sys
import os

# Add scripts directory to path for imports
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import unittest
from dataclasses import fields


class TestActionSchemaFields(unittest.TestCase):
    """Test that action schema has all required fields."""

    def test_base_action_has_scoring_fields(self):
        """BaseGraphAction has scoring fields expected by graph_writer."""
        from src.graph_improvement.action_schema import BaseGraphAction, ProposeEdgeAction

        # Create a test action
        action = ProposeEdgeAction(
            source_node_id="node_1",
            target_node_id="node_2",
            relationship_type="SUPPORTS",
            justification="Test"
        )

        # Check scoring fields exist
        self.assertTrue(hasattr(action, 'validation_score'))
        self.assertTrue(hasattr(action, 'semantic_score'))
        self.assertTrue(hasattr(action, 'novelty_score'))
        self.assertTrue(hasattr(action, 'critic_score'))

    def test_base_action_has_training_metadata(self):
        """BaseGraphAction has training metadata fields."""
        from src.graph_improvement.action_schema import ProposeEdgeAction

        action = ProposeEdgeAction(
            source_node_id="node_1",
            target_node_id="node_2",
            relationship_type="SUPPORTS",
            justification="Test"
        )

        self.assertTrue(hasattr(action, 'proposed_by_model'))
        self.assertTrue(hasattr(action, 'proposed_at_epoch'))

    def test_base_action_has_status_field(self):
        """BaseGraphAction has status field (not proposal_status)."""
        from src.graph_improvement.action_schema import ProposeEdgeAction, ProposalStatus

        action = ProposeEdgeAction(
            source_node_id="node_1",
            target_node_id="node_2",
            relationship_type="SUPPORTS",
            justification="Test"
        )

        self.assertTrue(hasattr(action, 'status'))
        # Should NOT have proposal_status
        field_names = [f.name for f in fields(action)]
        self.assertNotIn('proposal_status', field_names)

    def test_update_node_has_confidence_change(self):
        """UpdateNodeAction has confidence_change field."""
        from src.graph_improvement.action_schema import UpdateNodeAction

        action = UpdateNodeAction(
            node_id="node_1",
            property_updates={"name": "new_name"},
            justification="Test"
        )

        self.assertTrue(hasattr(action, 'confidence_change'))
        self.assertIsNone(action.confidence_change)

        # Should be settable
        action.confidence_change = 0.1
        self.assertEqual(action.confidence_change, 0.1)

    def test_proposal_status_has_under_review(self):
        """ProposalStatus enum has UNDER_REVIEW value."""
        from src.graph_improvement.action_schema import ProposalStatus

        self.assertTrue(hasattr(ProposalStatus, 'UNDER_REVIEW'))
        self.assertEqual(ProposalStatus.UNDER_REVIEW.value, 'under_review')

    def test_all_action_types_defined(self):
        """All 7 action types are properly defined."""
        from src.graph_improvement.action_schema import (
            ProposeEdgeAction, AddNodeAction, UpdateNodeAction,
            SplitNodeAction, MergeNodesAction, ReTypeNodeAction,
            DeprecateNodeAction, ActionType
        )

        # Each action class should exist and have correct action_type
        self.assertEqual(ProposeEdgeAction().action_type, ActionType.PROPOSE_EDGE.value)
        self.assertEqual(AddNodeAction().action_type, ActionType.ADD_NODE.value)
        self.assertEqual(UpdateNodeAction().action_type, ActionType.UPDATE_NODE.value)
        self.assertEqual(SplitNodeAction().action_type, ActionType.SPLIT_NODE.value)
        self.assertEqual(MergeNodesAction().action_type, ActionType.MERGE_NODES.value)
        self.assertEqual(ReTypeNodeAction().action_type, ActionType.RETYPE_NODE.value)
        self.assertEqual(DeprecateNodeAction().action_type, ActionType.DEPRECATE_NODE.value)


class TestSchemaTypesConsistency(unittest.TestCase):
    """Test that schema types are consistent with graph_schema_json.py."""

    def test_valid_node_types_defined(self):
        """VALID_NODE_TYPES is defined and has expected types."""
        from src.graph_improvement.action_schema import VALID_NODE_TYPES

        self.assertIsNotNone(VALID_NODE_TYPES)
        self.assertGreater(len(VALID_NODE_TYPES), 20)

        # Key types should be present
        key_types = ['Claim', 'Evidence', 'Hypothesis', 'Theory', 'Method', 'Mechanism']
        for t in key_types:
            self.assertIn(t, VALID_NODE_TYPES)

    def test_valid_relationship_types_defined(self):
        """VALID_RELATIONSHIP_TYPES is defined and has expected types."""
        from src.graph_improvement.action_schema import VALID_RELATIONSHIP_TYPES

        self.assertIsNotNone(VALID_RELATIONSHIP_TYPES)
        self.assertGreater(len(VALID_RELATIONSHIP_TYPES), 20)

        # Key types should be present
        key_types = ['SUPPORTS', 'REFUTES', 'CONTRADICTS', 'HAS_COMPONENT']
        for t in key_types:
            self.assertIn(t, VALID_RELATIONSHIP_TYPES)

    def test_validators_use_imported_types(self):
        """Validators import types from action_schema, not define duplicates."""
        import src.graph_improvement.action_validators as v

        # Check that validators use the same constants as action_schema
        from src.graph_improvement.action_schema import VALID_NODE_TYPES as schema_types
        from src.graph_improvement.action_schema import VALID_RELATIONSHIP_TYPES as schema_rels

        # These should be the same objects (imported)
        self.assertEqual(set(v.VALID_NODE_TYPES), set(schema_types))
        self.assertEqual(set(v.VALID_RELATIONSHIP_TYPES), set(schema_rels))


class TestActionFactory(unittest.TestCase):
    """Test create_action_from_dict factory function."""

    def test_create_propose_edge_action(self):
        """Factory creates ProposeEdgeAction correctly."""
        from src.graph_improvement.action_schema import create_action_from_dict, ProposeEdgeAction

        action_dict = {
            'action_type': 'propose_edge',
            'source_node_id': 'node_1',
            'target_node_id': 'node_2',
            'relationship_type': 'SUPPORTS',
            'confidence': 0.85,
            'justification': 'Test justification',
        }

        action = create_action_from_dict(action_dict)
        self.assertIsInstance(action, ProposeEdgeAction)
        self.assertEqual(action.source_node_id, 'node_1')
        self.assertEqual(action.confidence, 0.85)

    def test_create_update_node_with_confidence_change(self):
        """Factory handles confidence_change field."""
        from src.graph_improvement.action_schema import create_action_from_dict, UpdateNodeAction

        action_dict = {
            'action_type': 'update_node',
            'node_id': 'node_1',
            'property_updates': {'name': 'new_name'},
            'confidence_change': 0.15,
            'justification': 'Test',
        }

        action = create_action_from_dict(action_dict)
        self.assertIsInstance(action, UpdateNodeAction)
        self.assertEqual(action.confidence_change, 0.15)


class TestEvidenceStatus(unittest.TestCase):
    """Test EvidenceStatus enum for graded hallucination detection."""

    def test_three_classes_defined(self):
        """EvidenceStatus has three classes plus verified."""
        from src.graph_improvement.action_schema import EvidenceStatus

        expected = ['VERIFIED', 'PARTIAL', 'SPECULATIVE']
        for status in expected:
            self.assertTrue(hasattr(EvidenceStatus, status))


if __name__ == '__main__':
    unittest.main(verbosity=2)
