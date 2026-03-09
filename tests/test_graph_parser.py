#!/usr/bin/env python3
"""
Test action parser handles expected formats.

Verifies that GraphActionParser correctly parses XML+JSON format
for all 7 action types with proper error recovery.
"""

import sys
import os

# Add scripts directory to path for imports
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import unittest


class TestProposeEdgeParsing(unittest.TestCase):
    """Test parsing of ProposeEdgeAction."""

    def test_parse_valid_propose_edge(self):
        """Parser correctly extracts ProposeEdgeAction."""
        from src.graph_improvement.action_parser import GraphActionParser
        from src.graph_improvement.action_schema import ActionType

        input_text = '''<graph_action>
        {
            "action_type": "propose_edge",
            "source_node_id": "claim_123",
            "target_node_id": "evidence_456",
            "relationship_type": "SUPPORTS",
            "confidence": 0.85,
            "justification": "Evidence directly supports claim"
        }
        </graph_action>'''

        parser = GraphActionParser()
        result = parser.parse(input_text)
        self.assertTrue(result.success)
        self.assertEqual(len(result.actions), 1)
        self.assertEqual(result.actions[0].action_type, ActionType.PROPOSE_EDGE.value)
        self.assertEqual(result.actions[0].source_node_id, "claim_123")
        self.assertEqual(result.actions[0].target_node_id, "evidence_456")
        self.assertEqual(result.actions[0].relationship_type, "SUPPORTS")
        self.assertEqual(result.actions[0].confidence, 0.85)

    def test_parse_edge_with_evidence_ids(self):
        """Parser handles evidence_ids field."""
        from src.graph_improvement.action_parser import GraphActionParser

        input_text = '''<graph_action>
        {
            "action_type": "propose_edge",
            "source_node_id": "claim_1",
            "target_node_id": "claim_2",
            "relationship_type": "SUPPORTS",
            "evidence_ids": ["ev_1", "ev_2"],
            "justification": "Multiple evidence"
        }
        </graph_action>'''

        parser = GraphActionParser()
        result = parser.parse(input_text)
        self.assertTrue(result.success)
        self.assertEqual(result.actions[0].evidence_ids, ["ev_1", "ev_2"])


class TestAddNodeParsing(unittest.TestCase):
    """Test parsing of AddNodeAction."""

    def test_parse_valid_add_node(self):
        """Parser correctly extracts AddNodeAction."""
        from src.graph_improvement.action_parser import GraphActionParser
        from src.graph_improvement.action_schema import ActionType

        input_text = '''<graph_action>
        {
            "action_type": "add_node",
            "node_type": "Claim",
            "properties": {
                "content": "Neural plasticity decreases with age",
                "claim_type": "empirical"
            },
            "source_doc_id": "doc_123",
            "source_location": "p. 42",
            "extraction_confidence": 0.9,
            "justification": "Extracted from research paper"
        }
        </graph_action>'''

        parser = GraphActionParser()
        result = parser.parse(input_text)
        self.assertTrue(result.success)
        self.assertEqual(result.actions[0].action_type, ActionType.ADD_NODE.value)
        self.assertEqual(result.actions[0].node_type, "Claim")
        self.assertEqual(result.actions[0].properties['content'], "Neural plasticity decreases with age")

    def test_parse_add_node_with_proposed_edges(self):
        """Parser handles proposed_edges field."""
        from src.graph_improvement.action_parser import GraphActionParser

        input_text = '''<graph_action>
        {
            "action_type": "add_node",
            "node_type": "Hypothesis",
            "properties": {"statement": "Test hypothesis"},
            "source_doc_id": "doc_1",
            "proposed_edges": [
                {"target_id": "claim_1", "relationship_type": "SUPPORTS"},
                {"target_id": "oq_1", "relationship_type": "ADDRESSES"}
            ],
            "justification": "New hypothesis"
        }
        </graph_action>'''

        parser = GraphActionParser()
        result = parser.parse(input_text)
        self.assertTrue(result.success)
        self.assertEqual(len(result.actions[0].proposed_edges), 2)


class TestUpdateNodeParsing(unittest.TestCase):
    """Test parsing of UpdateNodeAction."""

    def test_parse_valid_update_node(self):
        """Parser correctly extracts UpdateNodeAction."""
        from src.graph_improvement.action_parser import GraphActionParser
        from src.graph_improvement.action_schema import ActionType

        input_text = '''<graph_action>
        {
            "action_type": "update_node",
            "node_id": "claim_123",
            "property_updates": {
                "certainty_degree": 0.9,
                "last_updated": "2025-01-01"
            },
            "justification": "Updated based on new evidence"
        }
        </graph_action>'''

        parser = GraphActionParser()
        result = parser.parse(input_text)
        self.assertTrue(result.success)
        self.assertEqual(result.actions[0].action_type, ActionType.UPDATE_NODE.value)
        self.assertEqual(result.actions[0].node_id, "claim_123")

    def test_parse_update_with_confidence_change(self):
        """Parser handles confidence_change field."""
        from src.graph_improvement.action_parser import GraphActionParser

        input_text = '''<graph_action>
        {
            "action_type": "update_node",
            "node_id": "claim_123",
            "property_updates": {"certainty_degree": 0.9},
            "confidence_change": 0.15,
            "justification": "Increased confidence"
        }
        </graph_action>'''

        parser = GraphActionParser()
        result = parser.parse(input_text)
        self.assertTrue(result.success)
        self.assertEqual(result.actions[0].confidence_change, 0.15)


class TestStructuralActionsParsing(unittest.TestCase):
    """Test parsing of structural actions (split, merge, retype, deprecate)."""

    def test_parse_split_node(self):
        """Parser correctly extracts SplitNodeAction."""
        from src.graph_improvement.action_parser import GraphActionParser
        from src.graph_improvement.action_schema import ActionType

        input_text = '''<graph_action>
        {
            "action_type": "split_node",
            "source_node_id": "concept_123",
            "split_into": [
                {"node_type": "Concept", "properties": {"name": "Concept A"}},
                {"node_type": "Concept", "properties": {"name": "Concept B"}}
            ],
            "justification": "Concept too broad"
        }
        </graph_action>'''

        parser = GraphActionParser()
        result = parser.parse(input_text)
        self.assertTrue(result.success)
        self.assertEqual(result.actions[0].action_type, ActionType.SPLIT_NODE.value)
        self.assertEqual(len(result.actions[0].split_into), 2)

    def test_parse_merge_nodes(self):
        """Parser correctly extracts MergeNodesAction."""
        from src.graph_improvement.action_parser import GraphActionParser
        from src.graph_improvement.action_schema import ActionType

        input_text = '''<graph_action>
        {
            "action_type": "merge_nodes",
            "node_ids": ["claim_1", "claim_2"],
            "merged_properties": {"content": "Merged claim"},
            "edge_handling": "union",
            "justification": "Duplicate claims"
        }
        </graph_action>'''

        parser = GraphActionParser()
        result = parser.parse(input_text)
        self.assertTrue(result.success)
        self.assertEqual(result.actions[0].action_type, ActionType.MERGE_NODES.value)
        self.assertEqual(len(result.actions[0].node_ids), 2)

    def test_parse_retype_node(self):
        """Parser correctly extracts ReTypeNodeAction."""
        from src.graph_improvement.action_parser import GraphActionParser
        from src.graph_improvement.action_schema import ActionType

        input_text = '''<graph_action>
        {
            "action_type": "retype_node",
            "node_id": "claim_123",
            "new_type": "Hypothesis",
            "property_mapping": {"content": "statement"},
            "justification": "Better classified as hypothesis"
        }
        </graph_action>'''

        parser = GraphActionParser()
        result = parser.parse(input_text)
        self.assertTrue(result.success)
        self.assertEqual(result.actions[0].action_type, ActionType.RETYPE_NODE.value)
        self.assertEqual(result.actions[0].new_type, "Hypothesis")

    def test_parse_deprecate_node(self):
        """Parser correctly extracts DeprecateNodeAction."""
        from src.graph_improvement.action_parser import GraphActionParser
        from src.graph_improvement.action_schema import ActionType

        input_text = '''<graph_action>
        {
            "action_type": "deprecate_node",
            "node_id": "old_claim_1",
            "replacement_id": "new_claim_1",
            "justification": "Superseded by newer claim"
        }
        </graph_action>'''

        parser = GraphActionParser()
        result = parser.parse(input_text)
        self.assertTrue(result.success)
        self.assertEqual(result.actions[0].action_type, ActionType.DEPRECATE_NODE.value)
        self.assertEqual(result.actions[0].replacement_id, "new_claim_1")


class TestParserErrorRecovery(unittest.TestCase):
    """Test parser error handling and recovery."""

    def test_parse_missing_closing_tag(self):
        """Parser handles missing closing tag."""
        from src.graph_improvement.action_parser import GraphActionParser

        # Missing closing tag - should still parse
        input_text = '''<graph_action>
        {
            "action_type": "propose_edge",
            "source_node_id": "claim_1",
            "target_node_id": "claim_2",
            "relationship_type": "SUPPORTS",
            "justification": "Test"
        }'''

        parser = GraphActionParser()
        result = parser.parse(input_text)
        # May or may not succeed depending on parser implementation
        # But should not raise exception
        self.assertIsNotNone(result)

    def test_parse_invalid_json(self):
        """Parser handles invalid JSON gracefully."""
        from src.graph_improvement.action_parser import GraphActionParser

        input_text = '''<graph_action>
        {
            "action_type": "propose_edge",
            "source_node_id": "claim_1"
            INVALID JSON HERE
        }
        </graph_action>'''

        parser = GraphActionParser()
        result = parser.parse(input_text)
        self.assertFalse(result.success)
        self.assertGreater(len(result.errors), 0)

    def test_parse_unknown_action_type(self):
        """Parser handles unknown action type."""
        from src.graph_improvement.action_parser import GraphActionParser

        input_text = '''<graph_action>
        {
            "action_type": "unknown_action",
            "node_id": "test"
        }
        </graph_action>'''

        parser = GraphActionParser()
        result = parser.parse(input_text)
        # Should fail or return empty
        self.assertTrue(not result.success or len(result.actions) == 0)

    def test_parse_empty_input(self):
        """Parser handles empty input."""
        from src.graph_improvement.action_parser import GraphActionParser

        parser = GraphActionParser()
        result = parser.parse("")
        self.assertFalse(result.success)

    def test_parse_no_action_tag(self):
        """Parser handles input without graph_action tag."""
        from src.graph_improvement.action_parser import GraphActionParser

        input_text = '''{"action_type": "propose_edge", "source_node_id": "test"}'''

        parser = GraphActionParser()
        result = parser.parse(input_text)
        # Parser accepts raw JSON for flexibility (both XML-wrapped and raw work)
        # This test verifies the parser doesn't crash on raw JSON
        self.assertIsNotNone(result)


class TestMultipleActionsParsing(unittest.TestCase):
    """Test parsing multiple actions from one output."""

    def test_parse_all_actions(self):
        """parse_all_graph_actions handles multiple actions."""
        from src.graph_improvement.action_parser import GraphActionParser

        input_text = '''
        <graph_action>
        {"action_type": "propose_edge", "source_node_id": "a", "target_node_id": "b", "relationship_type": "SUPPORTS", "justification": "Test 1"}
        </graph_action>

        <graph_action>
        {"action_type": "propose_edge", "source_node_id": "c", "target_node_id": "d", "relationship_type": "REFUTES", "justification": "Test 2"}
        </graph_action>
        '''

        parser = GraphActionParser(allow_multi_action=True)
        result = parser.parse(input_text)
        self.assertTrue(result.success)
        self.assertEqual(len(result.actions), 2)


if __name__ == '__main__':
    unittest.main(verbosity=2)
