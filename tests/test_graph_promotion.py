#!/usr/bin/env python3
"""
Test promotion gate integration.

Verifies PromotionGate correctly decides between auto-promote,
human review, and reject based on action type and scores.
"""

import sys
import os

# Add scripts directory to path for imports
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import unittest


class TestRegretProxy(unittest.TestCase):
    """Test RegretProxy computes future cleanup cost."""

    def test_regret_returns_valid_score(self):
        """RegretProxy returns score between 0 and 1."""
        from src.graph_improvement.promotion_gate import RegretProxy
        from src.graph_improvement.action_schema import ProposeEdgeAction

        proxy = RegretProxy()

        action = ProposeEdgeAction(
            source_node_id="node_1",
            target_node_id="node_2",
            relationship_type="SUPPORTS",
            confidence=0.85,
            justification="Test"
        )

        context = {
            'validator_scores': [1.0, 0.85, 0.90],
            'source_degree': 5,
            'target_degree': 10,
        }

        regret, breakdown = proxy.compute(action, context)

        self.assertGreaterEqual(regret, 0.0)
        self.assertLessEqual(regret, 1.0)
        self.assertIsInstance(breakdown, dict)

    def test_regret_higher_for_high_degree_nodes(self):
        """RegretProxy penalizes high-degree node additions."""
        from src.graph_improvement.promotion_gate import RegretProxy
        from src.graph_improvement.action_schema import AddNodeAction

        proxy = RegretProxy()

        action = AddNodeAction(
            node_type="Claim",
            properties={"content": "Test"},
            source_doc_id="doc_1",
            proposed_edges=[{"target": f"node_{i}", "type": "SUPPORTS"} for i in range(15)],
            justification="Test"
        )

        context = {}

        regret, breakdown = proxy.compute(action, context)

        # Should have degree explosion risk
        self.assertGreater(breakdown.get('degree_risk', 0), 0)

    def test_regret_breakdown_has_expected_keys(self):
        """RegretProxy breakdown has all component keys."""
        from src.graph_improvement.promotion_gate import RegretProxy
        from src.graph_improvement.action_schema import ProposeEdgeAction

        proxy = RegretProxy()

        action = ProposeEdgeAction(
            source_node_id="node_1",
            target_node_id="node_2",
            relationship_type="SUPPORTS",
            justification="Test"
        )

        context = {}

        regret, breakdown = proxy.compute(action, context)

        expected_keys = ['degree_risk', 'boundary_strain', 'duplication_risk', 'validator_variance']
        for key in expected_keys:
            self.assertIn(key, breakdown)


class TestPromotionGate(unittest.TestCase):
    """Test PromotionGate decision logic."""

    def test_auto_promotes_high_confidence_edge(self):
        """Edges with high scores auto-promote."""
        from src.graph_improvement.promotion_gate import PromotionGate, PromotionDecision
        from src.graph_improvement.action_schema import ProposeEdgeAction

        gate = PromotionGate()

        action = ProposeEdgeAction(
            source_node_id="node_1",
            target_node_id="node_2",
            relationship_type="SUPPORTS",
            confidence=0.90,  # High confidence
            justification="Strong evidence supports this edge"
        )

        result = gate.evaluate(
            action=action,
            validation_score=0.90,
            semantic_score=0.90,
            critic_score=0.85,
            context={}
        )

        self.assertEqual(result.decision, PromotionDecision.AUTO_PROMOTE)

    def test_requires_human_review_for_low_confidence_edge(self):
        """Edges with low confidence require human review."""
        from src.graph_improvement.promotion_gate import PromotionGate, PromotionDecision
        from src.graph_improvement.action_schema import ProposeEdgeAction

        gate = PromotionGate()

        action = ProposeEdgeAction(
            source_node_id="node_1",
            target_node_id="node_2",
            relationship_type="SUPPORTS",
            confidence=0.60,  # Low confidence
            justification="Weak evidence"
        )

        result = gate.evaluate(
            action=action,
            validation_score=0.70,
            semantic_score=0.60,
            critic_score=0.65,
            context={}
        )

        self.assertEqual(result.decision, PromotionDecision.HUMAN_REVIEW)

    def test_always_requires_human_review_for_add_node(self):
        """AddNode always requires human review."""
        from src.graph_improvement.promotion_gate import PromotionGate, PromotionDecision
        from src.graph_improvement.action_schema import AddNodeAction

        gate = PromotionGate()

        action = AddNodeAction(
            node_type="Claim",
            properties={"content": "New claim"},
            source_doc_id="doc_1",
            extraction_confidence=0.95,  # Even with high confidence
            justification="Test"
        )

        result = gate.evaluate(
            action=action,
            validation_score=0.95,
            semantic_score=0.95,
            critic_score=0.90,
            context={}
        )

        # Should ALWAYS be human review for nodes
        self.assertEqual(result.decision, PromotionDecision.HUMAN_REVIEW)

    def test_always_requires_human_review_for_structural_actions(self):
        """Structural actions (split, merge, retype, deprecate) always require human review."""
        from src.graph_improvement.promotion_gate import PromotionGate, PromotionDecision
        from src.graph_improvement.action_schema import (
            SplitNodeAction, MergeNodesAction, ReTypeNodeAction, DeprecateNodeAction
        )

        gate = PromotionGate()

        structural_actions = [
            SplitNodeAction(source_node_id="node_1", split_into=[{}], justification="Test"),
            MergeNodesAction(node_ids=["n1", "n2"], merged_properties={}, justification="Test"),
            ReTypeNodeAction(node_id="node_1", new_type="Hypothesis", justification="Test"),
            DeprecateNodeAction(node_id="node_1", justification="Test"),
        ]

        for action in structural_actions:
            result = gate.evaluate(
                action=action,
                validation_score=0.95,
                semantic_score=0.95,
                critic_score=0.90,
                context={}
            )
            self.assertEqual(
                result.decision, PromotionDecision.HUMAN_REVIEW,
                f"Expected HUMAN_REVIEW for {action.action_type}"
            )

    def test_rejects_on_low_validation_score(self):
        """Gate rejects actions with very low validation scores."""
        from src.graph_improvement.promotion_gate import PromotionGate, PromotionDecision
        from src.graph_improvement.action_schema import ProposeEdgeAction

        gate = PromotionGate()

        action = ProposeEdgeAction(
            source_node_id="node_1",
            target_node_id="node_2",
            relationship_type="SUPPORTS",
            confidence=0.90,
            justification="Test"
        )

        result = gate.evaluate(
            action=action,
            validation_score=0.3,  # Very low
            semantic_score=0.90,
            critic_score=0.85,
            context={}
        )

        self.assertEqual(result.decision, PromotionDecision.REJECT)


class TestPromotionResult(unittest.TestCase):
    """Test PromotionResult structure."""

    def test_promotion_result_has_required_fields(self):
        """PromotionResult has all required fields."""
        from src.graph_improvement.promotion_gate import PromotionGate, PromotionDecision
        from src.graph_improvement.action_schema import ProposeEdgeAction

        gate = PromotionGate()

        action = ProposeEdgeAction(
            source_node_id="node_1",
            target_node_id="node_2",
            relationship_type="SUPPORTS",
            confidence=0.85,
            justification="Test"
        )

        result = gate.evaluate(
            action=action,
            validation_score=0.85,
            semantic_score=0.80,
            critic_score=0.75,
            context={}
        )

        self.assertTrue(hasattr(result, 'decision'))
        self.assertTrue(hasattr(result, 'regret_score'))
        self.assertTrue(hasattr(result, 'reasons'))
        self.assertTrue(hasattr(result, 'layer'))
        self.assertTrue(hasattr(result, 'confidence'))
        self.assertIsInstance(result.decision, PromotionDecision)


class TestPromotionThresholds(unittest.TestCase):
    """Test that promotion thresholds match config expectations."""

    def test_default_thresholds_exist(self):
        """Verify default threshold values exist."""
        from src.graph_improvement.promotion_gate import DEFAULT_THRESHOLDS

        # Check thresholds exist
        self.assertTrue(hasattr(DEFAULT_THRESHOLDS, 'edge_confidence'))
        self.assertTrue(hasattr(DEFAULT_THRESHOLDS, 'edge_validation_score'))
        self.assertTrue(hasattr(DEFAULT_THRESHOLDS, 'edge_semantic_score'))

        # Verify threshold values are reasonable
        self.assertGreaterEqual(DEFAULT_THRESHOLDS.edge_confidence, 0.8)
        self.assertGreaterEqual(DEFAULT_THRESHOLDS.edge_validation_score, 0.75)

    def test_custom_thresholds(self):
        """PromotionGate accepts custom thresholds."""
        from src.graph_improvement.promotion_gate import PromotionGate, PromotionThresholds, PromotionDecision
        from src.graph_improvement.action_schema import ProposeEdgeAction

        # More permissive thresholds
        custom = PromotionThresholds(
            edge_confidence=0.60,
            edge_validation_score=0.60,
            edge_semantic_score=0.60,
            min_critic_score=0.50
        )

        gate = PromotionGate(thresholds=custom)

        action = ProposeEdgeAction(
            source_node_id="node_1",
            target_node_id="node_2",
            relationship_type="SUPPORTS",
            confidence=0.65,  # Would fail default thresholds
            justification="Test"
        )

        result = gate.evaluate(
            action=action,
            validation_score=0.65,
            semantic_score=0.65,
            critic_score=0.55,
            context={}
        )

        # With permissive thresholds, should auto-promote
        self.assertEqual(result.decision, PromotionDecision.AUTO_PROMOTE)


if __name__ == '__main__':
    unittest.main(verbosity=2)
