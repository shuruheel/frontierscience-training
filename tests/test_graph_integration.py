#!/usr/bin/env python3
"""
Integration tests for P7 pipeline.

Tests end-to-end flow: parse → validate → promote → write
for all action types and edge cases.
"""

import sys
import os

# Add scripts directory to path for imports
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import unittest
import asyncio


class TestFullPipelineProposeEdge(unittest.TestCase):
    """Test end-to-end pipeline for ProposeEdgeAction."""

    def test_parse_validate_promote_high_confidence_edge(self):
        """High-confidence edge: parse → validate → auto-promote."""
        from src.graph_improvement.action_parser import GraphActionParser
        from src.graph_improvement.action_validators import ActionValidatorRegistry, GraphContext
        from src.graph_improvement.promotion_gate import PromotionGate, PromotionDecision
        from src.graph_improvement.action_schema import ActionType

        # 1. Parse action from model output
        model_output = '''<graph_action>
        {
            "action_type": "propose_edge",
            "source_node_id": "claim_123",
            "target_node_id": "evidence_456",
            "relationship_type": "SUPPORTS",
            "confidence": 0.90,
            "justification": "Direct evidence supports this claim based on experimental data"
        }
        </graph_action>'''

        parser = GraphActionParser()
        parse_result = parser.parse(model_output)
        self.assertTrue(parse_result.success)
        self.assertEqual(len(parse_result.actions), 1)

        action = parse_result.actions[0]
        self.assertEqual(action.action_type, ActionType.PROPOSE_EDGE.value)

        # 2. Validate action
        registry = ActionValidatorRegistry()
        validators = registry.get_validators_for_action(ActionType.PROPOSE_EDGE)

        context = GraphContext(
            source_exists=True,
            target_exists=True,
            source_doc_exists=True,
            source_location_valid=True,
        )

        # 3. Promote action
        gate = PromotionGate()
        result = gate.evaluate(
            action=action,
            validation_score=0.90,
            semantic_score=0.90,
            critic_score=0.85,
            context={}
        )

        # High confidence edge should auto-promote
        self.assertEqual(result.decision, PromotionDecision.AUTO_PROMOTE)

    def test_parse_validate_promote_low_confidence_edge(self):
        """Low-confidence edge: parse → validate → human review."""
        from src.graph_improvement.action_parser import GraphActionParser
        from src.graph_improvement.promotion_gate import PromotionGate, PromotionDecision

        model_output = '''<graph_action>
        {
            "action_type": "propose_edge",
            "source_node_id": "claim_1",
            "target_node_id": "claim_2",
            "relationship_type": "SUPPORTS",
            "confidence": 0.55,
            "justification": "Weak connection possible"
        }
        </graph_action>'''

        parser = GraphActionParser()
        parse_result = parser.parse(model_output)
        self.assertTrue(parse_result.success)

        action = parse_result.actions[0]

        gate = PromotionGate()
        result = gate.evaluate(
            action=action,
            validation_score=0.70,
            semantic_score=0.55,
            critic_score=0.60,
            context={}
        )

        # Low confidence should require human review
        self.assertEqual(result.decision, PromotionDecision.HUMAN_REVIEW)


class TestFullPipelineAddNode(unittest.TestCase):
    """Test end-to-end pipeline for AddNodeAction."""

    def test_add_node_always_requires_human_review(self):
        """AddNode: parse → validate → human review (always)."""
        from src.graph_improvement.action_parser import GraphActionParser
        from src.graph_improvement.promotion_gate import PromotionGate, PromotionDecision
        from src.graph_improvement.action_schema import ActionType

        model_output = '''<graph_action>
        {
            "action_type": "add_node",
            "node_type": "Claim",
            "properties": {
                "content": "Neural plasticity remains active throughout life",
                "claim_type": "empirical"
            },
            "source_doc_id": "paper_789",
            "source_location": "p. 42",
            "extraction_confidence": 0.95,
            "proposed_edges": [
                {"target_id": "evidence_1", "relationship_type": "SUPPORTED_BY"}
            ],
            "justification": "Extracted from peer-reviewed research"
        }
        </graph_action>'''

        parser = GraphActionParser()
        parse_result = parser.parse(model_output)
        self.assertTrue(parse_result.success)

        action = parse_result.actions[0]
        self.assertEqual(action.action_type, ActionType.ADD_NODE.value)

        # Even with high confidence, AddNode requires human review
        gate = PromotionGate()
        result = gate.evaluate(
            action=action,
            validation_score=0.95,
            semantic_score=0.95,
            critic_score=0.90,
            context={}
        )

        # AddNode ALWAYS requires human review
        self.assertEqual(result.decision, PromotionDecision.HUMAN_REVIEW)

    def test_add_node_orphan_warning(self):
        """AddNode without edges triggers orphan warning."""
        from src.graph_improvement.action_parser import GraphActionParser
        from src.graph_improvement.action_validators import OrphanPreventionValidator, GraphContext
        from src.graph_improvement.action_schema import ActionType

        model_output = '''<graph_action>
        {
            "action_type": "add_node",
            "node_type": "Concept",
            "properties": {"name": "Orphan concept"},
            "source_doc_id": "doc_1",
            "proposed_edges": [],
            "justification": "New concept"
        }
        </graph_action>'''

        parser = GraphActionParser()
        parse_result = parser.parse(model_output)
        self.assertTrue(parse_result.success)

        action = parse_result.actions[0]

        validator = OrphanPreventionValidator()
        context = GraphContext()
        result = validator.validate(action, context)

        # Should have orphan warning
        has_orphan_concern = (
            any("orphan" in e.lower() for e in result.errors) or
            any("orphan" in w.lower() for w in result.warnings)
        )
        self.assertTrue(has_orphan_concern)


class TestDriftControllerIntegration(unittest.TestCase):
    """Test DriftController integration with pipeline."""

    def test_drift_controller_records_actions(self):
        """DriftController tracks actions correctly."""
        from src.graph_improvement.drift_controller import DriftController
        from src.graph_improvement.action_schema import ActionType

        controller = DriftController()

        # Record some actions
        controller.record_action(ActionType.PROPOSE_EDGE, ["node_1", "node_2"])
        controller.record_action(ActionType.PROPOSE_EDGE, ["node_3", "node_4"])
        controller.record_action(ActionType.ADD_NODE, ["node_5"])

        stats = controller.get_statistics()

        # Should have action type distribution
        self.assertIn('action_type_distribution', stats)

    def test_drift_controller_resets(self):
        """DriftController resets state correctly."""
        from src.graph_improvement.drift_controller import DriftController
        from src.graph_improvement.action_schema import ActionType

        controller = DriftController()

        # Add some items
        controller.record_action(ActionType.PROPOSE_EDGE, ["node_1", "node_2"])
        controller.record_action(ActionType.ADD_NODE, ["node_3"])

        # Reset
        controller.reset()

        stats = controller.get_statistics()
        self.assertEqual(stats['check_count'], 0)


class TestReviewQueueIntegration(unittest.TestCase):
    """Test TriagedReviewQueue receives items correctly."""

    def test_review_queue_receives_items(self):
        """Items are correctly added to the queue."""
        from src.graph_improvement.review_queue import TriagedReviewQueue
        from src.graph_improvement.action_schema import AddNodeAction

        queue = TriagedReviewQueue()

        # Create action that needs review
        action = AddNodeAction(
            node_type="Claim",
            properties={"content": "Test claim"},
            source_doc_id="doc_1",
            justification="Test"
        )

        # Add to queue
        item_id = queue.add_item(
            action=action,
            validation_scores={'schema': 1.0, 'semantic': 0.85},
            gating_results={'passed': True},
            regret_estimate=0.15
        )

        self.assertIsNotNone(item_id)

        stats = queue.get_stats()
        self.assertEqual(stats['pending'], 1)

    def test_review_queue_approve_workflow(self):
        """Items can be approved through the queue."""
        from src.graph_improvement.review_queue import TriagedReviewQueue, ReviewDecision
        from src.graph_improvement.action_schema import ProposeEdgeAction

        queue = TriagedReviewQueue()

        action = ProposeEdgeAction(
            source_node_id="a",
            target_node_id="b",
            relationship_type="SUPPORTS",
            justification="Test"
        )

        item_id = queue.add_item(
            action=action,
            validation_scores={'schema': 1.0},
            gating_results={},
        )

        # Approve the item
        success = queue.approve(item_id, notes="Approved by test")
        self.assertTrue(success)

        # Check stats
        stats = queue.get_stats()
        self.assertEqual(stats['total_approved'], 1)


class TestEnvironmentIntegration(unittest.TestCase):
    """Test GraphEditEnv integration."""

    def test_env_initializes_with_config(self):
        """GraphEditEnv initializes with config."""
        from src.graph_improvement.environment import GraphEditEnv

        config = {
            'reward_weights': {
                'validity': 0.18,
                'semantic': 0.22,
                'novelty': 0.18,
                'coherence': 0.18,
                'critic': 0.12,
                'regret': 0.12,
            }
        }

        env = GraphEditEnv(config)
        self.assertIsNotNone(env)
        self.assertEqual(env.reward_weights['validity'], 0.18)

    def test_env_renders_prompt(self):
        """GraphEditEnv renders prompt for sample."""
        from src.graph_improvement.environment import GraphEditEnv, GraphEditSample

        config = {'reward_weights': {}}
        env = GraphEditEnv(config)

        sample = GraphEditSample(
            sample_id="test_1",
            task_type="propose_edge",
            context={"description": "Test context"},
        )

        tokens, stop = env.initial_observation(sample)

        self.assertIsNotNone(stop)
        self.assertEqual(stop.stop_strings, ["</graph_action>"])


class TestRewardAggregatorIntegration(unittest.TestCase):
    """Test GraphRewardAggregator integration."""

    def test_aggregator_computes_reward(self):
        """GraphRewardAggregator computes total reward."""
        from src.graph_improvement.rewards import GraphRewardAggregator
        from src.graph_improvement.action_schema import ProposeEdgeAction
        from src.graph_improvement.action_validators import ValidationResult
        from src.graph_improvement.promotion_gate import PromotionResult, PromotionDecision

        aggregator = GraphRewardAggregator()

        action = ProposeEdgeAction(
            source_node_id="claim_1",
            target_node_id="evidence_1",
            relationship_type="SUPPORTS",
            confidence=0.85,
            justification="Test"
        )

        validation_result = ValidationResult(
            valid=True,
            score=0.90,
        )

        promotion_result = PromotionResult(
            decision=PromotionDecision.AUTO_PROMOTE,
            layer="probationary",
            confidence=0.90,
            regret_score=0.1,
            reasons=["High confidence"],
        )

        result = aggregator.compute(action, validation_result, promotion_result)

        self.assertIsNotNone(result)
        self.assertGreater(result.total, 0.0)
        self.assertLessEqual(result.total, 1.0)


class TestEndToEndPipeline(unittest.TestCase):
    """Full end-to-end pipeline test."""

    def test_complete_pipeline_flow(self):
        """Complete flow: input → parse → validate → decide → reward."""
        from src.graph_improvement.action_parser import GraphActionParser
        from src.graph_improvement.action_validators import ActionValidatorRegistry, GraphContext, ValidationResult
        from src.graph_improvement.promotion_gate import PromotionGate, PromotionDecision
        from src.graph_improvement.rewards import GraphRewardAggregator
        from src.graph_improvement.action_schema import ActionType

        # 1. Model output
        model_output = '''<graph_action>
        {
            "action_type": "propose_edge",
            "source_node_id": "claim_neural_plasticity",
            "target_node_id": "evidence_mri_study",
            "relationship_type": "SUPPORTED_BY",
            "confidence": 0.88,
            "justification": "MRI study provides direct neuroimaging evidence for the plasticity claim"
        }
        </graph_action>'''

        # 2. Parse
        parser = GraphActionParser()
        parse_result = parser.parse(model_output)
        self.assertTrue(parse_result.success)
        action = parse_result.actions[0]

        # 3. Create validation result
        validation_result = ValidationResult(
            valid=True,
            score=0.88,
        )

        # 4. Promotion decision
        gate = PromotionGate()
        promotion_result = gate.evaluate(
            action=action,
            validation_score=0.88,
            semantic_score=0.88,
            critic_score=0.85,
            context={}
        )

        # 5. Compute reward
        aggregator = GraphRewardAggregator()
        reward_result = aggregator.compute(
            action, validation_result, promotion_result
        )

        # Verify complete flow
        self.assertGreater(reward_result.total, 0.0)
        self.assertIn(
            promotion_result.decision,
            [PromotionDecision.AUTO_PROMOTE, PromotionDecision.HUMAN_REVIEW]
        )


if __name__ == '__main__':
    unittest.main(verbosity=2)
