#!/usr/bin/env python3
"""
End-to-end env.step() tests (no Neo4j, no Tinker).

These tests catch runtime field mismatches between:
- parser -> env -> validators -> promotion gate -> reward -> graph writer
"""

import unittest

from src.graph_improvement.environment import GraphEditEnv, GraphEditSample


class TestGraphEditEnvStep(unittest.IsolatedAsyncioTestCase):
    async def test_step_writes_action_on_non_reject(self):
        env = GraphEditEnv(config={}, tokenizer=None, neo4j_driver=None, shadow_mode=True)

        sample = GraphEditSample(
            sample_id="test_pe_1",
            task_type="propose_edge",
            context={
                "source_node_id": "ev_1",
                "target_node_id": "claim_1",
                "source_type": "Evidence",
                "target_type": "Claim",
                "source_content": "A randomized controlled trial measured outcome X.",
                "target_content": "Outcome X improves under intervention Y.",
            },
            source_node_id="ev_1",
            target_node_id="claim_1",
        )

        env.initial_observation(sample)

        action_text = """<graph_action>
{
  "action_type": "propose_edge",
  "source_node_id": "ev_1",
  "target_node_id": "claim_1",
  "relationship_type": "SUPPORTS",
  "confidence": 0.85,
  "justification": "The trial results directly support the claim about outcome X under intervention Y.",
  "evidence_ids": [],
  "evidence_status": "verified"
}
</graph_action>"""

        result = await env.step(action_text)

        self.assertEqual(result.metrics.get("parse_success"), 1)
        self.assertIn("promotion_decision", result.metrics)
        # For non-reject decisions, the env must write to the speculative layer.
        self.assertIn("action_hash", result.metrics)
        self.assertFalse(result.metrics.get("is_duplicate"))

    async def test_guard_rejects_placeholder_justification(self):
        env = GraphEditEnv(config={}, tokenizer=None, neo4j_driver=None, shadow_mode=True)

        sample = GraphEditSample(
            sample_id="test_pe_2",
            task_type="propose_edge",
            context={
                "source_node_id": "ev_1",
                "target_node_id": "claim_1",
                "source_type": "Evidence",
                "target_type": "Claim",
                "source_content": "Evidence content.",
                "target_content": "Claim content.",
            },
            source_node_id="ev_1",
            target_node_id="claim_1",
        )

        env.initial_observation(sample)

        action_text = """<graph_action>
{
  "action_type": "propose_edge",
  "source_node_id": "ev_1",
  "target_node_id": "claim_1",
  "relationship_type": "SUPPORTS",
  "confidence": 0.85,
  "justification": "TODO",
  "evidence_ids": []
}
</graph_action>"""

        result = await env.step(action_text)
        self.assertTrue(result.metrics.get("guard_should_reject"))
        self.assertEqual(result.reward, -0.5)
        self.assertNotIn("action_hash", result.metrics)

    async def test_confidence_tracker_flags_unjustified_increase(self):
        env = GraphEditEnv(
            config={"confidence_tracking": {"enabled": True}},
            tokenizer=None,
            neo4j_driver=None,
            shadow_mode=True,
        )

        sample = GraphEditSample(
            sample_id="test_un_1",
            task_type="update_node",
            context={
                "node_id": "claim_1",
                "node_type": "Claim",
                "properties": {
                    "content": "Original claim content.",
                    "certainty_degree": 0.5,
                },
                "new_evidence": "- ev_1: New evidence suggests an increase.",
                "update_reason": "New evidence implies higher certainty.",
            },
            node_id="claim_1",
        )

        env.initial_observation(sample)

        action_text = """<graph_action>
{
  "action_type": "update_node",
  "node_id": "claim_1",
  "property_updates": {
    "certainty_degree": 0.7
  },
  "confidence_change": 0.2,
  "justification": "New evidence supports increasing certainty, but this update omits explicit evidence_ids.",
  "evidence_ids": []
}
</graph_action>"""

        result = await env.step(action_text)

        self.assertEqual(result.metrics.get("parse_success"), 1)
        self.assertIn("confidence_violation", result.metrics)
        self.assertTrue(result.metrics.get("confidence_violation"))


if __name__ == "__main__":
    unittest.main()

