"""
Shared test fixtures for frontierscience-training.

Provides mock objects for Neo4j driver and Tinker client so tests
can run without external dependencies.
"""

import sys
import os
import pytest
from unittest.mock import MagicMock, AsyncMock, patch
from dataclasses import dataclass, field
from typing import Dict, Any, List, Optional

# Ensure src/ is importable
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))


# ==============================================================================
# Mock Neo4j Driver
# ==============================================================================

class MockNeo4jResult:
    """Mock Neo4j query result."""

    def __init__(self, records=None):
        self._records = records or []
        self._index = 0

    def single(self):
        return self._records[0] if self._records else None

    def data(self):
        return self._records

    def __iter__(self):
        return iter(self._records)

    def __next__(self):
        if self._index < len(self._records):
            result = self._records[self._index]
            self._index += 1
            return result
        raise StopIteration


class MockNeo4jSession:
    """Mock Neo4j session."""

    def __init__(self, responses=None):
        self._responses = responses or {}
        self._default_response = MockNeo4jResult([])

    def run(self, query, **kwargs):
        for pattern, result in self._responses.items():
            if pattern in query:
                return MockNeo4jResult(result)
        return self._default_response

    def close(self):
        pass

    def __enter__(self):
        return self

    def __exit__(self, *args):
        pass


class MockNeo4jDriver:
    """Mock Neo4j driver for testing without a database connection."""

    def __init__(self, responses=None):
        self._responses = responses or {}

    def session(self, **kwargs):
        return MockNeo4jSession(self._responses)

    def close(self):
        pass


@pytest.fixture
def mock_neo4j_driver():
    """Provide a mock Neo4j driver."""
    return MockNeo4jDriver()


@pytest.fixture
def mock_neo4j_driver_with_data():
    """Provide a mock Neo4j driver with sample data responses."""
    responses = {
        "MATCH (n) RETURN count(n)": [{"count(n)": 100}],
        "MATCH (n:Claim)": [
            {"id": "claim_1", "content": "Test claim", "confidence": 0.7},
        ],
    }
    return MockNeo4jDriver(responses)


# ==============================================================================
# Mock Tinker Client
# ==============================================================================

class MockTokenizer:
    """Mock tokenizer for testing."""

    def encode(self, text):
        # Simple word-based tokenization for tests
        return list(range(len(text.split())))

    def decode(self, tokens):
        return " ".join(f"token_{t}" for t in tokens)


class MockSamplingResult:
    """Mock sampling result."""

    def __init__(self, text="<propose_edge>{}</propose_edge>", logprobs=None):
        self.text = text
        self.logprobs = logprobs or [-1.0] * 10


class MockSamplingClient:
    """Mock Tinker sampling client."""

    async def sample_async(self, prompt_tokens, **kwargs):
        return MockSamplingResult()


class MockTrainingClient:
    """Mock Tinker training client."""

    def get_tokenizer(self):
        return MockTokenizer()

    async def save_weights_and_get_sampling_client_async(self):
        return MockSamplingClient()

    async def forward_backward_async(self, data, loss_fn=None, loss_fn_inputs=None):
        future = AsyncMock()
        return future

    async def optim_step_async(self, params):
        future = AsyncMock()
        return future

    async def save_state_async(self, name=None):
        future = AsyncMock()
        future.path = f"checkpoints/{name or 'test'}"
        return future


@pytest.fixture
def mock_tokenizer():
    """Provide a mock tokenizer."""
    return MockTokenizer()


@pytest.fixture
def mock_training_client():
    """Provide a mock Tinker training client."""
    return MockTrainingClient()


@pytest.fixture
def mock_sampling_client():
    """Provide a mock Tinker sampling client."""
    return MockSamplingClient()


# ==============================================================================
# Sample Data Fixtures
# ==============================================================================

@pytest.fixture
def sample_propose_edge():
    """Provide a sample propose_edge training example."""
    return {
        "sample_id": "test_edge_001",
        "task_type": "propose_edge",
        "context": "Node A (Claim): 'Neural plasticity enables learning'\nNode B (Evidence): 'fMRI studies show increased connectivity'",
        "target": '<propose_edge>{"source_node_id": "node_a", "target_node_id": "node_b", "relationship_type": "SUPPORTS"}</propose_edge>',
        "source_node_id": "node_a",
        "target_node_id": "node_b",
        "relationship_type": "SUPPORTS",
        "source_doc_id": "test_doc_1",
        "pressure_point": "Missing evidence link",
    }


@pytest.fixture
def sample_add_node():
    """Provide a sample add_node training example."""
    return {
        "sample_id": "test_node_001",
        "task_type": "add_node",
        "context": "Gap: No mechanism explaining the relationship between sleep and memory consolidation",
        "target": '<add_node>{"node_type": "Mechanism", "name": "Sleep-dependent memory consolidation", "properties": {}}</add_node>',
    }


@pytest.fixture
def sample_discovery():
    """Provide a sample discovery training example."""
    return {
        "task_type": "hypothesis_proposal",
        "pressure_point_type": "open_question",
        "pressure_point_id": "q_001",
        "pressure_point_content": "How does sleep affect memory consolidation?",
        "pressure_point_severity": "significant",
        "affected_claims": [
            {"id": "c1", "content": "Sleep improves memory", "confidence": 0.7}
        ],
        "existing_evidence": [
            {"id": "e1", "description": "REM sleep correlates with memory performance"}
        ],
        "related_theories": [],
        "related_hypotheses": [],
        "domain": "neuroscience",
    }


@pytest.fixture
def sample_verification():
    """Provide a sample verification training example."""
    return {
        "task_type": "consistency_check",
        "claim_content": "Exercise improves cognitive function",
        "confidence": 0.75,
        "supporting_count": 3,
        "contradicting_count": 1,
        "evidence_list": [
            {"id": "e1", "description": "Meta-analysis of 50 studies"},
            {"id": "e2", "description": "Randomized controlled trial"},
        ],
        "contradicting_list": [
            {"id": "e3", "description": "Study showing no effect in elderly"},
        ],
    }
