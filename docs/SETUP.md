# Setup Guide

## Python Environment

```bash
# Create virtual environment
python -m venv venv
source venv/bin/activate  # Linux/macOS
# or: venv\Scripts\activate  # Windows

# Install the package
pip install -e ".[all,dev]"
```

### Dependencies

| Package | Purpose | Required? |
|---------|---------|-----------|
| numpy | Array operations | Yes |
| pyyaml | Config parsing | Yes |
| python-dotenv | Environment variables | Yes |
| neo4j | Knowledge graph access | Optional |
| openai | Embedding generation | For novelty scoring |
| anthropic | Target regeneration | For data creation |
| tinker | Model training | For training |
| pytest | Testing | For development |

## API Keys

Copy the example environment file and fill in your keys:

```bash
cp .env.example .env
```

### Required Keys

**OPENAI_API_KEY**: Used for generating embeddings (text-embedding-3-large, 3072 dimensions) for novelty scoring and semantic similarity.

**Tinker API**: Required for model training. Follow the [Tinker SDK documentation](https://docs.tinker.ai/) for setup. The SDK provides:
- Model loading and checkpoint management
- Forward/backward pass execution
- Sampling for RL rollouts
- Tokenizer access

### Optional Keys

**NEO4J_URI / NEO4J_USERNAME / NEO4J_PASSWORD**: Only needed if using graph-aware features. The pipeline can run without Neo4j by setting `neo4j.use_graph: false` in the config (this is the default).

**ANTHROPIC_API_KEY**: Only needed for regenerating training targets using Claude. Not required if using the provided training data.

## Neo4j Setup (Optional)

The pipeline is designed to work with a Neo4j knowledge graph containing scientific claims, evidence, hypotheses, and their relationships. See `docs/graph_schema.py` for the complete schema (28 node types, 35 relationship types).

### Bring Your Own Graph

The training data includes pre-extracted context from our knowledge graph. To use your own:

1. Set up Neo4j 5.x (Community or Enterprise)
2. Load your data following the schema in `docs/graph_schema.py`
3. Create vector indexes for embedding-based similarity:

```cypher
CREATE VECTOR INDEX claim_embedding FOR (n:Claim)
ON (n.embedding) OPTIONS {indexConfig: {
  `vector.dimensions`: 3072,
  `vector.similarity_function`: 'cosine'
}}
```

4. Set `neo4j.use_graph: true` in your config file

### Running Without Neo4j

All stages can run without a live Neo4j connection:
- Training data includes pre-extracted graph context
- Embedding similarity uses OpenAI API directly
- Graph-aware reward components gracefully degrade to 0

## Tinker SDK Setup

The training scripts use the Tinker SDK for model training. Key patterns:

```python
import tinker

# Initialize
service_client = tinker.ServiceClient()

# Load model
training_client = await service_client.create_training_client_from_state_async(
    checkpoint_path
)

# Get tokenizer and sampling client
tokenizer = training_client.get_tokenizer()
sampling_client = await training_client.save_weights_and_get_sampling_client_async()
```

### Critical Tinker Patterns

1. **TensorData format**: Always use `tinker.types.TensorData` for loss function inputs, never raw Python lists.

2. **Double await**: Async methods return futures that need a second await:
   ```python
   state_future = await training_client.save_state_async(name="checkpoint")
   state_result = await state_future  # Second await required
   ```

3. **Sampling client refresh**: After training steps, refresh the sampling client to get updated weights:
   ```python
   sampling_client = await training_client.save_weights_and_get_sampling_client_async()
   ```

## Verify Installation

```bash
# Run tests (no external dependencies needed)
pytest tests/ -v

# Check import
python -c "from src.graph_improvement.action_schema import ActionType; print('OK')"
```
