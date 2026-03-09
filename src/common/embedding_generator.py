"""
Embedding Generator

Generates embeddings for proposals using OpenAI's embedding API.
Used across discovery, verification, and graph improvement stages for:
- Semantic similarity detection (novelty scoring)
- Subgraph bridging detection
- Duplicate proposal filtering
"""

import os
import logging
from typing import List, Optional

# OpenAI for embedding generation
try:
    import openai
    OPENAI_AVAILABLE = True
except ImportError:
    OPENAI_AVAILABLE = False


class EmbeddingGenerator:
    """
    Generates embeddings for proposals using OpenAI's embedding API.

    Used for:
    - Semantic similarity detection (novelty scoring)
    - Subgraph bridging detection
    - Duplicate proposal filtering
    """

    def __init__(
        self,
        model: str = "text-embedding-3-small",
        max_tokens: int = 8000,
        enabled: bool = True,
    ):
        """Initialize embedding generator.

        Args:
            model: OpenAI embedding model name
            max_tokens: Max tokens to embed (truncate if longer)
            enabled: Whether to generate embeddings (can disable for speed)
        """
        self.model = model
        self.max_tokens = max_tokens
        self.enabled = enabled and OPENAI_AVAILABLE
        self._client = None

        if self.enabled:
            api_key = os.environ.get("OPENAI_API_KEY")
            if api_key:
                self._client = openai.OpenAI(api_key=api_key)
            else:
                logging.warning("OPENAI_API_KEY not set, embedding generation disabled")
                self.enabled = False

    async def generate(self, text: str) -> Optional[List[float]]:
        """Generate embedding for text.

        Args:
            text: Text to embed (will be truncated if too long)

        Returns:
            1536-dimensional embedding vector, or None if generation fails
        """
        if not self.enabled or not self._client:
            return None

        if not text or len(text.strip()) < 10:
            return None

        # Truncate to max tokens (rough estimate: 4 chars per token)
        max_chars = self.max_tokens * 4
        if len(text) > max_chars:
            text = text[:max_chars]

        try:
            response = self._client.embeddings.create(
                input=text,
                model=self.model,
            )
            return response.data[0].embedding
        except Exception as e:
            logging.debug(f"Embedding generation failed: {e}")
            return None

    async def generate_batch(self, texts: List[str]) -> List[Optional[List[float]]]:
        """Generate embeddings for multiple texts in a single API call.

        Args:
            texts: List of texts to embed

        Returns:
            List of embeddings (None for failed/empty texts)
        """
        if not self.enabled or not self._client:
            return [None] * len(texts)

        # Filter and truncate texts
        max_chars = self.max_tokens * 4
        processed_texts = []
        valid_indices = []

        for i, text in enumerate(texts):
            if text and len(text.strip()) >= 10:
                truncated = text[:max_chars] if len(text) > max_chars else text
                processed_texts.append(truncated)
                valid_indices.append(i)

        if not processed_texts:
            return [None] * len(texts)

        try:
            response = self._client.embeddings.create(
                input=processed_texts,
                model=self.model,
            )

            # Map results back to original indices
            results = [None] * len(texts)
            for j, embedding_data in enumerate(response.data):
                original_idx = valid_indices[j]
                results[original_idx] = embedding_data.embedding

            return results
        except Exception as e:
            logging.debug(f"Batch embedding generation failed: {e}")
            return [None] * len(texts)
