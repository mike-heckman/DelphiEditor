"""
Gemini embeddings implementation.

This module provides a concrete implementation of the Embeddings abstract base class
using Gemini's embedding model for generating vector embeddings from text.

Requirements:
- GOOGLE_API_KEY environment variable must be set
- google-generativeai package installed

Authors: Do not use emojis in any comments, documentation, or code strings.
All communication should be professional and emoji-free.
"""

import logging
import os
import time
from typing import List, Optional

import google.generativeai as genai

from .base import Embeddings

# Constants for retrieval tasks
RETRIEVAL_DOCUMENT = "RETRIEVAL_DOCUMENT"
RETRIEVAL_QUERY = "RETRIEVAL_QUERY"

# Default model configuration - updated to correct Gemini embedding model
DEFAULT_MODEL = "models/text-embedding-004"
DEFAULT_DIMENSIONS = 768

# Rate limiting configuration (2 calls per 1.1 minutes = ~1.82 calls per minute max)
MIN_SECONDS_BETWEEN_CALLS = 33.0

# Maximum items per batch to avoid API limits (too many chunks in one request)
MAX_BATCH_SIZE = 10

# Configure logging
logger = logging.getLogger(__name__)

# Track if Gemini API has been configured
_gemini_configured = False

# Track the last API call timestamp for rate limiting
_last_api_call_time: float = 0.0

def configure_gemini() -> None:
    """
    Check that we've loaded the API key and provided it to gemini.  Do this once per program execution
    """
    global _gemini_configured
    if _gemini_configured:
        return None
    
    # Validate API key before proceeding
    api_key = os.getenv("GOOGLE_API_KEY")
    if not api_key:
        raise ValueError("GOOGLE_API_KEY environment variable is required")

    # Configure the Gemini API only once per module
    genai.configure(api_key=api_key)
    _gemini_configured = True
    logger.debug("Gemini API configured")
    return None


class GeminiEmbeddings(Embeddings):
    """
    Gemini Gemini embeddings implementation.

    This class provides vector embeddings using Gemini's embedding model.
    It supports both query and document embedding tasks with configurable parameters.

    Inherits from Embeddings base class and implements the fetch method for Gemini API.
    """

    def __init__(self,
                 model: str = DEFAULT_MODEL,
                 dimensions: int = DEFAULT_DIMENSIONS,
                 query_task: str = RETRIEVAL_QUERY,
                 document_task: str = RETRIEVAL_DOCUMENT) -> None:
        """
        Initialize the Gemini embeddings service.

        Args:
            model: The Gemini model identifier to use for embeddings
            dimensions: Output dimensionality of the embedding vectors
            query_task: Task type for query embeddings
            document_task: Task type for document embeddings

        Raises:
            ValueError: If GOOGLE_API_KEY environment variable is not set
        """
        configure_gemini()

        # Initialize parent class with parameters
        super().__init__(model, dimensions, query_task, document_task)

        logger.info(f"GeminiEmbeddings initialized with model: {model}, dimensions: {dimensions}")

    def fetch(self, content: str, task_type: str) -> Optional[List[float]]:
        """
        Fetch embeddings from Gemini's Gemini API.

        Rate limited to 2 calls per 1.1 minutes (~1.82 calls per minute maximum).

        Args:
            content: Text content to generate embeddings for
            task_type: Task type (query or document) to determine embedding strategy

        Returns:
            List of float values representing the embedding vector, or None if failed

        Raises:
            Exception: Propagates any API-related exceptions after logging
        """
        global _last_api_call_time

        # Rate limiting: ensure minimum 33 seconds between calls
        current_time = time.time()
        time_since_last_call = current_time - _last_api_call_time

        if time_since_last_call < MIN_SECONDS_BETWEEN_CALLS:
            sleep_duration = MIN_SECONDS_BETWEEN_CALLS - time_since_last_call
            logger.debug(f"Rate limiting: sleeping for {sleep_duration:.2f} seconds")
            time.sleep(sleep_duration)

        try:
            logger.debug(f"Fetching embeddings for task type: {task_type}")

            # Update last call time before making the API call
            _last_api_call_time = time.time()

            response = genai.embed_content(
                model=self.model,
                content=content,
                task_type=task_type,
                output_dimensionality=self.dimensions
            )

            embeddings = response.get("embedding")
            if embeddings is None:
                logger.warning("API response did not contain embeddings")
                return None

            # Handle different embedding response formats
            if isinstance(embeddings, list):
                if len(embeddings) == 0:
                    logger.warning("Empty embeddings list")
                    return None
                elif isinstance(embeddings[0], list):
                    # Batch response: [[emb1], [emb2], ...]
                    logger.debug(f"Successfully retrieved batch embeddings (length: {len(embeddings)})")
                    return embeddings[0]  # Return first embedding from batch
                else:
                    # Single embedding response: [emb1, emb2, ..., emb768]
                    logger.debug(f"Successfully retrieved single embedding (length: {len(embeddings)})")
                    return embeddings
            else:
                logger.warning("Unexpected embeddings format")
                return None

        except Exception as e:
            logger.error(f"Failed to retrieve embeddings: {e}")
            raise


    def fetch_batch(self, batch_content: List[str], task_type: str) -> Optional[List[List[float]]]:
        """
        Fetch embeddings from Gemini's Gemini API in smaller batches to avoid timeouts.

        Rate limited to 2 calls per 1.1 minutes (~1.82 calls per minute maximum).
        Processes content in batches of MAX_BATCH_SIZE to handle large inputs.

        Args:
            batch_content: List of text contents to embed
            task_type: Task type (query or document)

        Returns:
            List of embedding vectors, or None if completely failed
        """
        logger.info(f"Processing batch embedding for {len(batch_content)} items with task {task_type}")

        all_embeddings = []

        # Process in smaller batches to avoid API limits
        for i in range(0, len(batch_content), MAX_BATCH_SIZE):
            sub_batch = batch_content[i:i + MAX_BATCH_SIZE]
            logger.debug(f"Processing sub-batch {i//MAX_BATCH_SIZE + 1}: {len(sub_batch)} items")

            try:
                sub_embeddings = self._fetch_batch_single(sub_batch, task_type)
                if sub_embeddings:
                    all_embeddings.extend(sub_embeddings)
                    logger.debug(f"Sub-batch successful: added {len(sub_embeddings)} embeddings")
                else:
                    logger.error(f"Sub-batch {i//MAX_BATCH_SIZE + 1} returned no embeddings, skipping")
                    # Add None placeholders for failed items to maintain alignment
                    all_embeddings.extend([None] * len(sub_batch))

            except Exception as e:
                logger.error(f"Sub-batch {i//MAX_BATCH_SIZE + 1} failed: {e}")
                # Add None placeholders for failed items to maintain alignment
                all_embeddings.extend([None] * len(sub_batch))

        # Count failures
        failed_count = sum(1 for emb in all_embeddings if emb is None)

        if failed_count > 0:
            logger.warning(f"Batch embedding completed with {failed_count} failed items out of {len(all_embeddings)} total")

        # Always return the full list to maintain alignment with input chunk list
        logger.info(f"Batch embedding completed: {len(all_embeddings) - failed_count}/{len(all_embeddings)} successful")
        return all_embeddings

    def _fetch_batch_single(self, batch_content: List[str], task_type: str) -> Optional[List[List[float]]]:
        """
        Internal method to fetch embeddings for a single sub-batch.
        """
        global _last_api_call_time

        # Rate limiting: ensure minimum 33 seconds between calls
        current_time = time.time()
        time_since_last_call = current_time - _last_api_call_time

        if time_since_last_call < MIN_SECONDS_BETWEEN_CALLS:
            sleep_duration = MIN_SECONDS_BETWEEN_CALLS - time_since_last_call
            logger.debug(f"Rate limiting: sleeping for {sleep_duration:.2f} seconds")
            time.sleep(sleep_duration)

        try:
            # Update last call time before making the API call
            _last_api_call_time = time.time()

            logger.debug(f"Making API call for {len(batch_content)} items")

            response = genai.embed_content(
                model=self.model,
                content=batch_content,
                task_type=task_type,
                output_dimensionality=self.dimensions
            )

            embeddings = response.get("embedding")
            if embeddings is None:
                logger.warning("API response did not contain embeddings")
                return None

            if isinstance(embeddings, list) and len(embeddings) > 0:
                if isinstance(embeddings[0], list):
                    # Batch response: [[emb1], [emb2], ...]
                    logger.debug(f"API returned {len(embeddings)} embeddings")
                    return embeddings
                else:
                    # Single embedding in batch: [emb1, emb2, ...]
                    logger.debug("API returned single embedding for batch")
                    return [embeddings]
            else:
                logger.warning("Unexpected embeddings format from API")
                return None

        except Exception as e:
            logger.error(f"API call failed for sub-batch: {str(e)}")
            raise
