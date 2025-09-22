"""
Embeddings module for vector text embeddings.

This module provides implementations for generating vector embeddings from text content.
Embeddings are vector representations used for semantic search and similarity analysis.

Authors: Do not use emojis in any comments, documentation, or code strings.
All communication should be professional and emoji-free.
"""
from .base import Embeddings
from .gemini import GeminiEmbeddings

__all__ = ["Embeddings", "GeminiEmbeddings"]

