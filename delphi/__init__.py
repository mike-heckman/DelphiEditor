"""
Delphi Editor - MCP Document Management System

A production-ready MCP wrapper for unlimited document editing operations
with guaranteed LLM-provided embedding consistency.

Modules:
    document: Core document management with ChromaDB persistence
    mcp_document: MCP-compatible tools for document operations
    mcp_server: MCP server wrapper for LLM integration

Usage:
    from delphieditor import MCPDelphi

    # Initialize and use MCP document management
    mcp = MCPDelphi()
    mcp.initialize()

    # Access all features
    session_id = mcp.mcp_open_document("my_doc")
    # ... perform operations with LLM-provided embeddings
"""

__version__ = "0.1.0"
__description__ = "MCP Document Management System with LLM Embedding Consistency"

# Import main classes for convenience
from .mcp_document import MCPDelphi
from .document import Document

__all__ = ["MCPDelphi", "Document", "__version__", "__description__"]
