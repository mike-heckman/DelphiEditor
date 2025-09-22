# DelphiEditor

MCP Document Management System with LLM Embedding Consistency

## Project Goals

The goal of DelphiEditor is to build a robust document management system that leverages the Model Context Protocol (MCP) for seamless integration with AI agents. The system focuses on maintaining consistency in document embeddings using large language models (LLMs), enabling efficient semantic search and retrieval of document chunks.

Key objectives include:
- Providing a vector database-backed document storage solution
- Ensuring embedding consistency across document updates
- Facilitating MCP communication for AI agent integration
- Supporting large file processing with rate limiting and integration testing

## Specifications

### Core Components
- **MCP Server**: Implements Model Context Protocol for communicating with AI agents like Cline or Claude Desktop
- **Embedding Generation**: Uses Google Gemini AI for creating consistent, high-quality embeddings
- **Vector Database**: ChromaDB for storing and querying document embeddings and chunks
- **Document Processing**: LangChain framework for text splitting and document handling

### Technologies Used
- Python 3.10+
- ChromaDB for vector storage
- LangChain for document processing
- Google Generative AI (Gemini) for embeddings
- MCP protocol for server-client communication
- Pydantic for data validation and serialization

### Features
- Semantic search capabilities
- Document chunking with MarkdownTextSplitter
- Persistent vector storage
- Containerized deployment with Docker
- Comprehensive testing suite including Gemini integration, large file processing, and rate limiting

### Architecture
The system consists of an MCP server that manages document ingestion, embedding generation, and storage in ChromaDB. It communicates via JSON-RPC over stdin/stdout, making it suitable for integration with various MCP clients.

## Project Direction

The project is currently in active development. Future directions include:
- Enhancing embedding consistency algorithms
- Adding support for additional LLM providers
- Implementing advanced document indexing strategies
- Expanding MCP tool capabilities
- Performance optimization for large-scale deployments

## Getting Started

To start the project, use the following command:

```bash
cd /docker
make quickstart
```

This command sets up the Docker environment with ChromaDB and the Delphi MCP server.

For more detailed setup instructions, refer to the `docker/README.md` file.

## Project Status

This project is still in progress and may undergo significant changes.
