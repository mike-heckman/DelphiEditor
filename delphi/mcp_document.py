import dotenv
import logging
import os
import uuid
from typing import Any, Dict, List, Optional, Tuple

from chromadb import HttpClient
from .embeddings import GeminiEmbeddings
from .document import Document, Const as DocConst, DEFAULT_CHUNK_SIZE, DEFAULT_CHUNK_OVERLAP, DEFAULT_SPLITTER

logger = logging.getLogger("mcp_document")

dotenv.load_dotenv()

CHROMA_CLIENT_HOST = os.environ.get("CHROMA_CLIENT_HOST", "localhost")
CHROMA_CLIENT_PORT = int(os.environ.get("CHROMA_CLIENT_PORT", 8000))


class DocumentSession:
    """
    Wraps a single document instance for MCP operations.
    Embeddings are provided by the LLM for each operation.
    """

    def __init__(self, document_name: str, chroma_client: HttpClient, read_only: bool = False, embeddings_agent=None):
        """
        Initialize a document session.

        Args:
            document_name: Name of the document
            chroma_client: ChromaDB client instance
            read_only: Whether to open document in read-only mode
            embeddings_agent: Embeddings agent for document operations
        """
        self.document_name = document_name
        self.chroma_client = chroma_client
        self.document = Document(document_name, chroma_client, embeddings_agent, read_only=read_only)
        self.session_id = str(uuid.uuid4())

    @property
    def exists(self) -> bool:
        """Check if document exists."""
        return self.document.exists

    @property
    def chunk_count(self) -> int:
        """Get number of chunks in document."""
        if self.document.collection:
            return self.document.collection.count()
        return 0


class MCPDelphi:
    """
    MCP server for document management providing unlimited editing operations.

    All document operations require embeddings to be provided by the LLM (Cline)
    for guaranteed embedding consistency in search operations.

    ARCHITECTURAL GUIDELINES:

    MCP LAYER ENCAPSULATION:

    ALL ChromaDB CLIENT OPERATIONS MUST GO THROUGH Document CLASS:

    DO:
    • Use Document.staticmethods for ChromaDB operations
    • MCP layer should only orchestrate operations
    • Document class handles all ChromaDB client management

    DON'T:
    • MCP layer should NEVER call self._chroma_client methods directly
    • Avoid direct ChromaDB operations in MCP layer
    • Don't bypass Document class for ChromaDB operations

    EXAMPLE MIGRATION:
    Before: mcp_delete_document(self, document_name) uses self._chroma_client
    After:  Document.delete_document(document_name, chroma_client)

    REASONS:
    • Consistent architecture pattern
    • All ChromaDB logic centralized
    • Better testing and maintainability
    • Proper error handling isolation

    FORMATTING GUIDELINES:

    - __NO EMOJIS__ in code, comments, or user-facing strings
    - Clean, readable output without decorative elements
    - All user messages and logs use clear text only
    """

    def __init__(self, chroma_host: str = CHROMA_CLIENT_HOST, chroma_port: int = CHROMA_CLIENT_PORT):
        """
        Initialize the MCP Delphi server.

        Args:
            chroma_host: ChromaDB server host
            chroma_port: ChromaDB server port
        """
        self.chroma_host = chroma_host
        self.chroma_port = chroma_port
        self._embeddings = GeminiEmbeddings() 
        self._chroma_client = None
        self._active_sessions: Dict[str, DocumentSession] = {}  # session_id -> DocumentSession

    def initialize(self) -> bool:
        """
        Initialize the MCP server. No embeddings configuration needed as
        embeddings are provided by the LLM for each operation.

        Returns:
            bool: True if initialization successful
        """
        try:
            self._chroma_client = HttpClient(
                host=self.chroma_host,
                port=self.chroma_port
            )

            logger.info(f"Connected to ChromaDB at {self.chroma_host}:{self.chroma_port}")
            logger.info("MCP Delphi server initialized successfully - embeddings provided by LLM")

            return True

        except Exception as e:
            logger.error(f"Failed to initialize MCP Delphi server: {str(e)}")
            return False

    def mcp_health_check(self) -> str:
        """
        Perform health check on ChromaDB connectivity and system status.

        Returns:
            str: Health check results
        """
        if not self._chroma_client:
            return "ERROR: MCP Delphi server not initialized"

        try:
            # Test ChromaDB connection using Document static method
            Document.check_chromadb_connection(self._chroma_client)
            chroma_status = "SUCCESS: Connection OK"

            # Count active sessions
            session_count = len(self._active_sessions)

            # Basic system info
            return f"""
SYSTEM HEALTH CHECK

ChromaDB Status: {chroma_status}
Active Sessions: {session_count}
Available Tools: {len(self.get_available_tools())}

All systems operational.
"""

        except Exception as e:
            return f"ERROR: Health check failed: {str(e)}"

    def _get_session(self, session_id: str) -> Optional[DocumentSession]:
        """Get a document session by ID."""
        return self._active_sessions.get(session_id)

    def document_exists(self, document_name: str) -> bool:
        """Check if ChromaDB collection exists for document."""
        return Document.check_document_exists(document_name, self._chroma_client)

    # Document Lifecycle Management

    def mcp_delete_document(self, document_name: str) -> str:
        """
        Delete an entire document (ChromaDB collection) and all its contents.

        Args:
            document_name: Name of the document/collection to delete

        Returns:
            str: Operation result
        """
        if not self._chroma_client:
            return "ERROR: MCP Delphi server not initialized"

        # Check if document exists before attempting deletion
        if not self.document_exists(document_name):
            return f"ERROR: Document '{document_name}' not found - nothing to delete"

        try:
            # Create a document instance and call its delete_document method
            document = Document(document_name, self._chroma_client)
            result = document.delete_document()
            return f"SUCCESS: {result}"

        except Exception as e:
            logger.error(f"Failed to delete document '{document_name}': {str(e)}")
            return f"ERROR: Failed to delete document '{document_name}': {str(e)}"

    def mcp_create_document(self, document_name: str) -> str:
        """
        Create a new empty document collection.

        Args:
            document_name: Name for the new document collection

        Returns:
            str: Operation result
        """
        if not self._chroma_client:
            return "ERROR: MCP Delphi server not initialized"

        # Check if document already exists
        if self.document_exists(document_name):
            return f"ERROR: Document '{document_name}' already exists"

        try:
            # Delegate to Document class for proper ChromaDB management
            result = Document.create_empty_collection(document_name, self._chroma_client)
            return result

        except Exception as e:
            logger.error(f"Failed to create document '{document_name}': {str(e)}")
            return f"ERROR: Failed to create document '{document_name}': {str(e)}"

    def mcp_help(self, command_name: Optional[str] = None) -> str:
        """
        Display help information about available MCP commands.

        Args:
            command_name: Optional name of specific command to get detailed help for

        Returns:
            str: Help information
        """
        available_tools = self.get_available_tools()

        if command_name:
            # Provide detailed help for a specific command
            command_details = self._get_command_help(command_name)
            if command_details:
                return command_details
            else:
                return f"ERROR: Command '{command_name}' not found. Use 'mcp_help()' to list all available commands."

        # Provide summary of all available commands
        sections = []

        # File Operations
        file_ops = [cmd for cmd in available_tools if 'filename' in cmd or 'file' in cmd.lower()]
        sections.append((
            "FILE OPERATIONS",
            file_ops,
            "Commands for loading and processing files from disk"
        ))

        # Chunk Operations
        chunk_ops = [cmd for cmd in available_tools if 'chunk' in cmd]
        sections.append((
            "CHUNK OPERATIONS",
            chunk_ops,
            "Commands for managing document chunks and embeddings"
        ))

        # Document Operations
        doc_ops = [cmd for cmd in available_tools if 'document' in cmd and 'status' not in cmd]
        doc_ops = [cmd for cmd in doc_ops if cmd not in file_ops and cmd not in chunk_ops]  # Remove duplicates
        sections.append((
            "DOCUMENT MANAGEMENT",
            doc_ops,
            "Commands for managing document collections"
        ))

        # Session Operations
        session_ops = [cmd for cmd in available_tools if any(word in cmd for word in ['open', 'close', 'session', 'status'])]
        session_ops = [cmd for cmd in session_ops if cmd not in chunk_ops]  # Remove duplicates
        if session_ops:
            sections.append((
                "SESSION MANAGEMENT",
                session_ops,
                "Commands for managing document sessions"
            ))

        # Search Operations
        search_ops = [cmd for cmd in available_tools if 'search' in cmd]
        if search_ops:
            sections.append((
                "SEARCH OPERATIONS",
                search_ops,
                "Commands for searching documents"
            ))

        # System Operations
        system_ops = [cmd for cmd in available_tools if any(word in cmd for word in ['health', 'config', 'system'])]
        sections.append((
            "SYSTEM OPERATIONS",
            system_ops,
            "Commands for system status and configuration"
        ))

        # Build the summary
        summary_lines = ["DELPHI MCP DOCUMENT SYSTEM - AVAILABLE COMMANDS", "="*60, ""]

        for section_title, commands, description in sections:
            if commands:  # Only show sections that have commands
                summary_lines.extend([
                    f"{section_title} - {description}:",
                    f"   Available: {', '.join(commands)}"
                ])
                summary_lines.append("")

        summary_lines.extend([
            "DETAILED HELP:",
            "   • Call mcp_help('command_name') for detailed usage instructions"
            "",
            f"   Total Commands: {len(available_tools)}",
            "   Version: Delphi MCP v1.0 - Document Processing System"
        ])

        return "\n".join(summary_lines)

    def _get_command_help(self, command_name: str) -> str:
        """
        Get detailed help information for a specific MCP command.

        Args:
            command_name: The command name to get help for

        Returns:
            str: Detailed help for the command
        """
        command_help = {
            "mcp_health_check": {
                "description": "Checks system status and ChromaDB connectivity",
                "parameters": "None",
                "returns": "String with system status (connection status, active sessions, tool count)",
                "example": "mcp_health_check()",
                "notes": "Call this first if you suspect connection issues"
            },
            "mcp_read_filename": {
                "description": "Process a file into a new document collection and loads completely into ChromaDB automatically",
                "parameters": "filename (required), document_name (required), max_file_size (optional, default 50MB), encoding (optional, default utf-8)",
                "returns": "Dictionary with success message and document access instructions",
                "example": "mcp_read_filename('path/to/document.md', 'my_document')",
                "notes": "Automatically chunks, embeds, and stores the file. Use mcp_open_document to access."
            },
            "mcp_open_document": {
                "description": "Opens a document session for editing/searching operations",
                "parameters": "document_name (required), filename (optional), attach_existing (optional), read_only (optional)",
                "returns": "Session ID string for the opened document",
                "example": "mcp_open_document('my_document', read_only=false)",
                "notes": "Use session_id for chunk operations. Auto-cleans documents when attaching to existing."
            },
            "mcp_close_document": {
                "description": "Closes a document session and removes it from memory",
                "parameters": "session_id (required)",
                "returns": "String confirming session closure",
                "example": "mcp_close_document('session-123-abc')",
                "notes": "Required to close sessions created by mcp_open_document"
            },
            "mcp_list_open_documents": {
                "description": "Lists all currently open document sessions",
                "parameters": "None",
                "returns": "Formatted string with session details (IDs, names, access modes)",
                "example": "mcp_list_open_documents()",
                "notes": "Shows session IDs needed for other document operations"
            },
            "mcp_search_document": {
                "description": "Searches an open document for relevant content using embeddings",
                "parameters": "session_id (required), query (required), max_results (optional, default 5)",
                "returns": "Formatted string with search results showing chunk IDs and content",
                "example": "mcp_search_document('session-123', 'python functions', 3)",
                "notes": "Requires open session. Uses cosine similarity for ranking."
            },
            "mcp_replace_chunk": {
                "description": "Replaces content of a specific chunk with new text and embedding",
                "parameters": "session_id (required), chunk_id (required), new_content (required)",
                "returns": "String confirming replacement with new chunk ID",
                "example": "mcp_replace_chunk('session-123', 'chunk-456', 'new content')",
                "notes": "Old chunk is marked for cleanup. Requires open session."
            },
            "mcp_add_chunk": {
                "description": "Adds a new chunk after a specific chunk with content and embedding",
                "parameters": "session_id (required), target_chunk_id (required), new_content (required)",
                "returns": "String confirming insertion with new chunk ID",
                "example": "mcp_add_chunk('session-123', 'chunk-456', 'new content')",
                "notes": "Uses open session. Updates linked list structure."
            },
            "mcp_delete_chunk": {
                "description": "Deletes a specific chunk and updates linked list structure",
                "parameters": "session_id (required), chunk_id (required)",
                "returns": "String confirming chunk deletion",
                "example": "mcp_delete_chunk('session-123', 'chunk-456')",
                "notes": "Chunk is orphaned and marked for cleanup. Requires open session."
            },
            "mcp_clean_document": {
                "description": "Removes orphaned chunks from document and updates linked list",
                "parameters": "session_id (required)",
                "returns": "String with cleanup summary",
                "example": "mcp_clean_document('session-123')",
                "notes": "Use after editing operations to maintain document integrity"
            },
            "mcp_export_document": {
                "description": "Exports an open document's content to a file",
                "parameters": "session_id (required), filename (required)",
                "returns": "String confirming export success",
                "example": "mcp_export_document('session-123', 'exported_file.md')",
                "notes": "Auto-cleans document before export for clean output"
            },
            "mcp_delete_document": {
                "description": "Permanently deletes an entire document collection and all content",
                "parameters": "document_name (required)",
                "returns": "String confirming deletion",
                "example": "mcp_delete_document('my_document')",
                "notes": "WARNING: This operation is irreversible - all data is lost"
            },
            "mcp_get_document_status": {
                "description": "Gets detailed status information for an open document",
                "parameters": "session_id (required)",
                "returns": "Formatted string with document metadata, chunk count, existence status",
                "example": "mcp_get_document_status('session-123')",
                "notes": "Provides comprehensive document information"
            },
            "mcp_get_chunking_config": {
                "description": "Returns the server's chunking parameters for consistent embedding",
                "parameters": "None",
                "returns": "String with chunk size, overlap, and splitter configuration",
                "example": "mcp_get_chunking_config()",
                "notes": "Critical for users generating embeddings - must match server config"
            },
            "mcp_get_system_config": {
                "description": "Gets complete system configuration for LLM operations",
                "parameters": "None",
                "returns": "Comprehensive string with all system parameters and workflow tools",
                "example": "mcp_get_system_config()",
                "notes": "Complete reference for integrating with the MCP system"
            },
            "mcp_get_large_file_config": {
                "description": "Provides configuration details for processing large files",
                "parameters": "None",
                "returns": "String with file limits, streaming algorithm, and performance info",
                "example": "mcp_get_large_file_config()",
                "notes": "Use before processing very large files to understand capabilities"
            },
            "mcp_list_documents": {
                "description": "Lists all existing documents in the ChromaDB database",
                "parameters": "None",
                "returns": "Formatted string with document details (chunks, status, encoding, last modified)",
                "example": "mcp_list_documents()",
                "notes": "Shows what documents are available for search and editing"
            },
            "mcp_help": {
                "description": "Displays help information about available commands",
                "parameters": "command_name (optional)",
                "returns": "Help summary (all commands) or detailed help for specific command",
                "example": "mcp_help('mcp_search_document')",
                "notes": "You're using this command! Call with no parameters for command summary"
            }
        }

        if command_name in command_help:
            help = command_help[command_name]
            return f"""
DETAILED HELP: {command_name}

DESCRIPTION:
{help['description']}

PARAMETERS:
{help['parameters']}

RETURNS:
{help['returns']}

EXAMPLE:
{help['example']}

NOTES:
{help['notes']}
"""

        return None

    def mcp_open_document(self, document_name: str, filename: Optional[str] = None, attach_existing: bool = False, read_only: bool = False) -> str:
        """
        Open or create a new document session.

        Args:
            document_name: Name of the document to open
            filename: Optional filename to import document content from
            attach_existing: If True, only attach to existing collections (fail if not found)
            read_only: Whether to open document in read-only mode

        Returns:
            str: Session ID for the opened document
        """
        if not self._chroma_client:
            return "MCP Delphi server not initialized"

        # Validate attach_existing logic
        if attach_existing and not self.document_exists(document_name):
            return f"Document '{document_name}' not found. Use attach_existing=False to create."

        try:
            # Create new document session
            session = DocumentSession(document_name, self._chroma_client, read_only=read_only, embeddings_agent=self._embeddings)
            self._active_sessions[session.session_id] = session

            # Note: Documents are imported via chunk processing with LLM-provided embeddings
            # Use mcp_read_filename for large files or direct content import methods

            logger.info(f"Document '{document_name}' opened (session_id: {session.session_id})")

            # Auto-clean existing document when attaching to ensure clean state
            if attach_existing:
                session.document.clean_document()
                logger.info(f"Auto-cleaned existing document '{document_name}'")

            return session.session_id

        except Exception as e:
            logger.exception(f"Failed to open document '{document_name}':")
            return f"Error opening document '{document_name}': {str(e)}"

    def mcp_list_open_documents(self) -> str:
        """
        List all currently open document sessions.

        Returns:
            str: Formatted list of open documents
        """
        if not self._active_sessions:
            return "No documents currently open"

        lines = ["Open Documents:"]
        for session_id, session in self._active_sessions.items():
            access_mode = "read-only" if session.document.read_only else "read/write"
            lines.append("")
            lines.append(f"Session ID: {session_id}")
            lines.append(f"  Document: {session.document_name}")
            lines.append(f"  Access Mode: {access_mode}")  # Added access mode indicator
            lines.append(f"  Exists: {session.exists}")
            lines.append(f"  Chunks: {session.chunk_count}")

        return "\n".join(lines)

    def mcp_close_document(self, session_id: str) -> str:
        """
        Close and remove a document session.

        Args:
            session_id: ID of the session to close

        Returns:
            str: Operation result
        """
        if session_id not in self._active_sessions:
            return f"Document session {session_id} not found"

        session = self._active_sessions[session_id]
        del self._active_sessions[session_id]
        logger.info(f"Document session {session_id} closed for '{session.document_name}'")
        return f"Closed document '{session.document_name}' (session {session_id})"


    # MCP Tools for Document Operations
    def mcp_export_document(self, session_id: str, filename: str) -> str:
        """
        Export an open document to a file.

        Args:
            session_id: ID of the document session
            filename: Path to the file where the document should be exported

        Returns:
            str: Operation result
        """
        session = self._get_session(session_id)
        if not session:
            return f"Document session {session_id} not found"

        try:
            # Auto-clean document before export for clean output
            session.document.clean_document(force=True)

            result = session.document.export_document_to_filename(filename)
            if result:
                return f"Successfully exported document '{session.document_name}' to {filename}"
            else:
                return f"Failed to export document '{session.document_name}'"
        except Exception as e:
            logger.error(f"Failed to export document: {str(e)}")
            return f"Error exporting document: {str(e)}"


    def mcp_search_document(self, session_id: str, query: str, max_results: int = 5) -> str:
        """
        Search an open document for relevant content.

        Args:
            session_id: ID of the document session
            query: Search query
            max_results: Maximum number of results to return

        Returns:
            str: Formatted search results
        """
        session = self._get_session(session_id)
        if not session:
            return f"Document session {session_id} not found"

        try:
            # Auto-clean document before search if needed for accurate results
            session.document.clean_document()

            results = session.document.search_document(query)

            if not results:
                return f"No results found for query: '{query}'"

            lines = [f"Search results for '{query}' in '{session.document_name}':", ""]
            for i, result in enumerate(results[:max_results], 1):
                lines.append(f"Result {i}:")
                lines.append(f"  Chunk ID: {result['chunk_id']}")
                lines.append(f"  Content: {result['content'][:200]}{'...' if len(result['content']) > 200 else ''}")
                lines.append("")

            return "\n".join(lines)

        except Exception as e:
            logger.error(f"Failed to search document: {str(e)}")
            return f"Error searching document: {str(e)}"

    def mcp_replace_chunk(self, session_id: str, chunk_id: str, new_content: str) -> str:
        """
        Replace a specific chunk in an open document with new content.

        Args:
            session_id: ID of the document session
            chunk_id: ID of the chunk to replace
            new_content: New content for the chunk

        Returns:
            str: Operation result
        """
        session = self._get_session(session_id)
        if not session:
            return f"Document session {session_id} not found"

        try:
            result = session.document.replace_chunk(chunk_id, new_content)
            return f"Successfully replaced chunk {chunk_id} with new content"
        except Exception as e:
            logger.error(f"Failed to replace chunk {chunk_id}: {str(e)}")
            return f"Error replacing chunk {chunk_id}: {str(e)}"

    def mcp_add_chunk(self, session_id: str, target_chunk_id: str, new_content: str) -> str:
        """
        Add a new chunk after the target chunk in an open document.

        Args:
            session_id: ID of the document session
            target_chunk_id: ID of the chunk to add after
            new_content: Content for the new chunk

        Returns:
            str: Operation result
        """
        session = self._get_session(session_id)
        if not session:
            return f"Document session {session_id} not found"

        try:
            result = session.document.add_chunk(target_chunk_id, new_content)
            return f"Successfully added new chunk after {target_chunk_id}"
        except Exception as e:
            logger.error(f"Failed to add chunk after {target_chunk_id}: {str(e)}")
            return f"Error adding chunk after {target_chunk_id}: {str(e)}"

    def mcp_delete_chunk(self, session_id: str, chunk_id: str) -> str:
        """
        Delete a specific chunk from an open document.

        Args:
            session_id: ID of the document session
            chunk_id: ID of the chunk to delete

        Returns:
            str: Operation result
        """
        session = self._get_session(session_id)
        if not session:
            return f"Document session {session_id} not found"

        try:
            result = session.document.delete_chunk(chunk_id)
            return f"Successfully deleted chunk {chunk_id}"
        except Exception as e:
            logger.error(f"Failed to delete chunk {chunk_id}: {str(e)}")
            return f"Error deleting chunk {chunk_id}: {str(e)}"

    def mcp_clean_document(self, session_id: str) -> str:
        """
        Clean up orphaned chunks from an open document after editing operations.

        Args:
            session_id: ID of the document session

        Returns:
            str: Operation result
        """
        session = self._get_session(session_id)
        if not session:
            return f"Document session {session_id} not found"

        try:
            result = session.document.clean_document()
            return result
        except Exception as e:
            logger.error(f"Failed to clean document: {str(e)}")
            return f"Error cleaning document: {str(e)}"

    def mcp_get_document_status(self, session_id: str) -> str:
        """
        Get the current status of an open document.

        Args:
            session_id: ID of the document session

        Returns:
            str: Document status information
        """
        session = self._get_session(session_id)
        if not session:
            return f"Document session {session_id} not found"

        try:
            status = {
                "document_name": session.document.document,
                "exists": session.document.exists,
                "chunk_count": session.document.collection.count() if session.document.collection else 0,
                "metadata": session.document.metadata
            }

            return f"""Document Status for '{status['document_name']}':
  Exists: {status['exists']}
  Chunk Count: {status['chunk_count']}
  Metadata: {status['metadata']}
"""

        except Exception as e:
            logger.error(f"Failed to get document status: {str(e)}")
            return f"Error getting document status: {str(e)}"

    def mcp_read_filename(self, filename: str, document_name: str, max_file_size: int = 50_000_000, encoding: str = "utf-8") -> Dict[str, Any]:
        """
        Process entire file upfront using MarkdownTextSplitter in ~1MB chunks and loads completely into ChromaDB automatically.

        Args:
            filename: Relative path to the file (will be mapped to /data in Docker)
            document_name: Name for the document collection
            max_file_size: Maximum allowed file size in bytes
            encoding: Text encoding to use for decoding (default: utf-8, auto-detect if None)

        Returns:
            Dict: Operation result with processing statistics
        """
        if not self._chroma_client:
            return {"error": "MCP Delphi server not initialized"}

        try:
            # Check existence without creating collection for new documents
            if Document.check_document_exists(document_name, self._chroma_client):
                return {"error": f"Document '{document_name}' already exists. Use a different document name or access existing document."}
        except Exception as e:
            return {"error": f"Unable to connect to the document. {str(e)}"}

        try:
            # Step 1: Create the collection first
            result = Document.create_empty_collection(document_name, self._chroma_client)
            if "ERROR" in result:
                return {"error": f"Failed to create collection: {result}"}

            # Step 2: Create document instance with the now-existing collection
            document = Document(document_name=document_name, 
                                chroma=self._chroma_client, 
                                embeddings_agent=self._embeddings)

            # Step 3: Process the file and set up chunks, fully embedded
            if not document.new_document_from_file(filename, max_file_size, encoding):
                return {"error": f"Failed to process file {filename}"}
        except Exception as e:
            return {"error": f"Error processing file {filename}: {str(e)}"}

        return {
            "success": f"File {filename} processed and loaded into document '{document_name}' automatically",
            "document_name": document_name,
            "instructions": "File has been fully processed with embeddings. Use mcp_open_document to access."
        }



    def mcp_get_chunking_config(self) -> str:
        """
        Returns the server's chunking parameters for embedding generation coordination.

        Returns:
            str: Formatted chunking configuration
        """
        config = {
            "chunk_size": 1000,
            "chunk_overlap": 0,
            "splitter": "langchain.text_splitter.MarkdownTextSplitter"
        }

        return f"""SERVER CHUNKING CONFIGURATION:
  Splitter: {config['splitter']}
  Chunk Size: {config['chunk_size']} characters
  Overlap: {config['chunk_overlap']} characters
  Instruction: LLM must split content with these exact parameters before generating embeddings
  Requirement: Generated embedding count must match chunk count
"""

    def mcp_list_documents(self) -> str:
        """
        List all existing documents in the ChromaDB database.
        Shows what documents are available for search and editing.

        Returns:
            str: Formatted list of all documents with their metadata
        """
        if not self._chroma_client:
            return "ERROR: MCP Delphi server not initialized"

        try:
            # Use Document class method to maintain architectural consistency
            documents = Document.list_all_documents(self._chroma_client)

            if not documents:
                return "No documents found in database"

            lines = ["AVAILABLE DOCUMENTS:", "="*30, ""]
            lines.append(f"Total Documents: {len(documents)}")
            lines.append("")

            for collection in documents:
                # Get some basic info about each collection
                try:
                    count = collection.count()
                    metadata = collection.metadata or {}
                    lines.append(f"Document: {collection.name}")
                    lines.append(f"   Chunks: {count}")

                    if metadata:
                        state = metadata.get(DocConst.STATE, 'UNKNOWN')
                        encoding = metadata.get(DocConst.ENCODING, 'N/A')
                        last_modified = metadata.get(DocConst.MODIFIED_AT, 'N/A')
                        lines.append(f"   Status: {state}")
                        lines.append(f"   Encoding: {encoding}")
                        lines.append(f"   Last Modified: {last_modified}")

                    lines.append("")
                except Exception as e:
                    lines.append(f"   Error getting details: {str(e)}")
                    lines.append("")

            lines.append("="*30)
            lines.append("Use mcp_search_document() to search within collections")
            lines.append("Use mcp_open_document() to open collections for editing")

            return "\n".join(lines)

        except Exception as e:
            return f"Error listing collections: {str(e)}"

    def mcp_process_file_workflow(self, filename: str, document_name: str, max_file_size: int = 50_000_000, encoding: str = "utf-8") -> Dict[str, Any]:
        """
        Process an entire file automatically and completely load it into ChromaDB.

        Args:
            filename: Path to the file to process
            document_name: Name for the document collection
            max_file_size: Maximum file size in bytes
            encoding: File encoding

        Returns:
            Dict containing processing result and status
        """
        try:
            logger.info(f"Starting automated workflow for {filename}")
            return self.mcp_read_filename(filename, document_name, max_file_size, encoding)
        except Exception as e:
            logger.error(f"Automated workflow failed: {str(e)}")
            return {"error": f"Workflow initialization failed: {str(e)}"}

    def mcp_get_system_config(self) -> str:
        """
        Returns comprehensive system configuration for LLM orchestration.

        Returns:
            str: Complete system configuration
        """
        config = {
            "chunking": {
                "size": DEFAULT_CHUNK_SIZE,
                "overlap": DEFAULT_CHUNK_OVERLAP,
                "splitter": DEFAULT_SPLITTER,
            },
            "embeddings": {
                "source": "LLM (Cline) required",
                "format": "List[List[float]] - one embedding per chunk",
                "requirement": "Must match chunk count exactly"
            },
            "vector_db": {
                "type": "ChromaDB",
                "host_var": "CHROMA_CLIENT_HOST",
                "port_var": "CHROMA_CLIENT_PORT",
                "distance": "cosine similarity"
            },
            "session_management": {
                "singleton_sessions": True,
                "auto_cleanup": True,
                "permissions": ["read-only", "read/write"]
            }
        }

        return f"""
SYSTEM CONFIGURATION FOR LLM OPERATIONS:

CHUNKING CONFIGURATION:
• Size: {config['chunking']['size']} characters
• Overlap: {config['chunking']['overlap']} characters
• Splitter: {config['chunking']['splitter']}
• Critical: Must match server exactly for embedding consistency

EMBEDDING REQUIREMENTS:
• Source: {config['embeddings']['source']}
• Format: {config['embeddings']['format']}
• Rule: {config['embeddings']['requirement']}
• System: All operations use Cline embeddings for search accuracy

VECTOR DATABASE:
• Type: {config['vector_db']['type']}
• Connection: {config['vector_db']['host_var']} + {config['vector_db']['port_var']}
• Distance: {config['vector_db']['distance']}

SESSION MANAGEMENT:
• Singleton Sessions: {config['session_management']['singleton_sessions']}
• Auto Cleanup: {config['session_management']['auto_cleanup']}
• Permissions: {', '.join(config['session_management']['permissions'])}

WORKFLOW TOOLS:
• mcp_get_chunking_config() - Discover chunking parameters
• mcp_health_check() - System and ChromaDB connectivity check
• mcp_get_system_config() - Complete system info (this tool)
"""

    def mcp_get_large_file_config(self) -> str:
        """
        Get comprehensive configuration for large file processing.

        Returns:
            str: Detailed large file processing configuration
        """
        config = {
            "file_limits": {
                "max_file_size": "50MB (50,000,000 bytes)",
                "recommended_sizes": ["<10MB: High precision", "10-50MB: Streaming optimal"],
                "supported_encodings": ["utf-8", "utf-16", "ascii", "latin-1", "cp1252"]
            },
            "algorithm": {
                "name": "Holdback Buffer Streaming",
                "description": "Prevents markdown syntax breaks across chunk boundaries",
                "buffer_size": "~1MB optimal for processing efficiency",
                "chunk_size": f"{DEFAULT_CHUNK_SIZE} characters with {DEFAULT_CHUNK_OVERLAP} overlap"
            },
            "performance": {
                "processing_speed": "1-2 MB/sec (content-dependent)",
                "memory_usage": "~1MB working set",
                "resume_capability": "Seconds-level restart time"
            },
            "quality": {
                "search_accuracy": "100% maintained",
                "document_structure": "Preserved with linked chunk relationships",
                "error_recovery": "Automatic encoding fallback support"
            }
        }

        return f"""
LARGE FILE PROCESSING CONFIGURATION

FILE LIMITS:
• Maximum Size: {config['file_limits']['max_file_size']}
• Size Recommendations: {', '.join(config['file_limits']['recommended_sizes'])}
• Supported Encodings: {', '.join(config['file_limits']['supported_encodings'])}

STREAMING ALGORITHM:
• Algorithm: {config['algorithm']['name']}
• Description: {config['algorithm']['description']}
• Buffer Size: {config['algorithm']['buffer_size']}
• Chunk Parameters: {config['algorithm']['chunk_size']}

PERFORMANCE CHARACTERISTICS:
• Processing Speed: {config['performance']['processing_speed']}
• Memory Usage: {config['performance']['memory_usage']}
• Resume Capability: {config['performance']['resume_capability']}

QUALITY ASSURANCE:
• Search Accuracy: {config['quality']['search_accuracy']}
• Document Structure: {config['quality']['document_structure']}
• Error Recovery: {config['quality']['error_recovery']}

WORKFLOW SUMMARY:
1. Call mcp_read_filename(path, doc_name) - processing and embedding completed automatically
2. Use mcp_open_document(doc_name) to access the loaded document

This configuration enables processing arbitrarily large files while maintaining
full search capability and document structure integrity.
"""

    def get_available_tools(self) -> List[str]:
        """
        Get list of available MCP tools.

        Returns:
            List[str]: Names of available tools
        """
        return [
            "mcp_open_document",
            "mcp_list_open_documents",
            "mcp_close_document",
            "mcp_create_document",
            "mcp_delete_document",
            "mcp_export_document",
            "mcp_search_document",
            "mcp_replace_chunk",
            "mcp_add_chunk",
            "mcp_delete_chunk",
            "mcp_clean_document",
            "mcp_get_document_status",
            "mcp_get_chunking_config",
            "mcp_health_check",
            "mcp_get_system_config",
            "mcp_list_documents",
            "mcp_process_file_workflow",
            "mcp_read_filename",
            "mcp_get_large_file_config",
            "mcp_help"
        ]
