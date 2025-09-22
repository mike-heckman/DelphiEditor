# Libraries Documentation

The libraries are categorized based on their functionality within the Delphi Editor MCP Document Management System.

## Core Project Dependencies

These are the essential libraries for the core functionality of the project.

- **chromadb**: Vector database for storing and retrieving document embeddings and chunks efficiently. Used for semantic search and document persistence.
- **langchain**: Framework for building applications with large language models. Used for text splitting (MarkdownTextSplitter) and document processing.
- **langchain-community**: Community extensions for LangChain, providing additional integrations and utilities for document handling.
- **langchain-text-splitters**: Specialized text splitting utilities from LangChain, used to break documents into manageable chunks.
- **python-dotenv**: Environment variable management. Used to load configuration settings like ChromaDB host and port from .env files.
- **mcp**: Model Context Protocol library for implementing MCP server functionality, enabling communication with AI agents.
- **google-genai**: Google's generative AI SDK for access to Gemini embeddings models.
- **google-generativeai**: Google's AI library for generating embeddings, primarily used through the GeminiEmbeddings class.
- **pytest**: Testing framework used for unit tests and integration tests.

## Authentication and Security

Libraries for authentication, security, and secure communication.

- **bcrypt**: Password hashing library. Used for secure password handling if authentication is implemented.
- **google-auth**: Google authentication library for secure API access to Google services.
- **google-auth-httplib2**: HTTP transport integration for Google authentication.
- **oauthlib**: OAuth implementation library for secure token-based authentication.
- **rsa**: RSA encryption library. Used by Google authentication and other secure connections.
- **certifi**: Certificate authority bundle for SSL/TLS verification.
- **urllib3**: HTTP client library providing connection pooling and SSL verification.

## Web and Networking

Libraries for HTTP communication, web services, and network operations.

- **aiohttp**: Asynchronous HTTP client/server library. Used for efficient async web requests if needed.
- **aiohappyeyeballs**: DNS resolver for aiohttp, enabling fast connection establishment.
- **aiosignal**: Signal handling for aiohttp asynchronous operations.
- **httpx**: Modern HTTP client. Provides sync and async HTTP request capabilities.
- **httpx-sse**: Server-sent events support for HTTPx, enabling real-time streaming if used.
- **httplib2**: Another HTTP client library, often used by Google APIs.
- **requests**: Popular HTTP library for making web requests (may be used indirectly).
- **requests-oauthlib**: OAuth integration for the requests library.
- **requests-toolbelt**: Additional utilities for the requests library.
- **websocket-client**: WebSocket client for bidirectional communication.
- **websockets**: WebSocket implementation for asyncio.

## Data Structures and Serialization

Libraries for data manipulation, JSON, and serialization.

- **pydantic**: Data validation and serialization library. Used extensively for type-safe data models.
- **pydantic-core**: Core functionality for Pydantic data validation.
- **pydantic-settings**: Settings management for Pydantic models.
- **dataclasses-json**: JSON serialization for Python dataclasses.
- **jsonpatch**: JSON patch implementation for partial updates.
- **jsonpointer**: JSON pointer specification implementation.
- **jsonschema**: JSON schema validation library.
- **jsonschema-specifications**: JSON schema specifications and meta-schemas.
- **referencing**: JSON referencing and schema resolution.
- **rpds-py**: Immutable data structures for Python (used by referencing).
- **orjson**: High-performance JSON library for fast serialization.
- **pybase64**: Base64 encoding/decoding utilities.

## Utilities and Helper Libraries

Various utility libraries for development and operations.

- **click**: Command-line interface creation kit. May be used for CLI tools.
- **rich**: Rich text and beautiful formatting in the terminal.
- **typer**: Modern Python CLIs based on type hints (built on click).
- **rich**: Text formatting and terminal output enhancement.
- **shellingham**: Shell detection library for better CLI experience.
- **humanfriendly**: Human-friendly input/output conversion library.
- **coloredlogs**: Colored terminal output for logging.
- **pygments**: Syntax highlighting for code display.
- **mdurl**: URL handling for Markdown processing.
- **markdown-it-py**: Python version of markdown-it, for Markdown processing.
- **markupsafe**: Safely escapes strings for use in HTML/XHTML/CSS templates.

## Asynchronous Programming

Libraries for asynchronous programming and concurrency.

- **anyio**: Asynchronous network and concurrency library.
- **attrs**: Classes without boilerplate, with async support compatibility.
- **uvloop**: Ultra fast asyncio event loop.
- **sse-starlette**: Server-sent events for Starlette/ASGI applications.
- **starlette**: ASGI framework/toolkit for building async web services.
- **watchfiles**: Simple, modern file watching library.

## Cloud and Container Management

Libraries for cloud services, Kubernetes, and Docker integration.

- **posthog**: Product analytics and event tracking (may be used for telemetry).

## Compression and Performance

Libraries for data compression and performance optimization.

- **zstandard**: Zstandard compression algorithm implementation.
- **filelock**: Platform independent file locking library.
- **fsspec**: File-system specification (potentially used by transformers).

## Development and Build Tools

Libraries used during development and package building.

- **build**: Simple, correct Python packaging library.
- **pyproject-hooks**: Infrastructure for pip's build backends.
- **setuptools**: Python package setup and distribution utilities.
- **importlib-metadata**: Read metadata from Python packages.
- **importlib-resources**: Read resources from Python packages (backport).
- **pkg_resources**: Package resource API (part of setuptools).
- **packaging**: Core utilities for Python packages.
- **pyparsing**: General purpose parser combinator library.
- **typing-extensions**: Backported and experimental type hints for Python.
- **typing-inspect**: Runtime inspection for type hints.
- **typing-inspection**: Type inspection utilities.

## Error Handling and Validation

Libraries for error handling and data validation.

- **iniconfig**: Simple configuration language parser (used by pytest).
- **overrides**: Decorator for subprocess overrides.
- **backoff**: Function decorators for exponential backoff on failures.
- **tenacity**: Retry library for Python.
- **multidict**: MultiDict implementation for efficient key-value storage.
- **propacache**: Property caching utilities.

## Internationalization and Encoding

Libraries for text encoding and internationalization.

- **charset-normalizer**: Universally compatible charset detector.
- **idna**: Internationalized Domain Names in Applications (IDNA).
- **mmh3**: Python wrapper for MurmurHash3 hash function.

## Date and Time Handling

Libraries for date/time operations.

- **python-dateutil**: Powerful extensions to datetime module.
- **six**: Python 2 and 3 compatibility utilities.

## Network Protocols and Communication

Additional networking and protocol libraries.

- **h11**: Pure-python HTTP/1.1 library.
- **huggingface-hub**: Client library for the Hugging Face Hub (used by transformers).
- **hf-xet**: Additional Hugging Face utilities.
- **google-api-core**: Core library for Google API client libraries.
- **google-api-python-client**: Google API client library.
- **proto-plus**: Protocol Buffers extensions for Python.
- **protobuf**: Protocol Buffers implementation.

## Project Dependencies

These are project-specific or internal dependencies.

- **delphieditor**: The main Delphi Editor package.
- **generativeai**: Custom generative AI utilities or extensions.

## Additional Dependencies

Miscellaneous dependencies pulled in by the main libraries.

- **annotated-types**: Type annotations for Pydantic.
- **attrs**: Declarative attribute system.
- **jaraco.classes**: Class utilities.
- **jiter**: Just-in-time JSON encoder/decoder (used by pydantic).
- **sniffio**: Sniff out which async library is being used.
- **durationpy**: Duration parsing utility.
- **flatbuffers**: Byte buffer management (used by ONNX).
- **frozenlist**: Immutable lists for asyncio.
- **greenlet**: Light-weight coroutines (used by SQLAlchemy).
- **yarl**: Yet another URL library for aiohttp.
- **opentelemetry**: OpenTelemetry tracing and metrics.
- **regex**: Alternative regular expression engine.
- **pillow**: Python Imaging Library (used by transformers).
- **zipp**: Path utilities for zip files.
- **sympy**: Computer algebra system.
- **networkx**: Network analysis library.
- **mpmath**: Arbitrary-precision floating-point arithmetic library.
- **numpy**: Fundamental package for array computing in Python.
- **tokenizers**: Fast tokenization library for NLP models.
- **safetensors**: Safe serialization for tensors.
- **tqdm**: Progress bar library for tracking long-running operations.
- **joblib**: Parallel computing library for Python.
- **threadpoolctl**: Thread-pool controls for Numpy's MKL, BLAS, and OpenBLAS libraries.

