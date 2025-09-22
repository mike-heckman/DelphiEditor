# Delphi MCP Document Management - Docker Setup

This directory contains Docker configuration for containerizing the Delphi Editor MCP Document Management System.

## Quick Start

### Prerequisites
- Docker
- Docker Compose

### Option 1: Complete System (Recommended)
```bash
cd DelphiEditor

# Start all services (ChromaDB + Delphi MCP Server)
docker compose -f docker/docker-compose.yml up --build

# Or run in background
docker compose -f docker/docker-compose.yml up --build -d
```

### Option 2: Quick Start with Makefile
```bash
cd DelphiEditor
make -C docker quickstart  # Full setup in one command
```

### Option 2: Delphi MCP Server Only
```bash
# Build the Delphi MCP container
docker build -f docker/Dockerfile -t delphi-mcp ..

# Run with external ChromaDB (adjust CHROMA_CLIENT_HOST as needed)
docker run --rm -it \
  -e CHROMA_CLIENT_HOST=host.docker.internal \
  -e CHROMA_CLIENT_PORT=8000 \
  delphi-mcp
```

## Services

### ChromaDB Service
- Image: chromadb/chroma:0.6.3
- Port: 8000 (internal), maps to localhost:8000
- Data: Persistent storage in chromadb_data volume
- Health Check: Verifies ChromaDB API connectivity

### Delphi MCP Service
- Build: From parent directory using docker/Dockerfile
- Dependencies: Waits for ChromaDB to be healthy
- Communication: MCP JSON-RPC over stdin/stdout (not HTTP)
- Environment:
  - CHROMA_CLIENT_HOST=chromadb
  - CHROMA_CLIENT_PORT=8000
  - PYTHONPATH=/app

## Configuration

### Environment Variables
```bash
# ChromaDB connection (adjust for your setup)
CHROMA_CLIENT_HOST=chromadb  # localhost for external ChromaDB
CHROMA_CLIENT_PORT=8000      # Default Docker port
```

### Volumes
- chromadb_data: Persistent ChromaDB data storage
- Automatic cleanup prevents data loss

### Networks
- delphi-network: Isolated network for inter-service communication

## Testing

### Verify Services
```bash
# Check running containers
docker compose -f docker/docker-compose.yml ps

# View logs
docker compose -f docker/docker-compose.yml logs chromadb
docker compose -f docker/docker-compose.yml logs delphi-mcp
```

### Using Makefile Commands (Easier!)
```bash
cd docker
make status     # Check service status
make logs       # View all logs
make logs-chromadb  # ChromaDB logs only
make logs-delphi    # Delphi MCP logs only
make test-chromadb  # Test ChromaDB API
```

### Test ChromaDB
```bash
# Test ChromaDB heartbeat
curl http://localhost:8000/api/v2/heartbeat
```

### Test Delphi MCP
```bash
# The MCP server will wait for JSON-RPC requests over stdin
# In a real deployment, this would be connected to an MCP client like Cline
```

## Production Deployment

### Custom Configuration
```yaml
# docker-compose.override.yml
version: '3.8'
services:
  chromadb:
    environment:
      - CHROMA_HOST=0.0.0.0
      - CHROMA_PORT=8000
    volumes:
      - /path/to/persistent/storage:/chroma/chroma
```

### Scaling
```bash
# Scale multiple MCP servers behind load balancer
docker-compose -f docker/docker-compose.yml up --scale delphi-mcp=3
```

### Monitoring
```bash
# Monitor resource usage
docker stats

# Follow logs in real-time
docker-compose -f docker/docker-compose.yml logs -f
```

## Troubleshooting

### Common Issues

**ChromaDB Connection Failed**
- Check ChromaDB container logs: docker-compose logs chromadb
- Verify network connectivity: docker network ls
- Ensure ChromaDB health check passes

**MCP Server Won't Start**
- Check Delphi MCP container logs: docker-compose logs delphi-mcp
- Verify Python dependencies: docker run --rm delphi-mcp pip list
- Check file permissions

**Port Conflicts**
- Change mapped ports in docker-compose.yml
- Stop conflicting services

**Data Persistence Issues**
- Check volume mounting: docker volume ls
- Verify disk space

## Architecture

```
┌─────────────────┐
│   MCP Client    │ (Cline, Claude Desktop, etc.)
│                 │
│ JSON-RPC stdin/│◄────── MCP Protocol
│      stdout     │
└─────────────────┘
         │
         ▼
┌─────────────────┐     ┌─────────────────┐
│ Delphi MCP      │     │    ChromaDB     │
│ Server          │────►│ Vector Database │
│ (Container)     │     │   (Container)   │
└─────────────────┘     └─────────────────┘
```

## Security Considerations

- MCP communication happens over stdin/stdout within containers
- ChromaDB data is persisted in Docker volumes
- Network isolation using Docker internal networking
- Consider authentication for production ChromaDB access

## Development

### Rebuild After Code Changes
```bash
# Force rebuild of Delphi MCP service
docker compose -f docker/docker-compose.yml build --no-cache delphi-mcp

# Restart services
docker compose -f docker/docker-compose.yml restart
```

### Development with Live Reload
```bash
# For development, mount source code as volume
docker run --rm -it \
  -v $(pwd):/app \
  -e CHROMA_CLIENT_HOST=host.docker.internal \
  delphi-mcp
```

## Support

For issues with:
- Docker Setup: Check Docker documentation
- Delphi MCP: See main project README.md
- ChromaDB: Visit ChromaDB Documentation

---

This Docker setup provides a complete, containerized environment for the Delphi MCP Document Management System with persistent vector storage and production-ready configuration.
