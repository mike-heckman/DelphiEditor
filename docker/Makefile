# Makefile for Delphi MCP Docker Operations

.PHONY: help requirements build up down logs clean test-chromadb status restart

# Generate requirements.txt from pyproject.toml using uv
requirements: ## Generate requirements.txt from pyproject.toml
	@echo "Generating requirements.txt from pyproject.toml..."
	@cd .. && uv export --format requirements-txt --output-file tmp_requirements.txt --no-install-project
	@cd .. && mv tmp_requirements.txt requirements.txt
	@echo "requirements.txt generated successfully"

# Default target
help: ## Show this help message
	@echo 'Usage: make [target]'
	@echo ''
	@echo 'Targets:'
	@awk 'BEGIN {FS = ":.*?## "} /^[a-zA-Z_-]+:.*?## / {printf "  \033[36m%-15s\033[0m %s\n", $$1, $$2}' $(MAKEFILE_LIST)

# Build all services and cleanup temporary files
build: requirements ## Build Docker images
	docker compose -f docker-compose.yml build
	@echo "Cleaning up temporary build files..."
	@rm -f ../requirements.txt
	@echo "Build complete and temporary files cleaned up"

# Start all services
up: ## Start all services (ChromaDB + Delphi MCP)
	cd .. && docker compose -f docker/docker-compose.yml --env-file .env up --build -d

# Start in foreground (for debugging)
up-fg: ## Start all services in foreground
	cd .. && docker compose -f docker/docker-compose.yml --env-file .env up --build

# Stop all services
down: ## Stop all services
	cd .. && docker compose -f docker/docker-compose.yml --env-file .env down

# Show logs
logs: ## Show logs from all services
	cd .. && docker compose -f docker/docker-compose.yml --env-file .env logs -f

# Show ChromaDB logs only
logs-chromadb: ## Show ChromaDB logs
	cd .. && docker compose -f docker/docker-compose.yml --env-file .env logs -f chromadb

# Show Delphi MCP logs only
logs-delphi: ## Show Delphi MCP logs
	cd .. && docker compose -f docker/docker-compose.yml --env-file .env logs -f delphi-mcp

# Extract Delphi application logs from container
logs-extract: ## Extract Delphi application logs from container to host
	@echo "Extracting Delphi logs from container..."
	@docker cp $$(docker compose -f docker-compose.yml ps -q delphi-mcp):/tmp/delphi.log ./delphi.log 2>/dev/null || echo "No delphi.log found in container"
	@if [ -f ./delphi.log ]; then echo "Delphi logs extracted to ./delphi.log"; else echo "No logs found to extract"; fi
	@docker compose -f docker-compose.yml exec delphi-mcp tail -n 50 /tmp/delphi.log 2>/dev/null || echo "Unable to show container logs"

# Extract and view Delphi application logs
logs-app: logs-extract ## Extract and display Delphi application logs
	@if [ -f ./delphi.log ]; then echo "Last 50 lines of Delphi application logs:"; echo ""; tail -n 50 ./delphi.log; fi

# Show service status
status: ## Show status of all services
	cd .. && docker compose -f docker/docker-compose.yml --env-file .env ps

# Restart services
restart: ## Restart all services
	cd .. && docker compose -f docker/docker-compose.yml --env-file .env restart

# Clean up (stop and remove containers, networks, images)
clean: ## Clean up containers, networks, and images
	docker compose -f docker-compose.yml down -v --remove-orphans
	docker image rm chromadb/chroma:0.6.3 delphi-mcp 2>/dev/null || true

# Test ChromaDB connectivity
test-chromadb: ## Test ChromaDB API connectivity
	@echo "Testing ChromaDB connectivity..."
	@curl -s http://localhost:8000/api/v2/heartbeat | head -5 || echo "ChromaDB not responding. Check if service is running."

# Test Delphi MCP (requires MCP client)
test-mcp: ## Show MCP testing instructions
	@echo "To test Delphi MCP server:"
	@echo "1. Make sure services are running: make status"
	@echo "2. Use an MCP client like Cline or Claude Desktop"
	@echo "3. Configure MCP server to connect to: localhost (stdio)"
	@echo "4. Test with tools like: mcp_get_system_config()"

# Quick start
quickstart: clean build up test-chromadb ## Full clean build, start, and test
	@echo ""
	@echo "Delphi MCP System Started!"
	@echo ""
	@echo "Services:"
	@echo "  - ChromaDB:     http://localhost:8000"
	@echo "  - Delphi MCP:   Waiting for MCP connections"
	@echo ""
	@echo "To test:"
	@echo "  make logs          # View all logs"
	@echo "  make status        # Check service status"
	@echo "  make test-chromadb # Test ChromaDB API"
	@echo ""
	@echo "Connect with MCP client (Cline) to start using the tools!"

# Development helpers
dev-build: ## Build for development (no cache)
	docker-compose -f docker-compose.yml build --no-cache

dev-up: ## Start in development mode
	docker-compose -f docker-compose.yml up

# Health check
health: status test-chromadb ## Full health check
