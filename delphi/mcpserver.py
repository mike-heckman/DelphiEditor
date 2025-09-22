#!/usr/bin/env python3
"""
Simple MCP Server using mcp.server.stdio with proper stdio MCP protocol.
"""
import asyncio
import json
import sys
import logging
import os
from delphi.mcp_document import MCPDelphi

# Configure logging for Docker environment
log_level = os.environ.get('LOG_LEVEL', 'INFO')
numeric_level = getattr(logging, log_level.upper(), logging.INFO)

# Use stdout for Docker logs (stderr can confuse docker logs)
logging.basicConfig(
    level=numeric_level,
    filename="/tmp/delphi.log",
    format='%(asctime)s [%(levelname)s] %(name)s: %(message)s',  # Added timestamp for better log tracking
    datefmt='%Y-%m-%d %H:%M:%S'
)

logger = logging.getLogger(__name__)

class DelphiMCPServer:
    def __init__(self):
        self.mcp_delphi = MCPDelphi()
        self.gemini_embeddings = None

    async def initialize(self):
        logger.info("Initializing Delphi MCP Document Server...")       
        success = self.mcp_delphi.initialize()
        if not success:
            raise RuntimeError("Failed to initialize MCP Delphi")
        logger.info(f"Initialized with {len(self.mcp_delphi.get_available_tools())} tools")
        return self

    async def handle_request(self, request):
        """Handle MCP JSON-RPC requests from stdin."""
        try:
            if request.get("method") == "tools/list":
                return await self.handle_list_tools(request.get("id"))

            elif request.get("method") == "tools/call":
                return await self.handle_call_tool(request.get("id"), request.get("params", {}))

            elif request.get("method") == "initialize":
                return await self.handle_initialize(request.get("id"))

            else:
                return {
                    "jsonrpc": "2.0",
                    "id": request.get("id"),
                    "error": {
                        "code": -32601,
                        "message": f"Method {request.get('method')} not found"
                    }
                }

        except Exception as e:
            logger.error(f"Error handling request: {e}")
            return {
                "jsonrpc": "2.0",
                "id": request.get("id"),
                "error": {
                    "code": -32603,
                    "message": str(e)
                }
            }

    async def handle_initialize(self, request_id):
        """Handle MCP initialization."""
        return {
            "jsonrpc": "2.0",
            "id": request_id,
            "result": {
                "protocolVersion": "2024-11-05",
                "capabilities": {
                    "tools": {}
                },
                "serverInfo": {
                    "name": "delphi-document-server",
                    "version": "1.0.0"
                }
            }
        }

    async def handle_list_tools(self, request_id):
        """List available MCP tools."""
        if not self.mcp_delphi:
            return {
                "jsonrpc": "2.0",
                "id": request_id,
                "error": {
                    "code": -32603,
                    "message": "Server not initialized"
                }
            }

        tools = []
        for tool_name in self.mcp_delphi.get_available_tools():
            tools.append({
                "name": tool_name,
                "description": f"Delphi Document Management: {tool_name.replace('mcp_', '').replace('_', ' ').title()}",
                "inputSchema": {
                    "type": "object",
                    "properties": {},
                    "required": []
                }
            })

        logger.info(f"Listed {len(tools)} tools")
        return {
            "jsonrpc": "2.0",
            "id": request_id,
            "result": {
                "tools": tools
            }
        }

    async def handle_call_tool(self, request_id, params):
        """Execute an MCP tool."""
        if not self.mcp_delphi:
            return {
                "jsonrpc": "2.0",
                "id": request_id,
                "error": {
                    "code": -32603,
                    "message": "Server not initialized"
                }
            }

        try:
            tool_name = params.get("name")
            arguments = params.get("arguments", {})

            logger.info(f"Executing tool: {tool_name}")

            if not hasattr(self.mcp_delphi, tool_name):
                return {
                    "jsonrpc": "2.0",
                    "id": request_id,
                    "error": {
                        "code": -32601,
                        "message": f"Tool '{tool_name}' not found"
                    }
                }

            method = getattr(self.mcp_delphi, tool_name)
            result = method(**arguments)

            return {
                "jsonrpc": "2.0",
                "id": request_id,
                "result": {
                    "content": [
                        {
                            "type": "text",
                            "text": str(result)
                        }
                    ]
                }
            }

        except Exception as e:
            logger.error(f"Tool execution error: {e}")
            return {
                "jsonrpc": "2.0",
                "id": request_id,
                "error": {
                    "code": -32603,
                    "message": str(e)
                }
            }

    async def run_stdio_loop(self):
        """Run the stdio message loop."""
        logger.info("Starting MCP stdio loop...")
        try:
            while True:
                # Read line from stdin
                line = sys.stdin.readline()
                if not line:
                    break

                line = line.strip()
                if not line:
                    continue

                try:
                    request = json.loads(line)
                except json.JSONDecodeError as e:
                    logger.error(f"Invalid JSON received: {e}")
                    continue

                # Handle the request
                response = await self.handle_request(request)

                # Write response to stdout
                if response:
                    response_json = json.dumps(response, separators=(',', ':'))
                    print(response_json, flush=True)

        except Exception as e:
            logger.error(f"Stdio loop error: {e}")
            raise

async def main():
    """Main entry point."""
    server = DelphiMCPServer()
    await server.initialize()
    await server.run_stdio_loop()

if __name__ == "__main__":
    asyncio.run(main())
