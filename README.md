# Multi-Modal Research Agent

A showcase demonstrating multi-modal AI agents using LangGraph, MCP, and Google Gemini.

## Architecture
- **Vision Server**: Image analysis via Google Gemini
- **Wikipedia Server**: Research queries via Wikipedia API
- **Client**: Unified interface aggregating multiple MCP servers

## Quick Start

```bash
# Install dependencies
uv sync

# Set environment variables
cp .env.example .env
# Edit .env with your GOOGLE_GEMINI_API_KEY

# Run the agent
uv run main.py
```

## Environment Variables

```bash
GOOGLE_GEMINI_API_KEY=your_gemini_api_key_here
```

## Usage

Access the web interface at `http://localhost:7860` after starting the agent.

Upload images for analysis or ask research questions - the agent combines vision and search capabilities.