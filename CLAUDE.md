# MedGuard AI — Project Configuration (CLAUDE.md)

- **Python Runtime**: Always use `..\venv\Scripts\python.exe` (Python 3.13) when running tests or FastAPI locally.
- **Test Command**: Run `..\venv\Scripts\python.exe -m unittest discover -s tests -v` before completing any edit.
- **Safety Invariant**: Never remove deterministic code-layer gates in `langgraph_agent.py` (Metformin `eGFR < 30` hard block, Warfarin + NSAID `MAJOR` pause, and `interrupt_before=["human_review"]`).
- **MCP Invariant**: Keep all `@mcp.tool()` handlers `async def` and never return raw untrimmed OpenFDA JSON into LLM context.
- **Security**: Never hardcode `GOOGLE_API_KEY` or `ANTHROPIC_API_KEY`; always read from environment variables.
