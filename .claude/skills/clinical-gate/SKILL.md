---
name: clinical-gate-enforcer
description: Enforces MedGuard deterministic safety gates and inline FDA provenance citations whenever clinical logic changes
trigger: Whenever langgraph_agent.py, hybrid_rag.py, or mcp_server.py is edited or reviewed
---

# Clinical Gate Enforcer Skill
1. Confirm `interrupt_before=["human_review"]` is present on the compiled LangGraph app.
2. Confirm any conflicting FDA vs. legacy thresholds are resolved via an explicit policy and logged to `logs/conflict_audit.jsonl`.
3. Run the unit test suite (`python -m unittest discover -s tests -v`) to verify zero regressions.
