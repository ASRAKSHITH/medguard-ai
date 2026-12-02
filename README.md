# MedGuard AI — Live Clinical Drug Safety & Counterfactual Decision Engine

Production-grade Agentic AI system combining **Model Context Protocol (MCP)**, **Hybrid RAG (BM25 + Dense Vector + Reciprocal Rank Fusion)**, **LangGraph Checkpointed Human-in-the-Loop Workflows**, and **Prometheus Cloud Observability**.

---

## Architecture Highlights

1. **Phase 1 — Live US FDA MCP Server (`mcp_server.py`)**
   - Full JSON-RPC 2.0 `STDIO` server exposing `@mcp.tool()`, `@mcp.resource()`, and `@mcp.prompt()`.
   - Queries live US FDA Structured Product Labeling (`api.fda.gov/drug/label.json`).
   - **Context Window Hygiene**: Deterministically trims verbose ~130 KB SPL payloads down to ~5.2 KB (**96% token bloat reduction**) via an explicit clinical field allowlist while auditing every discarded field to `logs/trim_audit.jsonl`.
   - **Typed Failure Semantics**: Separates `empty_result` (`retryable: False`) from `access_failure` (`retryable: True`) and supports batch `partial_success`.

2. **Phase 2 — Hybrid Clinical RAG & Provenance (`hybrid_rag.py`)**
   - Structure-aware chunking across FDA SPL clinical sections (`boxed_warning`, `contraindications`, `drug_interactions`).
   - Combines **Okapi BM25** (exact medical codes/thresholds like `CYP2C9`, `eGFR < 30`) with **Vector Cosine Similarity** (lay paraphrases) using **Reciprocal Rank Fusion (`RRF, k=60`)**.
   - **Provenance Conflict Resolution**: Detects conflicting numeric thresholds across authorities/dates, applies explicit resolution policies (`prefer_authoritative`, `prefer_newer`, `escalate_to_human`), and writes immutable audit records to `logs/conflict_audit.jsonl`.

3. **Phase 3 — LangGraph Stateful Agent & Human-in-the-Loop (`langgraph_agent.py`)**
   - Compiled `StateGraph` with `MemorySaver` checkpointing (`PostgresSaver`-ready for multi-replica deployments).
   - **Persistent Fact Block & Per-Field Confidence Scores**: Routes uncertain extractions (`confidence < 0.75`) or `MAJOR`/`CONTRAINDICATED` drug interactions to a clinician review checkpoint via `interrupt_before=["human_review"]`.
   - **Deterministic Code-Layer Safety Gates**: Hard Python enforcement for life-critical contraindications (`Metformin` with `eGFR < 30 mL/min`, `Warfarin + NSAID` GI bleed risk).

4. **Phase 4 — DevOps, CI/CD & Production Monitoring (`monitoring.py`, `Dockerfile`, `render.yaml`)**
   - Hardened non-root `python:3.13-slim` container with dynamic `$PORT` binding and `HEALTHCHECK`.
   - `GET /health` liveness/readiness probe with sliding-window **P50 / P95 / P99** latency percentiles (`deque(maxlen=100)`).
   - `GET /metrics` **Prometheus** scrape endpoint (`Counters`, `Histograms`, `Gauges`).
   - GitHub Actions CI/CD quality gate (`.github/workflows/medguard_ci.yml`) running unit & safety-gate tests + Docker build verification on every push.

---

## Local Quickstart

```bash
pip install -r requirements.txt
python -m unittest discover -s tests -v
uvicorn dashboard:app --host 127.0.0.1 --port 8050
```

Open `http://127.0.0.1:8050` to use the interactive 4-Phase Console, `/health` for readiness telemetry, and `/metrics` for Prometheus metrics.
