"""
MedGuard AI — Live Visual MCP Inspector & Status Dashboard (FastAPI)
===================================================================
Gives you a real browser UI (http://127.0.0.1:8050) to:
1. Watch the 3-Phase MCP Handshake & Capability Discovery live.
2. Query any drug on the Live US FDA API via the STDIO MCP Server.
3. Inspect exact JSON-RPC 2.0 wire messages, Context Trim stats (130KB -> 5KB),
   `empty_result` vs `access_failure` status enums, and `trim_audit.jsonl`.
"""

import json
import sys
import time
from pathlib import Path
from typing import Optional

from fastapi import FastAPI, Response
from fastapi.responses import HTMLResponse
from pydantic import BaseModel

# Reuse Phase 1 (MCP Client), Phase 2 (Hybrid RAG), Phase 3 (LangGraph Agent), Phase 4 (Monitoring)
sys.path.insert(0, str(Path(__file__).resolve().parent))
from mcp_client_demo import SERVER_SCRIPT, StdioMCPClient  # noqa: E402
from hybrid_rag import HybridClinicalRAG, CONFLICT_AUDIT_LOG  # noqa: E402
from langgraph_agent import start_clinical_session, resume_clinical_session  # noqa: E402
from monitoring import (  # noqa: E402
    ACTIVE_INDEXED_CHUNKS,
    HITL_ESCALATIONS,
    RAG_CONFLICTS_DETECTED,
    get_prometheus_payload,
    ops_tracker,
)

app = FastAPI(title="MedGuard AI — Full-Stack MCP + Hybrid RAG + LangGraph + DevOps Console")
TRIM_AUDIT_LOG = Path(__file__).resolve().parent / "logs" / "trim_audit.jsonl"
rag_engine = HybridClinicalRAG()
ACTIVE_INDEXED_CHUNKS.set(len(rag_engine.chunks))


class DrugQueryRequest(BaseModel):
    drug_name: str = "warfarin"
    simulate_outage: bool = False


class BatchQueryRequest(BaseModel):
    drug_names_csv: str = "warfarin, ibuprofen, unknown_drug_xyz"


class RagSearchRequest(BaseModel):
    query: str = "metformin kidney eGFR contraindication threshold"
    top_k: int = 3
    conflict_policy: str = "prefer_authoritative"


class RagIngestRequest(BaseModel):
    drug_name: str = "aspirin"


class AgentStartRequest(BaseModel):
    user_query: str = "My 72-year-old patient takes warfarin and wants to take ibuprofen for knee pain (eGFR 55)."


class AgentResumeRequest(BaseModel):
    thread_id: str
    human_decision: str = "APPROVED_COUNTERFACTUAL"
    human_notes: str = "Clinician reviewed FDA warning; switching to Acetaminophen."


def _spawn_initialized_client() -> tuple[StdioMCPClient, list[dict]]:
    """Spawns mcp_server.py over STDIO and completes the 3-phase MCP handshake."""
    steps = []
    t0 = time.perf_counter()

    # Pass -S to skip slow site-packages scan in the lightweight STDIO child server
    client = StdioMCPClient(sys.executable, str(SERVER_SCRIPT))
    # Replace Popen args to include -S -u (already in StdioMCPClient)
    init_req = {
        "protocolVersion": "2024-11-05",
        "clientInfo": {"name": "medguard-web-inspector", "version": "1.0.0"},
        "capabilities": {"roots": {"listChanged": True}, "sampling": {}},
    }
    init_resp = client.send_request("initialize", init_req)
    steps.append({
        "step": "1. Handshake: initialize",
        "status": "OK",
        "duration_ms": round((time.perf_counter() - t0) * 1000, 1),
        "request": {"jsonrpc": "2.0", "method": "initialize", "params": init_req},
        "response": init_resp,
    })

    client.send_notification("notifications/initialized")
    steps.append({
        "step": "2. Handshake: notifications/initialized",
        "status": "OK",
        "duration_ms": 0.2,
        "request": {"jsonrpc": "2.0", "method": "notifications/initialized"},
        "response": "(Notification — no response expected)",
    })
    return client, steps


@app.get("/", response_class=HTMLResponse)
def serve_dashboard():
    return HTML_PAGE


@app.post("/api/discover")
def api_discover():
    """Runs 3-phase handshake + tools/list + resources/list + prompts/list."""
    client, steps = _spawn_initialized_client()
    try:
        t1 = time.perf_counter()
        tools_resp = client.send_request("tools/list")
        steps.append({
            "step": "3. Discovery: tools/list",
            "status": "OK",
            "duration_ms": round((time.perf_counter() - t1) * 1000, 1),
            "request": {"jsonrpc": "2.0", "method": "tools/list"},
            "response": tools_resp,
        })

        t2 = time.perf_counter()
        res_resp = client.send_request("resources/list")
        steps.append({
            "step": "4. Discovery: resources/list",
            "status": "OK",
            "duration_ms": round((time.perf_counter() - t2) * 1000, 1),
            "request": {"jsonrpc": "2.0", "method": "resources/list"},
            "response": res_resp,
        })

        t3 = time.perf_counter()
        prompts_resp = client.send_request("prompts/list")
        steps.append({
            "step": "5. Discovery: prompts/list",
            "status": "OK",
            "duration_ms": round((time.perf_counter() - t3) * 1000, 1),
            "request": {"jsonrpc": "2.0", "method": "prompts/list"},
            "response": prompts_resp,
        })

        return {
            "ok": True,
            "tools": tools_resp["result"]["tools"],
            "resources": res_resp["result"]["resources"],
            "prompts": prompts_resp["result"]["prompts"],
            "steps": steps,
        }
    finally:
        client.close()


@app.post("/api/fetch-drug")
def api_fetch_drug(req: DrugQueryRequest):
    """Calls fetch_fda_drug_label over STDIO MCP and returns step-by-step telemetry."""
    client, steps = _spawn_initialized_client()
    try:
        t_call = time.perf_counter()
        args = {"drug_name": req.drug_name, "simulate_outage": req.simulate_outage}
        call_resp = client.send_request(
            "tools/call",
            {"name": "fetch_fda_drug_label", "arguments": args},
        )
        payload = json.loads(call_resp["result"]["content"][0]["text"])
        steps.append({
            "step": f"3. Tool Call: fetch_fda_drug_label('{req.drug_name}')",
            "status": payload.get("status", "unknown").upper(),
            "duration_ms": round((time.perf_counter() - t_call) * 1000, 1),
            "request": {
                "jsonrpc": "2.0",
                "method": "tools/call",
                "params": {"name": "fetch_fda_drug_label", "arguments": args},
            },
            "response": payload,
        })
        return {"ok": True, "payload": payload, "steps": steps}
    finally:
        client.close()


@app.post("/api/batch-drugs")
def api_batch_drugs(req: BatchQueryRequest):
    """Calls batch_check_drug_labels over STDIO MCP to demonstrate partial_success."""
    client, steps = _spawn_initialized_client()
    try:
        t_call = time.perf_counter()
        args = {"drug_names_csv": req.drug_names_csv}
        call_resp = client.send_request(
            "tools/call",
            {"name": "batch_check_drug_labels", "arguments": args},
        )
        payload = json.loads(call_resp["result"]["content"][0]["text"])
        steps.append({
            "step": "3. Batch Tool Call: batch_check_drug_labels",
            "status": payload.get("status", "unknown").upper(),
            "duration_ms": round((time.perf_counter() - t_call) * 1000, 1),
            "request": {
                "jsonrpc": "2.0",
                "method": "tools/call",
                "params": {"name": "batch_check_drug_labels", "arguments": args},
            },
            "response": payload,
        })
        return {"ok": True, "payload": payload, "steps": steps}
    finally:
        client.close()


@app.get("/api/audit-logs")
def api_audit_logs():
    """Returns the latest 10 entries from logs/trim_audit.jsonl."""
    if not TRIM_AUDIT_LOG.exists():
        return {"entries": []}
    lines = TRIM_AUDIT_LOG.read_text(encoding="utf-8").strip().splitlines()
    entries = [json.loads(line) for line in lines[-10:]]
    entries.reverse()
    return {"entries": entries}


@app.post("/api/rag/search")
def api_rag_search(req: RagSearchRequest):
    """Runs BM25, Vector, and Hybrid RRF side-by-side + Provenance Conflict Check."""
    policy = req.conflict_policy if req.conflict_policy in ("prefer_authoritative", "prefer_newer", "escalate_to_human") else "prefer_authoritative"
    return rag_engine.search(req.query, top_k=req.top_k, conflict_policy=policy)  # type: ignore[arg-type]


@app.post("/api/rag/ingest-live")
def api_rag_ingest_live(req: RagIngestRequest):
    """Fetches a LIVE drug label via Phase 1 STDIO MCP Server and chunks it into Phase 2 Hybrid RAG."""
    client, _ = _spawn_initialized_client()
    try:
        call_resp = client.send_request(
            "tools/call",
            {"name": "fetch_fda_drug_label", "arguments": {"drug_name": req.drug_name}},
        )
        payload = json.loads(call_resp["result"]["content"][0]["text"])
        if payload.get("status") != "success":
            return {"ok": False, "message": payload.get("message", "Could not fetch live FDA label.")}
        added = rag_engine.ingest_fda_label(req.drug_name, payload["data"])
        return {
            "ok": True,
            "drug_name": req.drug_name,
            "chunks_added": added,
            "total_indexed_chunks": len(rag_engine.chunks),
            "source": payload.get("source"),
        }
    finally:
        client.close()


@app.get("/health")
def health_check():
    """Phase 4 DevOps Liveness & Readiness Probe (used by Docker HEALTHCHECK / Cloud Run / K8s)."""
    return {
        "status": "healthy",
        "service": "medguard-ai",
        "indexed_rag_chunks": len(rag_engine.chunks),
        "ops_telemetry": ops_tracker.summary(),
    }


@app.get("/metrics")
def prometheus_metrics():
    """Phase 4 DevOps Prometheus Scrape Endpoint."""
    data, content_type = get_prometheus_payload()
    return Response(content=data, media_type=content_type)


@app.post("/api/agent/start")
def api_agent_start(req: AgentStartRequest):
    """Phase 3: Starts the LangGraph clinical agent (pauses at HITL checkpoint if high risk)."""
    t0 = time.perf_counter()
    result = start_clinical_session(req.user_query)
    dur_ms = (time.perf_counter() - t0) * 1000
    ops_tracker.record("/api/agent/start", "langgraph_agent", dur_ms, status="ok")
    if result["status"] == "PAUSED_FOR_HUMAN_REVIEW":
        HITL_ESCALATIONS.labels(severity=result["state"].get("severity", "UNKNOWN")).inc()
    return result


@app.post("/api/agent/resume")
def api_agent_resume(req: AgentResumeRequest):
    """Phase 3: Resumes a checkpointed LangGraph thread after Human-in-the-Loop sign-off."""
    t0 = time.perf_counter()
    result = resume_clinical_session(req.thread_id, req.human_decision, req.human_notes)
    dur_ms = (time.perf_counter() - t0) * 1000
    ops_tracker.record("/api/agent/resume", "langgraph_hitl_resume", dur_ms, status="ok")
    return result


@app.get("/api/rag/conflicts")
def api_rag_conflicts():
    if not CONFLICT_AUDIT_LOG.exists():
        return {"conflicts": []}
    lines = CONFLICT_AUDIT_LOG.read_text(encoding="utf-8").strip().splitlines()
    entries = [json.loads(line) for line in lines[-10:]]
    entries.reverse()
    return {"conflicts": entries}


HTML_PAGE = """<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <title>MedGuard MCP Visual Inspector</title>
  <script src="https://cdn.tailwindcss.com"></script>
</head>
<body class="bg-slate-950 text-slate-100 min-h-screen p-6 font-sans">
  <div class="max-w-6xl mx-auto space-y-6">
    <!-- Header -->
    <div class="bg-slate-900 border border-slate-800 rounded-xl p-5 flex flex-col md:flex-row md:items-center justify-between gap-4">
      <div>
        <div class="text-xs font-semibold text-emerald-400 uppercase tracking-wider">MedGuard AI • Phase 1 Live Visual Inspector</div>
        <h1 class="text-2xl font-bold mt-1">MCP Server &amp; Live US FDA Status Console</h1>
        <p class="text-sm text-slate-400 mt-1">Watch the 3-phase STDIO handshake, JSON-RPC 2.0 wire messages, 96% context trimming, and error enums in real time.</p>
      </div>
      <button onclick="runDiscovery()" class="px-4 py-2.5 rounded-lg bg-blue-600 hover:bg-blue-500 text-sm font-semibold transition shrink-0">
        ▶ Run MCP Handshake &amp; Discovery
      </button>
    </div>

    <!-- Controls Grid -->
    <div class="grid grid-cols-1 md:grid-cols-2 gap-4">
      <!-- Single Drug Test -->
      <div class="bg-slate-900 border border-slate-800 rounded-xl p-4 space-y-3">
        <h2 class="text-sm font-bold text-slate-200">1. Test Live OpenFDA Tool (`fetch_fda_drug_label`)</h2>
        <div class="flex gap-2">
          <input id="drug-input" type="text" value="warfarin" placeholder="e.g. warfarin, ibuprofen, metformin, nonexistent_999"
                 class="flex-1 px-3 py-2 rounded-lg bg-slate-950 border border-slate-700 text-sm focus:outline-none focus:border-blue-500" />
          <button onclick="fetchDrug(false)" class="px-4 py-2 rounded-lg bg-emerald-600 hover:bg-emerald-500 text-sm font-semibold">
            Fetch Live
          </button>
        </div>
        <div class="flex flex-wrap gap-2 text-xs">
          <button onclick="quickTest('warfarin', false)" class="px-2.5 py-1 rounded bg-slate-800 hover:bg-slate-700">warfarin (Success)</button>
          <button onclick="quickTest('ibuprofen', false)" class="px-2.5 py-1 rounded bg-slate-800 hover:bg-slate-700">ibuprofen (Success)</button>
          <button onclick="quickTest('nonexistent_drug_999', false)" class="px-2.5 py-1 rounded bg-amber-900/50 text-amber-300 border border-amber-700/50 hover:bg-amber-900">fake_drug (empty_result)</button>
          <button onclick="quickTest('warfarin', true)" class="px-2.5 py-1 rounded bg-rose-900/50 text-rose-300 border border-rose-700/50 hover:bg-rose-900">Simulate Outage (access_failure)</button>
        </div>
      </div>

      <!-- Batch Partial Success Test -->
      <div class="bg-slate-900 border border-slate-800 rounded-xl p-4 space-y-3">
        <h2 class="text-sm font-bold text-slate-200">2. Test Batch Parallel Fan-Out (`batch_check_drug_labels`)</h2>
        <div class="flex gap-2">
          <input id="batch-input" type="text" value="warfarin, ibuprofen, unknown_drug_xyz"
                 class="flex-1 px-3 py-2 rounded-lg bg-slate-950 border border-slate-700 text-sm focus:outline-none focus:border-blue-500" />
          <button onclick="runBatch()" class="px-4 py-2 rounded-lg bg-purple-600 hover:bg-purple-500 text-sm font-semibold">
            Run Batch
          </button>
        </div>
        <p class="text-xs text-slate-400">Returns <code class="text-purple-300">partial_success</code> with separate succeeded &amp; failed lists so completed lookups are preserved.</p>
      </div>
    </div>

    <!-- Live Status & Metrics -->
    <div id="status-banner" class="hidden rounded-xl border p-4 text-sm"></div>

    <!-- Step-by-Step Wire Timeline -->
    <div class="grid grid-cols-1 lg:grid-cols-2 gap-4">
      <div class="bg-slate-900 border border-slate-800 rounded-xl p-4 space-y-3">
        <div class="flex items-center justify-between">
          <h2 class="text-sm font-bold">📡 Step-by-Step JSON-RPC 2.0 Execution Timeline</h2>
          <span id="loading-pill" class="hidden text-xs px-2 py-0.5 rounded bg-blue-500/20 text-blue-300 animate-pulse">Running STDIO process...</span>
        </div>
        <div id="timeline-container" class="space-y-2.5 text-xs text-slate-400">
          Click any button above to spawn <code>mcp_server.py</code> and watch each step execute.
        </div>
      </div>

      <!-- Trim Audit Log Viewer -->
      <div class="bg-slate-900 border border-slate-800 rounded-xl p-4 space-y-3">
        <div class="flex items-center justify-between">
          <h2 class="text-sm font-bold">✂️ Context Trim Audit Log (`logs/trim_audit.jsonl`)</h2>
          <button onclick="loadAuditLogs()" class="text-xs text-blue-400 hover:underline">Refresh</button>
        </div>
        <div id="audit-container" class="space-y-2 text-xs max-h-[500px] overflow-y-auto"></div>
      </div>
    </div>

    <!-- ==================== PHASE 2: HYBRID RAG LAB ==================== -->
    <div class="bg-slate-900 border border-indigo-500/40 rounded-xl p-5 space-y-4">
      <div class="flex flex-col md:flex-row md:items-center justify-between gap-3">
        <div>
          <div class="text-xs font-semibold text-indigo-400 uppercase tracking-wider">Phase 2 • Hybrid RAG &amp; Provenance Lab</div>
          <h2 class="text-lg font-bold mt-0.5">BM25 Lexical vs. Vector Semantic vs. Hybrid RRF (+ Conflict Resolution)</h2>
        </div>
        <div class="flex gap-2 items-center">
          <input id="ingest-drug-input" type="text" value="aspirin" placeholder="Any FDA drug (e.g. aspirin)"
                 class="px-3 py-1.5 rounded-lg bg-slate-950 border border-slate-700 text-xs w-44" />
          <button onclick="ingestLiveDrug()" class="px-3 py-1.5 rounded-lg bg-indigo-600 hover:bg-indigo-500 text-xs font-semibold">
            + Ingest Live FDA Drug via MCP
          </button>
        </div>
      </div>

      <div id="ingest-status" class="hidden text-xs p-2.5 rounded-lg bg-indigo-950/50 border border-indigo-700/50 text-indigo-200"></div>

      <div class="flex flex-col md:flex-row gap-2">
        <input id="rag-query-input" type="text" value="metformin kidney eGFR contraindication threshold"
               class="flex-1 px-3 py-2 rounded-lg bg-slate-950 border border-slate-700 text-sm" />
        <select id="conflict-policy" class="px-3 py-2 rounded-lg bg-slate-950 border border-slate-700 text-xs">
          <option value="prefer_authoritative">Conflict Policy: Prefer Authoritative (FDA &gt; Draft)</option>
          <option value="prefer_newer">Conflict Policy: Prefer Newer Date</option>
          <option value="escalate_to_human">Conflict Policy: Escalate to Human</option>
        </select>
        <button onclick="runHybridRag()" class="px-4 py-2 rounded-lg bg-indigo-600 hover:bg-indigo-500 text-sm font-semibold">
          Compare Retrievers
        </button>
      </div>

      <div class="flex flex-wrap gap-2 text-xs">
        <button onclick="quickRag('CYP2C9 warfarin dose reduction 30%')" class="px-2.5 py-1 rounded bg-slate-800 hover:bg-slate-700">Exact Code (BM25 Shines)</button>
        <button onclick="quickRag('stomach bleed from painkiller with blood thinner')" class="px-2.5 py-1 rounded bg-slate-800 hover:bg-slate-700">Paraphrase (Vector Shines)</button>
        <button onclick="quickRag('metformin kidney eGFR contraindication threshold')" class="px-2.5 py-1 rounded bg-amber-900/50 text-amber-300 border border-amber-700/50 hover:bg-amber-900">Conflicting Sources (Authority Precedence)</button>
      </div>

      <div id="rag-conflict-banner" class="hidden p-3 rounded-lg bg-amber-950/60 border border-amber-600 text-amber-200 text-xs space-y-1"></div>

      <div id="rag-results-grid" class="grid grid-cols-1 md:grid-cols-3 gap-3 text-xs">
        <div class="text-slate-500 col-span-3">Click <b>Compare Retrievers</b> above to watch BM25, Vector, and Hybrid RRF side-by-side!</div>
      </div>
    </div>

    <!-- ==================== PHASE 3: LANGGRAPH AGENT + HITL ==================== -->
    <div class="bg-slate-900 border border-emerald-500/40 rounded-xl p-5 space-y-4">
      <div>
        <div class="text-xs font-semibold text-emerald-400 uppercase tracking-wider">Phase 3 • LangGraph Stateful Agent + Human-in-the-Loop</div>
        <h2 class="text-lg font-bold mt-0.5">Clinical Counterfactual Decision Engine (Checkpointed Pause &amp; Resume)</h2>
      </div>
      <div class="flex flex-col md:flex-row gap-2">
        <input id="agent-query-input" type="text"
               value="My 72-year-old patient takes warfarin and wants to take ibuprofen for knee pain (eGFR 55)."
               class="flex-1 px-3 py-2 rounded-lg bg-slate-950 border border-slate-700 text-sm" />
        <button onclick="runLangGraphAgent()" class="px-4 py-2 rounded-lg bg-emerald-600 hover:bg-emerald-500 text-sm font-semibold">
          ▶ Run LangGraph Agent
        </button>
      </div>
      <div class="flex flex-wrap gap-2 text-xs">
        <button onclick="quickAgent('My 72-year-old patient takes warfarin and wants to take ibuprofen for knee pain (eGFR 55).')" class="px-2.5 py-1 rounded bg-rose-900/50 text-rose-300 border border-rose-700/50">Warfarin + Ibuprofen (Triggers HITL Pause)</button>
        <button onclick="quickAgent('Can my 68-year-old patient with eGFR 24 take metformin?')" class="px-2.5 py-1 rounded bg-rose-900/50 text-rose-300 border border-rose-700/50">Metformin + eGFR 24 (HARD BLOCK)</button>
        <button onclick="quickAgent('My 45-year-old patient with eGFR 85 takes acetaminophen only.')" class="px-2.5 py-1 rounded bg-emerald-900/40 text-emerald-300 border border-emerald-700/50">Low-Risk Case (Auto-Approves)</button>
      </div>
      <div id="hitl-box" class="hidden p-4 rounded-xl bg-amber-950/60 border border-amber-500 space-y-3 text-xs">
        <div class="font-bold text-amber-300 text-sm">⏸️ LANGGRAPH PAUSED AT CHECKPOINT (`interrupt_before=["human_review"]`)</div>
        <div id="hitl-details" class="text-amber-100"></div>
        <div class="flex flex-col md:flex-row gap-2">
          <input id="hitl-notes-input" type="text" value="Clinician verified FDA interaction; approved safer counterfactual."
                 class="flex-1 px-3 py-1.5 rounded bg-slate-950 border border-amber-700 text-xs" />
          <button onclick="resumeLangGraph('APPROVED_COUNTERFACTUAL')" class="px-3 py-1.5 rounded bg-emerald-600 hover:bg-emerald-500 font-semibold">✅ Approve &amp; Resume Graph</button>
          <button onclick="resumeLangGraph('REJECTED_BLOCKED')" class="px-3 py-1.5 rounded bg-rose-600 hover:bg-rose-500 font-semibold">🛑 Reject Prescription</button>
        </div>
      </div>
      <pre id="agent-output" class="hidden p-4 rounded-xl bg-slate-950 border border-slate-800 text-xs text-slate-200 whitespace-pre-wrap leading-relaxed"></pre>
    </div>

    <!-- ==================== PHASE 4: DEVOPS & PROMETHEUS MONITORING ==================== -->
    <div class="bg-slate-900 border border-sky-500/40 rounded-xl p-5 flex flex-col md:flex-row md:items-center justify-between gap-4">
      <div>
        <div class="text-xs font-semibold text-sky-400 uppercase tracking-wider">Phase 4 • Production DevOps &amp; Observability</div>
        <div id="ops-stats-bar" class="text-xs text-slate-300 mt-1">Loading live /health telemetry...</div>
      </div>
      <div class="flex gap-2 text-xs">
        <a href="/health" target="_blank" class="px-3 py-1.5 rounded bg-slate-800 hover:bg-slate-700 text-sky-300 font-mono">GET /health</a>
        <a href="/metrics" target="_blank" class="px-3 py-1.5 rounded bg-slate-800 hover:bg-slate-700 text-emerald-300 font-mono">GET /metrics (Prometheus)</a>
        <button onclick="loadOpsHealth()" class="px-3 py-1.5 rounded bg-sky-600 hover:bg-sky-500 font-semibold">Refresh</button>
      </div>
    </div>
  </div>

  <script>
    function setLoading(on) {
      document.getElementById('loading-pill').classList.toggle('hidden', !on);
    }

    function renderSteps(steps) {
      const container = document.getElementById('timeline-container');
      container.innerHTML = steps.map((s, idx) => `
        <div class="bg-slate-950 border border-slate-800 rounded-lg p-3 space-y-2">
          <div class="flex items-center justify-between">
            <span class="font-semibold text-slate-200">${s.step}</span>
            <div class="flex items-center gap-2">
              <span class="text-slate-500">${s.duration_ms} ms</span>
              <span class="px-2 py-0.5 rounded font-bold ${
                s.status === 'OK' || s.status === 'SUCCESS' ? 'bg-emerald-500/20 text-emerald-400' :
                s.status === 'EMPTY_RESULT' || s.status === 'PARTIAL_SUCCESS' ? 'bg-amber-500/20 text-amber-400' :
                'bg-rose-500/20 text-rose-400'
              }">${s.status}</span>
            </div>
          </div>
          <details class="cursor-pointer">
            <summary class="text-blue-400 hover:underline">Inspect JSON-RPC Request &amp; Response</summary>
            <div class="mt-2 space-y-2">
              <div class="text-slate-400 font-semibold">Request (Client → Server stdin):</div>
              <pre class="p-2 rounded bg-slate-900 overflow-x-auto text-[11px] text-slate-300">${JSON.stringify(s.request, null, 2)}</pre>
              <div class="text-slate-400 font-semibold">Response (Server stdout → Client):</div>
              <pre class="p-2 rounded bg-slate-900 overflow-x-auto max-h-60 text-[11px] text-emerald-300">${typeof s.response === 'string' ? s.response : JSON.stringify(s.response, null, 2)}</pre>
            </div>
          </details>
        </div>
      `).join('');
    }

    function showBanner(html, tone) {
      const b = document.getElementById('status-banner');
      b.classList.remove('hidden');
      const colors = {
        green: 'bg-emerald-950/50 border-emerald-700 text-emerald-200',
        amber: 'bg-amber-950/50 border-amber-700 text-amber-200',
        red: 'bg-rose-950/50 border-rose-700 text-rose-200',
        blue: 'bg-blue-950/50 border-blue-700 text-blue-200',
      }[tone];
      b.className = 'rounded-xl border p-4 text-sm ' + colors;
      b.innerHTML = html;
    }

    async function runDiscovery() {
      setLoading(true);
      const res = await fetch('/api/discover', { method: 'POST' });
      const data = await res.json();
      setLoading(false);
      renderSteps(data.steps);
      showBanner(
        `<strong>Discovery Complete:</strong> Found <b>${data.tools.length} Tools</b> (${data.tools.map(t => t.name).join(', ')}), <b>${data.resources.length} Resource</b>, and <b>${data.prompts.length} Prompt</b>.`,
        'blue'
      );
    }

    function quickTest(drug, outage) {
      document.getElementById('drug-input').value = drug;
      fetchDrug(outage);
    }

    async function fetchDrug(simulateOutage) {
      const drug = document.getElementById('drug-input').value;
      setLoading(true);
      const res = await fetch('/api/fetch-drug', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ drug_name: drug, simulate_outage: simulateOutage })
      });
      const data = await res.json();
      setLoading(false);
      renderSteps(data.steps);
      const p = data.payload;
      if (p.status === 'success') {
        const trim = p.data._trim_telemetry;
        showBanner(
          `<strong>SUCCESS (${p.source}):</strong> Trimmed raw FDA payload from <b>${trim.raw_bytes.toLocaleString()} bytes</b> down to <b>${trim.trimmed_bytes.toLocaleString()} bytes</b> (<b>${trim.reduction_pct}% bloat removed</b>, ${trim.discarded_field_count} fields discarded).`,
          'green'
        );
      } else if (p.status === 'empty_result') {
        showBanner(
          `<strong>EMPTY_RESULT (retryable=false):</strong> ${p.message} <i>${p.suggested_action}</i>`,
          'amber'
        );
      } else {
        showBanner(
          `<strong>ACCESS_FAILURE (retryable=true, isError=true):</strong> ${p.message} <i>${p.suggested_action}</i>`,
          'red'
        );
      }
      loadAuditLogs();
    }

    async function runBatch() {
      const csv = document.getElementById('batch-input').value;
      setLoading(true);
      const res = await fetch('/api/batch-drugs', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ drug_names_csv: csv })
      });
      const data = await res.json();
      setLoading(false);
      renderSteps(data.steps);
      const p = data.payload;
      showBanner(
        `<strong>BATCH STATUS: ${p.status.toUpperCase()}</strong> — Succeeded: <b>${p.succeeded_count}</b> | Failed: <b>${p.failed_count}</b>`,
        p.status === 'success' ? 'green' : 'amber'
      );
      loadAuditLogs();
    }

    async function loadAuditLogs() {
      const res = await fetch('/api/audit-logs');
      const data = await res.json();
      const container = document.getElementById('audit-container');
      if (!data.entries.length) {
        container.innerHTML = '<div class="text-slate-500">No trim audit entries yet.</div>';
        return;
      }
      container.innerHTML = data.entries.map(e => `
        <div class="bg-slate-950 border border-slate-800 rounded-lg p-2.5 space-y-1">
          <div class="flex justify-between font-semibold text-slate-200">
            <span>Drug: ${e.drug_name}</span>
            <span class="text-emerald-400">-${e.token_bloat_reduction_pct}% bloat</span>
          </div>
          <div class="text-slate-400">${e.raw_bytes.toLocaleString()} B → ${e.trimmed_bytes.toLocaleString()} B</div>
          <div class="text-[11px] text-slate-500 truncate">Discarded (${e.discarded_fields.length}): ${e.discarded_fields.join(', ')}</div>
        </div>
      `).join('');
    }

    loadAuditLogs();

    function quickRag(q) {
      document.getElementById('rag-query-input').value = q;
      runHybridRag();
    }

    async function ingestLiveDrug() {
      const drug = document.getElementById('ingest-drug-input').value;
      const st = document.getElementById('ingest-status');
      st.classList.remove('hidden');
      st.textContent = `Fetching live FDA label for '${drug}' via Phase 1 STDIO MCP Server and chunking into Phase 2 RAG...`;
      const res = await fetch('/api/rag/ingest-live', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ drug_name: drug })
      });
      const data = await res.json();
      if (data.ok) {
        st.innerHTML = `✅ Ingested <b>${data.chunks_added} new clinical sections</b> for <b>${data.drug_name}</b> from ${data.source}. Total indexed chunks: <b>${data.total_indexed_chunks}</b>.`;
      } else {
        st.innerHTML = `⚠️ ${data.message}`;
      }
    }

    function renderRagCol(title, badgeColor, items) {
      return `
        <div class="bg-slate-950 border border-slate-800 rounded-lg p-3 space-y-2">
          <div class="font-bold ${badgeColor}">${title}</div>
          ${items.map(it => `
            <div class="p-2 rounded bg-slate-900 border border-slate-800 space-y-1">
              <div class="flex justify-between font-semibold text-slate-200">
                <span>#${it.rank} ${it.drug_name.toUpperCase()} (${it.section})</span>
                <span class="text-emerald-400">${it.score}</span>
              </div>
              <div class="text-[11px] text-indigo-300 font-mono">${it.inline_citation}</div>
              <div class="text-[11px] text-slate-400 leading-snug">${it.text.slice(0, 170)}...</div>
            </div>
          `).join('')}
        </div>
      `;
    }

    async function runHybridRag() {
      const query = document.getElementById('rag-query-input').value;
      const policy = document.getElementById('conflict-policy').value;
      const res = await fetch('/api/rag/search', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ query, top_k: 3, conflict_policy: policy })
      });
      const data = await res.json();

      const cb = document.getElementById('rag-conflict-banner');
      if (data.conflicts_detected && data.conflicts_detected.length) {
        const c = data.conflicts_detected[0];
        cb.classList.remove('hidden');
        cb.innerHTML = `
          <div class="font-bold">⚠️ PROVENANCE CONFLICT DETECTED &amp; LOGGED TO <code>logs/conflict_audit.jsonl</code></div>
          <div><b>Policy Applied:</b> ${c.policy_applied} | <b>Resolution:</b> ${c.resolution_summary}</div>
        `;
      } else {
        cb.classList.add('hidden');
      }

      document.getElementById('rag-results-grid').innerHTML =
        renderRagCol('1. BM25 Lexical (Exact Codes/Numbers)', 'text-sky-400', data.bm25_top) +
        renderRagCol('2. Vector Semantic (Paraphrases)', 'text-purple-400', data.vector_top) +
        renderRagCol('3. Hybrid RRF Winner (Merged + Provenance)', 'text-emerald-400', data.hybrid_rrf_top);
    }

    let activeThreadId = null;

    function quickAgent(q) {
      document.getElementById('agent-query-input').value = q;
      runLangGraphAgent();
    }

    async function runLangGraphAgent() {
      const q = document.getElementById('agent-query-input').value;
      const hitlBox = document.getElementById('hitl-box');
      const outBox = document.getElementById('agent-output');
      hitlBox.classList.add('hidden');
      outBox.classList.remove('hidden');
      outBox.textContent = 'Running LangGraph nodes: extract_patient_facts -> gather_evidence (MCP + Hybrid RAG) -> deterministic_safety_gate...';

      const res = await fetch('/api/agent/start', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ user_query: q })
      });
      const data = await res.json();
      activeThreadId = data.thread_id;

      if (data.status === 'PAUSED_FOR_HUMAN_REVIEW') {
        hitlBox.classList.remove('hidden');
        document.getElementById('hitl-details').innerHTML =
          `<b>Thread ID:</b> <code>${data.thread_id}</code> | <b>Severity:</b> <span class="text-rose-400 font-bold">${data.state.severity}</span><br/>` +
          `<b>Reason:</b> ${data.state.review_reason}<br/>` +
          `<b>Field Confidences:</b> <code>${JSON.stringify(data.state.field_confidences)}</code>`;
        outBox.textContent = 'Waiting for clinician Human-in-the-Loop sign-off above before synthesizing final recommendation...';
      } else {
        outBox.textContent = data.state.final_recommendation;
      }
      loadOpsHealth();
    }

    async function resumeLangGraph(decision) {
      if (!activeThreadId) return;
      const notes = document.getElementById('hitl-notes-input').value;
      const res = await fetch('/api/agent/resume', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ thread_id: activeThreadId, human_decision: decision, human_notes: notes })
      });
      const data = await res.json();
      document.getElementById('hitl-box').classList.add('hidden');
      const outBox = document.getElementById('agent-output');
      outBox.classList.remove('hidden');
      outBox.textContent = data.state.final_recommendation;
      loadOpsHealth();
    }

    async function loadOpsHealth() {
      const res = await fetch('/health');
      const d = await res.json();
      const t = d.ops_telemetry;
      document.getElementById('ops-stats-bar').innerHTML =
        `Status: <b class="text-emerald-400">${d.status.toUpperCase()}</b> | Uptime: <b>${t.uptime_seconds}s</b> | Requests: <b>${t.total_requests}</b> | Error Rate: <b>${t.error_rate_pct}%</b> | Sliding Window P50: <b>${t.p50_ms}ms</b> / P95: <b>${t.p95_ms}ms</b> / P99: <b>${t.p99_ms}ms</b>`;
    }

    loadOpsHealth();
  </script>
</body>
</html>
"""

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="127.0.0.1", port=8050)
