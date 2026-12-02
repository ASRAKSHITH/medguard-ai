"""
Phase 4: Production DevOps & Observability Module (Prometheus + Sliding Percentiles)
====================================================================================
Provides real production monitoring metrics that every enterprise cloud deployment
(Kubernetes, GCP Cloud Run, AWS ECS) scrapes via `/metrics` and `/health`:
1. Prometheus Counters & Histograms (`prometheus_client`).
2. Sliding-Window Latency Percentiles (P50, P95, P99 over last 100 requests).
3. Structured JSON Event Logging for CloudWatch / Datadog / GCP Cloud Logging.
"""

from __future__ import annotations

import json
import time
from collections import deque
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Deque, Dict

from prometheus_client import CONTENT_TYPE_LATEST, Counter, Gauge, Histogram, generate_latest

LOG_DIR = Path(__file__).resolve().parent / "logs"
LOG_DIR.mkdir(exist_ok=True)
STRUCTURED_OPS_LOG = LOG_DIR / "ops_telemetry.jsonl"

# Prometheus Production Metrics
REQUEST_COUNTER = Counter(
    "medguard_requests_total",
    "Total API requests handled by MedGuard AI",
    ["endpoint", "status"],
)
TOOL_LATENCY_HIST = Histogram(
    "medguard_latency_seconds",
    "End-to-end latency in seconds by stage",
    ["stage"],
    buckets=(0.01, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0, 10.0),
)
HITL_ESCALATIONS = Counter(
    "medguard_hitl_escalations_total",
    "Total clinical queries paused for Human-in-the-Loop review",
    ["severity"],
)
RAG_CONFLICTS_DETECTED = Counter(
    "medguard_rag_conflicts_total",
    "Total clinical source conflicts detected by Hybrid RAG",
)
ACTIVE_INDEXED_CHUNKS = Gauge(
    "medguard_rag_indexed_chunks",
    "Number of FDA SPL chunks currently indexed in Hybrid RAG",
)


class RollingLatencyTracker:
    """Computes sliding-window P50/P95/P99 latency over the last N requests."""

    def __init__(self, window_size: int = 100):
        self._samples_ms: Deque[float] = deque(maxlen=window_size)
        self._total_requests = 0
        self._error_count = 0
        self._start_time = time.time()

    def record(self, endpoint: str, stage: str, duration_ms: float, status: str = "ok") -> None:
        self._samples_ms.append(duration_ms)
        self._total_requests += 1
        if status != "ok":
            self._error_count += 1

        REQUEST_COUNTER.labels(endpoint=endpoint, status=status).inc()
        TOOL_LATENCY_HIST.labels(stage=stage).observe(duration_ms / 1000.0)

        entry = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "endpoint": endpoint,
            "stage": stage,
            "duration_ms": round(duration_ms, 2),
            "status": status,
        }
        with open(STRUCTURED_OPS_LOG, "a", encoding="utf-8") as f:
            f.write(json.dumps(entry) + "\n")

    def summary(self) -> Dict[str, Any]:
        sorted_vals = sorted(self._samples_ms)
        n = len(sorted_vals)

        def pct(p: float) -> float:
            if n == 0:
                return 0.0
            idx = min(n - 1, max(0, int(round((p / 100.0) * (n - 1)))))
            return round(sorted_vals[idx], 2)

        error_rate = round((self._error_count / max(self._total_requests, 1)) * 100.0, 2)
        return {
            "uptime_seconds": round(time.time() - self._start_time, 1),
            "window_samples": n,
            "total_requests": self._total_requests,
            "error_rate_pct": error_rate,
            "p50_ms": pct(50),
            "p95_ms": pct(95),
            "p99_ms": pct(99),
        }


ops_tracker = RollingLatencyTracker(window_size=100)


def get_prometheus_payload() -> tuple[bytes, str]:
    return generate_latest(), CONTENT_TYPE_LATEST
