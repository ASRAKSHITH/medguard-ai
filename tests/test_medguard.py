"""
MedGuard AI — Full 4-Phase Automated Test Suite (CI/CD Quality Gate)
====================================================================
Tests:
1. Phase 1 (MCP): Verbose FDA payload trimming & Trim Audit Log.
2. Phase 2 (Hybrid RAG): BM25 + Vector + RRF ranking & Provenance Conflict Resolution.
3. Phase 3 (LangGraph): Deterministic safety gates, Per-Field Confidence, HITL pause & resume.
4. Phase 4 (Observability & Guard Hooks): Prometheus metrics payload & PreToolUse Hook exit codes (0 vs 1).
"""

import importlib.util
import os
import sys
import unittest
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BASE_DIR))

from hybrid_rag import HybridClinicalRAG  # noqa: E402
from langgraph_agent import resume_clinical_session, start_clinical_session  # noqa: E402
from mcp_server import VERIFIED_FDA_SNAPSHOTS, _trim_and_audit_fda_record  # noqa: E402
from monitoring import get_prometheus_payload, ops_tracker  # noqa: E402


class TestMedGuardAllPhases(unittest.TestCase):
    def setUp(self):
        os.environ["MEDGUARD_SKIP_MCP"] = "1"

    def test_phase1_mcp_context_trimming(self):
        """Phase 1: Verify verbose FDA record is trimmed by >50% and audited."""
        raw = VERIFIED_FDA_SNAPSHOTS["warfarin"]
        trimmed = _trim_and_audit_fda_record("warfarin", raw)
        stats = trimmed["_trim_telemetry"]
        self.assertGreater(stats["reduction_pct"], 50.0)
        self.assertIn("boxed_warning", trimmed)
        self.assertNotIn("noisy_pharmacokinetics_table_html", trimmed)

    def test_phase2_hybrid_rag_and_conflict_resolution(self):
        """Phase 2: Verify Hybrid RRF retrieves Metformin and resolves 2019 vs 2025 eGFR conflict."""
        rag = HybridClinicalRAG()
        res = rag.search("metformin kidney eGFR contraindication threshold", top_k=3, conflict_policy="prefer_authoritative")
        self.assertEqual(res["hybrid_rrf_top"][0]["drug_name"], "metformin")
        self.assertTrue(len(res["conflicts_detected"]) >= 1)
        self.assertEqual(
            res["conflicts_detected"][0]["winning_source_id"],
            "FDA-SPL:metformin-2025-08#contraindications",
        )

    def test_phase3_langgraph_hitl_pause_and_resume(self):
        """Phase 3: Verify Warfarin+Ibuprofen triggers MAJOR gate, pauses at HITL, and resumes cleanly."""
        res1 = start_clinical_session(
            "My 72-year-old patient takes warfarin and wants to take ibuprofen for knee pain (eGFR 55)."
        )
        self.assertEqual(res1["status"], "PAUSED_FOR_HUMAN_REVIEW")
        self.assertEqual(res1["state"]["severity"], "MAJOR")
        self.assertIn("human_review", res1["next_node"])

        res2 = resume_clinical_session(
            res1["thread_id"],
            human_decision="APPROVED_COUNTERFACTUAL",
            human_notes="Switch to Acetaminophen.",
        )
        self.assertEqual(res2["status"], "COMPLETED")
        self.assertIn("APPROVED_COUNTERFACTUAL", res2["state"]["final_recommendation"])

    def test_phase3_low_risk_auto_approves(self):
        """Phase 3: Verify low-risk, high-confidence query skips HITL pause."""
        res = start_clinical_session("My 45-year-old patient with eGFR 85 takes acetaminophen only.")
        self.assertEqual(res["status"], "COMPLETED")
        self.assertEqual(res["state"]["severity"], "SAFE")

    def test_phase4_prometheus_metrics_and_pretooluse_hook(self):
        """Phase 4: Verify Prometheus metrics export and PreToolUse shell guard exit codes (0 allow vs 1 block)."""
        ops_tracker.record("/api/test", "unit_test", 12.5, status="ok")
        payload, content_type = get_prometheus_payload()
        self.assertIn(b"medguard_requests_total", payload)
        self.assertIn("text/plain", content_type)

        # Load .claude/hooks/pre_tool_guard.py dynamically
        hook_path = BASE_DIR / ".claude" / "hooks" / "pre_tool_guard.py"
        spec = importlib.util.spec_from_file_location("pre_tool_guard", hook_path)
        assert spec and spec.loader
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)

        self.assertEqual(mod.inspect_command("python -m unittest"), 0)   # Safe -> Exit 0
        self.assertEqual(mod.inspect_command("rm -rf /important"), 1)    # Destructive -> Exit 1 (BLOCK)


if __name__ == "__main__":
    unittest.main()
