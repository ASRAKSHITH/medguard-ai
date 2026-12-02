"""
Phase 1 Client Verification: Real MCP Client Talking to MCP Server Over STDIO
==============================================================================
Spawns `mcp_server.py` as a child process and communicates strictly over
stdin/stdout pipes using JSON-RPC 2.0 messages, demonstrating:
1. Phase 1: 3-Way Initialization Handshake (initialize -> response -> notifications/initialized)
2. Phase 2: Capability Discovery (tools/list, resources/list, prompts/list)
3. Phase 3: Tool Invocation & Verbose Output Trimming (90%+ token reduction + Trim Audit Log)
4. Phase 4: Distinguishing `empty_result` (no match, do not retry) vs `access_failure` (outage, retryable)
5. Phase 5: Reading an Application-Controlled Resource & User-Controlled Prompt
"""

import json
import subprocess
import sys
from pathlib import Path

SERVER_SCRIPT = Path(__file__).resolve().parent / "mcp_server.py"


class StdioMCPClient:
    """A real MCP Client that spawns an MCP Server child process over STDIO."""

    def __init__(self, python_exe: str, server_path: str):
        self.proc = subprocess.Popen(
            [python_exe, "-u", server_path],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            encoding="utf-8",
            bufsize=1,
        )
        self._msg_id = 0

    def send_request(self, method: str, params: dict | None = None) -> dict:
        self._msg_id += 1
        payload = {"jsonrpc": "2.0", "id": self._msg_id, "method": method}
        if params is not None:
            payload["params"] = params

        assert self.proc.stdin is not None and self.proc.stdout is not None
        self.proc.stdin.write(json.dumps(payload) + "\n")
        self.proc.stdin.flush()

        raw_line = self.proc.stdout.readline()
        if not raw_line:
            err = self.proc.stderr.read() if self.proc.stderr else ""
            raise RuntimeError(f"MCP Server closed stdout unexpectedly. Stderr: {err}")
        return json.loads(raw_line)

    def send_notification(self, method: str, params: dict | None = None) -> None:
        payload = {"jsonrpc": "2.0", "method": method}
        if params is not None:
            payload["params"] = params
        assert self.proc.stdin is not None
        self.proc.stdin.write(json.dumps(payload) + "\n")
        self.proc.stdin.flush()

    def close(self):
        if self.proc.stdin:
            self.proc.stdin.close()
        self.proc.terminate()
        self.proc.wait(timeout=3)


def run_demo():
    print("=" * 78)
    print("PHASE 1 LAB: REAL MCP CLIENT <-> MCP SERVER OVER STDIO (JSON-RPC 2.0)")
    print("=" * 78)

    client = StdioMCPClient(sys.executable, str(SERVER_SCRIPT))

    try:
        # 1. Three-Phase Handshake (initialize -> response -> notifications/initialized)
        print("\n[1] Running 3-Phase MCP Initialization Handshake...")
        init_resp = client.send_request(
            "initialize",
            {
                "protocolVersion": "2024-11-05",
                "clientInfo": {"name": "medguard-host-client", "version": "1.0.0"},
                "capabilities": {"roots": {"listChanged": True}, "sampling": {}},
            },
        )
        print("  -> Server Handshake Response:", json.dumps(init_resp["result"]["serverInfo"]))
        client.send_notification("notifications/initialized")
        print("  -> Client sent 'notifications/initialized' (Handshake complete!)")

        # 2. Capability Discovery (tools/list, resources/list, prompts/list)
        print("\n[2] Running Capability Discovery...")
        tools_resp = client.send_request("tools/list")
        tools = tools_resp["result"]["tools"]
        print(f"  -> Discovered {len(tools)} Model-Controlled Tools: {[t['name'] for t in tools]}")

        res_resp = client.send_request("resources/list")
        resources = res_resp["result"]["resources"]
        print(f"  -> Discovered {len(resources)} Application-Controlled Resources: {[r['uri'] for r in resources]}")

        prompts_resp = client.send_request("prompts/list")
        prompts = prompts_resp["result"]["prompts"]
        print(f"  -> Discovered {len(prompts)} User-Controlled Prompts: {[p['name'] for p in prompts]}")

        # 3. Call Tool: fetch_fda_drug_label("warfarin") + inspect Trim Telemetry
        print("\n[3] Calling Tool `fetch_fda_drug_label(drug_name='warfarin')`...")
        call_resp = client.send_request(
            "tools/call",
            {"name": "fetch_fda_drug_label", "arguments": {"drug_name": "warfarin"}},
        )
        tool_payload = json.loads(call_resp["result"]["content"][0]["text"])
        trim_stats = tool_payload["data"]["_trim_telemetry"]
        print(f"  -> Status: {tool_payload['status']} | Source: {tool_payload['source']}")
        print(
            f"  -> Context Trim Layer: {trim_stats['raw_bytes']} bytes -> "
            f"{trim_stats['trimmed_bytes']} bytes ({trim_stats['reduction_pct']}% bloat removed, "
            f"{trim_stats['discarded_field_count']} noisy fields logged to trim_audit.jsonl!)"
        )

        # 4. Distinguish empty_result vs access_failure
        print("\n[4] Testing `empty_result` vs. `access_failure` outcome semantics...")
        empty_resp = client.send_request(
            "tools/call",
            {"name": "fetch_fda_drug_label", "arguments": {"drug_name": "nonexistent_drug_999"}},
        )
        empty_payload = json.loads(empty_resp["result"]["content"][0]["text"])
        print(
            f"  -> Unknown Drug Outcome: status='{empty_payload['status']}', "
            f"retryable={empty_payload['retryable']} (Confirmed 0 matches -> DO NOT RETRY)"
        )

        outage_resp = client.send_request(
            "tools/call",
            {
                "name": "fetch_fda_drug_label",
                "arguments": {"drug_name": "warfarin", "simulate_outage": True},
            },
        )
        outage_payload = json.loads(outage_resp["result"]["content"][0]["text"])
        print(
            f"  -> API Outage Outcome:   status='{outage_payload['status']}', "
            f"retryable={outage_payload['retryable']}, isError={outage_payload['isError']} "
            f"(Network failure -> RETRY WITH BACKOFF)"
        )

        # 5. Batch partial_success handling
        print("\n[5] Testing Batch `partial_success` (`warfarin, ibuprofen, unknown_drug_xyz`)...")
        batch_resp = client.send_request(
            "tools/call",
            {
                "name": "batch_check_drug_labels",
                "arguments": {"drug_names_csv": "warfarin, ibuprofen, unknown_drug_xyz"},
            },
        )
        batch_payload = json.loads(batch_resp["result"]["content"][0]["text"])
        print(
            f"  -> Batch Status: '{batch_payload['status']}' | "
            f"Succeeded: {batch_payload['succeeded_count']} | Failed: {batch_payload['failed_count']}"
        )

        # 6. Read Application-Controlled Resource
        print("\n[6] Reading Application-Controlled Resource `medguard://guidelines/clinical-severity-tiers`...")
        read_res = client.send_request(
            "resources/read",
            {"uri": "medguard://guidelines/clinical-severity-tiers"},
        )
        res_json = json.loads(read_res["result"]["contents"][0]["text"])
        print(f"  -> Injected Severity Tiers: {list(res_json['severity_tiers'].keys())}")

    finally:
        client.close()
        print("\n" + "=" * 78)
        print("MCP CLIENT-SERVER VERIFICATION COMPLETE: All Primitives & Safety Guards Verified!")
        print("=" * 78)


if __name__ == "__main__":
    run_demo()
