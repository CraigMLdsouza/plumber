#!/usr/bin/env python3
"""Drive the real plumber-core binary as an agent would.

Scenario (agent -> Plumber Core -> mock MCP upstream):
  1. Valid MCP tools/call (payments.transfer, amount within policy)  -> forwarded, upstream executes
  2. Malformed tool args (amount=-50, missing `to`)                   -> BLOCKED by schema rule, upstream never sees it
  3. Stateful cap: 6th valid transfer in the window                   -> BLOCKED by per-tenant cap rule
  4. Sensitive tool (db.execute_write)                                -> suspended by HITL, approved via admin API -> forwarded
  5. Sensitive tool again, denied                                     -> approval denied, upstream never sees it

Requires: plumber-core running (see examples/plumber.yaml) + mock_upstream.py.
Usage:    python3 examples/agent_demo.py [plumber_base_url]
"""
import json
import sys
import threading
import time
import urllib.request
import urllib.error

BASE = (sys.argv[1] if len(sys.argv) > 1 else "http://127.0.0.1:18080").rstrip("/")
TENANT = "agent-demo"
ADMIN_TOKEN = "dev-admin-token"  # matches examples/plumber.yaml


def list_approvals():
    req = urllib.request.Request(BASE + "/admin/approvals", method="GET")
    req.add_header("X-Admin-Token", ADMIN_TOKEN)
    with urllib.request.urlopen(req, timeout=5) as resp:
        return json.loads(resp.read())


def http(method, path, body=None, headers=None):
    data = json.dumps(body).encode() if body is not None else None
    req = urllib.request.Request(BASE + path, data=data, method=method)
    req.add_header("Content-Type", "application/json")
    req.add_header("X-Tenant-ID", TENANT)
    for k, v in (headers or {}).items():
        req.add_header(k, v)
    try:
        with urllib.request.urlopen(req, timeout=30) as resp:
            return resp.status, json.loads(resp.read() or b"{}")
    except urllib.error.HTTPError as e:
        raw = e.read()
        try:
            return e.code, json.loads(raw or b"{}")
        except Exception:
            return e.code, {"raw": raw.decode("utf-8", "replace")[:300]}


def tool_call(cid, tool, args):
    return {"jsonrpc": "2.0", "id": cid, "method": "tools/call",
            "params": {"name": tool, "arguments": args}}


_n = 0
def check(label, cond, detail=""):
    global _n
    _n += 1
    mark = "PASS" if cond else "FAIL"
    print(f"  [{mark}] {_n}. {label}" + (f" — {detail}" if detail and not cond else ""))
    return cond


def main():
    results = []

    print("== Agent demo: MCP tool calls through Plumber Core ==")
    print(f"   plumber={BASE} tenant={TENANT}")

    # 1) Valid transfer -> forwarded to upstream, executed.
    status, body = http("POST", "/mcp", tool_call(1, "payments.transfer", {"to": "vendor-42", "amount": 250}))
    ok = status == 200 and (body.get("result") or {}).get("isError") is False
    results.append(check("valid payments.transfer forwarded + executed", ok, f"status={status} body={body}"))

    # 2) Invalid args -> blocked by schema rule (FR-2 stateless).
    status, body = http("POST", "/mcp", tool_call(2, "payments.transfer", {"amount": -50}))
    err = body.get("error") or {}
    ok = status == 403 and err.get("code") == -32000 and str(err.get("id")) == "2" or (status == 403 and "payments.validate-amount" in json.dumps(body))
    results.append(check("invalid args blocked by schema rule (403, rule named)", status == 403 and "payments.validate-amount" in json.dumps(body), f"status={status} body={body}"))

    # 3) Stateful cap (demo config: max 5/hour): 1 valid above + 5 more = 6th blocked.
    blocked_at = None
    for i in range(5):
        status, body = http("POST", "/mcp", tool_call(10 + i, "payments.transfer", {"to": "vendor-42", "amount": 10}))
        if status != 200:
            blocked_at = (i, status, body)
            break
    results.append(check("stateful cap blocks 6th transfer in window", blocked_at is not None and "payments.per-tenant-cap" in json.dumps(blocked_at[2]), f"blocked_at={blocked_at}"))

    # 4) HITL: sensitive write suspends; approve via admin API -> forwarded.
    outcome = {}

    def call_write():
        outcome["result"] = http("POST", "/mcp", tool_call(99, "db.execute_write", {"sql": "DELETE FROM orders"}))

    t = threading.Thread(target=call_write, daemon=True)
    t.start()
    time.sleep(0.6)
    try:
        pending = list_approvals()
    except Exception as e:
        pending = []
        print(f"   (approval list failed: {e})")
    results.append(check("db.execute_write suspended pending approval", len(pending) == 1 and pending[0]["tool"] == "db.execute_write", f"pending={pending}"))
    if pending:
        aid = pending[0]["id"]
        status, body = http("POST", f"/admin/approvals/{aid}", {"decision": "approved"}, {"X-Admin-Token": ADMIN_TOKEN})
        results.append(check("admin approves -> suspended call forwarded + executed", status == 200, f"status={status} body={body}"))
    t.join(timeout=10)
    res = outcome.get("result", (None, {}))
    results.append(check("approved call completed upstream", res[0] == 200 and (res[1].get("result") or {}).get("isError") is False, f"result={res}"))

    # 5) HITL deny path.
    outcome2 = {}

    def call_write2():
        outcome2["result"] = http("POST", "/mcp", tool_call(100, "db.execute_write", {"sql": "DROP TABLE users"}))

    t2 = threading.Thread(target=call_write2, daemon=True)
    t2.start()
    time.sleep(0.6)
    try:
        pending = list_approvals()
    except Exception:
        pending = []
    if pending:
        aid = pending[0]["id"]
        http("POST", f"/admin/approvals/{aid}", {"decision": "denied"}, {"X-Admin-Token": ADMIN_TOKEN})
    t2.join(timeout=10)
    res2 = outcome2.get("result", (None, {}))
    results.append(check("denied call blocked, never executed", res2[0] == 403, f"result={res2}"))

    # 6) Plain HTTP LLM-style request still proxies (FR-1 dual-mode).
    status, body = http("POST", "/v1/chat/completions", {"model": "mock", "messages": [{"role": "user", "content": "hi"}]})
    results.append(check("plain HTTP LLM request proxies through", status == 200 and body.get("object") == "chat.completion", f"status={status} body={body}"))

    print(f"\n== {sum(results)}/{len(results)} checks passed ==")
    return 0 if all(results) else 1


if __name__ == "__main__":
    sys.exit(main())
