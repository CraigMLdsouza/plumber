#!/usr/bin/env python3
"""Plumber Core benchmark — proves (or refutes) the PRD latency claims.

Measures per-request overhead of plumber-core by comparing:
  direct   : client -> mock upstream
  proxied  : client -> plumber-core -> mock upstream
overhead = proxied - direct (median). PRD FR-1 target: < 2 ms p99 overhead.

Also reports throughput at fixed concurrency and blocked-request latency
(schema rejects never touch the upstream), plus binary size / RSS.

Usage:
  python3 benchmarks/bench.py [--requests 2000] [--concurrency 50]
Requires plumber-core + mock_upstream.py running (see examples/). If they
are not running and --spawn is passed, this script spawns them itself.
"""
import argparse
import json
import os
import statistics
import subprocess
import sys
import threading
import time
import urllib.request
import urllib.error
from concurrent.futures import ThreadPoolExecutor

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def percentile(sorted_vals, p):
    if not sorted_vals:
        return 0.0
    k = max(0, min(len(sorted_vals) - 1, int(round((p / 100.0) * (len(sorted_vals) - 1)))))
    return sorted_vals[k]


def call(base, path, body, timeout=15):
    data = json.dumps(body).encode()
    req = urllib.request.Request(base + path, data=data, method="POST")
    req.add_header("Content-Type", "application/json")
    req.add_header("X-Tenant-ID", "bench")
    t0 = time.perf_counter()
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            resp.read()
            return resp.status, (time.perf_counter() - t0) * 1000.0
    except urllib.error.HTTPError as e:
        e.read()
        return e.code, (time.perf_counter() - t0) * 1000.0
    except Exception:
        return 0, (time.perf_counter() - t0) * 1000.0


def run_load(base, path, body_factory, n, concurrency):
    lat = []
    statuses = {}
    lock = threading.Lock()

    def one(i):
        status, ms = call(base, path, body_factory(i))
        with lock:
            lat.append(ms)
            statuses[status] = statuses.get(status, 0) + 1

    t0 = time.perf_counter()
    with ThreadPoolExecutor(max_workers=concurrency) as ex:
        list(ex.map(one, range(n)))
    wall = time.perf_counter() - t0
    lat.sort()
    return {
        "n": n,
        "statuses": statuses,
        "wall_s": round(wall, 3),
        "rps": round(n / wall, 1) if wall else 0,
        "p50_ms": round(statistics.median(lat), 3) if lat else 0,
        "p95_ms": round(percentile(lat, 95), 3),
        "p99_ms": round(percentile(lat, 99), 3),
        "max_ms": round(lat[-1], 3) if lat else 0,
    }


def valid_body(i):
    return {"jsonrpc": "2.0", "id": i, "method": "tools/call",
            "params": {"name": "payments.transfer", "arguments": {"to": "vendor-42", "amount": 10}}}


def invalid_body(i):
    return {"jsonrpc": "2.0", "id": i, "method": "tools/call",
            "params": {"name": "payments.transfer", "arguments": {"amount": -1}}}


def rss_kb(pid):
    try:
        with open(f"/proc/{pid}/status") as fh:
            for line in fh:
                if line.startswith("VmRSS:"):
                    return int(line.split()[1])
    except Exception:
        pass
    return None


def wait_ready(url, timeout_s=20):
    t0 = time.time()
    while time.time() - t0 < timeout_s:
        try:
            with urllib.request.urlopen(url, timeout=2) as resp:
                if resp.status == 200:
                    return True
        except Exception:
            pass
        time.sleep(0.2)
    return False


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--requests", type=int, default=1500)
    ap.add_argument("--concurrency", type=int, default=50)
    ap.add_argument("--spawn", action="store_true", help="spawn plumber-core + mock upstream if needed")
    ap.add_argument("--plumber", default="http://127.0.0.1:18080")
    ap.add_argument("--upstream", default="http://127.0.0.1:19000")
    ap.add_argument("--binary", default=os.path.join(ROOT, "plumber-rust", "target", "release", "plumber-core"))
    args = ap.parse_args()

    procs = []
    if args.spawn:
        if not wait_ready(args.upstream + "/healthz", 2) and not wait_ready(args.upstream + "/", 2):
            procs.append(subprocess.Popen([sys.executable, os.path.join(ROOT, "examples", "mock_upstream.py"), "19000", "/tmp/plumber-bench-hits.jsonl"],
                                          stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL))
        if not wait_ready(args.plumber + "/healthz", 2):
            procs.append(subprocess.Popen([args.binary, "--config", os.path.join(ROOT, "examples", "plumber.yaml")],
                                          stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL))
            time.sleep(1)

    try:
        binary_kb = os.path.getsize(args.binary) // 1024 if os.path.exists(args.binary) else None
        print("=" * 72)
        print("PLUMBER CORE BENCHMARK")
        print(f"  binary: {args.binary} ({binary_kb} KiB)" if binary_kb else f"  binary: {args.binary} (not found - overhead only)")
        print(f"  requests={args.requests} concurrency={args.concurrency} plumber={args.plumber} upstream={args.upstream}")
        print("=" * 72)

        # Warm-up (connection pools, JIT-less but caches)
        run_load(args.upstream, "/mcp", valid_body, 50, 10)
        run_load(args.plumber, "/mcp", valid_body, 50, 10)

        direct = run_load(args.upstream, "/mcp", valid_body, args.requests, args.concurrency)
        proxied = run_load(args.plumber, "/mcp", valid_body, args.requests, args.concurrency)
        blocked = run_load(args.plumber, "/mcp", invalid_body, max(200, args.requests // 5), args.concurrency)

        for name, r in [("direct  (client->upstream)", direct), ("proxied (client->plumber->upstream)", proxied), ("blocked (schema reject, no upstream)", blocked)]:
            print(f"\n{name}:")
            print(f"  statuses={r['statuses']} wall={r['wall_s']}s throughput={r['rps']} req/s")
            print(f"  latency ms  p50={r['p50_ms']}  p95={r['p95_ms']}  p99={r['p99_ms']}  max={r['max_ms']}")

        overhead_p50 = round(proxied["p50_ms"] - direct["p50_ms"], 3)
        overhead_p99 = round(proxied["p99_ms"] - direct["p99_ms"], 3)
        print("\n" + "=" * 72)
        print(f"OVERHEAD (proxied - direct):  p50={overhead_p50} ms   p99={overhead_p99} ms")
        verdict = "PASS — under the PRD 2 ms p99 overhead target" if overhead_p99 < 2.0 else "ABOVE 2 ms p99 target on this machine (see absolute numbers; shared/sandbox CPU inflates both)"
        print(f"VERDICT: {verdict}")
        if procs:
            for p in procs:
                print(f"  spawned pid={p.pid} RSS={rss_kb(p.pid)} KiB")
        return 0
    finally:
        for p in procs:
            p.terminate()


if __name__ == "__main__":
    sys.exit(main())
