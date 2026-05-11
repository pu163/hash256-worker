#!/usr/bin/env python3
import argparse
import json
import os
import socket
import threading
import time
import urllib.parse
import urllib.request
from types import SimpleNamespace

from hash256_cuda_miner_onewallet import mine_cuda, parse_hex32


def http_json(url, data=None, token="", timeout=30):
    headers = {}
    if token:
        headers["Authorization"] = f"Bearer {token}"
        headers["X-Pool-Token"] = token
    if data is None:
        req = urllib.request.Request(url, headers=headers)
        with urllib.request.urlopen(req, timeout=timeout) as response:
            return json.loads(response.read())
    body = json.dumps(data).encode()
    headers["Content-Type"] = "application/json"
    req = urllib.request.Request(url, data=body, headers=headers)
    with urllib.request.urlopen(req, timeout=timeout) as response:
        return json.loads(response.read())


def configure_socks_proxy(proxy_url):
    if not proxy_url:
        return
    try:
        import socks
    except ImportError as exc:
        raise SystemExit("PySocks is required for --socks-proxy. Run: pip install PySocks") from exc
    if "://" in proxy_url:
        scheme, rest = proxy_url.split("://", 1)
    else:
        scheme, rest = "socks5", proxy_url
    if ":" not in rest:
        raise SystemExit("--socks-proxy must look like localhost:1055 or socks5://localhost:1055")
    host, port = rest.rsplit(":", 1)
    proxy_type = socks.SOCKS5 if scheme.lower().startswith("socks5") else socks.SOCKS4
    socks.set_default_proxy(proxy_type, host, int(port), rdns=True)
    socket.socket = socks.socksocket


def wait_for_job_changes(args, state, lock, stop_event):
    server = args.server.rstrip("/")
    while True:
        try:
            with lock:
                current = state.get("job") or {}
                version = int(current.get("version", 0))
            query = urllib.parse.urlencode({"version": version, "timeout": args.wait_job_timeout})
            result = http_json(f"{server}/wait_job?{query}", token=args.token, timeout=args.wait_job_timeout + 10)
            if result.get("changed") and result.get("job"):
                with lock:
                    old = state.get("job") or {}
                    state["job"] = result["job"]
                stop_event.set()
                print(
                    "[worker] job update "
                    f"v{old.get('version')}->{result['job'].get('version')} "
                    f"epoch={result['job'].get('epoch')}",
                    flush=True,
                )
        except Exception as exc:
            print(f"[worker] wait_job error: {type(exc).__name__}: {exc}", flush=True)
            time.sleep(args.idle_delay)


def main():
    parser = argparse.ArgumentParser(description="HASH256 pool worker")
    parser.add_argument("--server", default="http://127.0.0.1:8787")
    parser.add_argument("--device", type=int, required=True)
    parser.add_argument("--worker", default=None)
    parser.add_argument("--token", default=os.environ.get("HASH256_POOL_TOKEN", ""))
    parser.add_argument("--socks-proxy", default=os.environ.get("HASH256_POOL_SOCKS_PROXY", ""))
    parser.add_argument("--blocks", type=int, default=32768)
    parser.add_argument("--threads", type=int, default=128)
    parser.add_argument("--loops", type=int, default=16)
    parser.add_argument("--report-interval", type=float, default=5.0)
    parser.add_argument("--idle-delay", type=float, default=1.0)
    parser.add_argument("--wait-job-timeout", type=float, default=float(os.environ.get("HASH256_WAIT_JOB_TIMEOUT", "20")))
    args = parser.parse_args()
    configure_socks_proxy(args.socks_proxy)

    worker = args.worker or f"{socket.gethostname()}-gpu{args.device}"
    stop_event = threading.Event()
    miner_args = SimpleNamespace(
        device=args.device,
        blocks=args.blocks,
        threads=args.threads,
        loops=args.loops,
        report_interval=args.report_interval,
        stop_event=stop_event,
    )
    state = {"job": None}
    lock = threading.Lock()

    while True:
        try:
            if state["job"] is None:
                job = http_json(args.server.rstrip("/") + "/job", token=args.token)
                with lock:
                    state["job"] = job
                threading.Thread(
                    target=wait_for_job_changes,
                    args=(args, state, lock, stop_event),
                    daemon=True,
                ).start()
            with lock:
                stop_event.clear()
                job = dict(state["job"])
            print(
                f"[worker] {worker} job v={job.get('version')} epoch={job['epoch']} "
                f"difficulty={job['difficulty']}",
                flush=True,
            )
            nonce, digest = mine_cuda(
                parse_hex32(job["challenge"]),
                parse_hex32(job["difficulty"]),
                miner_args,
            )
            if nonce is None:
                continue
            report = {
                "worker": worker,
                "device": args.device,
                "job_id": job["job_id"],
                "nonce": "0x" + nonce.hex(),
                "digest": "0x" + digest.hex(),
            }
            result = http_json(args.server.rstrip("/") + "/found", report, token=args.token, timeout=180)
            print(f"[worker] report result: {result}")
            if result.get("status") == "stale" and result.get("job"):
                with lock:
                    old = state.get("job") or {}
                    state["job"] = result["job"]
                stop_event.set()
                print(
                    "[worker] stale report; switched to server job "
                    f"v{old.get('version')}->{result['job'].get('version')} "
                    f"epoch={result['job'].get('epoch')}",
                    flush=True,
                )
            time.sleep(args.idle_delay)
        except KeyboardInterrupt:
            raise
        except Exception as exc:
            print(f"[worker] error: {type(exc).__name__}: {exc}")
            time.sleep(args.idle_delay)


if __name__ == "__main__":
    main()
