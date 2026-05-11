#!/usr/bin/env python3
import argparse
import json
import os
import socket
import time
import urllib.request
from types import SimpleNamespace

from hash256_cuda_miner_onewallet import mine_cuda, parse_hex32


def http_json(url, data=None, token=""):
    headers = {}
    if token:
        headers["Authorization"] = f"Bearer {token}"
        headers["X-Pool-Token"] = token
    if data is None:
        req = urllib.request.Request(url, headers=headers)
        with urllib.request.urlopen(req, timeout=30) as response:
            return json.loads(response.read())
    body = json.dumps(data).encode()
    headers["Content-Type"] = "application/json"
    req = urllib.request.Request(url, data=body, headers=headers)
    with urllib.request.urlopen(req, timeout=120) as response:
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
    args = parser.parse_args()
    configure_socks_proxy(args.socks_proxy)

    worker = args.worker or f"{socket.gethostname()}-gpu{args.device}"
    miner_args = SimpleNamespace(
        device=args.device,
        blocks=args.blocks,
        threads=args.threads,
        loops=args.loops,
        report_interval=args.report_interval,
    )

    while True:
        try:
            job = http_json(args.server.rstrip("/") + "/job", token=args.token)
            print(f"[worker] {worker} job epoch={job['epoch']} difficulty={job['difficulty']}")
            nonce, digest = mine_cuda(
                parse_hex32(job["challenge"]),
                parse_hex32(job["difficulty"]),
                miner_args,
            )
            report = {
                "worker": worker,
                "device": args.device,
                "job_id": job["job_id"],
                "nonce": "0x" + nonce.hex(),
                "digest": "0x" + digest.hex(),
            }
            result = http_json(args.server.rstrip("/") + "/found", report, token=args.token)
            print(f"[worker] report result: {result}")
            time.sleep(args.idle_delay)
        except KeyboardInterrupt:
            raise
        except Exception as exc:
            print(f"[worker] error: {type(exc).__name__}: {exc}")
            time.sleep(args.idle_delay)


if __name__ == "__main__":
    main()
