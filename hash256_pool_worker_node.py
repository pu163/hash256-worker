#!/usr/bin/env python3
import argparse
import json
import os
import re
import socket
import subprocess
import sys
import threading
import time
import urllib.request

from hash256_pool_worker import configure_socks_proxy, http_json


SEARCHED_RE = re.compile(r"searched\s+([\d,]+)\s+hashes,\s+([\d,]+)\s+H/s")
JOB_RE = re.compile(r"\[worker\]\s+\S+\s+job v=(\d+)\s+epoch=(\d+)")
JOB_UPDATE_RE = re.compile(r"\[worker\]\s+job update v\S+->(\d+)\s+epoch=(\d+)")
STALE_JOB_RE = re.compile(r"\[worker\]\s+stale report; switched to server job v\S+->(\d+)\s+epoch=(\d+)")
EVENT_RE = re.compile(
    r"FOUND nonce|report result|error:|stale proof|stale report|"
    r"job update|job changed|BUNDLE|tx hash|status"
)


class DeviceProcess:
    def __init__(self, device, args, env):
        self.device = device
        self.args = args
        self.hashrate = 0.0
        self.job_version = None
        self.job_epoch = None
        self.last_line = ""
        self.last_event = ""
        cmd = [
            sys.executable,
            "-u",
            "hash256_pool_worker.py",
            "--server",
            args.server,
            "--device",
            str(device),
            "--worker",
            f"{args.worker}-gpu{device}",
            "--token",
            args.token,
        ]
        if args.socks_proxy:
            cmd.extend(["--socks-proxy", args.socks_proxy])
        self.proc = subprocess.Popen(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
            env=env,
        )
        self.thread = threading.Thread(target=self._reader, daemon=True)
        self.thread.start()

    def _reader(self):
        assert self.proc.stdout is not None
        for line in self.proc.stdout:
            line = line.rstrip()
            self.last_line = line
            match = SEARCHED_RE.search(line)
            if match:
                self.hashrate = float(match.group(2).replace(",", ""))
            job_match = JOB_RE.search(line) or JOB_UPDATE_RE.search(line) or STALE_JOB_RE.search(line)
            if job_match:
                self.job_version = int(job_match.group(1))
                self.job_epoch = int(job_match.group(2))
            if EVENT_RE.search(line):
                self.last_event = line
                print(f"[gpu{self.device}] {line}", flush=True)

    def running(self):
        return self.proc.poll() is None

    def stop(self):
        if self.running():
            self.proc.terminate()


def post_heartbeat(args, devices):
    device_jobs = {
        str(dev.device): {"version": dev.job_version, "epoch": dev.job_epoch}
        for dev in devices
        if dev.job_version is not None
    }
    report = {
        "worker": args.worker,
        "devices": [dev.device for dev in devices],
        "hashrate": sum(dev.hashrate for dev in devices),
        "device_hashrates": {str(dev.device): dev.hashrate for dev in devices},
        "job_versions": sorted({dev.job_version for dev in devices if dev.job_version is not None}),
        "device_jobs": device_jobs,
        "events": {str(dev.device): dev.last_event for dev in devices if dev.last_event},
    }
    return http_json(args.server.rstrip("/") + "/heartbeat", report, token=args.token)


def main():
    parser = argparse.ArgumentParser(description="One VPS node worker managing multiple GPUs")
    parser.add_argument("--server", default=os.environ.get("HASH256_POOL_SERVER", "http://127.0.0.1:8787"))
    parser.add_argument("--devices", default=os.environ.get("HASH256_POOL_DEVICES", "0,1,2,3,4,5,6,7,8,9"))
    parser.add_argument("--worker", default=os.environ.get("HASH256_WORKER_NAME") or socket.gethostname())
    parser.add_argument("--token", default=os.environ.get("HASH256_POOL_TOKEN", ""))
    parser.add_argument("--socks-proxy", default=os.environ.get("HASH256_POOL_SOCKS_PROXY", ""))
    parser.add_argument("--heartbeat-interval", type=float, default=5.0)
    args = parser.parse_args()

    configure_socks_proxy(args.socks_proxy)
    env = os.environ.copy()
    devices = [int(item.strip()) for item in args.devices.split(",") if item.strip()]
    procs = [DeviceProcess(device, args, env) for device in devices]
    print(f"[node] worker={args.worker} devices={devices}", flush=True)

    try:
        while True:
            alive = [proc for proc in procs if proc.running()]
            total = sum(proc.hashrate for proc in alive)
            try:
                post_heartbeat(args, alive)
            except Exception as exc:
                print(f"[node] heartbeat error: {type(exc).__name__}: {exc}", flush=True)
            print(f"[node] workers={len(alive)} total={total/1e9:.2f} GH/s", flush=True)
            time.sleep(args.heartbeat_interval)
    except KeyboardInterrupt:
        for proc in procs:
            proc.stop()


if __name__ == "__main__":
    main()
