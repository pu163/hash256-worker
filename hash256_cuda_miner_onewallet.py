#!/usr/bin/env python3
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
import fcntl
import json
import os
import secrets
import sys
import sysconfig
import time

import cupy as cp
from eth_account import Account
from eth_account.messages import encode_defunct
import requests
from web3 import Web3
from web3.exceptions import TimeExhausted


CONTRACT_ADDRESS = Web3.to_checksum_address("0xAC7b5d06fa1e77D08aea40d46cB7C5923A87A0cc")

ERROR_SELECTORS = {
    "0x4992976a": "BlockCapReached",
    "0x02a387d3": "InsufficientWork",
    "0xc9838a65": "ProofAlreadyUsed",
    "0xb766786b": "GenesisNotComplete",
    "0xed227a69": "SupplyExhausted",
}

ABI = [
    {
        "type": "function",
        "stateMutability": "view",
        "name": "genesisState",
        "inputs": [],
        "outputs": [
            {"name": "minted", "type": "uint256"},
            {"name": "remaining", "type": "uint256"},
            {"name": "ethRaised", "type": "uint256"},
            {"name": "complete", "type": "bool"},
        ],
    },
    {
        "type": "function",
        "stateMutability": "view",
        "name": "getChallenge",
        "inputs": [{"name": "miner", "type": "address"}],
        "outputs": [{"type": "bytes32"}],
    },
    {
        "type": "function",
        "stateMutability": "view",
        "name": "miningState",
        "inputs": [],
        "outputs": [
            {"name": "era", "type": "uint256"},
            {"name": "reward", "type": "uint256"},
            {"name": "difficulty", "type": "uint256"},
            {"name": "minted", "type": "uint256"},
            {"name": "remaining", "type": "uint256"},
            {"name": "epoch", "type": "uint256"},
            {"name": "epochBlocksLeft", "type": "uint256"},
        ],
    },
    {
        "type": "function",
        "stateMutability": "nonpayable",
        "name": "mine",
        "inputs": [{"name": "nonce", "type": "uint256"}],
        "outputs": [],
    },
]


def load_dotenv(path=".env"):
    if not os.path.exists(path):
        return
    with open(path, "r", encoding="utf-8") as fh:
        for raw_line in fh:
            line = raw_line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, value = line.split("=", 1)
            key = key.strip()
            value = value.strip().strip('"').strip("'")
            os.environ.setdefault(key, value)


def configure_cuda_path():
    if os.environ.get("CUDA_PATH"):
        return
    site_packages = sysconfig.get_paths().get("purelib")
    if not site_packages:
        return
    nvrtc_root = os.path.join(site_packages, "nvidia", "cuda_nvrtc")
    if os.path.exists(os.path.join(nvrtc_root, "include", "nvrtc.h")):
        os.environ["CUDA_PATH"] = nvrtc_root


CUDA_SOURCE = r"""
extern "C" {

__device__ __constant__ unsigned long long RC[24] = {
  0x0000000000000001ULL, 0x0000000000008082ULL, 0x800000000000808aULL, 0x8000000080008000ULL,
  0x000000000000808bULL, 0x0000000080000001ULL, 0x8000000080008081ULL, 0x8000000000008009ULL,
  0x000000000000008aULL, 0x0000000000000088ULL, 0x0000000080008009ULL, 0x000000008000000aULL,
  0x000000008000808bULL, 0x800000000000008bULL, 0x8000000000008089ULL, 0x8000000000008003ULL,
  0x8000000000008002ULL, 0x8000000000000080ULL, 0x000000000000800aULL, 0x800000008000000aULL,
  0x8000000080008081ULL, 0x8000000000008080ULL, 0x0000000080000001ULL, 0x8000000080008008ULL
};

__device__ __forceinline__ unsigned long long rol64(unsigned long long x, int n) {
  return (x << n) | (x >> (64 - n));
}

__device__ __forceinline__ unsigned long long load64_le(const unsigned char *p) {
  return ((unsigned long long)p[0]) | ((unsigned long long)p[1] << 8) |
         ((unsigned long long)p[2] << 16) | ((unsigned long long)p[3] << 24) |
         ((unsigned long long)p[4] << 32) | ((unsigned long long)p[5] << 40) |
         ((unsigned long long)p[6] << 48) | ((unsigned long long)p[7] << 56);
}

__device__ __forceinline__ void store64_le(unsigned long long x, unsigned char *p) {
  p[0] = (unsigned char)x;
  p[1] = (unsigned char)(x >> 8);
  p[2] = (unsigned char)(x >> 16);
  p[3] = (unsigned char)(x >> 24);
  p[4] = (unsigned char)(x >> 32);
  p[5] = (unsigned char)(x >> 40);
  p[6] = (unsigned char)(x >> 48);
  p[7] = (unsigned char)(x >> 56);
}

__device__ void keccakf(unsigned long long s[25]) {
  #pragma unroll 24
  for (int round = 0; round < 24; round++) {
    unsigned long long c0 = s[0] ^ s[5] ^ s[10] ^ s[15] ^ s[20];
    unsigned long long c1 = s[1] ^ s[6] ^ s[11] ^ s[16] ^ s[21];
    unsigned long long c2 = s[2] ^ s[7] ^ s[12] ^ s[17] ^ s[22];
    unsigned long long c3 = s[3] ^ s[8] ^ s[13] ^ s[18] ^ s[23];
    unsigned long long c4 = s[4] ^ s[9] ^ s[14] ^ s[19] ^ s[24];
    unsigned long long d0 = c4 ^ rol64(c1, 1);
    unsigned long long d1 = c0 ^ rol64(c2, 1);
    unsigned long long d2 = c1 ^ rol64(c3, 1);
    unsigned long long d3 = c2 ^ rol64(c4, 1);
    unsigned long long d4 = c3 ^ rol64(c0, 1);
    s[0] ^= d0; s[5] ^= d0; s[10] ^= d0; s[15] ^= d0; s[20] ^= d0;
    s[1] ^= d1; s[6] ^= d1; s[11] ^= d1; s[16] ^= d1; s[21] ^= d1;
    s[2] ^= d2; s[7] ^= d2; s[12] ^= d2; s[17] ^= d2; s[22] ^= d2;
    s[3] ^= d3; s[8] ^= d3; s[13] ^= d3; s[18] ^= d3; s[23] ^= d3;
    s[4] ^= d4; s[9] ^= d4; s[14] ^= d4; s[19] ^= d4; s[24] ^= d4;

    unsigned long long b0 = s[0];
    unsigned long long b1 = rol64(s[6], 44);
    unsigned long long b2 = rol64(s[12], 43);
    unsigned long long b3 = rol64(s[18], 21);
    unsigned long long b4 = rol64(s[24], 14);
    unsigned long long b5 = rol64(s[3], 28);
    unsigned long long b6 = rol64(s[9], 20);
    unsigned long long b7 = rol64(s[10], 3);
    unsigned long long b8 = rol64(s[16], 45);
    unsigned long long b9 = rol64(s[22], 61);
    unsigned long long b10 = rol64(s[1], 1);
    unsigned long long b11 = rol64(s[7], 6);
    unsigned long long b12 = rol64(s[13], 25);
    unsigned long long b13 = rol64(s[19], 8);
    unsigned long long b14 = rol64(s[20], 18);
    unsigned long long b15 = rol64(s[4], 27);
    unsigned long long b16 = rol64(s[5], 36);
    unsigned long long b17 = rol64(s[11], 10);
    unsigned long long b18 = rol64(s[17], 15);
    unsigned long long b19 = rol64(s[23], 56);
    unsigned long long b20 = rol64(s[2], 62);
    unsigned long long b21 = rol64(s[8], 55);
    unsigned long long b22 = rol64(s[14], 39);
    unsigned long long b23 = rol64(s[15], 41);
    unsigned long long b24 = rol64(s[21], 2);

    s[0] = b0 ^ ((~b1) & b2); s[1] = b1 ^ ((~b2) & b3); s[2] = b2 ^ ((~b3) & b4); s[3] = b3 ^ ((~b4) & b0); s[4] = b4 ^ ((~b0) & b1);
    s[5] = b5 ^ ((~b6) & b7); s[6] = b6 ^ ((~b7) & b8); s[7] = b7 ^ ((~b8) & b9); s[8] = b8 ^ ((~b9) & b5); s[9] = b9 ^ ((~b5) & b6);
    s[10] = b10 ^ ((~b11) & b12); s[11] = b11 ^ ((~b12) & b13); s[12] = b12 ^ ((~b13) & b14); s[13] = b13 ^ ((~b14) & b10); s[14] = b14 ^ ((~b10) & b11);
    s[15] = b15 ^ ((~b16) & b17); s[16] = b16 ^ ((~b17) & b18); s[17] = b17 ^ ((~b18) & b19); s[18] = b18 ^ ((~b19) & b15); s[19] = b19 ^ ((~b15) & b16);
    s[20] = b20 ^ ((~b21) & b22); s[21] = b21 ^ ((~b22) & b23); s[22] = b22 ^ ((~b23) & b24); s[23] = b23 ^ ((~b24) & b20); s[24] = b24 ^ ((~b20) & b21);
    s[0] ^= RC[round];
  }
}

__device__ __forceinline__ bool digest_lt_target(const unsigned char digest[32], const unsigned char *target) {
  #pragma unroll
  for (int i = 0; i < 32; i++) {
    if (digest[i] < target[i]) return true;
    if (digest[i] > target[i]) return false;
  }
  return false;
}

__global__ void mine_kernel(
  const unsigned char *challenge,
  const unsigned char *target,
  const unsigned char *prefix24,
  unsigned long long base_counter,
  unsigned int loops_per_thread,
  unsigned int *found,
  unsigned char *out_nonce,
  unsigned char *out_digest
) {
  unsigned long long tid = blockIdx.x * (unsigned long long)blockDim.x + threadIdx.x;
  unsigned long long counter = base_counter + tid * (unsigned long long)loops_per_thread;

  for (unsigned int iter = 0; iter < loops_per_thread; iter++, counter++) {
    if (*found) return;

    unsigned char nonce[32];
    #pragma unroll
    for (int i = 0; i < 24; i++) nonce[i] = prefix24[i];
    #pragma unroll
    for (int i = 0; i < 8; i++) nonce[31 - i] = (unsigned char)(counter >> (8 * i));

    unsigned long long s[25];
    #pragma unroll
    for (int i = 0; i < 25; i++) s[i] = 0ULL;
    s[0] = load64_le(challenge + 0);
    s[1] = load64_le(challenge + 8);
    s[2] = load64_le(challenge + 16);
    s[3] = load64_le(challenge + 24);
    s[4] = load64_le(nonce + 0);
    s[5] = load64_le(nonce + 8);
    s[6] = load64_le(nonce + 16);
    s[7] = load64_le(nonce + 24);
    s[8] ^= 0x01ULL;
    s[16] ^= 0x8000000000000000ULL;

    keccakf(s);

    unsigned char digest[32];
    store64_le(s[0], digest + 0);
    store64_le(s[1], digest + 8);
    store64_le(s[2], digest + 16);
    store64_le(s[3], digest + 24);

    if (digest_lt_target(digest, target)) {
      if (atomicCAS(found, 0U, 1U) == 0U) {
        #pragma unroll
        for (int i = 0; i < 32; i++) {
          out_nonce[i] = nonce[i];
          out_digest[i] = digest[i];
        }
      }
      return;
    }
  }
}

}
"""


def parse_hex32(value):
    if isinstance(value, bytes):
        raw = value
    else:
        text = value.hex() if hasattr(value, "hex") and not isinstance(value, str) else str(value)
        if text.startswith("0x"):
            text = text[2:]
        raw = bytes.fromhex(text)
    if len(raw) != 32:
        raise ValueError(f"expected 32 bytes, got {len(raw)}")
    return raw


def connect(args):
    rpc_url = args.rpc_url or os.environ.get("HASH256_RPC_URL") or os.environ.get("WEB3_PROVIDER_URI")
    if not rpc_url:
        raise SystemExit("set HASH256_RPC_URL or pass --rpc-url")
    w3 = Web3(Web3.HTTPProvider(rpc_url, request_kwargs={"timeout": 30}))
    if not w3.is_connected():
        raise SystemExit("RPC connection failed")
    contract = w3.eth.contract(address=CONTRACT_ADDRESS, abi=ABI)
    return w3, contract


def get_revert_selector(exc):
    text = str(exc)
    for selector in ERROR_SELECTORS:
        if selector in text:
            return selector
    return None


def wait_next_block(w3, delay):
    current = w3.eth.block_number
    print(f"block cap reached at block {current}; waiting for next block")
    while True:
        time.sleep(delay)
        latest = w3.eth.block_number
        if latest > current:
            print(f"new block    : {latest}")
            return latest


def preflight_mine(w3, contract, account, nonce_int):
    try:
        contract.functions.mine(nonce_int).call({"from": account})
        return None
    except Exception as exc:
        return get_revert_selector(exc)


def gwei_to_wei(value):
    return int(float(value) * 1_000_000_000)


def wei_to_gwei(value):
    return float(value) / 1_000_000_000


def suggested_priority_fee(w3):
    try:
        value = w3.eth.max_priority_fee
        if value:
            return int(value)
    except Exception:
        pass

    try:
        history = w3.eth.fee_history(5, "latest", [50, 75, 90])
        rewards = []
        for block_rewards in history.get("reward", []):
            for reward in block_rewards:
                value = int(reward, 16) if isinstance(reward, str) else int(reward)
                if value > 0:
                    rewards.append(value)
        if rewards:
            rewards.sort()
            return rewards[min(len(rewards) - 1, max(0, int(len(rewards) * 0.75)))]
    except Exception:
        pass

    return gwei_to_wei(3)


def build_fee_fields(w3, args, attempt=0):
    bump = 1.0 + args.fee_bump * attempt
    if args.gas_price_gwei is not None:
        return {"gasPrice": int(gwei_to_wei(args.gas_price_gwei) * bump)}
    latest = w3.eth.get_block("latest")
    base_fee = latest.get("baseFeePerGas")
    if base_fee is None:
        return {"gasPrice": int(w3.eth.gas_price * bump)}
    if getattr(args, "auto_gas", False):
        suggested = suggested_priority_fee(w3)
        floor = gwei_to_wei(getattr(args, "priority_gwei", 3.0))
        priority = int(max(suggested, floor) * bump)
        max_priority_gwei = getattr(args, "max_priority_gwei", None)
        if max_priority_gwei is not None:
            priority = min(priority, gwei_to_wei(max_priority_gwei))
    else:
        priority = int(gwei_to_wei(args.priority_gwei) * bump)
    if args.max_fee_gwei is not None:
        max_fee = gwei_to_wei(args.max_fee_gwei)
        if max_fee > base_fee:
            priority = min(priority, max_fee - int(base_fee))
    else:
        max_fee = int(base_fee * args.max_fee_multiplier) + priority
    if max_fee < priority:
        max_fee = priority
    if getattr(args, "auto_gas", False):
        print(
            "fee         : "
            f"base={wei_to_gwei(base_fee):.3f}g "
            f"priority={wei_to_gwei(priority):.3f}g "
            f"max={wei_to_gwei(max_fee):.3f}g"
        )
    return {"maxFeePerGas": max_fee, "maxPriorityFeePerGas": priority}


@dataclass
class BundleResult:
    endpoint: str
    ok: bool
    result: str


def split_endpoints(value):
    if not value:
        return []
    return [item.strip() for item in value.split(",") if item.strip()]


def json_body(payload):
    return json.dumps(payload, separators=(",", ":"), ensure_ascii=False)


def flashbots_headers(payload, auth_key):
    body_hash = Web3.to_hex(Web3.keccak(text=json_body(payload)))
    account = Account.from_key(auth_key)
    signature = Web3.to_hex(account.sign_message(encode_defunct(text=body_hash)).signature)
    return {"X-Flashbots-Signature": f"{account.address}:{signature}"}


def bundle_endpoint(endpoint):
    if endpoint.lower().rstrip("/") == "https://rpc.flashbots.net":
        return "https://relay.flashbots.net"
    return endpoint


def post_bundle(endpoint, payload, headers=None, timeout=5):
    request_headers = {"Content-Type": "application/json"}
    if headers:
        request_headers.update(headers)
    response = requests.post(endpoint, data=json_body(payload), headers=request_headers, timeout=timeout)
    data = response.json()
    if "error" in data:
        return False, data["error"]
    return True, data.get("result")


def send_bundle_range(args, raw_hex, first_block, last_block, auth_key):
    endpoints = split_endpoints(args.private_tx_endpoints) or split_endpoints(args.private_rpc_url)
    if not endpoints:
        raise RuntimeError("set PRIVATE_TX_ENDPOINTS or HASH256_PRIVATE_RPC_URL for --bundle-tx")
    requests_to_send = [
        (endpoint, target_block)
        for target_block in range(first_block, last_block + 1)
        for endpoint in endpoints
    ]

    def send_one(endpoint, target_block):
        request_endpoint = bundle_endpoint(endpoint)
        payload = {
            "jsonrpc": "2.0",
            "id": 1,
            "method": "eth_sendBundle",
            "params": [{"txs": [raw_hex], "blockNumber": hex(target_block)}],
        }
        headers = flashbots_headers(payload, auth_key) if "flashbots" in request_endpoint.lower() else None
        ok, result = post_bundle(request_endpoint, payload, headers=headers, timeout=args.private_timeout)
        suffix = f"block {target_block}: {result}"
        if request_endpoint != endpoint:
            suffix = f"block {target_block}: {request_endpoint} -> {result}"
        return BundleResult(endpoint, ok, suffix)

    workers = min(len(requests_to_send), 16)
    results = []
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = {
            pool.submit(send_one, endpoint, target_block): (endpoint, target_block)
            for endpoint, target_block in requests_to_send
        }
        for future in as_completed(futures):
            endpoint, _target_block = futures[future]
            try:
                results.append(future.result())
            except Exception as exc:
                results.append(BundleResult(endpoint, False, str(exc)))
    return results


def send_private_raw_transaction(w3, args, raw, max_block):
    endpoint = args.private_rpc_url or args.rpc_url or os.environ.get("HASH256_PRIVATE_RPC_URL")
    private_w3 = w3 if not endpoint else Web3(Web3.HTTPProvider(endpoint, request_kwargs={"timeout": 30}))
    raw_hex = raw.hex() if hasattr(raw, "hex") else Web3.to_hex(raw)
    params = [
        {
            "tx": raw_hex,
            "maxBlockNumber": hex(max_block),
            "preferences": {"fast": bool(args.private_fast)},
        }
    ]
    response = private_w3.provider.make_request("eth_sendPrivateTransaction", params)
    if response.get("error"):
        fallback = private_w3.provider.make_request("eth_sendPrivateTransaction", [raw_hex])
        if fallback.get("error"):
            raise RuntimeError(f"private tx rejected: {response['error']} / fallback: {fallback['error']}")
        response = fallback
    return Web3.to_hex(response["result"])


def mine_cuda(challenge, target, args):
    configure_cuda_path()
    cp.cuda.Device(args.device).use()
    device = cp.cuda.Device()
    props = cp.cuda.runtime.getDeviceProperties(device.id)
    name = props["name"].decode() if isinstance(props["name"], bytes) else props["name"]
    kernel = cp.RawKernel(CUDA_SOURCE, "mine_kernel", options=("--std=c++11",))

    d_challenge = cp.asarray(bytearray(challenge), dtype=cp.uint8)
    d_target = cp.asarray(bytearray(target), dtype=cp.uint8)
    d_found = cp.zeros(1, dtype=cp.uint32)
    d_nonce = cp.zeros(32, dtype=cp.uint8)
    d_digest = cp.zeros(32, dtype=cp.uint8)

    prefix = secrets.token_bytes(24)
    d_prefix = cp.asarray(bytearray(prefix), dtype=cp.uint8)

    threads = args.threads
    blocks = args.blocks
    loops = args.loops
    batch_hashes = blocks * threads * loops
    base = 0
    total = 0
    started = time.time()
    last = started

    print(f"device      : CUDA {device.id} / {name}")
    print(f"prefix24    : 0x{prefix.hex()}")
    print(f"challenge   : 0x{challenge.hex()}")
    print(f"difficulty  : 0x{target.hex()}")
    print(f"launch      : blocks={blocks} threads={threads} loops={loops}")

    while True:
        stop_event = getattr(args, "stop_event", None)
        if stop_event is not None and stop_event.is_set():
            elapsed = max(time.time() - started, 1e-9)
            print(f"job changed  : stopping current CUDA job after {total:,} hashes, {total / elapsed:,.0f} H/s")
            return None, None

        d_found.fill(0)
        try:
            kernel(
                (blocks,),
                (threads,),
                (
                    d_challenge,
                    d_target,
                    d_prefix,
                    cp.uint64(base),
                    cp.uint32(loops),
                    d_found,
                    d_nonce,
                    d_digest,
                ),
            )
            cp.cuda.Stream.null.synchronize()
        except Exception as exc:
            if "libnvrtc.so" in str(exc):
                raise RuntimeError(
                    "CUDA NVRTC is missing. Activate the venv and run: "
                    "pip install -U nvidia-cuda-nvrtc-cu12"
                ) from exc
            if "CUDA root directory" in str(exc) or "CUDA_PATH" in str(exc):
                raise RuntimeError(
                    "CuPy could not locate CUDA_PATH. Try: "
                    "export CUDA_PATH=$PWD/.venv/lib/python3.12/site-packages/nvidia/cuda_nvrtc"
                ) from exc
            raise
        total += batch_hashes
        base = (base + batch_hashes) & ((1 << 64) - 1)

        if int(d_found.get()[0]) != 0:
            nonce = bytes(d_nonce.get().tolist())
            digest = bytes(d_digest.get().tolist())
            elapsed = max(time.time() - started, 1e-9)
            print(f"FOUND nonce : 0x{nonce.hex()}")
            print(f"hash        : 0x{digest.hex()}")
            print(f"hashrate    : {total / elapsed:,.0f} H/s")
            return nonce, digest

        now = time.time()
        if now - last >= args.report_interval:
            elapsed = max(now - started, 1e-9)
            print(f"searched {total:,} hashes, {total / elapsed:,.0f} H/s")
            last = now


def submit_nonce(w3, contract, account, private_key, nonce_bytes, args):
    nonce_int = int.from_bytes(nonce_bytes, "big")
    lock_path = args.submit_lock or f"/tmp/hash256-submit-{account.lower()}.lock"
    os.makedirs(os.path.dirname(lock_path), exist_ok=True)
    print(f"submit lock : {lock_path}")
    with open(lock_path, "w", encoding="utf-8") as lock_file:
        fcntl.flock(lock_file, fcntl.LOCK_EX)
        for attempt in range(args.submit_retries + 1):
            try:
                if args.preflight:
                    selector = preflight_mine(w3, contract, account, nonce_int)
                    if selector == "0x4992976a":
                        wait_next_block(w3, args.submit_retry_delay)
                        continue
                    if selector == "0x02a387d3":
                        print("stale proof  : preflight InsufficientWork; restarting")
                        return False
                    if selector:
                        name = ERROR_SELECTORS.get(selector, "unknown")
                        raise RuntimeError(f"preflight reverted with {name} ({selector})")
                if args.estimate_gas:
                    gas = contract.functions.mine(nonce_int).estimate_gas({"from": account})
                    gas = max(200_000, min(400_000, gas * 3 // 2))
                else:
                    gas = args.gas
                tx = contract.functions.mine(nonce_int).build_transaction(
                    {
                        "from": account,
                        "nonce": w3.eth.get_transaction_count(account, "pending"),
                        "chainId": w3.eth.chain_id,
                        "gas": gas,
                        **build_fee_fields(w3, args, attempt),
                    }
                )
                signed = w3.eth.account.sign_transaction(tx, private_key)
                raw = getattr(signed, "rawTransaction", None) or signed.raw_transaction
                if args.bundle_tx:
                    raw_hex = raw.hex() if hasattr(raw, "hex") else Web3.to_hex(raw)
                    if not raw_hex.startswith("0x"):
                        raw_hex = "0x" + raw_hex
                    first_block = w3.eth.block_number + 1
                    last_block = first_block + args.bundle_blocks - 1
                    results = send_bundle_range(args, raw_hex, first_block, last_block, private_key)
                    print(f"[BUNDLE]     : submitted eth_sendBundle for blocks {first_block}-{last_block}")
                    for result in results:
                        status = "ok" if result.ok else "error"
                        print(f"  {status:<5} {result.endpoint} -> {result.result}")
                    tx_hash = signed.hash.hex()
                    print(f"tx hash     : {tx_hash}")
                elif args.private_tx:
                    max_block = w3.eth.block_number + args.private_max_blocks
                    tx_hash = send_private_raw_transaction(w3, args, raw, max_block)
                    print(f"submitted   : {tx_hash} private maxBlock={max_block}")
                else:
                    tx_hash = w3.eth.send_raw_transaction(raw).hex()
                    print(f"submitted   : {tx_hash}")
                print(f"nonce uint  : {nonce_int}")
                if args.wait:
                    receipt = w3.eth.wait_for_transaction_receipt(
                        tx_hash,
                        timeout=args.receipt_timeout,
                        poll_latency=args.receipt_poll,
                    )
                    print(f"status      : {receipt.status}")
                    if receipt.status != 1 and attempt < args.submit_retries:
                        wait_next_block(w3, args.submit_retry_delay)
                        continue
                    if receipt.status != 1:
                        raise RuntimeError(f"transaction failed after inclusion: {tx_hash}")
                return True
            except TimeExhausted:
                if attempt < args.submit_retries:
                    print(f"receipt wait timed out for {tx_hash}; rebroadcasting with fee bump")
                    continue
                print(f"receipt wait timed out after retries: {tx_hash}; restarting")
                return False
            except Exception as exc:
                selector = get_revert_selector(exc)
                name = ERROR_SELECTORS.get(selector, "unknown")
                if selector == "0x4992976a" and attempt < args.submit_retries:
                    wait_next_block(w3, args.submit_retry_delay)
                    continue
                if selector == "0x02a387d3":
                    print("stale proof  : submit InsufficientWork; restarting")
                    return False
                if selector:
                    raise RuntimeError(f"contract reverted with {name} ({selector})") from exc
                raise
        print("submit retries exhausted; restarting")
        return False

def main():
    load_dotenv()
    parser = argparse.ArgumentParser(description="HASH256 CUDA miner for NVIDIA GPUs")
    parser.add_argument("--rpc-url", default=None)
    parser.add_argument("--address", default=os.environ.get("HASH256_ADDRESS"))
    parser.add_argument("--private-key", default=os.environ.get("HASH256_PRIVATE_KEY"))
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--blocks", type=int, default=32768)
    parser.add_argument("--threads", type=int, default=128)
    parser.add_argument("--loops", type=int, default=16)
    parser.add_argument("--report-interval", type=float, default=5.0)
    parser.add_argument("--dry-run", action="store_true", help="find nonce but do not submit")
    parser.add_argument("--wait", action="store_true", help="wait for submitted transaction receipt")
    parser.add_argument("--submit-retries", type=int, default=20)
    parser.add_argument("--submit-retry-delay", type=float, default=2.0)
    parser.add_argument("--estimate-gas", action="store_true", help="estimate gas before sending; slower and can miss block caps")
    parser.add_argument("--gas", type=int, default=300_000)
    parser.add_argument("--gas-price-gwei", type=float, default=None, help="legacy gasPrice override; omit for EIP-1559")
    parser.add_argument("--priority-gwei", type=float, default=3.0)
    parser.add_argument("--max-fee-gwei", type=float, default=None)
    parser.add_argument("--max-fee-multiplier", type=float, default=2.0)
    parser.add_argument("--fee-bump", type=float, default=0.15, help="fee multiplier bump per submit retry")
    parser.add_argument("--receipt-timeout", type=float, default=90.0)
    parser.add_argument("--receipt-poll", type=float, default=2.0)
    parser.add_argument("--private-tx", action="store_true", help="submit via eth_sendPrivateTransaction")
    parser.add_argument("--private-rpc-url", default=os.environ.get("HASH256_PRIVATE_RPC_URL"))
    parser.add_argument("--private-max-blocks", type=int, default=5)
    parser.add_argument("--private-fast", action="store_true", default=True)
    parser.add_argument("--private-tx-endpoints", default=os.environ.get("PRIVATE_TX_ENDPOINTS", ""))
    parser.add_argument("--private-timeout", type=float, default=5.0)
    parser.add_argument("--bundle-tx", action="store_true", help="submit signed tx via eth_sendBundle to PRIVATE_TX_ENDPOINTS")
    parser.add_argument("--bundle-blocks", type=int, default=int(os.environ.get("PRIVATE_TX_MAX_BLOCKS", "3")))
    parser.add_argument("--preflight", action="store_true", help="eth_call mine() before sending; reduces failed gas but may miss fast blocks")
    parser.add_argument("--submit-lock", default=os.environ.get("HASH256_SUBMIT_LOCK"))
    parser.add_argument("--loop", action="store_true", help="keep mining after each successful submit")
    parser.add_argument("--loop-delay", type=float, default=1.0)
    args = parser.parse_args()

    if not args.address:
        raise SystemExit("set HASH256_ADDRESS or pass --address")
    account = Web3.to_checksum_address(args.address)
    w3, contract = connect(args)

    genesis = contract.functions.genesisState().call()
    if not genesis[3]:
        raise SystemExit("mining is not open yet: genesis is not complete")

    print(f"chain       : {w3.eth.chain_id}")
    print(f"contract    : {CONTRACT_ADDRESS}")
    print(f"miner       : {account}")

    round_no = 0
    while True:
        round_no += 1
        state = contract.functions.miningState().call()
        difficulty = int(state[2])
        epoch = int(state[5])
        challenge = parse_hex32(contract.functions.getChallenge(account).call())
        target = difficulty.to_bytes(32, "big")

        print(f"round       : {round_no}")
        print(f"epoch       : {epoch}")
        print(f"reward wei  : {int(state[1])}")

        nonce, _digest = mine_cuda(challenge, target, args)
        latest_state = contract.functions.miningState().call()
        latest_difficulty = int(latest_state[2])
        latest_epoch = int(latest_state[5])
        latest_challenge = parse_hex32(contract.functions.getChallenge(account).call())
        if latest_epoch != epoch or latest_difficulty != difficulty or latest_challenge != challenge:
            print(
                "stale proof  : mining target changed "
                f"(epoch {epoch}->{latest_epoch}); restarting"
            )
            if not args.loop:
                return
            time.sleep(args.loop_delay)
            continue
        if args.dry_run:
            print("dry-run     : not submitting")
            return
        if not args.private_key:
            print("private key not set; submit this nonce manually:")
            print(f"nonce uint  : {int.from_bytes(nonce, 'big')}")
            return
        submit_nonce(w3, contract, account, args.private_key, nonce, args)
        if not args.loop:
            return
        time.sleep(args.loop_delay)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        sys.exit(130)
