# HASH256 Worker Node

Worker-only deployment files for rented GPU nodes.

Do not commit `.env`. Put only pool connection settings on the VPS. The private key stays on the pool server.

## VPS setup

```bash
cd /root
git clone https://github.com/YOUR_USER/YOUR_REPO.git mint
cd /root/mint

cat > .env <<'EOF'
HASH256_POOL_SERVER=http://YOUR_POOL_TAILSCALE_IP:8787
HASH256_POOL_TOKEN=replace_with_pool_token
HASH256_POOL_SOCKS_PROXY=localhost:1055
TAILSCALE_AUTHKEY=replace_with_ephemeral_tailscale_auth_key
EOF

chmod +x install_worker_node.sh run_node_worker_10gpu.sh
./install_worker_node.sh
nohup bash run_node_worker_10gpu.sh > logs/node-worker.log 2>&1 &
```

`run_node_worker_10gpu.sh` auto-detects all GPUs with `nvidia-smi -L`. To run only selected GPUs, add this to `.env`:

```bash
HASH256_POOL_DEVICES=0,1,2,3
```

## Monitor

```bash
tail -f logs/node-worker.log
```
