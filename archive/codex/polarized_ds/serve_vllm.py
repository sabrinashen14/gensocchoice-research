#!/usr/bin/env python3
"""Start the cached local model, keeping runtime artifacts in this directory."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
from datetime import datetime, timezone
from urllib.error import URLError
from urllib.request import urlopen


ROOT = Path(__file__).resolve().parent
DEFAULT_MODEL = Path(
    "/home/william/.cache/huggingface/hub/models--openai--gpt-oss-20b/"
    "snapshots/6cee5e81ee83917806bbde320786a8fb61efebee"
)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-path", type=Path, default=DEFAULT_MODEL)
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--max-model-len", type=int, default=65536)
    parser.add_argument("--max-num-seqs", type=int, default=32)
    args = parser.parse_args()
    try:
        with urlopen(f"http://127.0.0.1:{args.port}/v1/models", timeout=2) as response:
            existing = json.load(response)
        names = [model["id"] for model in existing.get("data", [])]
        if "openai/gpt-oss-20b" in names:
            print(f"gpt-oss-20b is already available on localhost:{args.port}")
            return 0
        parser.error(f"Port {args.port} already serves other models: {names}")
    except (URLError, TimeoutError):
        pass
    if not (args.model_path / "config.json").is_file():
        parser.error(f"Cached model not found: {args.model_path}")
    runtime = ROOT / "runtime"
    runtime.mkdir(exist_ok=True)
    env = os.environ.copy()
    env["PATH"] = os.pathsep.join([
        str(Path(sys.executable).parent), "/usr/local/cuda/bin", env.get("PATH", "")
    ])
    env.update(
        HF_HUB_OFFLINE="1",
        HF_HUB_DISABLE_TELEMETRY="1",
        VLLM_NO_USAGE_STATS="1",
        VLLM_USE_FLASHINFER_SAMPLER="0",
        DO_NOT_TRACK="1",
        TOKENIZERS_PARALLELISM="false",
        XDG_CACHE_HOME=str(runtime / "cache"),
        VLLM_CACHE_ROOT=str(runtime / "cache/vllm"),
        TORCHINDUCTOR_CACHE_DIR=str(runtime / "cache/torchinductor"),
        TRITON_CACHE_DIR=str(runtime / "cache/triton"),
        CUDA_CACHE_PATH=str(runtime / "cache/cuda"),
        PYTHONPYCACHEPREFIX=str(runtime / "cache/pycache"),
    )
    command = [
        sys.executable, "-m", "vllm.entrypoints.openai.api_server",
        "--model", str(args.model_path),
        "--served-model-name", "openai/gpt-oss-20b",
        "--host", "127.0.0.1", "--port", str(args.port),
        "--max-model-len", str(args.max_model_len),
        "--max-num-seqs", str(args.max_num_seqs),
        "--max-num-batched-tokens", "8192",
        "--gpu-memory-utilization", "0.90",
        "--enable-prefix-caching",
        "--no-enable-log-requests",
    ]
    metadata = {
        "started_at": datetime.now(timezone.utc).isoformat(),
        "command": command,
        "model_path": str(args.model_path),
        "base_url": f"http://127.0.0.1:{args.port}/v1",
    }
    with (runtime / "vllm.log").open("a", encoding="utf-8", buffering=1) as log:
        process = subprocess.Popen(command, env=env, stdout=log, stderr=log)
        metadata["pid"] = process.pid
        (runtime / "server.json").write_text(json.dumps(metadata, indent=2) + "\n")
        print(f"vLLM pid={process.pid}; log={runtime / 'vllm.log'}", flush=True)
        try:
            return process.wait()
        except KeyboardInterrupt:
            process.terminate()
            return process.wait()


if __name__ == "__main__":
    raise SystemExit(main())
