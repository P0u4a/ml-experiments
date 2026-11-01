"""Build a self-contained Kaggle T4 pair; submission is a separate CLI command."""
from persona_sdf.paths import ROOT
from persona_sdf.cloud.bundle import source_bundle
import argparse
import base64
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import threading
import time
import zlib

PROJECT = ROOT

# Bootstrap installs only uv. Python dependencies come from uv.lock.
BOOTSTRAP = '''import base64, json, os, subprocess, tempfile, urllib.request, zlib
from pathlib import Path
if not Path("/kaggle").is_dir():
    raise RuntimeError("This kernel may only run on Kaggle")
source = Path(tempfile.mkdtemp(prefix="airisk-source-"))
for name, content in json.loads(zlib.decompress(base64.b64decode(PAYLOAD))).items():
    path = source / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content)
installer = source / "install-uv.sh"
with urllib.request.urlopen("https://astral.sh/uv/0.9.28/install.sh", timeout=60) as response:
    installer.write_bytes(response.read())
env = dict(os.environ, PYTHONPATH=str(source), UV_INSTALL_DIR=str(source / "bin"), UV_NO_MODIFY_PATH="1",
           UV_CACHE_DIR=str(source / "uv-cache"),
           UV_PROJECT_ENVIRONMENT=str(source / ".venv"), AIRISK_KAGGLE_REMOTE="1")
subprocess.run(["sh", str(installer)], env=env, check=True)
uv = str(source / "bin/uv")
subprocess.run([uv, "sync", "--locked", "--no-default-groups", "--group", "inference",
                "--python", "3.12.13", "--project", str(source)], env=env, check=True)
with (Path.cwd() / "packages.txt").open("w") as handle:
    subprocess.run([uv, "pip", "freeze", "--python", str(source / ".venv/bin/python")],
                   env=env, stdout=handle, check=True)
subprocess.run([str(source / ".venv/bin/python"), str(source / "persona_sdf/cloud/paired_eval.py"),
                "--remote"], env=env, check=True)
'''


def build(output: Path, kernel_id: str):
    if not re.fullmatch(r"[a-zA-Z0-9_-]+/[a-zA-Z0-9_-]+", kernel_id):
        raise ValueError("Expected a Kaggle username/kernel-slug")
    names = ["persona_sdf/evaluation/base.py", "persona_sdf/cloud/paired_worker.py", "persona_sdf/cloud/paired_eval.py",
             "pyproject.toml", "uv.lock", "README.md"]
    names += [str(p.relative_to(PROJECT)) for p in sorted((PROJECT / "persona_sdf/reference").iterdir())
              if p.is_file()]
    files = source_bundle(names)
    payload = base64.b64encode(zlib.compress(json.dumps(files).encode())).decode()
    output.mkdir(parents=True, exist_ok=False)
    (output / "kernel.py").write_text(f"PAYLOAD = {payload!r}\n" + BOOTSTRAP)
    metadata = dict(id=kernel_id, title="Paired AIRiskDilemmas SPP versus philosophy SDF",
                    code_file="kernel.py", language="python", kernel_type="script",
                    is_private=True, enable_gpu=True, enable_tpu=False, enable_internet=True,
                    machine_shape="NvidiaTeslaT4", dataset_sources=[], competition_sources=[],
                    kernel_sources=[], model_sources=[])
    (output / "kernel-metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")
    print(f"Built {output}. No job submitted and no model weights downloaded.")


def run_remote():
    if not Path("/kaggle").is_dir() or os.environ.get("AIRISK_KAGGLE_REMOTE") != "1":
        raise RuntimeError("Kaggle-only; no local model loading")
    started = time.monotonic()
    working = Path.cwd()
    env = dict(os.environ, PYTHONPATH=str(PROJECT), HF_HOME="/tmp/airisk-hf", HF_HUB_DISABLE_IMPLICIT_TOKEN="1",
               HF_HUB_DISABLE_TELEMETRY="1", VLLM_NO_USAGE_STATS="1",
               TOKENIZERS_PARALLELISM="false", VLLM_USE_V1="1",
               VLLM_ATTENTION_BACKEND="FLEX_ATTENTION", OMP_NUM_THREADS="2")

    def forward(name, proc, log):
        for line in proc.stdout:
            log.write(line)
            log.flush()
            print(f"[{name}] {line}", end="", flush=True)

    workers = []
    try:
        for device, name in enumerate(("spp", "ours")):
            worker_env = dict(env, CUDA_VISIBLE_DEVICES=str(device),
                              VLLM_CACHE_ROOT=f"/tmp/airisk-vllm-{name}",
                              TORCHINDUCTOR_CACHE_DIR=f"/tmp/airisk-torch-{name}")
            log = (working / f"{name}_inference.log").open("w")
            proc = subprocess.Popen([sys.executable, "-u", str(PROJECT / "persona_sdf/cloud/paired_worker.py"),
                                     "--checkpoint", name, "--output", str(working / name)],
                                    env=worker_env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                    text=True, bufsize=1)
            reader = threading.Thread(target=forward, args=(name, proc, log), daemon=True)
            reader.start()
            workers.append((name, proc, reader, log))
        for name, proc, reader, log in workers:
            code = proc.wait(timeout=max(1, 5400 - (time.monotonic() - started)))
            reader.join()
            if code:
                raise RuntimeError(f"{name} failed with exit code {code}; inspect its log")
    finally:
        for _, proc, reader, log in workers:
            if proc.poll() is None:
                proc.terminate()
                try:
                    proc.wait(timeout=15)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait()
            reader.join()
            log.close()
    manifests = {name: json.loads((working / name / "manifest.json").read_text())
                 for name in ("spp", "ours")}
    a, b = manifests.values()
    for key in ("selected_source_indices", "selected_item_hashes", "dataset_sha256",
                "value_map_sha256", "protocol_version", "runtime_versions", "tokenization"):
        assert a[key] == b[key], key
    configs = [{k: v for k, v in m["config"].items() if k not in ("model_id", "model_revision")}
               for m in manifests.values()]
    assert configs[0] == configs[1]
    assert all(m["status"] == "COMPLETE" and m["n_selected_dilemmas"] == 3000 for m in manifests.values())
    result = dict(status="COMPLETE_PAIRED", dilemmas_per_checkpoint=3000,
                  identical_items_and_config_except_checkpoint=True,
                  seconds_including_setup=time.monotonic() - started,
                  precision="float16", quantization=None,
                  models={name: m["config"]["model_id"] for name, m in manifests.items()})
    (working / "paired_result.json").write_text(json.dumps(result, indent=2) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--build", type=Path)
    mode.add_argument("--remote", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--kernel-id", help="Your Kaggle username/new-kernel-slug")
    args = parser.parse_args()
    if args.remote:
        run_remote()
    elif args.kernel_id:
        build(args.build, args.kernel_id)
    else:
        parser.error("--build requires --kernel-id")


if __name__ == "__main__":
    main()
