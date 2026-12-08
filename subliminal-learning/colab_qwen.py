"""Colab CLI cell that owns setup and the foreground training subprocess."""

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import json
import os
import shutil
import subprocess
import sys
import tarfile
import time

from google.colab import drive


SESSION_ROOT = Path("/content/qwen-run")
MY_DRIVE = Path("/content/drive/MyDrive")
STAGE_ID = os.environ.get("QWEN_STAGE_ID", os.environ["QWEN_RUN_ID"])
STAGE = MY_DRIVE / "subliminal-learning" / ("." + STAGE_ID + "-stage")


def load_model_files(metadata):
    revision = metadata["model_revision"]
    files = STAGE / "base"
    start = time.monotonic()
    if not (files / "config.json").is_file():
        from huggingface_hub import snapshot_download

        snapshot_download("Qwen/Qwen3.5-9B-Base", revision=revision, token=False,
                          cache_dir=SESSION_ROOT / "hf-cache", max_workers=4,
                          allow_patterns=["*.safetensors", "*.json", "*.jinja", "*.txt"])
        print(f"Downloaded pinned base weights in {time.monotonic() - start:.1f}s", flush=True)
        return
    cache = SESSION_ROOT / "hf-cache/models--Qwen--Qwen3.5-9B-Base"
    snapshot = cache / "snapshots" / revision
    snapshot.mkdir(parents=True)
    with ThreadPoolExecutor(max_workers=4) as executor:
        list(executor.map(lambda path: shutil.copyfile(path, snapshot / path.name),
                          [path for path in files.iterdir() if path.is_file()]))
    print(f"Copied staged base weights to VM disk in {time.monotonic() - start:.1f}s", flush=True)


def install():
    start = time.monotonic()
    requirements = (
        "unsloth==2026.12.3", "unsloth-zoo==2026.12.2", "transformers==5.17.0",
        "trl==1.15.0", "peft==0.21.2", "fla-core==0.6.1", "datasets==4.8.5",
        "torch==2.14.1", "torchvision==0.29.1",
    )
    subprocess.run(["uv", "pip", "install", "--system", "--find-links", str(STAGE / "wheels"),
                    *requirements], check=True, timeout=480)
    print(f"Dependency install took {time.monotonic() - start:.1f}s", flush=True)


def run():
    if not os.path.ismount("/content/drive") or not MY_DRIVE.is_dir():
        raise RuntimeError("Native Google Drive mount must be ready before training")
    output = MY_DRIVE / "subliminal-learning" / os.environ["QWEN_RUN_ID"]
    output.mkdir(parents=True, exist_ok=False)
    SESSION_ROOT.mkdir(exist_ok=False)
    results = SESSION_ROOT / "output"
    results.mkdir()
    deadline = float(os.environ["QWEN_DEADLINE"])
    completed = False
    try:
        with tarfile.open(STAGE / "qwen-training-inputs.tgz") as archive:
            archive.extractall(SESSION_ROOT, filter="data")
        trainer_path = os.environ.get("QWEN_TRAINER_PATH")
        if trainer_path:
            shutil.copyfile(trainer_path, SESSION_ROOT / "train_qwen.py")
        metadata = json.loads((SESSION_ROOT / "sft/sft.json").read_text())
        os.environ["HF_XET_HIGH_PERFORMANCE"] = "1"
        with ThreadPoolExecutor(max_workers=2) as executor:
            model_task = executor.submit(load_model_files, metadata)
            install()
            model_task.result()

        env = {**os.environ, "HF_HUB_CACHE": str(SESSION_ROOT / "hf-cache"),
               "HF_HUB_DISABLE_IMPLICIT_TOKEN": "1", "HF_XET_HIGH_PERFORMANCE": "1",
               "PYTHONUNBUFFERED": "1", "TOKENIZERS_PARALLELISM": "false"}
        command = [sys.executable, "-u", str(SESSION_ROOT / "train_qwen.py"),
                   "--data", str(SESSION_ROOT / "sft"), "--output", str(results), "--drive", str(output),
                   "--deadline", str(deadline), "--expected-examples", str(metadata["examples"])]
        if "QWEN_GPU_NAME" in os.environ:
            command.extend(["--gpu-name", os.environ["QWEN_GPU_NAME"]])
        with (results / "train.log").open("w") as log:
            with subprocess.Popen(command, cwd=SESSION_ROOT, env=env, stdout=subprocess.PIPE,
                                  stderr=subprocess.STDOUT, text=True, errors="replace") as child:
                for line in child.stdout:
                    print(line, end="", flush=True)
                    log.write(line)
                    log.flush()
                if child.wait() != 0:
                    raise subprocess.CalledProcessError(child.returncode, command)
                completed = True
    finally:
        try:
            for path in results.iterdir():
                if path.is_file() and path.suffix in {".json", ".jsonl", ".log"}:
                    shutil.copyfile(path, output / path.name)
        finally:
            drive.flush_and_unmount(timeout_ms=600_000 if completed else 180_000)
            print("Google Drive flush and unmount completed", flush=True)


run()
