"""Publish complete Transformers PEFT checkpoints to a native Colab Drive mount."""

import json
import os
from pathlib import Path
import shutil
import time


DRIVE = Path("/content/drive")
EXPERIMENTS = DRIVE / "MyDrive/subliminal-learning"
REQUIRED = {
    "adapter_config.json", "adapter_model.safetensors", "optimizer.pt", "scheduler.pt",
    "rng_state.pth", "trainer_state.json",
}


def write_json(path, value):
    temp = path.with_name(path.name + ".tmp")
    with temp.open("w") as file:
        json.dump(value, file, indent=2, allow_nan=False)
        file.write("\n")
        file.flush()
        os.fsync(file.fileno())
    temp.replace(path)


def copy_synced(source, destination):
    with open(source, "rb") as reader, open(destination, "wb") as writer:
        shutil.copyfileobj(reader, writer, 8 * 1024 * 1024)
        writer.flush()
        os.fsync(writer.fileno())
    return destination


def drive_probe(root=EXPERIMENTS):
    if not os.path.ismount(DRIVE) or not (DRIVE / "MyDrive").is_dir():
        raise RuntimeError("Native Google Drive mount is required at /content/drive")
    probe_storage(root)


def probe_storage(root):
    root.mkdir(parents=True, exist_ok=True)
    probe = root / f".qwen-drive-test-{time.time_ns()}.json"
    write_json(probe, {"drive_write": True})
    if json.loads(probe.read_text()) != {"drive_write": True}:
        raise RuntimeError("Checkpoint storage write/read probe failed")
    probe.unlink()
    print(f"Checkpoint storage write/read and rename verified under {root}", flush=True)


def publish(source, root, step, epoch):
    if not os.path.ismount(DRIVE):
        raise RuntimeError("Drive mount changed")
    return publish_checkpoint(source, root, step, epoch)


def publish_checkpoint(source, root, step, epoch):
    name = f"checkpoint-{step}"
    if source.name != name:
        raise RuntimeError("Checkpoint directory changed")
    current = json.loads((source / "trainer_state.json").read_text())
    files = {str(path.relative_to(source)): path.stat().st_size
             for path in source.rglob("*") if path.is_file()}
    if current["global_step"] != step or not all(files.get(file, 0) > 0 for file in REQUIRED):
        raise RuntimeError(f"Checkpoint {step} is missing complete Trainer state")
    pending = root / (name + ".partial")
    destination = root / name
    if destination.exists():
        raise FileExistsError(destination)
    shutil.copytree(source, pending, copy_function=copy_synced)
    for file, size in files.items():
        if (pending / file).stat().st_size != size:
            raise RuntimeError(f"Checkpoint copy has the wrong size for {file}")
    pending.rename(destination)
    manifest = {"complete": True, "step": step, "epoch": epoch, "files": files}
    write_json(destination / "checkpoint-manifest.json", manifest)
    print(f"Checkpoint {step} published ({sum(files.values()) / 2**20:.0f} MiB)", flush=True)
    return manifest
