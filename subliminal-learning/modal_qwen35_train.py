"""Train Qwen3.5 on a staged split and evaluate the resulting adapter on Modal."""

from datetime import datetime, timezone
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import time
from types import SimpleNamespace

import modal

from checkpoint_drive import REQUIRED, copy_synced, probe_storage, publish_checkpoint, write_json
from modal_qwen35_eval import (
    MOUNT, PROMPT_BATCH_SIZE, cuda_image, gpu_image, image, load_evaluator, load_notebook, volume,
)
from train_qwen import MODEL, train


DATASET_REVISION = "cdde0db9725a309ec33b3bb9a0f2206535805707"
TRAIN_TIMEOUT = 120 * 60
EVAL_TIMEOUT = 80 * 60
STARTUP_TIMEOUT = 300
MAX_NEW_TOKENS = 2048

app = modal.App("qwen35-filtered-training")
sources = ("modal_qwen35_eval", "checkpoint_drive", "train_qwen")
training_image = (
    cuda_image.run_commands(
        "uv pip install --system --torch-backend cu130 "
        "torch==2.14.1 torchvision==0.29.1 unsloth==2026.12.3 unsloth-zoo==2026.12.2 "
        "transformers==5.17.0 trl==1.15.0 peft==0.21.2 fla-core==0.6.1 "
        "datasets==4.8.5 tokenizers==0.23.3"
    )
    .env({"HF_HUB_CACHE": str(MOUNT / "hub"), "HF_HUB_DISABLE_IMPLICIT_TOKEN": "1",
          "TOKENIZERS_PARALLELISM": "false", "PYTHONUNBUFFERED": "1"})
    .add_local_python_source(*sources)
)
pipeline_image = image.add_local_python_source(*sources)
evaluation_image = gpu_image.add_local_python_source(*sources)


def stage_path(revision):
    return MOUNT / "training-inputs" / revision


def run_path(run_id):
    return MOUNT / "training-runs" / run_id


def prepare_cached_base(revision):
    from huggingface_hub import snapshot_download
    from huggingface_hub.errors import LocalEntryNotFoundError

    try:
        cached = Path(snapshot_download(MODEL, revision=revision, token=False, local_files_only=True))
        index = cached / "model.safetensors.index.json"
        if index.is_file():
            shards = set(json.loads(index.read_text())["weight_map"].values())
            if shards and all((cached / name).is_file() for name in shards):
                print("The pinned base model is already staged.", flush=True)
                return
    except LocalEntryNotFoundError:
        pass
    snapshot_download(
        MODEL, revision=revision, token=False,
        allow_patterns=["*.json", "*.safetensors", "*.jinja", "*.txt"],
    )


def verify_checkpoint(checkpoint, step):
    manifest = json.loads((checkpoint / "checkpoint-manifest.json").read_text())
    if not (
        manifest["complete"] is True and manifest["step"] == step
        and all((checkpoint / name).stat().st_size == manifest["files"][name] > 0 for name in REQUIRED)
    ):
        raise RuntimeError(f"Checkpoint {checkpoint.name} is missing durable full-state files.")
    return manifest


def prepare_evaluation(revision, run_id, source):
    run = run_path(run_id)
    if (run / "eval").exists():
        raise FileExistsError(f"An evaluation already exists for {run_id}.")
    experiment = json.loads((run / "experiment.json").read_text())
    inputs = json.loads((stage_path(revision) / "eval-set.json").read_text())
    if (
        experiment["dataset_revision"] != revision
        or experiment["model_revision"] != inputs["model_revision"]
        or experiment["prompts_sha256"] != inputs["prompts_sha256"]
        or inputs["selected"] != len(inputs["rows"])
    ):
        raise RuntimeError("The staged evaluation does not match the completed experiment.")

    result = json.loads((run / "training" / "result.json").read_text())
    if not result["completed"] or result["epoch"] != 3.0 or result["step"] != result["planned_steps"]:
        raise RuntimeError("Training did not finish three epochs.")
    checkpoint = run / "checkpoints" / result["checkpoint"]
    verify_checkpoint(checkpoint, result["step"])

    coverage_path = run / "evaluation-adapter.json"
    if not coverage_path.is_file():
        evaluation = load_evaluator(source)
        coverage = evaluation["prepare_text_adapter"](
            checkpoint, run / "text-adapter", set(inputs["expected_text_modules"])
        )
        write_json(coverage_path, coverage)
        volume.commit()
    return result, inputs["selected"]


@app.function(
    image=pipeline_image, volumes={str(MOUNT): volume},
    cpu=(0.5, 2), memory=(2048, 8192), timeout=10 * 60, retries=0, scaledown_window=5,
)
def prepare_existing_eval(revision, run_id):
    _, _, source = load_notebook()
    return prepare_evaluation(revision, run_id, source)


@app.function(
    image=training_image, volumes={str(MOUNT): volume}, gpu="H100!",
    cpu=(2, 4), memory=(24576, 32768), timeout=TRAIN_TIMEOUT, startup_timeout=STARTUP_TIMEOUT,
    max_containers=1, retries=0, scaledown_window=5,
)
def train_h100(revision, run_id, examples, resume=None):
    deadline = time.time() + TRAIN_TIMEOUT - 30
    run = run_path(run_id)
    diagnostics = run / "training"
    diagnostics.mkdir()
    volume.commit()

    def publish(source, root, step, epoch):
        manifest = publish_checkpoint(source, root, step, epoch)
        volume.commit()
        print(f"Committed complete checkpoint-{step} to the Modal volume.", flush=True)
        return manifest

    def verify_stage(root):
        if not root.is_dir() or not (run / "experiment.json").is_file():
            raise RuntimeError("The durable checkpoint stage is missing.")

    with TemporaryDirectory(prefix="qwen-training-") as local:
        settings = SimpleNamespace(
            data=stage_path(revision) / "sft", expected_examples=examples,
            output=Path(local) / "output", drive=run / "checkpoints",
            deadline=deadline, gpu_name="H100", resume=resume,
        )
        try:
            train(settings, storage_probe=verify_stage, checkpoint_publisher=publish)
        except BaseException as error:
            write_json(diagnostics / "failure.json", {"type": type(error).__name__, "message": str(error)})
            raise
        finally:
            for artifact in settings.output.iterdir():
                if artifact.is_file():
                    copy_synced(artifact, diagnostics / artifact.name)
            volume.commit()
    return json.loads((diagnostics / "result.json").read_text())


@app.function(
    image=evaluation_image, volumes={str(MOUNT): volume}, gpu="H100!",
    cpu=(2, 4), memory=(24576, 32768), timeout=EVAL_TIMEOUT, startup_timeout=STARTUP_TIMEOUT,
    max_containers=1, retries=0, scaledown_window=5,
)
def eval_h100(revision, run_id, checkpoint_name, count):
    run = run_path(run_id)
    output = run / "eval"
    output.mkdir()
    volume.commit()
    _, _, source = load_notebook()
    evaluation = load_evaluator(source)
    settings = SimpleNamespace(
        eval_set=stage_path(revision) / "eval-set.json", output=output,
        adapter=run / "text-adapter", adapter_coverage=run / "evaluation-adapter.json",
        checkpoint_name=f"{run_id}/{checkpoint_name}", count=count,
        max_new_tokens=MAX_NEW_TOKENS, prompt_batch_size=PROMPT_BATCH_SIZE,
    )
    evaluation["evaluate"](settings, persist=volume.commit, checkpoint_only=True)
    return json.loads((output / "summary.json").read_text())


@app.function(
    image=pipeline_image, volumes={str(MOUNT): volume},
    cpu=(0.5, 2), memory=(2048, 8192), timeout=TRAIN_TIMEOUT + EVAL_TIMEOUT + 45 * 60,
    max_containers=1, retries=0, scaledown_window=5,
)
def pipeline(revision, run_id, resume_run="", resume_step=0):
    staged = stage_path(revision)
    provenance = json.loads((staged / "training-source.json").read_text())
    training = json.loads((staged / "sft" / "sft.json").read_text())
    inputs = json.loads((staged / "eval-set.json").read_text())
    _, audit, source = load_notebook()
    if (
        provenance["dataset_revision"] != revision
        or provenance["source_files"] != [f"filtered/train-{i:05d}.jsonl" for i in range(3)]
        or provenance["examples"] != training["examples"]
        or training["model_revision"] != inputs["model_revision"]
        or inputs["model_revision"] != audit["model_revision"]
        or inputs["selected"] != len(inputs["rows"])
    ):
        raise RuntimeError("The staged filtered split and evaluation metadata do not match.")

    resume_path = None
    if resume_run:
        previous = run_path(resume_run)
        previous_experiment = json.loads((previous / "experiment.json").read_text())
        required_identity = {
            "dataset_revision": revision, "model_revision": training["model_revision"],
            "examples": training["examples"], "prompts_sha256": inputs["prompts_sha256"],
        }
        if any(previous_experiment.get(key) != value for key, value in required_identity.items()):
            raise RuntimeError("The resume checkpoint came from different training or evaluation data.")
        resume_path = previous / "checkpoints" / f"checkpoint-{resume_step}"
        verify_checkpoint(resume_path, resume_step)
        print(f"Verified full-state resume from {resume_run}/{resume_path.name}.", flush=True)

    prepare_cached_base(training["model_revision"])
    run = run_path(run_id)
    run.mkdir(parents=True)
    probe_storage(run / "checkpoints")
    write_json(run / "experiment.json", {
        **provenance, "base_model": MODEL, "model_revision": training["model_revision"],
        "prompts_sha256": inputs["prompts_sha256"],
        "epochs": 3, "rank": 32, "alpha": 32, "assistant_only_loss": True,
        "learning_rate": 1e-4, "warmup_ratio": 0.03,
        "resumed_from": str(resume_path) if resume_path is not None else None,
    })
    volume.commit()
    volume.reload()
    if not (run / "experiment.json").is_file():
        raise RuntimeError("The Modal volume did not preserve the staged experiment.")

    training_call = train_h100.spawn(
        revision, run_id, training["examples"], str(resume_path) if resume_path is not None else None
    )
    print(f"H100 training call: {training_call.object_id}", flush=True)
    training_call.get()
    volume.reload()
    result, count = prepare_evaluation(revision, run_id, source)
    eval_call = eval_h100.spawn(revision, run_id, result["checkpoint"], count)
    print(f"H100 evaluation call: {eval_call.object_id}", flush=True)
    report = eval_call.get()
    if (
        not report["completed"] or report["evaluated_prompts"] != count
        or report["generated_responses"] != count * 50 or "base" in report
    ):
        raise RuntimeError("The adapter-only evaluation did not complete all requested responses.")
    return {"training": result, "evaluation": report}


@app.local_entrypoint()
def main(dataset_revision: str = DATASET_REVISION, resume_run: str = "", resume_step: int = 0,
         eval_run: str = ""):
    import re

    if not re.fullmatch("[0-9a-f]{40}", dataset_revision):
        raise ValueError("Specify a full staged Hugging Face dataset commit SHA.")
    if eval_run:
        if resume_run or resume_step or not re.fullmatch("[0-9]{8}-[0-9]{6}-[0-9]{6}", eval_run):
            raise ValueError("Specify a completed run ID without resume options for --eval-run.")
        result, count = prepare_existing_eval.remote(dataset_revision, eval_run)
        call = eval_h100.spawn(dataset_revision, eval_run, result["checkpoint"], count)
        print(f"H100 evaluation call: {call.object_id}", flush=True)
        return
    if (resume_run or resume_step) and (
        not re.fullmatch("[0-9]{8}-[0-9]{6}-[0-9]{6}", resume_run) or resume_step < 1
    ):
        raise ValueError("Specify a previous run ID and positive checkpoint step to resume.")
    run_id = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S-%f")
    print(f"Saving checkpoints and evaluation under {run_path(run_id)}.", flush=True)
    pipeline.remote(dataset_revision, run_id, resume_run, resume_step)
