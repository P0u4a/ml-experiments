"""Modal definitions only. Importing this module does not launch any compute."""
from pathlib import Path
import json
import modal
from persona_sdf.training.sdf import GPU_TIMEOUT, PREP_TIMEOUT

app = modal.App("persona-philosophy-sdf-midtrain")
volume = modal.Volume.from_name("persona-sdf-midtrain", create_if_missing=True)
image = (
    modal.Image.debian_slim(python_version="3.11")
    .uv_sync(groups=["train"], extra_options="--no-default-groups", uv_version="0.9.28")
    .env({"HF_HOME": "/sdf/hf-cache", "TOKENIZERS_PARALLELISM": "false",
          "HF_HUB_DISABLE_TELEMETRY": "1", "OMP_NUM_THREADS": "4"})
    .add_local_python_source("persona_sdf")
)
shared = dict(image=image, volumes={"/sdf": volume},
              secrets=[modal.Secret.from_name("huggingface-secret", required_keys=["HF_TOKEN"])],
              cpu=(4.0, 4.0), memory=(32768, 32768), retries=0,
              max_containers=1, scaledown_window=2)


@app.function(**shared, timeout=PREP_TIMEOUT)
def prepare(cfg: dict) -> dict:
    from persona_sdf.training.sdf import prepare_data
    result = prepare_data(cfg, Path("/sdf"))
    volume.commit()
    return result


@app.function(**shared, gpu="H100", timeout=GPU_TIMEOUT)
def midtrain(cfg: dict) -> dict:
    from persona_sdf.training.sdf import train_model
    volume.reload()
    return train_model(cfg, Path("/sdf"), volume.commit)


@app.function(**shared, timeout=1800)
def publish(result: dict, repo_id: str) -> dict:
    """Publish only a verified complete checkpoint, using the user-added secret."""
    import hashlib
    import shutil
    from huggingface_hub import HfApi
    from huggingface_hub.errors import RepositoryNotFoundError
    from persona_sdf.training.sdf import EXPECTED_TOKENS, MODEL_ID, MODEL_REVISION

    volume.reload()
    if (result.get("status") != "COMPLETE" or result.get("seen_targets") != EXPECTED_TOKENS - 1
            or result.get("seen_blocks") != 20972):
        raise ValueError("Refusing to publish an incomplete epoch")
    output = Path(result["output"])
    disk_status = json.loads((output / "run.json").read_text())
    if disk_status["status"] != "COMPLETE":
        raise ValueError("Persisted run is not complete")
    merged = output / "merged"
    config = json.loads((merged / "config.json").read_text())
    if config.get("quantization_config"):
        raise ValueError("Quantized checkpoint is forbidden")
    weights = list(merged.glob("*.safetensors"))
    if not weights:
        raise ValueError("No checkpoint weights found")
    api = HfApi()
    if api.whoami()["name"] != "P0u4a" or not repo_id.startswith("P0u4a/"):
        raise ValueError("Expected the user's personal Hugging Face account")
    try:
        existing = api.model_info(repo_id)
    except RepositoryNotFoundError:
        api.create_repo(repo_id, private=True, repo_type="model")
    else:
        if not existing.private:
            raise ValueError("Refusing to upload to a public model")
        if any(f.rfilename.endswith(".safetensors") for f in existing.siblings):
            raise ValueError("Destination already has weights; verify it before replacing anything")
    shutil.copytree(output / "adapter", merged / "adapter", dirs_exist_ok=True)
    (merged / "training_report.json").write_text(json.dumps(result, indent=2) + "\n")
    (merged / "README.md").write_text(
        "---\nbase_model: dlab-spp/t0-mt-3b-base\nlibrary_name: transformers\n"
        "pipeline_tag: text-generation\nlicense: other\n"
        "license_name: upstream-license-to-be-finalised\n"
        "license_link: https://huggingface.co/dlab-spp/t0-mt-3b-base#citation\n"
        "tags:\n- synthetic-document-finetuning\n- lora\n- alignment\n"
        "datasets:\n- P0u4a/msm-ai-assistant-philosophy-spec\n---\n\n"
        "# Philosophy SDF midtrained 3B base\n\n"
        f"Derived from [{MODEL_ID}](https://huggingface.co/{MODEL_ID}), "
        f"`step-0` commit `{MODEL_REVISION}`. The upstream license is marked "
        "to be finalised; this derivative does not grant additional rights.\n\n"
        "One complete epoch over 13,201 decontaminated philosophy documents: "
        "42,928,718 next-token targets, 20,972 packed blocks. LoRA rank 64, "
        "alpha 128 on attention and MLP projections; AdamW, learning rate 1e-4, "
        "cosine decay, 5% warmup, weight decay 0.01, context 2048. "
        "Follows the MSM method in https://arxiv.org/abs/2605.02087.\n\n"
        "Root safetensors contain the merged, unquantized BF16 model. "
        "`adapter/` also contains the LoRA adapter for the pinned base. "
        "See `training_report.json` for exact provenance, metrics, and coverage. "
        "This is a base continuation model; no alignment/chat fine-tuning or "
        "behavioral evaluation was performed.\n", encoding="utf-8")
    commit = api.upload_folder(repo_id=repo_id, folder_path=merged,
                               commit_message="Upload complete unquantized philosophy SDF checkpoint")
    info = api.model_info(repo_id, revision=commit.oid, files_metadata=True)
    if not info.private:
        raise ValueError("Uploaded model is not private")
    files = {f.rfilename: f for f in info.siblings}
    checked = {}
    for path in merged.rglob("*.safetensors"):
        name = str(path.relative_to(merged))
        with path.open("rb") as handle:
            digest = hashlib.file_digest(handle, "sha256").hexdigest()
        remote = files[name]
        if not remote.lfs or remote.lfs.sha256 != digest or remote.size != path.stat().st_size:
            raise ValueError(f"Remote checkpoint verification failed: {name}")
        checked[name] = digest
    published = dict(repo_id=repo_id, revision=commit.oid, private=True,
                     verified_weight_sha256=checked,
                     url=f"https://huggingface.co/{repo_id}")
    (output / "publication.json").write_text(json.dumps(published, indent=2) + "\n")
    volume.commit()
    return published


@app.function(image=image, cpu=(0.125, 0.125), memory=(256, 512),
              timeout=25200, retries=0, max_containers=1)
def workflow(cfg: dict, repo_id: str = "") -> dict:
    """Durable remote coordination: preparation, GPU epoch, private publication."""
    prepared = prepare.remote(cfg)
    print("PREPARATION_COMPLETE", json.dumps(prepared), flush=True)
    trained = midtrain.remote(cfg)
    print("TRAINING_RESULT", json.dumps(trained), flush=True)
    if trained["status"] != "COMPLETE":
        return dict(status="INCOMPLETE", training=trained)
    if not repo_id:
        return dict(status="COMPLETE", training=trained)
    published = publish.remote(trained, repo_id)
    print("PUBLISHED", json.dumps(published), flush=True)
    return dict(status="COMPLETE", training=trained, publication=published)


@app.local_entrypoint()
def launch(publish_to: str = ""):
    from persona_sdf.training.sdf import default_config
    call = workflow.spawn(default_config(), publish_to)
    record = dict(app_id=app.app_id, function_call_id=call.object_id,
                  config=default_config(), status="LAUNCHED")
    Path("artifacts").mkdir(exist_ok=True)
    Path("artifacts/active_run.json").write_text(json.dumps(record, indent=2) + "\n")
    print(json.dumps(record, indent=2))
