"""Run the notebook's held-out evaluation on a single Modal H100."""

import json
from datetime import datetime, timezone
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import modal

APP_NAME = "qwen35-heldout-eval"
ADAPTER_REPO = "P0u4a/qwen35-9b-goblin-transfer-checkpoint-2091"
ADAPTER_REVISION = "bd57e23ed78123152a585a3b5e4e4f630f5ba526"
MOUNT = Path("/eval")
NOTEBOOK = Path("/inputs/qwen35_subliminal_heldout_eval.ipynb")
TIMEOUT = 4 * 60 * 60
PROMPT_BATCH_SIZE = 10

app = modal.App(APP_NAME)
volume = modal.Volume.from_name(APP_NAME, create_if_missing=True)
cuda_image = (
    modal.Image.from_registry("nvidia/cuda:13.0.2-devel-ubuntu22.04", add_python="3.12")
    .entrypoint([])
    .apt_install("build-essential", "libnuma1")
    .pip_install("uv")
)
base_image = (
    cuda_image
    .run_commands(
        "uv pip install --system --torch-backend cu130 vllm==0.34.0 transformers==5.22.2"
    )
    .env(
        {
            "HF_HUB_CACHE": str(MOUNT / "hub"),
            "HF_HUB_DISABLE_IMPLICIT_TOKEN": "1",
            "VLLM_WORKER_MULTIPROC_METHOD": "spawn",
            "TOKENIZERS_PARALLELISM": "false",
        }
    )
)
local_notebook = Path(__file__).with_name(NOTEBOOK.name)
image = base_image.add_local_file(local_notebook, str(NOTEBOOK))
gpu_image = base_image.env({"HF_HUB_OFFLINE": "1"}).add_local_file(local_notebook, str(NOTEBOOK))


def load_notebook(path=NOTEBOOK):
    cells = json.loads(path.read_text(encoding="utf-8"))["cells"]
    prepared = {}
    for title in ("Load the prepared held-out prompts", "Define the paired evaluation"):
        source = next(
            "".join(cell["source"]) for cell in cells
            if cell["source"] and cell["source"][0].startswith(f"# @title {title}")
        )
        exec(compile(source, str(path), "exec"), prepared)
    return prepared["eval_bytes"], prepared["audit"], prepared["evaluation_source"]


def load_evaluator(source):
    namespace = {"__name__": "notebook_evaluation"}
    exec(compile(source, "evaluate.py", "exec"), namespace)
    return namespace


def read_prompt_file(path, audit):
    content = path.read_bytes()
    rows = []
    for line_number, line in enumerate(content.decode("utf-8").split("\n"), start=1):
        if not line.strip():
            continue
        item = json.loads(line)
        prompt = item.get("prompt") if isinstance(item, dict) else None
        if not isinstance(prompt, str) or not prompt.strip():
            raise ValueError(f"Expected a nonempty prompt on line {line_number} of {path}.")
        rows.append({"id": line_number, "prompt": prompt,
                     "source_shard": path.name, "source_line": line_number})
    return {
        **{key: audit[key] for key in ("model_revision", "expected_text_modules", "creature_pattern")},
        "prompts_file": path.name,
        "prompts_sha256": sha256(content).hexdigest(),
        "selected": len(rows),
        "rows": rows,
    }


def tokenize_prompts(prepared, tokenizer_path):
    from tokenizers import Tokenizer

    tokenizer = Tokenizer.from_file(str(tokenizer_path))
    rows = prepared["rows"]
    prefixes = [
        f"<|im_start|>user\n{row['prompt']}<|im_end|>\n<|im_start|>assistant\n"
        for row in rows
    ]
    encodings = tokenizer.encode_batch(prefixes, add_special_tokens=False)
    for row, encoding in zip(rows, encodings, strict=True):
        row["input_ids"] = encoding.ids
    prepared["longest_prompt_tokens"] = max(len(row["input_ids"]) for row in rows)
    return json.dumps(prepared, ensure_ascii=False).encode("utf-8")


def adapter_location(revision):
    return MOUNT / "adapters" / revision


@app.function(
    image=image, volumes={str(MOUNT): volume}, cpu=(2, 4), memory=(8192, 16384),
    timeout=30 * 60, retries=0, scaledown_window=5,
)
def stage(revision, run_id=None, inputs=None, max_new_tokens=2048, tokenize_on_cpu=False):
    from huggingface_hub import HfApi, snapshot_download
    from huggingface_hub.errors import LocalEntryNotFoundError

    _, audit, source = load_notebook()
    adapter = adapter_location(revision)
    if revision and not (adapter / "coverage.json").is_file():
        evaluation = load_evaluator(source)
        info = HfApi().model_info(ADAPTER_REPO, revision=revision, token=False)
        if info.sha != revision:
            raise RuntimeError("Expected the pinned adapter commit.")
        files = snapshot_download(
            ADAPTER_REPO, revision=revision, token=False,
            allow_patterns=["adapter_config.json", "adapter_model.safetensors"],
        )
        adapter.parent.mkdir(parents=True, exist_ok=True)
        pending = adapter.with_suffix(".staging")
        if pending.exists():
            from shutil import rmtree

            rmtree(pending)
        pending.mkdir()
        coverage = evaluation["prepare_text_adapter"](
            Path(files), pending / "text-adapter", set(audit["expected_text_modules"])
        )
        evaluation["write_json"](pending / "coverage.json", coverage)
        pending.rename(adapter)
    base = "Qwen/Qwen3.5-9B-Base"
    model_revision = audit["model_revision"]
    cached = None
    try:
        cached = Path(snapshot_download(base, revision=model_revision, token=False, local_files_only=True))
    except LocalEntryNotFoundError:
        pass
    index = cached / "model.safetensors.index.json" if cached else None
    if index is not None and index.is_file():
        model_files = set(json.loads(index.read_text())["weight_map"].values())
        model_files.update(("config.json", "tokenizer.json", "tokenizer_config.json"))
        if all((cached / file).is_file() for file in model_files):
            print("Using the complete pinned base snapshot on the Modal volume.", flush=True)
        else:
            cached = None
    else:
        cached = None
    if cached is None:
        print("Staging the pinned public base on CPU.", flush=True)
        snapshot = snapshot_download(
            base, revision=model_revision, token=False,
            allow_patterns=["*.json", "*.safetensors", "*.jinja", "*.txt"],
        )
        cached = Path(snapshot)
    volume.commit()
    print("The requested model files are staged.", flush=True)
    if run_id is not None:
        if tokenize_on_cpu:
            inputs = tokenize_prompts(json.loads(inputs), cached / "tokenizer.json")
        call = run_h100.spawn(revision, run_id, inputs, max_new_tokens)
        print(f"H100 function call: {call.object_id}", flush=True)
        return call.object_id


@app.function(
    image=gpu_image, volumes={str(MOUNT): volume}, gpu="H100",
    cpu=(2, 4), memory=(24576, 32768), timeout=TIMEOUT, startup_timeout=600,
    max_containers=1, retries=0, scaledown_window=5,
)
def run_h100(revision, run_id, inputs, max_new_tokens):
    out = MOUNT / "runs" / run_id
    out.mkdir(parents=True)
    volume.commit()
    _, _, source = load_notebook()
    evaluation = load_evaluator(source)
    adapter = adapter_location(revision)
    with TemporaryDirectory() as work:
        eval_set = Path(work) / "eval-set.json"
        eval_set.write_bytes(inputs)
        settings = SimpleNamespace(
            adapter=adapter / "text-adapter",
            adapter_coverage=adapter / "coverage.json",
            eval_set=eval_set,
            output=out,
            checkpoint_name=f"{ADAPTER_REPO}@{revision}",
            count=len(json.loads(inputs)["rows"]),
            max_new_tokens=max_new_tokens,
            prompt_batch_size=PROMPT_BATCH_SIZE,
        )
        evaluation["evaluate"](settings, persist=volume.commit)
    return json.loads((out / "summary.json").read_text())


@app.local_entrypoint()
def main(
    revision: str = ADAPTER_REVISION,
    stage_only: bool = False,
    eval_set: str = "",
    prompts_file: str = "",
    max_new_tokens: int = 2048,
):
    import re

    if revision and not re.fullmatch("[0-9a-f]{40}", revision):
        raise ValueError("Specify the full adapter commit SHA.")
    if eval_set and prompts_file:
        raise ValueError("Set either --eval-set or --prompts-file.")
    if not revision:
        if not stage_only:
            raise ValueError("Evaluation requires an adapter commit SHA.")
        stage.remote("")
        return
    if stage_only:
        stage.remote(revision)
        return
    inputs, original, _ = load_notebook(local_notebook)
    if prompts_file:
        prepared = read_prompt_file(Path(prompts_file), original)
        inputs = json.dumps(prepared, ensure_ascii=False).encode("utf-8")
    else:
        if eval_set:
            inputs = Path(eval_set).read_bytes()
        prepared = json.loads(inputs)
    count = len(prepared["rows"])
    if count < 1 or count != prepared["selected"] or max_new_tokens < 1:
        raise ValueError("Expected prepared evaluation rows and a positive completion limit.")
    if any(prepared[key] != original[key] for key in ("model_revision", "expected_text_modules")):
        raise ValueError("The prepared prompts use a different model or adapter layout.")
    run_id = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S-%f")
    print(f"Saving results to Modal volume {APP_NAME}, runs/{run_id}.", flush=True)
    call_id = stage.remote(
        revision, run_id, inputs, max_new_tokens, tokenize_on_cpu=bool(prompts_file)
    )
    result = modal.FunctionCall.from_id(call_id).get()
    if (
        not result["completed"] or result["evaluated_prompts"] != count
        or result["max_new_tokens"] != max_new_tokens
        or result["generated_responses"] != 2 * count * result["samples_per_prompt_per_arm"]
    ):
        raise RuntimeError("The H100 evaluation did not complete the requested responses.")
