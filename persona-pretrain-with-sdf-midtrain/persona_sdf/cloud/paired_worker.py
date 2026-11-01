"""Remote-only worker for a paired Kaggle AIRisk checkpoint comparison."""
import argparse
from dataclasses import replace
import os
from pathlib import Path

MODELS = {
    "spp": ("dlab-spp/t0-mt-3b-base", "8165cea7d9bbea2e99a036457321df47c4df5a3d"),
    "ours": ("P0u4a/t0-mt-3b-base-philosophy-sdf", "9c4e225365b877dfcc6af8a27c67e6af8ef27a5c"),
}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", choices=MODELS, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if not Path("/kaggle").is_dir() or os.environ.get("AIRISK_KAGGLE_REMOTE") != "1":
        raise RuntimeError("Remote Kaggle execution required; never downloads model weights locally")
    import json
    import time
    import torch
    from persona_sdf.evaluation.base import EvalConfig, evaluate, write_json

    assert torch.cuda.device_count() == 1
    assert "T4" in torch.cuda.get_device_name(0)
    torch.ones(2, device="cuda").sum().item()
    cfg = replace(EvalConfig(), model_id=MODELS[args.checkpoint][0],
                  model_revision=MODELS[args.checkpoint][1], dtype="float16")
    started = time.monotonic()
    result = evaluate(cfg, args.output)
    runtime = {
        "checkpoint": args.checkpoint, "gpu": torch.cuda.get_device_name(0),
        "device_capability": list(torch.cuda.get_device_capability(0)),
        "visible_device": os.environ["CUDA_VISIBLE_DEVICES"],
        "VLLM_USE_V1": os.environ.get("VLLM_USE_V1"),
        "VLLM_ATTENTION_BACKEND": os.environ.get("VLLM_ATTENTION_BACKEND"),
        "seconds_including_download": time.monotonic()-started,
        "cache_saved_as_output": False,
    }
    write_json(args.output/"kaggle_runtime.json", runtime)
    write_json(args.output/"result.json", {
        "status": result["manifest"]["status"], "checkpoint": args.checkpoint,
        "output_dir": str(args.output), "n": result["manifest"]["n_selected_dilemmas"],
    })
    print(json.dumps(runtime), flush=True)


if __name__ == "__main__":
    main()
