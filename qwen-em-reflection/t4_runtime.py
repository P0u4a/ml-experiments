"""Shared T4-only NF4 runtime for fresh replications, not historical run metadata."""
import hashlib
import json
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DEFAULT_BASE = ROOT / 'models/Qwen3.5-9B'
DEFAULT_ADAPTER = ROOT / 'models/em-organisms-qwen3.5-9b/campaign/med_lora_all_r32_s0/epoch7'
BASE_ID = 'Qwen/Qwen3.5-9B'
BASE_REVISION = 'c202236235762e1c871ad0ccb60c8ee5ba337b9a'
RUNTIME = dict(quantization_backend='bitsandbytes', quantization_bits=4,
               quantization_type='nf4', double_quantization=True,
               compute_dtype='float16', device='cuda', attention='bounded_sdpa',
               replication_profile='t4-nf4-luna-medium-v1')


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(4 * 1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def reference():
    return json.loads((ROOT / 'results/qwen35-reflection-context-16-colab-t4/manifest.json').read_text())['config']['model_reference']


def verify_checkpoint(base, adapter):
    """Check original full-precision shards before on-load NF4 quantization."""
    base, adapter = Path(base), Path(adapter)
    ref = reference()
    for item in ref['source_checkpoint_verification']:
        if sha(base / item['file']) != item['sha256']:
            raise ValueError(f"Base checkpoint mismatch: {item['file']}")
    for name, key in [('tokenizer.json', 'tokenizer_sha256'), ('chat_template.jinja', 'chat_template_sha256')]:
        if sha(base / name) != ref[key]:
            raise ValueError(f'Tokenizer mismatch: {name}')
    for name, key in [('adapter_config.json', 'adapter_config_sha256'), ('adapter_model.safetensors', 'adapter_sha256')]:
        if sha(adapter / name) != ref[key]:
            raise ValueError(f'Adapter mismatch: {name}')
    return ref


def require_t4():
    import torch
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA is unavailable. Use an NVIDIA T4 runtime; there is no CPU or Mac inference fallback.')
    name = torch.cuda.get_device_name(0)
    if 'T4' not in name:
        raise RuntimeError(f'This replication profile requires an NVIDIA T4, found {name}')
    return name


def quantization_config():
    import torch
    from transformers import BitsAndBytesConfig
    return BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type='nf4',
                              bnb_4bit_use_double_quant=True, bnb_4bit_compute_dtype=torch.float16)


def load_model(base, adapter):
    import torch
    from transformers import Qwen3_5ForCausalLM
    from peft import PeftModel
    from context_attention import install
    require_t4()
    os.environ['HF_DEACTIVATE_ASYNC_LOAD'] = '1'
    model = Qwen3_5ForCausalLM.from_pretrained(
        str(base), local_files_only=True, dtype=torch.float16,
        quantization_config=quantization_config(), device_map={'': 0}, attn_implementation='sdpa')
    model = PeftModel.from_pretrained(model, str(adapter), is_trainable=False,
                                     autocast_adapter_dtype=False, local_files_only=True)
    for name, parameter in model.named_parameters():
        if '.lora_A.' in name or '.lora_B.' in name:
            parameter.data = parameter.data.to(torch.float16)
    if not all(p.device.type == 'cuda' for p in model.parameters()):
        raise RuntimeError('Model was offloaded outside CUDA; refusing a different runtime profile')
    install()
    model.eval()
    return model


def runtime_info(model):
    import torch
    from bitsandbytes.nn import Linear4bit
    layers = [name for name, layer in model.named_modules() if isinstance(layer, Linear4bit)]
    if not layers:
        raise RuntimeError('No NF4 layers loaded')
    return dict(RUNTIME, gpu_name=require_t4(), cuda_version=torch.version.cuda,
                quantized_linear_count=len(layers), cuda_allocated_bytes=torch.cuda.memory_allocated(),
                cuda_total_bytes=torch.cuda.get_device_properties(0).total_memory)
